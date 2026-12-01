"""AWQ and MBQ scale search on the framework's Qwen decoder and calibration rows."""

from collections import defaultdict
from contextlib import ExitStack
from functools import partial

import torch
from accelerate.utils import send_to_device
from tqdm import tqdm
from transformers import AutoProcessor

from custom_dataset import prepare_dataset, prepare_dataset_before_quant
from qmllm.methods.mbq.quantize.auto_scale import (
    qwen_scale_groups, scale_fc_fc, scale_ln_fcs, search_scale_grid,
)
from qmllm.sensitive.gen_grad import generate_gradients, gradient_weights
from quantize.quantizer import UniformAffineQuantizer
from utils import save_tensor_file


def decoder_path(model):
    # LMClass exposes the VL conditional generator or the Omni Thinker.
    return "model.language_model.layers" if hasattr(model, "language_model") else "model.layers"


def calibration_batches(model, args):
    vl = hasattr(model, "language_model")
    captions = vl and (args.write_mbq_gradients is not None or args.scale_search == "mbq")
    prompts = prepare_dataset(args.nsamples, args.dataset_type, args.data_root, with_captions=captions)
    processor = AutoProcessor.from_pretrained(args.model)
    device = next(model.parameters()).device
    for prompt in prompts:
        batch, = prepare_dataset_before_quant(processor, [prompt], is_qwen_vl=vl)
        inputs = batch.to(device)
        ids = inputs["input_ids"]
        masks = {"vis": ids == model.config.image_token_id}
        media = masks["vis"]
        if not vl:
            masks["aud"] = ids == model.config.audio_token_id
            media = media | masks["aud"]
        if captions:
            # Upstream Qwen supervision starts at the final assistant-turn marker.
            marker = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
            start = (ids[0] == marker).nonzero()[-1, 0]
            masks["cap"] = torch.arange(ids.shape[1], device=device)[None, :] >= start
        else:
            masks["cap"] = inputs["attention_mask"].bool() & ~media
        yield inputs, masks


def capture_inputs(model, first_layer, batches):
    hidden, kwargs, masks = [], [], []

    class Captured(Exception):
        pass

    def capture(module, args, layer_kwargs):
        hidden.append(args[0].cpu())
        # Dense decoder projections do not consume MAS's expanded channel masks.
        kwargs.append(send_to_device({k: v for k, v in layer_kwargs.items() if k != "multi_modal_mask"}, "cpu"))
        raise Captured

    with first_layer.register_forward_pre_hook(capture, with_kwargs=True):
        for inputs, token_masks in batches:
            try:
                model(**inputs, use_cache=False)
            except Captured:
                masks.append(send_to_device(token_masks, "cpu"))
    return hidden, kwargs, masks


def search_group(block, linears, features, kwargs, token_weights, weight_quant, act_quant):
    device = linears[0].weight.device
    weights = [fc.weight.detach() for fc in linears]

    def forward(x, row):
        output = block(x, **send_to_device(kwargs[row], device)) if kwargs else block(x)
        return output[0] if isinstance(output, tuple) else output

    # Pool all real tokens before the grid search. Keep only one example on the GPU.
    refs = []
    channel_sum = torch.zeros(features[0].shape[-1], device=device)
    tokens = 0
    for row, feature in enumerate(features):
        x = feature.to(device)
        channel_sum += x.abs().sum((0, 1), dtype=torch.float32)
        tokens += x.shape[1]
        refs.append(forward(x, row).cpu())

    def score(scale):
        for fc, weight in zip(linears, weights):
            fc.weight.data = weight_quant(weight * scale)
        error = torch.zeros((), device=device)
        for row, feature in enumerate(features):
            x = act_quant(feature.to(device) / scale)
            diff = forward(x, row).float() - refs[row].to(device).float()
            if token_weights is None:
                error += diff.square().sum()
            else:
                error += (diff.abs().sum(-1) * token_weights[row]).sum()
        # The MSE/weighted MAE denominator is constant across candidates.
        return error.item()

    try:
        return search_scale_grid((channel_sum / tokens).to(weights[0].dtype), score).cpu()
    finally:
        for fc, weight in zip(linears, weights):
            fc.weight.data = weight


@torch.no_grad()
def search_scales(model, args, batches, gradients):
    prefix = decoder_path(model)
    layers = model.get_submodule(prefix)
    hidden, kwargs, masks = capture_inputs(model, layers[0], batches)
    weight_quant = UniformAffineQuantizer(**args.weight_quant_params)
    act_quant = UniformAffineQuantizer(**args.act_quant_params)
    if args.scale_search == "mbq":
        modalities = [m for m in masks[0] if m != "cap" and any(row[m].any() for row in masks)]
        ratios = gradient_weights(gradients, len(layers), modalities)
    scales = []
    for i, layer in enumerate(tqdm(layers, desc=f"{args.scale_search.upper()} scale search")):
        device = next(layer.parameters()).device
        features = defaultdict(list)

        def record(name, module, inputs):
            features[name].append(inputs[0].cpu())

        groups = list(qwen_scale_groups(layer))
        with ExitStack() as hooks:
            for _, names, _, _ in groups:
                hooks.enter_context(layer.get_submodule(names[0]).register_forward_pre_hook(partial(record, names[0])))
            for row, x in enumerate(hidden):
                hidden[row] = layer(x.to(device), **send_to_device(kwargs[row], device))[0].cpu()

        for prev, names, inspect, group in groups:
            token_weights = None
            if args.scale_search == "mbq":
                ratio = ratios[i][group]
                token_weights = [sum(row[m].to(device) * w for m, w in ratio.items()) for row in masks]
            scale = search_group(layer.get_submodule(inspect), [layer.get_submodule(n) for n in names],
                                 features.pop(names[0]), kwargs if inspect == "self_attn" else None,
                                 token_weights, weight_quant, act_quant)
            path = f"{prefix}.{i}."
            scales.append((path + prev, tuple(path + n for n in names), scale))
    return {"scale": scales}


def calibrate(model, args, gradients):
    batches = calibration_batches(model, args)
    if args.write_mbq_gradients:
        layers = model.get_submodule(decoder_path(model))
        save_tensor_file(generate_gradients(model, layers, batches, args.nsamples), args.write_mbq_gradients)
    else:
        save_tensor_file(search_scales(model, args, batches, gradients), args.baseline_scales)


def apply_scales(model, path):
    """Fold upstream named scales into the dense decoder before the shared RTN path."""
    entries = torch.load(path, map_location="cpu", weights_only=True)["scale"]
    prefix = decoder_path(model)
    expected = ((f"{prefix}.{i}.", prev, names) for i, layer in enumerate(model.get_submodule(prefix))
                for prev, names, _, _ in qwen_scale_groups(layer))
    for (base, prev, names), (source, targets, scale) in zip(expected, entries, strict=True):
        if source != base + prev or tuple(targets) != tuple(base + n for n in names):
            raise ValueError(f"Expected scales for {base}{prev} -> {names}, found {source} -> {targets}")
        linears = [model.get_submodule(n) for n in targets]
        if scale.shape != (linears[0].in_features,) or not torch.all(torch.isfinite(scale) & (scale > 0)):
            raise ValueError(f"Invalid scale vector for {source}")
        previous = model.get_submodule(source)
        if isinstance(previous, torch.nn.Linear):
            scale_fc_fc(previous, linears[0], scale)
        else:
            scale_ln_fcs(previous, linears, scale)
