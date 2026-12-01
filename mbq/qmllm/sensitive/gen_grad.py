"""MBQ output-gradient statistics for unpadded Qwen calibration examples."""

from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from math import isfinite
from statistics import median

import torch
from tqdm import tqdm


PROJECTIONS = {"attn": "self_attn.o_proj", "mlp": "mlp.down_proj"}


@torch.enable_grad()
def generate_gradients(model, layers, batches, n_samples):
    # The model is frozen. Start the backward graph at the language decoder input.
    def enable_input_grad(module, args):
        args[0].requires_grad_()

    values = defaultdict(lambda: defaultdict(list))

    def collect(name, module, grad_input, grad_output):
        grad = grad_output[0].float()
        for modality, mask in present_masks.items():
            values[name][modality].append(grad[mask].abs().mean().detach())

    with ExitStack() as hooks:
        hooks.enter_context(layers[0].register_forward_pre_hook(enable_input_grad))
        for i, layer in enumerate(layers):
            for projection in PROJECTIONS.values():
                name = f"layers.{i}.{projection}"
                hooks.enter_context(layer.get_submodule(projection).register_full_backward_hook(partial(collect, name)))
        for inputs, masks in tqdm(batches, total=n_samples, desc="MBQ gradients"):
            present_masks = {m: mask for m, mask in masks.items() if mask.any()}
            labels = inputs["input_ids"].masked_fill(~masks["cap"], -100)
            loss = model(**inputs, labels=labels, use_cache=False).loss
            (loss / n_samples).backward()

    return {name: {f"{m}_avg_grad": torch.stack(samples).mean().item()
                   for m, samples in modalities.items()} for name, modalities in values.items()}


def gradient_weights(gradients, n_layers, modalities):
    """Clip each modality/text ratio from below at its cross-layer median."""
    weights = [{group: {"cap": 1.0} for group in PROJECTIONS} for _ in range(n_layers)]
    for group, projection in PROJECTIONS.items():
        for modality in modalities:
            ratios = []
            for i in range(n_layers):
                layer = f"layers.{i}"
                # Released Omni files have one statistic per layer. Upstream MBQ
                # and the generation stage have separate attention and MLP values.
                stats = gradients[layer] if layer in gradients else gradients[f"{layer}.{projection}"]
                cap = stats["cap_avg_grad"]
                if not isfinite(cap) or cap <= 0:
                    raise ValueError(f"Invalid text gradient at {layer}.{projection}: {cap}")
                ratio = stats[f"{modality}_avg_grad"] / cap
                if not isfinite(ratio) or ratio < 0:
                    raise ValueError(f"Invalid {modality}/text gradient ratio at {layer}.{projection}: {ratio}")
                ratios.append(ratio)
            floor = median(ratios)
            for row, ratio in zip(weights, ratios):
                row[group][modality] = max(ratio, floor)
    return weights
