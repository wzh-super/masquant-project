# coding=utf-8 
# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#   http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import csv
from copy import deepcopy
from functools import partial
from pathlib import Path
import torch
import random
import numpy as np

from transformers import AutoTokenizer, AutoModelForCausalLM
# from models.int_qwen_omni_layer import omni_quantize_model
from quantize.svd_utils import (allocate_ranks, get_white_matrix, load_calibration,
                                modality_err_low_rank_decomposition, trans_scales)
from models.LMClass import LMClass
from main import evaluate
import utils
import argparse
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoProcessor,
)
from quantize.infer_quant import mas_quantize_model, set_adapters, vision_adapter_importance
from quantize.quantizer import CMC_FACTOR_BITS_OFF


from experiment_data import add_runtime_args
DEFAULT_OPTIONS = ("fixed", "weight")

parser = argparse.ArgumentParser()
add_runtime_args(parser)
parser.add_argument("--input_file", type=str) #sqnr推理数据集
parser.add_argument("--output_file", type=str) #sqnr推理结果保存
parser.add_argument("--mode", type=str, default="infer", choices=['train', 'infer'])
parser.add_argument("--cache_dir", default="./cache", type=str, help="cache dir of dataset, leading to faster debug")
parser.add_argument("--output_dir", default="./log/", type=str, help="direction of logging file")
parser.add_argument("--output_dir_postfix", type=str, default="", help="post fix for output dir")
parser.add_argument("--batch_size", default=1, type=int)

parser.add_argument(
    "--scales_path",
    type=str,
    required=True,
)
net_choices = [
    "qwen2.5-omni-3b",
    "qwen2.5-omni-7b",
    "qwen2.5-vl-3b",
    "qwen2.5-vl-7b",
]

parser.add_argument("--net", type=str, default=None, choices=net_choices)
parser.add_argument("--limit", type=int, default=-1)
parser.add_argument("--n_cali_samples", type=int, default=8)  # 白化校准集样本数
parser.add_argument("--cali_data_type", type=str, default="text-audio-vision")  # 白化校准集类型
parser.add_argument("--n_samples", type=int, default=None)  # 评测ppl测试集样本数
parser.add_argument("--rank", type=float, default=0.2)  # 低秩分解的rank
parser.add_argument("--rank-mode", choices=["fixed", "dynamic"], default=DEFAULT_OPTIONS[0])
parser.add_argument("--cmc-target", choices=["weight", "act"], default=DEFAULT_OPTIONS[1])
parser.add_argument("--cmc-factor-bits", type=int, choices=range(2, CMC_FACTOR_BITS_OFF + 1),
                    default=CMC_FACTOR_BITS_OFF)
parser.add_argument("--quant_cmc", type=int, default=0)  # 白化矩阵存储
parser.add_argument("--save_white_matrix_path", type=str, default="")  # 白化矩阵存储
parser.add_argument("--save_low_rank_adapters", type=str, default="")  # 低秩适配器存储
parser.add_argument("--abits", type=int, default=8)
parser.add_argument("--wbits", type=int, default=4)
parser.add_argument("--LR", action="store_true")
parser.add_argument("--quantize", action="store_true")
parser.add_argument("--eval_ppl", action="store_true")
parser.add_argument("--eval_sqnr", action="store_true")
parser.add_argument("--eval_omni_task", action="store_true")
parser.add_argument("--limit_multimodal", type=float, default=0.1)
parser.add_argument("--num_fewshot", type=int, default=0)
parser.add_argument("--tasks", default="")
parser.add_argument("--seed", type=int, default=2, help="Seed for sampling the calibration data.")
parser.add_argument("--tasks_multimodal", default="")
#eval参数
parser.add_argument("--multigpu", action="store_true", help="at eval, map model to multiple gpus")
parser.add_argument("--sqnr_result", default="outputs/sqnr_result.csv")
parser.add_argument("--ppl_result", default="outputs/ppl_result.csv")

parser.add_argument("--rank-result", type=Path)
args = parser.parse_args()
if args.net is None:
    args.net = Path(args.model).name
Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

scales_path = args.scales_path
artifact_dir = Path(scales_path).parent
artifact_key = f"{args.net}-w{args.wbits}a{args.abits}-{Path(scales_path).stem}-{args.cali_data_type}-n{args.n_cali_samples}"
if 'Qwen2.5-VL' in args.model and args.salience_gamma > 0:
    artifact_key += f"-g{args.salience_gamma}"
n_samples = args.n_samples
n_cali_samples = args.n_cali_samples
# cali_data_type = args.cali_data_type
rank = args.rank
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

cmc_options = (args.rank_mode, args.cmc_target)
option_suffix = "".join(f"-{value}" for value, default in zip(cmc_options, DEFAULT_OPTIONS) if value != default)
target_suffix = f"-{args.cmc_target}" if args.cmc_target != DEFAULT_OPTIONS[1] else ""
if args.save_white_matrix_path == "":
    save_white_matrix_path = artifact_dir / f"white-{artifact_key}{target_suffix}.pt"
else:
    save_white_matrix_path = args.save_white_matrix_path

if args.save_low_rank_adapters == "":
    save_low_rank_adapters = artifact_dir / f"adapters-{artifact_key}-q{args.quant_cmc}-r{args.rank}{option_suffix}.pt"
else:
    save_low_rank_adapters = args.save_low_rank_adapters
for path in (save_white_matrix_path, save_low_rank_adapters):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

args.weight_quant_params = {'n_bits': args.wbits, 'per_channel_axes': [0], 'symmetric': args.abits < 16,
                            'dynamic_method': 'per_channel', 'group_size': 128 if args.abits == 16 else 0,
                            'lwc': False, 'disable_zero_point': False}

args.act_quant_params = {'n_bits': args.abits, 'per_channel_axes': [], 'symmetric': True,
                         'dynamic_method': 'per_token'}

args.q_quant_params = {
    "n_bits": args.abits,
    "per_channel_axes": [],
    "symmetric": False,
    "dynamic_method": 'per_token',
}
args.k_quant_params = {
    "n_bits": args.abits,
    "per_channel_axes": [],
    "symmetric": False,
    "dynamic_method": 'per_token',
}
args.v_quant_params = {
    "n_bits": args.abits,
    "per_channel_axes": [],
    "symmetric": False,
    "dynamic_method": 'per_token',
}
args.p_quant_params = {
    "n_bits": 16,
    "metric": "fix0to1",
}
args.model_family = args.net.split('-')[0]

#加载模型
llm = LMClass(args)
llm.seqlen = 2048
llm.model.eval()
for param in llm.model.parameters():
    param.requires_grad = False
llm.model.to("cuda")
processor = AutoProcessor.from_pretrained(args.model)
inference_mode = "split_scales"

# 加载日志
# init logger
if args.output_dir:
    from datetime import datetime

    current_time = datetime.now()
    formatted_with_ms = current_time.strftime("%m%d-%H%M%S.%f")

    # args.output_dir = f'{args.output_dir}/{args.net}-{args.dataset_type}-{args.epochs}epochs-w{args.wbits}a{args.abits}-{args.output_dir_postfix}-{formatted_with_ms}'
    args.output_dir = f'{args.output_dir}/{args.net}-w{args.wbits}a{args.abits}-{args.output_dir_postfix}-{formatted_with_ms}-{inference_mode}'
    print(f'output_dir is: {args.output_dir}')
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

output_dir = Path(args.output_dir)
logger = utils.create_logger(output_dir)
logger.info(args)

print(f'act_scales_path:  {scales_path}, a_bit: {args.abits}, w_bit: {args.wbits}')
if "omni" in args.model.lower():
    model_type = "omni"
elif "vl" in args.model.lower():
    model_type = "vl"
else:
    raise Exception("Unknown model type")
scales = torch.load(scales_path, map_location="cpu")
if model_type == "omni":
    down_shape = llm.model.model.layers[0].mlp.down_proj.weight.shape[1]
else:
    down_shape = llm.model.model.language_model.layers[0].mlp.down_proj.weight.shape[1]
#转换scale格式
text_scales, vision_scales, audio_scales = trans_scales(scales, down_shape, model_type)

quantize_model = partial(mas_quantize_model, text_scales=text_scales, vision_scales=vision_scales,
                         audio_scales=audio_scales, args=args)


def fresh(path):
    return Path(path).is_file() and Path(path).stat().st_mtime_ns >= Path(scales_path).stat().st_mtime_ns


def load_whitening(vision_data):
    act_target = args.cmc_target == "act"
    if fresh(save_white_matrix_path):
        matrices = torch.load(save_white_matrix_path)
        if act_target == ("vision_projection" in matrices):
            return matrices

    whiten = args.cali_data_type != "no-white"
    matrices = {"vision": None}
    projections = {} if act_target else None
    if whiten or act_target:
        matrices["vision"] = get_white_matrix(llm.model, processor, vision_scales, args, data_type=vision_data,
                                              projections=projections, whiten=whiten)
    if act_target:
        matrices["vision_projection"] = projections
    if model_type == "omni":
        matrices["audio"] = None
        if whiten:
            audio_data = "audio-only" if args.cali_data_type == "vision-audio-only" else args.cali_data_type
            matrices["audio"] = get_white_matrix(llm.model, processor, audio_scales, args,
                                                 data_type=audio_data, output_type="audio")
    utils.save_tensor_file(matrices, save_white_matrix_path)
    return matrices


def fit_adapters():
    vision_data = args.cali_data_type
    if vision_data == "vision-audio-only":
        vision_data = "vision-only"
    elif vision_data == "no-white":
        vision_data = "text-vision" if model_type == "vl" else "text-audio-vision"
    elif vision_data not in ("text-vision", "text-audio-vision", "mas_mix_dataset"):
        raise ValueError("Unknown cali_data_type")
    matrices = load_whitening(vision_data)
    rank_rows = [] if args.rank_result else None
    spectra = {} if args.rank_mode == "dynamic" else None
    decompose = partial(modality_err_low_rank_decomposition, llm.model, text_scales, rank=rank,
                        weight_quant_params=args.weight_quant_params, quant_cmc=args.quant_cmc)
    fit_vision = partial(decompose, vision_scales, matrices["vision"], modality="vision",
                         projections=matrices.get("vision_projection"))
    adapters = {"vision": fit_vision(rank_rows=rank_rows, spectra=spectra)}
    if model_type == "omni":
        adapters["audio"] = decompose(audio_scales, matrices["audio"], modality="audio", rank_rows=rank_rows)
    if args.rank_result:
        with args.rank_result.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["module", "modality", "dimension", "effective_rank_before", "effective_rank_after"])
            writer.writerows(rank_rows)

    if spectra is not None:
        # QuantLinear retains the original weight for the final SVD.
        probe_model = quantize_model(llm.model if args.quantize else deepcopy(llm.model), adapters).eval()
        image_id = probe_model.config.image_token_id if model_type == "vl" else probe_model.config.image_token_index
        # The probe scores text after the image, so image-only whitening data cannot drive it.
        probe_data = {"vl": "text-vision", "omni": "text-audio-vision"}[model_type] if vision_data == "vision-only" else vision_data
        importance = vision_adapter_importance(
            probe_model, adapters["vision"], load_calibration(processor, args, probe_data), image_id)
        fixed = {name: adapter["L"].shape[1] for name, adapter in adapters["vision"].items()}
        costs = {name: sum(probe_model.get_submodule(name).weight.shape) for name in fixed}
        ranks, used, budget = allocate_ranks(spectra, importance, fixed, costs)
        adapters["vision"] = fit_vision(allocated_ranks=ranks)
        if args.quantize:
            for name in adapters["vision"]:
                set_adapters(probe_model.get_submodule(name), adapters, name, args.cmc_factor_bits)
        path = Path(save_low_rank_adapters)
        with path.with_name(f"{path.stem}-allocation.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["module", "importance_kl", "fixed_rank", "allocated_rank",
                             "fixed_params", "allocated_params"])
            for name in ranks:
                writer.writerow([name, importance[name], fixed[name], ranks[name],
                                 fixed[name] * costs[name], ranks[name] * costs[name]])
            writer.writerow(["total", "", "", "", budget, used])
        logger.info("Dynamic vision CMC uses %d of %d parameters", used, budget)
    if cmc_options != DEFAULT_OPTIONS:
        adapters["cmc_options"] = cmc_options
    utils.save_tensor_file(adapters, save_low_rank_adapters)
    return adapters


low_rank_adapters = {}
already_quantized = False
if args.LR:
    if not args.rank_result and fresh(save_low_rank_adapters):
        low_rank_adapters = torch.load(save_low_rank_adapters)
        if low_rank_adapters.get("cmc_options", DEFAULT_OPTIONS) != cmc_options:
            low_rank_adapters = {}
    if not low_rank_adapters and rank > 0:
        low_rank_adapters = fit_adapters()
        already_quantized = args.quantize and args.rank_mode == "dynamic"

if args.quantize:
    if not already_quantized:
        quantize_model(llm.model, low_rank_adapters, factor_bits=args.cmc_factor_bits)
    del low_rank_adapters
    import gc
    gc.collect()
    torch.cuda.empty_cache()
if args.tasks or args.tasks_multimodal or args.eval_ppl or args.eval_sqnr or args.eval_omni_task:
    results = evaluate(llm, args, logger)
    if args.eval_sqnr:
        with Path(args.sqnr_result).with_name("rank_sqnr.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["model", "wbits", "abits", "whitening", "rank_ratio", "final_layer_sqnr_db"])
            writer.writerow([args.net, args.wbits, args.abits, args.cali_data_type, rank, results["final_layer_sqnr_db"]])
