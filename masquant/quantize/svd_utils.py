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

import os
from tqdm import tqdm
import torch
import torch.nn as nn

import functools
from custom_dataset import prepare_dataset, prepare_dataset_before_quant
from quantize.quantizer import UniformAffineQuantizer

# cuSOLVER's default Jacobi SVD stalls on rank-deficient Gram matrices. QR-based gesvd gives the same factors.
SVD_DRIVER = "gesvd"

def trans_scales(scales, down_shape, model_type):
    # 将omniquant的三模态scale文件格式，转换为smoothquant的单独scale文件格式
    text_scales = {}
    vision_scales = {}
    audio_scales = {}
    if model_type == 'vl':
        prefix = "model.language_model."
    elif model_type == 'omni':
        prefix = "model."
    else:
        raise Exception("Unknown model type")
    for i in range(len(scales)):  # 每层单独赋值
        text_scales[f"{prefix}layers.{i}.self_attn.q_proj"] = scales[i]["self_attn.q_proj.text_smooth_scale"].to("cuda")
        text_scales[f"{prefix}layers.{i}.self_attn.k_proj"] = scales[i]["self_attn.k_proj.text_smooth_scale"].to("cuda")
        text_scales[f"{prefix}layers.{i}.self_attn.v_proj"] = scales[i]["self_attn.v_proj.text_smooth_scale"].to("cuda")
        text_scales[f"{prefix}layers.{i}.self_attn.o_proj"] = scales[i]["self_attn.o_proj.text_smooth_scale"].to("cuda")
        text_scales[f"{prefix}layers.{i}.mlp.gate_proj"] = scales[i]["mlp.gate_proj.text_smooth_scale"].to("cuda")
        text_scales[f"{prefix}layers.{i}.mlp.up_proj"] = scales[i]["mlp.up_proj.text_smooth_scale"].to("cuda")

        vision_scales[f"{prefix}layers.{i}.self_attn.q_proj"] = scales[i]["self_attn.q_proj.vision_smooth_scale"].to("cuda")
        vision_scales[f"{prefix}layers.{i}.self_attn.k_proj"] = scales[i]["self_attn.k_proj.vision_smooth_scale"].to("cuda")
        vision_scales[f"{prefix}layers.{i}.self_attn.v_proj"] = scales[i]["self_attn.v_proj.vision_smooth_scale"].to("cuda")
        vision_scales[f"{prefix}layers.{i}.self_attn.o_proj"] = scales[i]["self_attn.o_proj.vision_smooth_scale"].to("cuda")
        vision_scales[f"{prefix}layers.{i}.mlp.gate_proj"] = scales[i]["mlp.gate_proj.vision_smooth_scale"].to("cuda")
        vision_scales[f"{prefix}layers.{i}.mlp.up_proj"] = scales[i]["mlp.up_proj.vision_smooth_scale"].to("cuda")

        audio_scales[f"{prefix}layers.{i}.self_attn.q_proj"] = scales[i]["self_attn.q_proj.audio_smooth_scale"].to("cuda")
        audio_scales[f"{prefix}layers.{i}.self_attn.k_proj"] = scales[i]["self_attn.k_proj.audio_smooth_scale"].to("cuda")
        audio_scales[f"{prefix}layers.{i}.self_attn.v_proj"] = scales[i]["self_attn.v_proj.audio_smooth_scale"].to("cuda")
        audio_scales[f"{prefix}layers.{i}.self_attn.o_proj"] = scales[i]["self_attn.o_proj.audio_smooth_scale"].to("cuda")
        audio_scales[f"{prefix}layers.{i}.mlp.gate_proj"] = scales[i]["mlp.gate_proj.audio_smooth_scale"].to("cuda")
        audio_scales[f"{prefix}layers.{i}.mlp.up_proj"] = scales[i]["mlp.up_proj.audio_smooth_scale"].to("cuda")

        text_scales[f"{prefix}layers.{i}.mlp.down_proj"] = torch.ones(down_shape, dtype=torch.bfloat16).to("cuda") #down没有参与训练
        vision_scales[f"{prefix}layers.{i}.mlp.down_proj"] = torch.ones(down_shape, dtype=torch.bfloat16).to("cuda") #down没有参与训练
        audio_scales[f"{prefix}layers.{i}.mlp.down_proj"] = torch.ones(down_shape, dtype=torch.bfloat16).to("cuda") #down没有参与训练
        # text_scales[f"model.layers.{i}.mlp.down_proj"] = scales[i]["mlp.down_proj.text_smooth_scale"].to("cuda")
        # vision_scales[f"model.layers.{i}.mlp.down_proj"] = scales[i]["mlp.down_proj.vision_smooth_scale"].to("cuda")
        # audio_scales[f"model.layers.{i}.mlp.down_proj"] = scales[i]["mlp.down_proj.audio_smooth_scale"].to("cuda")

    return text_scales, vision_scales, audio_scales #三模态各自返回

def trans_scales_mbq(scales, o_shape, down_shape):
    # 将omniquant的scale文件格式，转换为smoothquant的scale文件格式
    s_scales = {}
    layer_num = int(len(scales["scale"]) / 3)
    for i in range(layer_num):  # 每层单独赋值
        s_scales[f"model.layers.{i}.self_attn.q_proj"] = scales['scale'][3*i][2].to("cuda").to(torch.bfloat16)
        s_scales[f"model.layers.{i}.self_attn.k_proj"] = scales['scale'][3*i][2].to("cuda").to(torch.bfloat16)
        s_scales[f"model.layers.{i}.self_attn.v_proj"] = scales['scale'][3*i][2].to("cuda").to(torch.bfloat16)
        # s_scales[f"model.layers.{i}.self_attn.o_proj"] = scales[i]["out_smooth_scale"].to("cuda")
        s_scales[f"model.layers.{i}.self_attn.o_proj"] = torch.ones(o_shape, dtype=torch.float16).to("cuda").to(torch.bfloat16)
        s_scales[f"model.layers.{i}.mlp.gate_proj"] = scales['scale'][3*i+1][2].to("cuda").to(torch.bfloat16)
        s_scales[f"model.layers.{i}.mlp.up_proj"] = scales['scale'][3*i+1][2].to("cuda").to(torch.bfloat16)
        s_scales[f"model.layers.{i}.mlp.down_proj"] = torch.ones(down_shape, dtype=torch.bfloat16).to("cuda") #后续需要修改，在omniquant框架中学出一个down来
        # s_scales[f"model.layers.{i}.mlp.down_proj"] = scales['scale'][3*i+2][2].to("cuda").half()
    return s_scales, s_scales, s_scales

# def trans_scales(scales):
#     return scales

def compensated_linears(model):
    excluded = ('visual', 'lm_head', 'audio', 'down')
    return ((name, m) for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and not any(part in name for part in excluded))


def get_id_matrix(model):
    # 不加白化的选项下，相当于白化矩阵是单位阵
    white_matrix = {}
    filter_modules = ['visual', 'lm_head', 'audio', 'down']
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and not any(f in name for f in filter_modules):
            white_matrix[name] = torch.eye(m.weight.shape[1], dtype=torch.float64)
    return white_matrix

def uses_salience(args, output_type="vision"):
    return 'Qwen2.5-VL' in args.model and output_type == "vision" and args.salience_gamma > 0


def load_calibration(processor, args, data_type):
    from utils import save_tensor_file

    cache_dataloader = f'{args.cache_dir}/dataloader_{args.net}_{data_type}_{args.n_cali_samples}.cache'
    if os.path.exists(cache_dataloader):
        dataloader = torch.load(cache_dataloader, weights_only=False)
        print(f"load calibration from {cache_dataloader}")
    else:
        if 'qwen' in args.net.lower():
            calibration_dataset = prepare_dataset(n_sample=args.n_cali_samples, data_type=data_type, data_root=args.data_root)
            batch_size = 1 if uses_salience(args) else args.batch_size  # Salience assumes one unpadded sample.
            dataloader = prepare_dataset_before_quant(processor, calibration_dataset, batch_size=batch_size, is_qwen_vl="vl" in args.net.lower())
        else:
            raise ValueError
        save_tensor_file(dataloader, cache_dataloader)

    return dataloader


def activation_projection(gram, cross):
    """Fit the map from scaled vision inputs to their quantized values."""
    if torch.equal(gram, cross):
        return None  # Exact identity, including on a singular Gram matrix.
    system = gram.to(torch.float64, copy=True)
    system.diagonal().add_(1e-6 * system.diagonal().mean())
    return torch.linalg.solve(system, cross.double())


def cmc_target(vision_weight, text_weight, projection):
    if projection is None:
        return (vision_weight - text_weight).T
    return vision_weight.T.double() - projection.to(text_weight.device) @ text_weight.T.double()


def get_white_matrix(model, processor, multimodal_scales, args, seq_len=512, data_type='text-only', output_type="vision",
                     projections=None, whiten=True):
    model.eval()
    device = next(model.parameters()).device
    covs = {}
    cross_products = {}
    if projections is not None:
        act_quantizer = UniformAffineQuantizer(**args.act_quant_params)
    if "omni" not in args.model.lower(): #vl模型
        if output_type == "vision":
            multimodal_token_index = model.config.image_token_id
        else:
            multimodal_token_index = -1
    else: #omni模型
        if output_type == "vision":
            multimodal_token_index = model.config.image_token_index
        else:
            multimodal_token_index = model.config.audio_token_index

    hooks = []
    use_salience = uses_salience(args, output_type) and "text" in data_type  # Salience needs text after the image.
    if use_salience:
        from quantize.salience import salience_weights

        def capture_salience(attn, _, kwargs):
            nonlocal token_weights, previous_score
            weights, previous_score = salience_weights(
                attn, kwargs["hidden_states"], kwargs["position_embeddings"],
                multimodal_mask, previous_score, args.salience_gamma,
            )
            token_weights = torch.zeros(multimodal_mask.shape, device=weights.device)
            token_weights[multimodal_mask] = weights
            token_weights = token_weights.unsqueeze(-1)

        for layer in model.model.language_model.layers:
            hooks.append(layer.self_attn.register_forward_pre_hook(capture_salience, with_kwargs=True))

    def stat_tensor(name, tensor, multimodal_mask=None):
        tmp_tensor = tensor.div(multimodal_scales[name]) #先除以vision_token_scale,这是vision_token的真实激活
        multimodal_mask = multimodal_mask.unsqueeze(-1).expand_as(tensor).cuda()
        scaled_input = tmp_tensor * multimodal_mask
        multimodal_tensor = scaled_input.float()
        weighted = multimodal_tensor * token_weights if use_salience else multimodal_tensor
        adds = torch.matmul(weighted.transpose(1, 2), multimodal_tensor)
        adds_sum = torch.sum(adds, dim=0)
        if name in covs:
            covs[name] = covs[name] + adds_sum
        else:
            covs[name] = adds_sum

        if projections is not None:
            quantized = act_quantizer(scaled_input).float()
            cross = torch.matmul(weighted.transpose(1, 2), quantized).sum(dim=0)
            if name in cross_products:
                cross_products[name].add_(cross)
            else:
                cross_products[name] = cross

    def stat_input_hook(m, x, y, name):
        if isinstance(x, tuple):
            x = x[0]
        stat_tensor(name, x, multimodal_mask=multimodal_mask)

    for name, m in compensated_linears(model):
        hooks.append(m.register_forward_hook(functools.partial(stat_input_hook, name=name)))

    dataloader = load_calibration(processor, args, data_type)
    for batch in tqdm(dataloader, desc="Collecting activation stats"):
        multimodal_mask = (batch['input_ids'] == multimodal_token_index).to(device)
        token_weights = previous_score = None
        inputs = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            model(**inputs)
    for h in hooks:
        h.remove()

    #求白化矩阵
    white_matrix = {}
    for name, m in compensated_linears(model):
        gram = covs.pop(name)
        if projections is not None:
            projection = activation_projection(gram, cross_products.pop(name))
            if projection is not None:
                projections[name] = projection.cpu()
        if not whiten:
            continue
        raw_scaling_diag_matrix = gram.double().to("cuda")
        # try:
        #     scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)
        # except Exception as e:
        #     print("Warning: eigen scaling_diag_matrix is not positive!")
        #     eigenvalues = torch.linalg.eigvalsh(raw_scaling_diag_matrix)
        #     raw_scaling_diag_matrix += (- eigenvalues[0] + 1e-5) * torch.eye(raw_scaling_diag_matrix.shape[0]).to("cuda")
        #     scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)
        #     eigenvalues = None
        #     del eigenvalues
        u, s, vh = torch.linalg.svd(raw_scaling_diag_matrix, full_matrices=False, driver=SVD_DRIVER)
        s_sqrt = s.sqrt()
        white_matrix[name] = (u * s_sqrt).T.cpu() #右乘，需要转置一下
        print("gen whtie matrix: ", name, white_matrix[name].shape)
        raw_scaling_diag_matrix = None
        del raw_scaling_diag_matrix
        torch.cuda.empty_cache()
    return white_matrix if whiten else None


def _svd(white_matrix, wo_eq):
    wo_eq = wo_eq.to(torch.float64)
    if white_matrix is None:
        return torch.linalg.svd(wo_eq, full_matrices=False, driver=SVD_DRIVER)
    else:
        mat = torch.matmul(white_matrix, wo_eq) #左乘白化矩阵
        if torch.isnan(mat).any():
            print("Warning: svd input matrix contains NaN!")
        elif torch.isinf(mat).any():
            print("Warning: svd input matrix contains Inf!")
        return torch.linalg.svd(mat, full_matrices=False, driver=SVD_DRIVER)

def fixed_rank(rank, dimension):
    return max(32, int(dimension * rank if rank <= 1 else rank))


def allocate_ranks(spectra, importance, fixed_ranks, costs):
    """Spend the fixed-rank parameter budget in order of block benefit per parameter."""
    block_size = 4
    ranks = {name: min(8, sigma.numel()) for name, sigma in spectra.items()}
    budget = sum(fixed_ranks[name] * cost for name, cost in costs.items())
    used = sum(ranks[name] * cost for name, cost in costs.items())
    blocks = []
    for name, sigma in spectra.items():
        energy = sigma.double().square()
        fixed_energy = energy[:fixed_ranks[name]].sum().item()
        weight = importance[name] / fixed_energy if fixed_energy else 0
        block_cost = block_size * costs[name]
        tail = energy[ranks[name]:]
        n_blocks = tail.numel() // block_size
        gains = tail[:n_blocks * block_size].reshape(n_blocks, block_size).sum(dim=1)
        blocks.extend((score, name, block_cost) for score in (gains * (weight / block_cost)).tolist())

    for _, name, block_cost in sorted(blocks, key=lambda block: block[0], reverse=True):
        if used + block_cost > budget:
            break
        ranks[name] += block_size
        used += block_cost
    return ranks, used, budget


def _low_rank(u, sigma, v, T, rank, dtype):
    ur = u[:, :rank]
    sigma_mat = torch.diag(sigma[:rank])
    vr = v[:rank, :]

    def clamp_tensor(tensor):
        return torch.clamp(tensor, min=-65500, max=65500)

    if T is None:
        la = clamp_tensor(ur.float())
        lb = clamp_tensor(torch.matmul(sigma_mat, vr).float())
        return la, lb, rank
    else:
        Tinv = torch.linalg.pinv(T)
        la = torch.matmul(Tinv, ur)
        lb = torch.matmul(sigma_mat, vr)
        la = clamp_tensor(la).to(dtype)
        lb = clamp_tensor(lb).to(dtype)
        return la, lb, rank

def get_effectivate_rank(sigma, modality_err): #计算残差矩阵的有效秩
    eps = 1e-15
    S = sigma[sigma > eps]
    if S.numel() == 0:
        effective_rank = torch.tensor(0.0, device=sigma.device, dtype=sigma.dtype)
    else:
        # Normalize to probability distribution
        p = S / S.sum()
        # Compute Shannon entropy (add small eps for numerical stability)
        entropy = -(p * torch.log(p + 1e-12)).sum()
        # Exponentiate to get "effective rank"
        effective_rank = torch.exp(entropy)
    # 最大可能秩
    min_dim = min(modality_err.shape)
    erank_ratio = effective_rank / min_dim  # 有效秩比例（越小越低秩）
    return effective_rank, min_dim, erank_ratio

def modality_err_low_rank_decomposition(model, text_scales, multimodal_scales, white_matrix, rank, weight_quant_params,
                                        quant_cmc, rank_rows=None, modality=None, projections=None,
                                        spectra=None, allocated_ranks=None):
    low_rank_adapters = {}
    if allocated_ranks is None:
        modules = compensated_linears(model)
    else:
        modules = ((name, model.get_submodule(name)) for name in allocated_ranks)
    for name, m in modules:
        print("low rank decomposition: ", name)
        T = white_matrix[name].to("cuda") if white_matrix is not None else None
        device, dtype = m.weight.device, m.weight.dtype
        text_scale = text_scales[name].to(device=device, dtype=dtype)
        multimodal_scale = multimodal_scales[name].to(device=device, dtype=dtype)
        stW = m.weight.data.mul(text_scale.view(1, -1))
        weight_quantizer = UniformAffineQuantizer(**weight_quant_params, shape=stW.shape)
        qstW = weight_quantizer(stW)
        smW = m.weight.data.mul(multimodal_scale.view(1, -1))
        if quant_cmc: #补偿到量化权重
            qsmW = weight_quantizer(smW)
        else: #补偿到浮点权重
            qsmW = smW
        projection = projections.get(name) if projections is not None else None
        target = cmc_target(qsmW, qstW, projection)
        u, sigma, v = _svd(T, target)
        if spectra is not None:
            spectra[name] = sigma.cpu()
        effective_rank, min_dim, erank_ratio,  = get_effectivate_rank(sigma, target)
        print(f"[{name}] Effective Rank: {erank_ratio}")

        if rank_rows is not None:
            raw_sigma = torch.linalg.svdvals(target.T.double(), driver=SVD_DRIVER) if T is not None else sigma
            before, _, _ = get_effectivate_rank(raw_sigma, target)
            rank_rows.append((name, modality, min_dim, before.item(), effective_rank.item()))

        module_rank = allocated_ranks[name] if allocated_ranks is not None else fixed_rank(rank, min_dim)
        l, r, rank_svd = _low_rank(u, sigma, v, T, module_rank, torch.float64) #高精度存储
        reconstruct = torch.matmul(l,r)
        e = reconstruct - target
        print("矩阵重构误差: ", e.mean().item())
        adapters = {"L": l.to(device="cpu", dtype=dtype), "R": r.to(device="cpu", dtype=dtype), "rank": rank_svd}
        low_rank_adapters[name] = adapters
    return low_rank_adapters

def compute_sqnr(original, quantized):
    error = original - quantized
    signal_power = torch.mean(original ** 2)
    noise_power = torch.mean(error ** 2)
    sqnr = 10 * torch.log10(signal_power / noise_power)

    return sqnr.item()

def get_ranks(model, text_scales, multimodal_scales, white_matrix, rank, weight_quant_params, quant_cmc):
    low_rank_adapters = {}
    effective_ranks = {}
    for name, m in model.named_modules():
        filter_modules = ['visual', 'lm_head', 'audio', 'down']
        if isinstance(m, nn.Linear) and not any(f in name for f in filter_modules):
            print("low rank decomposition: ", name)
            T = white_matrix[name].to("cuda") if white_matrix is not None else None
            device, dtype = m.weight.device, m.weight.dtype
            text_scale = text_scales[name].to(device=device, dtype=dtype)
            multimodal_scale = multimodal_scales[name].to(device=device, dtype=dtype)
            stW = m.weight.data.mul(text_scale.view(1, -1))
            weight_quantizer = UniformAffineQuantizer(**weight_quant_params, shape=stW.shape)
            qstW = weight_quantizer(stW)
            smW = m.weight.data.mul(multimodal_scale.view(1, -1))
            if quant_cmc: #补偿到量化权重
                qsmW = weight_quantizer(smW)
            else: #补偿到浮点权重
                qsmW = smW
            # scale_err = (multimodal_scale - text_scale).view(1, -1)
            modality_err =  qsmW - qstW #pytorch的linear写法是 X*(weight^T)
            u, sigma, v = _svd(T, modality_err.T)
            effective_rank, min_dim, erank_ratio,  = get_effectivate_rank(sigma, modality_err)
            effective_ranks[name] = (
                effective_rank.detach().cpu().item(), min_dim, erank_ratio.detach().cpu().item())
            print(f"[{name}] Effective Rank: {erank_ratio}")
    return effective_ranks
