import hashlib
import json
import os
import random
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".cache/models/Qwen2.5-VL-3B-Instruct"
DATA = ROOT / ".cache/data"
NAMES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def json_hash(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_torch(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def vision_sdpa(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
    """Exact independent windows, without allocating a quadratic block-diagonal mask."""
    length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    lengths = cu_seqlens.diff().tolist()
    out = []
    offset = 0
    start = 0
    while start < len(lengths):
        n = lengths[start]
        end = start + 1
        while end < len(lengths) and lengths[end] == n and (end - start + 1) * n <= 4096:
            end += 1
        count = end - start
        groups = [t[offset:offset + count*n].reshape(count, n, self.num_heads, -1).transpose(1, 2)
                  for t in (q, k, v)]
        # Q blocks see every K in their own window, including at full-image attention layers.
        span = max(1, min(n, 4_000_000 // (count * n * self.num_heads)))
        if span < n and getattr(self, "efficient_full_window", False) and torch.backends.cuda.can_use_efficient_attention(
                torch.backends.cuda.SDPAParams(*groups, None, 0., False, False)):
            # CUTLASS streams the softmax over K in-device without building an N x N matrix.
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
                attended = F.scaled_dot_product_attention(*groups, dropout_p=0)
        else:
            pieces = [F.scaled_dot_product_attention(part, groups[1], groups[2], dropout_p=0)
                      for part in groups[0].split(span, dim=2)]
            attended = torch.cat(pieces, 2)
        out.append(attended.transpose(1, 2).reshape(count*n, -1))
        offset += count * n
        start = end
    return self.proj(torch.cat(out, dim=0))


def load_model(dtype, model_dir=MODEL):
    processor = AutoProcessor.from_pretrained(str(model_dir), use_fast=False, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_dir), torch_dtype=dtype, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, local_files_only=True).eval()
    model.requires_grad_(False)
    for block in model.model.visual.blocks:
        block.attn.forward = MethodType(vision_sdpa, block.attn)
    return model, processor


def encode(processor, samples, max_pixels=0, vision_only=False):
    from qwen_vl_utils import process_vision_info
    messages = []
    flat_images = []
    for images, prompt in samples:
        content = []
        for path in images:
            with Image.open(path) as im:
                item = {"type": "image", "image": im.convert("RGB")}
            if max_pixels:
                item["max_pixels"] = max_pixels
            content.append(item)
        if not vision_only:
            content.append({"type": "text", "text": prompt})
        system = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
                  "perceiving auditory and visual inputs, as well as generating text and speech.") if vision_only else "You are a helpful assistant."
        chat = [{"role": "system", "content": system},
                {"role": "user", "content": content}]
        resized, _ = process_vision_info(chat)
        flat_images.extend(resized or [])
        messages.append(processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
    return processor(text=messages, images=flat_images or None, padding=True, return_tensors="pt")


def calibration(count):
    manifest = json.loads((DATA / "vl-calibration.json").read_text(encoding="utf8"))
    if not 0 < count <= len(manifest):
        raise ValueError(f"requested {count} of {len(manifest)} available calibration samples")
    for row in manifest[:count]:
        prompt = [c["value"] for c in row["conversations"] if c["from"] == "human"][-1]
        yield row["id"], [DATA / row["image"]], prompt.replace("<image>", "").replace("\n", "")


def to_gpu(inputs, dtype):
    return {k: v.to(device="cuda", dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
