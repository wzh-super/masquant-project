"""Local data contract shared by preprocessing, calibration and evaluation."""

import json
import os
from itertools import islice
from pathlib import Path

SHAREGPT = Path(__file__).parent / "dataset/sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json"
DATA_ROOT = Path(os.getenv("MASQUANT_DATA_ROOT", "data"))
SYSTEM = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."


def add_runtime_args(parser):
    model = os.getenv("MASQUANT_MODEL")
    parser.add_argument("--model", default=model, required=model is None)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--attn_implementation", choices=["sdpa", "flash_attention_2"],
                        default=os.getenv("MASQUANT_ATTN", "flash_attention_2"))
    parser.add_argument("--salience-gamma", type=float, default=0.0,
                        help="Image-token salience weight for Qwen2.5-VL calibration")


def sharegpt_rows(with_captions=False):
    for row in json.loads(SHAREGPT.read_text()):
        question = next(x["value"] for x in reversed(row["conversations"]) if x["from"] == "human")
        prompt = [{"role": "user", "content": [
            {"type": "image", "image": row["image"]},
            {"type": "text", "text": question.replace("<image>", "").replace("\n", "")},
        ]}]
        if with_captions:
            caption = next(x["value"] for x in reversed(row["conversations"]) if x["from"] == "gpt")
            prompt.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
        yield {"id": row["id"], "prompt": prompt}


def resolve_media(prompt, root):
    for turn in prompt:
        for item in turn["content"]:
            kind = item["type"]
            if kind in ("image", "audio", "video"):
                path = item[kind]
                if "://" not in path and not path.startswith("data:"):
                    item[kind] = str((root / path).resolve())
    return prompt


def read_rows(path, limit=None):
    with open(path, encoding="utf-8") as source:
        yield from map(json.loads, islice(source, limit))
