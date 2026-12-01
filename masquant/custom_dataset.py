from itertools import islice
from typing import Dict
from experiment_data import DATA_ROOT, SYSTEM, read_rows, resolve_media, sharegpt_rows


def prepare_dataset(n_sample: int = 8, data_type: str = 'text-vision', data_root=DATA_ROOT, with_captions=False):
    if with_captions and data_type not in ("text-vision", "vision-only"):
        raise ValueError("Supervised VL calibration requires the ShareGPT4V captions")
    if data_type == "text-only":
        from datasets import load_dataset
        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=f"train[:{n_sample}]")
        return [[{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                 {"role": "user", "content": [{"type": "text", "text": row["text"]}]}] for row in rows]
    if data_type in ("text-vision", "vision-only"):
        rows = islice(sharegpt_rows(with_captions), n_sample)
    else:
        files = {"audio-only": "libri_test_other", "text-audio": "libri_test_other",
                 "text-audio-vision": "omnibench", "mas_mix_dataset": "mas_mix_dataset",
                 "vision-audio": "omnibench"}
        rows = read_rows(data_root / "jsonls" / (files[data_type] + ".jsonl"), n_sample)
    prompts = []
    for row in rows:
        prompt = resolve_media(row["prompt"], data_root)
        if data_type in ("vision-only", "audio-only", "vision-audio"):
            for turn in prompt:
                if turn["role"] == "user":
                    turn["content"] = [item for item in turn["content"] if item["type"] != "text"]
            if data_type == "vision-only":
                prompt.insert(0, {"role": "system", "content": [{"type": "text", "text": SYSTEM}]})
        prompts.append(prompt)
    if len(prompts) != n_sample:
        raise ValueError(f"{data_type}: requested {n_sample} samples, found {len(prompts)}")
    return prompts


def batched(iterable, n: int, process_func):
    # batched('ABCDEFG', 3) → ABC DEF G
    assert n >= 1, "batch size must be at least one"
    from itertools import islice
    iterator = iter(iterable)
    while batch := tuple(islice(iterator, n)):
        if process_func is None:
            yield batch
        else:
            yield [process_func(item) for item in batch]

def preprocess_dataset(sample: Dict) -> Dict:
    return sample

def prepare_dataset_before_quant(processor, calibration_dataset, batch_size: int = 1, is_qwen_vl: bool = False, is_minicpm: bool = False):
    from qwen_omni_utils import process_mm_info
    
    calib_data = []
    for batch in batched(calibration_dataset, batch_size, process_func=preprocess_dataset):
        if is_minicpm:
            # For MiniCPM-V, we need both image and text to compute proper activation scales
            # We'll process the full multimodal input
            try:
                inputs = processor(batch, return_tensors="pt", max_slice_nums=9)
                calib_data.append(inputs)
            except Exception as e:
                print(f"Error processing MiniCPM input: {e}")
                import traceback
                traceback.print_exc()
                continue
        else:
            text = processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=batch[0][-1]["role"] != "assistant")
            if is_qwen_vl == False:
                audios, images, videos = process_mm_info(batch, use_audio_in_video=False)
                inputs = processor(text=text, images=images, videos=videos, audio=audios, padding=True, return_tensors="pt")
            else:
                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(batch)
                inputs = processor(
                    text=text,
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
            calib_data.append(inputs)
    return calib_data

