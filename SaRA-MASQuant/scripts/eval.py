"""Greedy generation on pinned public splits. Checkpoint one scored prediction per item."""
import argparse
import copy
import gc
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from functools import lru_cache

import torch
import transformers
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sara.common import atomic_json, encode, json_hash, load_model, seed_all, to_gpu
from scripts.prepare import TASKS, EXPECTED
from sara.eval_inputs import EvaluationInputs


def score(task, meta, answer, seed):
    module, prefix = TASKS[task]
    random.seed(seed)
    output = getattr(module, prefix + "_process_results")(copy.deepcopy(meta), [answer])
    if task == "mmmu":
        return module.evaluate_mmmu([output["mmmu_acc"]])[1]["acc"]
    if task == "ocrbench":
        return output["ocrbench_accuracy"]["score"]
    return output["exact_match"]

@lru_cache(maxsize=15000)
def image_tokens(path):
    with Image.open(path) as im:
        w,h = im.size
    return max(4,min(16384,math.ceil(w/28)*math.ceil(h/28)))


def generate_batch(model, processor, pipeline, batch, args, task):
    if args.task_generation and len(batch)>1 and task in ("ocrbench","textvqa","vizwiz"):
        lengths=[sum(image_tokens(args.data / p) for p in row["images"]) + len(row["prompt"])//3 + 64 for row in batch]
        if max(lengths)*len(batch)>16384:
            mid = len(batch)//2
            return (generate_batch(model,processor,pipeline,batch[:mid],args,task)
                    + generate_batch(model,processor,pipeline,batch[mid:],args,task))
    inputs = None
    try:
        inputs = pipeline.batch(batch, args.data)
        short_task = args.task_generation and not args.published_decoding and task in ("mmmu", "scienceqa")
        cap = 16 if short_task else args.new_tokens
        decoding = {}
        if args.task_generation:
            decoding = {"eos_token_id": processor.tokenizer.eos_token_id, "pad_token_id":processor.tokenizer.pad_token_id}
        ids = model.generate(**inputs, max_new_tokens=cap, do_sample=False, use_cache=True, **decoding)
        answers = processor.batch_decode(ids[:,inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
        if args.task_generation and task in ("textvqa", "vizwiz"):
            answers = [a.split("ASSISTANT:", 1)[0] for a in answers]
        return [(answer.strip(), len(batch)) for answer in answers]
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    # Leave the exception handler before clearing references held by its traceback.
    inputs = None
    pipeline.embeddings = None
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    print("Retrying CUDA OOM by splitting batch", len(batch), "at", mid, flush=True)
    return (generate_batch(model,processor,pipeline,batch[:mid],args,task)
            + generate_batch(model,processor,pipeline,batch[mid:],args,task))


def evaluate(args):
    if args.published_decoding and (not args.task_generation or args.batch!=1 or args.new_tokens!=128):
        raise ValueError("The VL release wrapper uses task stop rules, batch 1, and a 128-token limit")
    if args.offset and not args.limit:
        raise ValueError("a nonzero offset requires an explicit sample count")
    if args.parent_batch and (not args.limit or args.offset%args.batch):
        raise ValueError("a parent-aligned subset requires a limit and batch-aligned offset")
    seed_all(args.seed)
    dtype = torch.float16 if args.method == "dense" else torch.bfloat16
    model, processor = load_model(dtype)
    if args.task_generation:
        for block in model.model.visual.blocks:
            block.attn.efficient_full_window = True
    calibration_id = None
    if args.method != "dense":
        from sara.fit import mount
        calibration_id = mount(model, args.fit, args.method, args.ratio, args.floor, args.block)
        if args.fast_aq:
            from sara.core import FrozenLinear
            from sara.fast_aq import verify
            print("Exact activation kernel verified on", verify(), "elements", flush=True)
            for module in model.modules():
                if isinstance(module, FrozenLinear):
                    module.fast_bits = calibration_id["bits"]
    pipeline = EvaluationInputs(model, processor, dtype, args.vision_cache, args.max_pixels)
    pipeline.full_window = args.task_generation
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(method=args.method, seed=args.seed, bits=calibration_id["bits"] if calibration_id else None, calibration=calibration_id,
                    ratio=args.ratio if args.method!="dense" else None, max_pixels=args.max_pixels,
                    max_new_tokens=args.new_tokens, batch=args.batch, attention="segmented-sdpa", dtype=str(dtype),
                    model_revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
                    transformers=transformers.__version__, torch=str(torch.__version__),
                    hardware=torch.cuda.get_device_name(), python=platform.python_version())
    if args.task_generation:
        settings["task_generation"] = {"mmmu":16, "scienceqa":16, "ocrbench":args.new_tokens,
                                      "textvqa":args.new_tokens,"vizwiz":args.new_tokens,
                                      "vqa_stop":"ASSISTANT:", "eos_token_id":processor.tokenizer.eos_token_id}
    if args.published_decoding:
        settings["task_generation"].update(mmmu=128,scienceqa=128)
        settings["published_vl_wrapper"] = {"batch":1,"images_per_question":"first","max_new_tokens":128}
    if args.offset:
        settings.update(sample_offset=args.offset,sample_count=args.limit)
    if args.parent_batch:
        settings["keep_complete_parent_batches"]=True
    meta_path = args.out/"run.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf8")) != settings:
        raise ValueError(f"incompatible prior experiment at {args.out}")
    atomic_json(meta_path, settings)
    if args.task_generation:
        atomic_json(args.out/"batch-policy.json",dict(max_batch=args.batch,est_padded_token_budget=16384,
                    tasks=["ocrbench","textvqa","vizwiz"],oom_retry="bisect",actual_sizes="per prediction"))
    for task in args.tasks:
        rows = [json.loads(line) for line in (args.data/(task+".jsonl")).read_text(encoding="utf8").splitlines()]
        if args.published_decoding:
            # The published VL wrapper flattens images and takes index zero at batch size one.
            rows = [dict(row,images=row["images"][:1]) for row in rows]
        generation_rows=rows
        if args.limit:
            if args.offset<0 or args.offset+args.limit>len(rows):
                raise ValueError(f"requested sample extends beyond {task}")
            rows = rows[args.offset:args.offset+args.limit]
            generation_rows=generation_rows[args.offset:] if args.parent_batch else rows
        elif len(rows) != EXPECTED[task]:
            raise ValueError(f"incomplete full split: {task} has {len(rows)}")
        path = args.out/(task+".jsonl")
        completed = []
        if path.exists():
            with path.open("rb+") as f:
                while True:
                    pos=f.tell(); line=f.readline()
                    if not line: break
                    if not line.endswith(b"\n"):
                        f.truncate(pos); break
                    row=json.loads(line)
                    if len(completed)>=len(rows) or row["input_hash"] != json_hash(rows[len(completed)]):
                        raise ValueError(f"input changed in {path}")
                    completed.append(row)
        start = time.monotonic()
        initial_count=len(completed)
        trim_count=0
        capacity=torch.cuda.get_device_properties(0).total_memory
        with path.open("a", encoding="utf8") as out, torch.inference_mode():
            first_batch=len(rows) if len(completed)==len(rows) else (len(completed)//args.batch)*args.batch
            for j in range(first_batch,len(rows),args.batch):
                if args.rows_per_pass and j-initial_count>=args.rows_per_pass:
                    break
                batch = generation_rows[j:j+args.batch]
                answers = generate_batch(model,processor,pipeline,batch,args,task)
                first=max(0,len(completed)-j)
                last=min(len(batch),len(rows)-j)
                for row, (answer,effective_batch) in zip(batch[first:last],answers[first:last], strict=True):
                    canonical_hash=json_hash(row)
                    entry = dict(id=row["id"], index=row["index"], prediction=answer,
                                 reference=row["meta"].get("answers",row["meta"].get("answer")),
                                 points=score(task,row["meta"],answer,args.seed+row["index"]),
                                 input_hash=canonical_hash, effective_batch=effective_batch)
                    completed.append(entry); out.write(json.dumps(entry,ensure_ascii=False)+"\n")
                out.flush()
                if os.name=="nt" and (args.task_generation or args.offset) and len(completed)%32<args.batch:
                    reserved=torch.cuda.memory_reserved()
                    unused=reserved-torch.cuda.memory_allocated()
                    if reserved>.78*capacity and unused>.25*capacity:
                        pipeline.embeddings=None
                        torch.cuda.empty_cache()
                        trim_count+=1
                        if trim_count==1 or trim_count%50==0:
                            print("Released inactive CUDA cache",round(reserved/2**30,2),"to",
                                  round(torch.cuda.memory_reserved()/2**30,2),"GiB",flush=True)
                if j == 0 or len(completed)%20 < args.batch:
                    print(task, len(completed), "/", len(rows), round(time.monotonic()-start,1), "s", flush=True)
        resource=dict(first=initial_count,end=len(completed),seconds=time.monotonic()-start,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,cache_trims=trim_count)
        passes=args.out/(task+".passes.jsonl")
        if len(completed)>initial_count:
            with passes.open("a",encoding="utf8") as log:
                log.write(json.dumps(resource)+"\n")
        if len(completed)<len(rows):
            print("Saved",task,len(completed),"/",len(rows),"before releasing the process",flush=True)
            continue
        history=[json.loads(line) for line in passes.read_text(encoding="utf8").splitlines()] if passes.is_file() else [resource]
        result=dict(task=task,n=len(completed),full=len(completed)==EXPECTED[task],
                    accuracy_pct=100*sum(row["points"] for row in completed)/len(completed),
                    peak_allocated_gib=max(s["peak_allocated_gib"] for s in history),
                    peak_reserved_gib=max(s["peak_reserved_gib"] for s in history),
                    process_tasks=args.tasks,seconds_this_invocation=time.monotonic()-start,
                    new_predictions_this_invocation=len(completed)-initial_count,cache_trims=trim_count,
                    resource_records=len(history),resource_rows=sum(s["end"]-s["first"] for s in history))
        atomic_json(args.out/(task+".score.json"),result)
        print(result, flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=["dense","smoothquant","fixed","dynamic","dynamic-cover-fixed","dynamic-block1-mlp-floor","reference"],default="dense")
    p.add_argument("--fit",type=Path)
    p.add_argument("--data",type=Path,default=ROOT/".cache/bench")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",choices=list(TASKS),default=list(TASKS))
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--offset",type=int,default=0,help="offset in the per-task seeded permutation")
    p.add_argument("--parent-batch",action="store_true",help="preserve full-run batch context at the right edge of a subset")
    p.add_argument("--seed",type=int,default=2)
    p.add_argument("--max-pixels",type=int,default=0,help="zero preserves the checkpoint's default")
    p.add_argument("--new-tokens",type=int,default=128)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--rows-per-pass",type=int,default=0,help="checkpoint after this many rows at a batch boundary")
    p.add_argument("--ratio",type=float,default=.02)
    p.add_argument("--floor",type=int,default=32)
    p.add_argument("--block",type=int,default=4)
    p.add_argument("--vision-cache",type=Path,help="disk cache of exact vision embeddings for repeated batches")
    p.add_argument("--fast-aq",action="store_true",help="bit-exact BF16 inference kernel, checked on startup")
    p.add_argument("--task-generation",action="store_true",help="apply lmms-eval 0.4 task-specific decoding settings")
    p.add_argument("--published-decoding",action="store_true",help="use the release VL wrapper's batch-one, first-image, 128-token settings")
    evaluate(p.parse_args())
