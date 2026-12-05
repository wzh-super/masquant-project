"""Measure propagated visual-token reconstruction error on held-out TextVQA images."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sara.common import atomic_json, atomic_torch, encode, json_hash, load_model, seed_all, to_gpu
from sara.core import salience_weights
from sara.fit import mount


@torch.inference_mode()
def run(args):
    seed_all(2)
    rows = [json.loads(s) for s in (args.data / "textvqa.jsonl").read_text(encoding="utf8").splitlines()]
    rows=rows[args.offset:args.offset+args.n]
    if args.offset<0 or len(rows)!=args.n:
        raise ValueError("requested diagnostic sample is outside the dataset")
    cases=[]
    if not args.no_cases:
        cases = [row["id"] for row in rows if any(t in row["prompt"].lower() for t in ("pamphlet", "sign"))][:2]
        if len(cases)!=2:
            raise ValueError("both preselected TextVQA case types are required")
    inputs=dict(ids=[r["id"] for r in rows],layer=args.layer,version=2)
    if args.no_cases:
        inputs["cases"]=[]
    key = json_hash(inputs)
    folder = ROOT / ".cache/diagnostic-reference" / key
    folder.mkdir(parents=True, exist_ok=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(torch.bfloat16)
    layers = model.model.language_model.layers
    ctx = {}
    hooks = []
    if not (folder / "complete.json").exists():
        def save_layer(index):
            def hook(_, inputs, output):
                ctx["layers"].append(output[0][0].cpu())
            return hook
        def attention(module, positional, kw):
            if ctx["case"]:
                x = kw.get("hidden_states", positional[0] if positional else None)
                _, ctx["ema"] = salience_weights(module, x, kw["position_embeddings"],
                                                  ctx["mask"][None], ctx["ema"], .5)
            return None
        for i, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(save_layer(i)))
            if i <= args.layer:
                hooks.append(layer.self_attn.register_forward_pre_hook(attention, with_kwargs=True))
        for row in rows:
            inputs = to_gpu(encode(processor, [([args.data/p for p in row["images"]], row["prompt"])]), torch.bfloat16)
            ctx.update(mask=inputs["input_ids"][0] == model.config.image_token_id, layers=[],
                       case=row["id"] in cases, ema=None)
            model.model(**inputs, use_cache=False)
            grid = inputs["image_grid_thw"][0].cpu().tolist()
            atomic_torch(folder / (row["id"] + ".pt"),
                         dict(layers=ctx["layers"], grid=grid, ema=ctx["ema"]))
        for h in hooks:
            h.remove()
        atomic_json(folder / "complete.json", dict(ids=[r["id"] for r in rows], key=key))
    if args.reference_only:
        return
    alloc = mount(model, args.fit, args.method, args.ratio, args.floor, 4)
    signal = np.zeros((len(rows),len(layers)))
    noise = np.zeros_like(signal)
    vision_db = np.zeros_like(signal)
    all_db = np.zeros_like(signal)
    summaries = []
    def measure(index):
        def hook(_, inputs, output):
            full = output[0][0].float()
            dense = ctx["ref"]["layers"][index].to(full.device).float()
            squared = (full - dense).square()
            token_db = 10*torch.log10(dense.square().mean(-1).clamp_min(1e-30) / squared.mean(-1).clamp_min(1e-5))
            all_db[ctx["j"],index] = token_db.mean().item()
            vision_db[ctx["j"],index] = token_db[ctx["mask"]].mean().item()
            truth = dense[ctx["mask"]]
            diff = squared[ctx["mask"]]
            signal[ctx["j"], index] = truth.square().sum(dtype=torch.float64).item()
            noise[ctx["j"], index] = diff.sum(dtype=torch.float64).item()
            if index == args.layer and ctx["case"]:
                ctx["rmse"] = diff.mean(-1).sqrt().cpu().numpy()
        return hook
    hooks = [layer.register_forward_hook(measure(i)) for i,layer in enumerate(layers)]
    for j,row in enumerate(rows):
        ref = torch.load(folder/(row["id"]+".pt"), weights_only=True, map_location="cpu")
        inputs = to_gpu(encode(processor, [([args.data/p for p in row["images"]],row["prompt"])]),torch.bfloat16)
        ctx.update(j=j, ref=ref, mask=inputs["input_ids"][0] == model.config.image_token_id, case=row["id"] in cases)
        model(**inputs, use_cache=False)
        if ctx["case"]:
            _,h,w = ref["grid"]
            merge = model.model.visual.spatial_merge_size
            shape = (h // merge, w // merge)
            raw = ref["ema"].numpy().reshape(shape)
            score = (raw / max(raw.mean(), 1e-12)).clip(max=5.)
            rmse = ctx["rmse"].reshape(shape)
            np.savez_compressed(out/(row["id"]+".npz"), salience=score, patch_rmse=rmse)
            summaries.append(dict(id=row["id"], image=row["images"][0], prompt=row["prompt"],
                                  mean_rmse=float(rmse.mean()), salient_quartile_rmse=float(rmse[score>=np.quantile(score,.75)].mean())))
    for h in hooks:
        h.remove()
    np.savez_compressed(out/"signal-noise.npz",signal=signal,noise=noise,token_db=all_db,visual_token_db=vision_db)
    pooled = 10*np.log10(signal.sum(0) / np.maximum(noise.sum(0), 1e-20))
    layer_db = vision_db.mean(0)
    atomic_json(out/"summary.json", dict(n=len(rows), ids=[r["id"] for r in rows], cases=summaries,
                case_layer=args.layer, reference="BF16", metric="per-token SQNR (1e-5 noise floor), mean per image then across images",
                method=args.method, ratio=args.ratio, floor=args.floor, calibration=alloc, layer_db=layer_db.tolist(),
                pooled_visual_layer_db=pooled.tolist(),all_token_layer_db=all_db.mean(0).tolist(),mean_layer_db=float(layer_db.mean())))
    print(args.method, args.ratio, "mean layer SQNR (dB)",round(layer_db.mean(),3), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/".cache/pilot")
    p.add_argument("--n",type=int,default=12)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--no-cases",action="store_true",help="measure all selected images without rendering case maps")
    p.add_argument("--layer",type=int,default=18)
    p.add_argument("--reference-only",action="store_true")
    p.add_argument("--fit",type=Path)
    p.add_argument("--method",choices=["fixed","dynamic","dynamic-cover-fixed","dynamic-block1-mlp-floor"],default="fixed")
    p.add_argument("--ratio",type=float,default=.02)
    p.add_argument("--floor",type=int,default=32)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
