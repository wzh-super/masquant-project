"""Snapshot exact data, model and software versions used in this checkout."""
import hashlib
import importlib.metadata
import io
import json
import platform
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
read=lambda p: json.loads(p.read_text(encoding="utf8"))
data=ROOT/".cache/data"
model=read(ROOT/".cache/models/Qwen2.5-VL-3B-Instruct.json")
images=read(data/"vl-images-manifest.json")
prompt_counts=Counter(next(c["value"] for c in reversed(row["conversations"]) if c["from"]=="human")
    .replace("<image>","").replace("\n","").strip() for row in read(data/"vl-calibration.json"))
for item in images:
    with (data/item["image"]).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=item["sha256"]:
            raise ValueError(item["id"])
tasks={p.parent.name:read(p) for p in data.glob("*/source.json")}
bench=ROOT/".cache/bench"
prepared={p.stem:hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in bench.glob("*.jsonl")}
cal_jpegs=set()
for item in images:
    with Image.open(data/item["image"]) as im, io.BytesIO() as buf:
        im.convert("RGB").save(buf,"JPEG")
        cal_jpegs.add(hashlib.sha256(buf.getvalue()).hexdigest())
overlap={}
image_counts={}
for path in bench.glob("*.jsonl"):
    rows=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    overlap[path.stem]=[r["id"] for r in rows if any(Path(image).stem in cal_jpegs for image in r["images"])]
    image_counts[path.stem]=dict(sorted(Counter(len(r["images"]) for r in rows).items()))
fits={}
for fit in (ROOT/".cache/fits").glob("*/complete.json"):
    complete=read(fit)
    hashes={}
    for index in range(complete["layers"]):
        layer=fit.parent/f"layer-{index:02}.pt"
        with layer.open("rb") as stream:
            hashes[layer.name]=hashlib.file_digest(stream,"sha256").hexdigest()
    fits[fit.parent.name]={"complete":complete,"config":read(fit.parent/"fit.json"),
                          "layer_checkpoint_sha256":hashes}
result=dict(model=dict(id=model["id"],revision=model["sha"],shards={
            s["rfilename"]:s["lfs"]["sha256"] for s in model["siblings"] if s["rfilename"].endswith(".safetensors")}),
            tasks=tasks,prepared_jsonl_sha256_lf=prepared,images_per_question=image_counts,calibration=dict(image_manifest=images, n=len(images),prompt_counts=dict(prompt_counts),exact_jpeg_overlap=overlap,
            messages_sha256=hashlib.sha256((data/"vl-calibration.json").read_bytes()).hexdigest()),fits=fits,
            packages={k:importlib.metadata.version(k) for k in (
                "torch","torchvision","transformers","accelerate","qwen-vl-utils","numpy",
                "Pillow","pyarrow","scipy","matplotlib","av","requests")})
result["snapshot_environment"]={"python":platform.python_version(),"platform":platform.platform()}
smi=shutil.which("nvidia-smi")
if smi:
    gpu=subprocess.run([smi,"--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],
                       capture_output=True,text=True,timeout=10)
    if gpu.returncode==0:
        result["snapshot_environment"]["gpu_name_memory_driver"]=gpu.stdout.strip().splitlines()
result["experiment_code_sha256_lf_at_snapshot"]={p.relative_to(ROOT).as_posix():
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        for package in ("sara","scripts") for p in sorted((ROOT/package).iterdir()) if p.suffix in (".py",".cu")}
ordinary=ROOT/".cache/fits/upstream-w4a6-g05"
aware=ROOT/".cache/fits/upstream-w4a6-g05-qa"
rank_name="ranks-dynamic-r0.02-floor32-g4.json"
if all((folder/"complete.json").is_file() and (folder/rank_name).is_file() for folder in (ordinary,aware)):
    import torch
    vectors=0
    changed=[]
    for i in range(36):
        a,b=(torch.load(folder/f"layer-{i:02}.pt",map_location="cpu",weights_only=True) for folder in (ordinary,aware))
        for name in a["candidates"]:
            for key in ("st","sv"):
                vectors+=1
                if not torch.equal(a["scales"][name][key],b["scales"][name][key]):
                    changed.append(f"{i}.{name}.{key}")
    a,b=(read(folder/rank_name) for folder in (ordinary,aware))
    if a["budget"]!=b["budget"] or a["modules"].keys()!=b["modules"].keys():
        raise ValueError("W4A6 residual modes use different rank budgets or projections")
    result["w4a6_residual_ablation"]=dict(fitted_scale_vectors=vectors,changed_scale_vectors=changed,
            changed_ranks=sum(mod["rank"]!=b["modules"][n]["rank"] for n,mod in a["modules"].items()),
            projections=len(a["modules"]),budget=a["budget"],weight_residual_params=a["used"],activation_residual_params=b["used"])
(ROOT/"results/provenance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
