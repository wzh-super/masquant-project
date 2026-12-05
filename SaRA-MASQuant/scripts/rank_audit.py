"""Audit actual parameter counts under the upstream and plan rank floors."""
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sara.common import NAMES, atomic_json
from sara.core import allocate


def audit():
    rows = []
    for folder in sorted((ROOT/".cache/fits").glob("*")):
        if not (folder/"complete.json").is_file():
            continue
        cache = ROOT/"results/ranks"/folder.name
        done = json.loads((folder/"complete.json").read_text())
        cfg = json.loads((folder/"fit.json").read_text())
        receipt = cache/"audit.json"
        include_guarded=folder.name in ("upstream-w4a8-g05","upstream-w4a6-g05")
        version=6 if include_guarded else 5
        if receipt.exists() and (old:=json.loads(receipt.read_text()))["fit"]==done["config_hash"] and old.get("version")==version:
            rows+=old["rows"]
            continue
        rec={}
        read_start=time.perf_counter()
        for i in range(done["layers"]):
            for n,v in torch.load(folder/f"layer-{i:02}.pt",map_location="cpu",weights_only=True)["candidates"].items():
                rec[f"{i}.{n}"]={k:v[k] for k in ("d_in","d_out","sigma","energy")}
        read_seconds=time.perf_counter()-read_start
        new=[]
        for ratio in (.01,.02,.05,.08):
            for floor in (1,32):
                methods=["fixed","dynamic"]
                if ratio==.02 and floor==32:
                    methods.append("dynamic-cover-fixed")
                    if include_guarded:
                        methods.append("dynamic-block1-mlp-floor")
                for method in methods:
                    protected=("1.mlp.gate_proj","1.mlp.up_proj") if method=="dynamic-block1-mlp-floor" else ()
                    start=time.perf_counter()
                    ranks,budget,used=allocate(rec,ratio,4,floor,method!="fixed",cover_fixed=method=="dynamic-cover-fixed",protect_fixed=protected)
                    allocation_ms=1000*(time.perf_counter()-start)
                    modules={}
                    for i in range(done["layers"]):
                        for name in NAMES:
                            key=f"{i}.{name}"
                            if key in rec:
                                modules[key]=dict(rank=ranks[key],d_in=rec[key]["d_in"],d_out=rec[key]["d_out"])
                            else:
                                up=rec[f"{i}.mlp.up_proj"]
                                modules[key]=dict(rank=0,d_in=up["d_out"],d_out=up["d_in"])
                    actual=sum(m["rank"]*(m["d_in"]+m["d_out"]) for m in modules.values())
                    assert len(modules)==252 and actual==used<=budget
                    row=dict(fit=folder.name,bits=cfg["bits"],gamma=cfg["gamma"],qa=cfg["qa"],ratio=ratio,
                             floor=floor,method=method,budget=budget,used=used,unspent=budget-used,
                             active=sum(m["rank"]>0 for m in modules.values()),
                             mean_captured_normalized_energy=sum(float(rec[k]["sigma"][:v].double().square().sum())/
                                                               rec[k]["energy"] for k,v in ranks.items())/len(rec))
                    atomic_json(cache/f"{method}-r{ratio}-floor{floor}.json",dict(**row,modules=modules))
                    row.update(read_layer_caches_s=read_seconds,allocate_ranks_ms=allocation_ms)
                    new.append(row)
        atomic_json(receipt,dict(fit=done["config_hash"],version=version,rows=new))
        rows+=new
    if rows:
        with (ROOT/"results/rank_budgets.csv").open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    audit()
