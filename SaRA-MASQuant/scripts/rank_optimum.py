"""Certify the rank-allocation objective for Qwen's three distinct block costs."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sara.common import NAMES, atomic_json
from sara.core import allocate, fixed_rank


def optimum(records,ratio,floor,cover):
    step=4
    greedy,budget,used=allocate(records,ratio,step,floor,True,cover_fixed=cover)
    by_cost=defaultdict(list)
    for name,rec in records.items():
        dim=min(rec["d_in"],rec["d_out"])
        limit=int(min(.25,4*ratio)*dim)
        if cover:
            limit=max(limit,step*math.ceil(fixed_rank(rec,ratio,floor)/step))
        blocks=min(limit,len(rec["sigma"]))//step
        gains=rec["sigma"][:step*blocks].double().square().reshape(-1,step).sum(1)/rec["energy"]
        # In each module, decreasing singular values imply decreasing block gains.
        for i,gain in enumerate(gains.tolist()):
            by_cost[step*(rec["d_in"]+rec["d_out"])].append((-gain,name,i))
    if len(by_cost)!=3:
        raise ValueError("This certificate is for Qwen's three distinct projection costs")
    # With equal cost the best k blocks are a sorted prefix across all modules.
    groups=sorted(((cost,sorted(candidates)) for cost,candidates in by_cost.items()),key=lambda x:len(x[1]))
    costs=[c for c,_ in groups]
    prefix=[np.r_[0.,np.cumsum([-g for g,_,_ in blocks])] for _,blocks in groups]
    best=-1.
    choice=None
    for first in range(min(len(prefix[0])-1,budget//costs[0])+1):
        remaining=budget-first*costs[0]
        second=np.arange(min(len(prefix[1])-1,remaining//costs[1])+1,dtype=np.int64)
        third=np.minimum(len(prefix[2])-1,(remaining-second*costs[1])//costs[2])
        value=prefix[0][first]+prefix[1][second]+prefix[2][third]
        j=int(np.argmax(value))
        if value[j]>best:
            best=float(value[j])
            choice=(first,int(second[j]),int(third[j]))
    ranks=dict.fromkeys(records,0)
    for take,(_,blocks) in zip(choice,groups):
        for _,name,block in blocks[:take]:
            assert ranks[name]==block*step
            ranks[name]+=step
    exact_cost=sum((records[n]["d_in"]+records[n]["d_out"])*r for n,r in ranks.items())
    def energy(mapping):
        return sum(float(records[n]["sigma"][:r].double().square().sum())/records[n]["energy"]
                   for n,r in mapping.items())
    actual=energy(ranks)
    approx=energy(greedy)
    assert exact_cost<=budget and math.isclose(best,actual,rel_tol=1e-11) and approx<=actual+1e-11
    return dict(ratio=ratio,floor=floor,cover_fixed=cover,step=step,projection_block_costs=sorted(costs),
                budget=budget,greedy_cost=used,exact_cost=exact_cost,
                greedy_mean_energy=approx/len(records),optimal_mean_energy=actual/len(records),
                greedy_relative_gap=(actual-approx)/actual,changed_modules=sum(ranks[n]!=greedy[n] for n in ranks),
                ranks={f"{i}.{n}":ranks.get(f"{i}.{n}",0) for i in range(36) for n in NAMES})


def main(names):
    for name in names:
        fit=ROOT/".cache/fits"/name
        complete=json.loads((fit/"complete.json").read_text())
        records={}
        for i in range(complete["layers"]):
            pack=torch.load(fit/f"layer-{i:02}.pt",weights_only=True,map_location="cpu")
            for n,rec in pack["candidates"].items():
                records[f"{i}.{n}"]={k:rec[k] for k in ("d_in","d_out","sigma","energy")}
        cases=[optimum(records,.02,floor,cover) for floor,cover in ((32,False),(32,True),(1,False))]
        atomic_json(ROOT/"results/ranks"/name/"optimality.json",dict(fit=name,config=complete["config_hash"],cases=cases))
        print(name,[(r["floor"],r["cover_fixed"],r["greedy_relative_gap"],r["changed_modules"]) for r in cases],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fits",nargs="+")
    main(p.parse_args().fits)
