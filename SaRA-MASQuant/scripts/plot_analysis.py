"""Plot measured outputs. Accuracy and SQNR panels require matched run IDs."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sara.common import NAMES
from scripts.run_suite import TASKS

plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"axes.grid":False,"figure.facecolor":"white"})
COLORS = {"Fixed rank":"#37649a","SaRA":"#bf5930"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(fig, folder, stem):
    for ext in ("png","pdf"):
        fig.savefig(folder/(stem+"."+ext),dpi=300,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
    print(stem,flush=True)


def rank_map(path, folder):
    info=read(path)
    ranks=np.array([[info["modules"][f"{l}.{name}"]["rank"] /
                     min(info["modules"][f"{l}.{name}"]["d_in"],info["modules"][f"{l}.{name}"]["d_out"])
                     for l in range(36)] for name in NAMES])
    fig,ax=plt.subplots(figsize=(9.4,2.65),layout="constrained")
    im=ax.imshow(100*ranks,aspect="auto",interpolation="nearest",cmap="viridis",vmin=0)
    ax.set_yticks(range(7),["Q","K","V","O","Gate","Up","Down"])
    ax.set_xticks([0,5,10,15,20,25,30,35])
    ax.set_xlabel("Decoder block")
    fig.colorbar(im,ax=ax,label="Local rank (%)",shrink=.83)
    ax.set_title(f"W4A{info['bits']}  |  {info['used']:,} of {info['budget']:,} CMC parameters",loc="left")
    save(fig,folder,"B-rank-allocation")
    np.savetxt(folder/"B-rank-percent.csv",100*ranks,fmt="%.6f",delimiter=",")


def cases(fixed, sara, data, folder):
    f,s=read(fixed/"summary.json"),read(sara/"summary.json")
    if f["ids"]!=s["ids"] or f["case_layer"]!=s["case_layer"]:
        raise ValueError("mismatched diagnostic images")
    fig,axes=plt.subplots(2,4,figsize=(10.9,5.75),layout="constrained")
    for i,item in enumerate(f["cases"]):
        uid=item["id"]
        a,b=np.load(fixed/(uid+".npz")),np.load(sara/(uid+".npz"))
        with Image.open(data/item["image"]) as original:
            image=np.array(original.convert("RGB"))
        h,w=image.shape[:2]
        extent=[0,w,h,0]
        axes[i,0].imshow(image)
        axes[i,0].set_title("TextVQA "+uid)
        for col in (1,2,3):
            axes[i,col].imshow(image,alpha=.3,extent=extent)
        sal=axes[i,1].imshow(a["salience"],cmap="magma",vmin=0,vmax=5,alpha=.84,extent=extent,interpolation="nearest")
        fig.colorbar(sal,ax=axes[i,1],orientation="horizontal",fraction=.07,pad=.025)
        # Same scale and displayed range across both methods for this image.
        top=max(a["patch_rmse"].max(),b["patch_rmse"].max())
        for col,arr,title in ((2,a,"Fixed rank"),(3,b,"SaRA")):
            err=axes[i,col].imshow(arr["patch_rmse"],cmap="inferno",vmin=0,vmax=top,alpha=.86,
                                   extent=extent,interpolation="nearest")
            axes[i,col].set_title(f"{title}  ·  RMSE {arr['patch_rmse'].mean():.3f}")
        fig.colorbar(err,ax=list(axes[i,2:]),orientation="horizontal",fraction=.055,pad=.025,label="Patch RMSE")
        axes[i,1].set_title("Relative attention")
        for ax in axes[i]:
            ax.set_axis_off()
    fig.suptitle(f"W4A{f['calibration']['bits']} · Text-conditioned attention and visual output error at decoder block {f['case_layer']}",fontsize=13)
    save(fig,folder,"A-spatial-error")


def layers(fixed, sara, folder):
    a,b=read(fixed/"summary.json"),read(sara/"summary.json")
    if a["ids"]!=b["ids"]:
        raise ValueError("SQNR curves must use the same images")
    bits=a["calibration"]["bits"]
    curves=[(a,"Fixed rank",COLORS["Fixed rank"],"-"),(b,"SaRA",COLORS["SaRA"],"-")]
    guarded=fixed.parent/f"protected-mlp-w4a{bits}/summary.json"
    if guarded.exists():
        g=read(guarded)
        if a["ids"]!=g["ids"]:
            raise ValueError("protected-rank diagnostics use different images")
        curves.append((g,"SaRA + block 1 MLP floor","#298064","--"))
    fig,axs=plt.subplots(1,2,figsize=(9.7,3.5),layout="constrained",sharey=True)
    for ax,metric,title in zip(axs,("all_token_layer_db","layer_db"),("All prompt tokens","Visual tokens")):
        for info,label,color,style in curves:
            ax.plot(info[metric],label=label,color=color,ls=style,lw=2)
        ax.grid(axis="y",alpha=.2)
        ax.set(xlabel="Decoder block",xlim=(0,35),title=title)
    axs[0].set_ylabel("Token SQNR (dB)")
    sample="held-out TextVQA images" if "holdout" in fixed.parent.name else "paired diagnostic TextVQA images"
    fig.suptitle(f"W4A{bits}  |  {a['n']} {sample}, BF16 reference")
    axs[0].legend(frameon=False)
    save(fig,folder,"D-layer-sqnr")


def sweep(scope, folder, prefix):
    points=[]
    def interval(groups):
        # Resample images for SQNR and questions within each task for the macro score.
        rng=np.random.default_rng(2)
        samples=np.zeros(3000)
        for values in groups:
            for start in range(0,len(samples),100):
                samples[start:start+100]+=rng.choice(values,(100,len(values))).mean(1)/len(groups)
        return np.quantile(samples,[.025,.975])
    for ratio in (.01,.02,.05,.08):
        for method,label in (("fixed","Fixed rank"),("dynamic","SaRA")):
            name=(("E2-w4a6" if method=="fixed" else "E5-w4a6") if ratio==.02 else f"E7-{method}-r{ratio}")
            diag=ROOT/"results"/(prefix+"diagnostics")/name/"summary.json"
            run=ROOT/"results"/(prefix+scope)/name
            if not diag.exists() or not all((run/(t+".score.json")).exists() for t in TASKS):
                continue
            info=read(diag)
            scores=[read(run/(t+".score.json")) for t in TASKS]
            if scope=="full" and not all(x["full"] for x in scores):
                continue
            with np.load(diag.parent/"signal-noise.npz") as measurements:
                db=measurements["visual_token_db"].mean(1)
            task_points=[]
            for task,summary in zip(TASKS,scores,strict=True):
                with (run/(task+".jsonl")).open(encoding="utf8") as predictions:
                    items=np.array([100*json.loads(line)["points"] for line in predictions])
                if len(items)!=summary["n"] or not np.isclose(items.mean(),summary["accuracy_pct"]):
                    raise ValueError(f"inconsistent raw scores for {name}/{task}")
                task_points.append(items)
            points.append((label,ratio,info["calibration"]["used"],info["mean_layer_db"],
                           np.mean([x["accuracy_pct"] for x in scores]),*interval([db]),*interval(task_points)))
    if len(points)!=8:
        return False
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.5),layout="constrained")
    budgets=[p for p in points if p[0]=="Fixed rank"]
    for label in COLORS:
        subset=[p for p in points if p[0]==label]
        for j,ax in enumerate(axs):
            x=[100*p[1] for p in subset]
            ax.fill_between(x,[p[5+2*j] for p in subset],[p[6+2*j] for p in subset],color=COLORS[label],alpha=.14,lw=0)
            ax.plot(x,[p[3+j] for p in subset],marker="o",color=COLORS[label],label=label)
            ax.set_xticks([100*p[1] for p in budgets],[f"{100*p[1]:.0f}%\n{p[2]/1e6:.1f}M" for p in budgets])
            ax.set_xlabel("Target rank / fixed CMC budget (parameters)")
            ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Mean visual-token SQNR (dB)")
    axs[1].set_ylabel("Five-task mean score (%)")
    axs[0].legend(frameon=False)
    fig.suptitle("W4A6 rank sweep  |  12 diagnostic images  ·  "+("full task splits" if scope=="full" else "24 questions per task")+"  ·  pointwise 95% intervals")
    save(fig,folder,"C-rank-sweep")
    with (folder/"C-rank-sweep.csv").open("w",encoding="utf8") as f:
        print("method,target_ratio,lowrank_params,mean_layer_sqnr_db,five_task_avg_pct,sqnr_low,sqnr_high,score_low,score_high",file=f)
        for row in points:
            print(*row,sep=",",file=f)
    return True


def salience_comparison(folder, receipt):
    data=read(receipt)
    if data.get("batch_alignment",{}).get("all_eight_models_matched")!=data["questions"]:
        return
    controls=("source_equal","fixed","release_example")
    labels=("Author whitening, matched calibration","FP64 whitening, matched calibration",
            "Published example calibration")
    comparisons={(r["bits"],r["baseline"]):r for r in data["comparisons"]}
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.3),sharex=True,sharey=True,layout="constrained")
    for ax,bits,color in zip(axes,(8,6),("#37649a","#a84a27"),strict=True):
        ax.axvline(0,color="#757575",lw=1)
        for y,control in zip((2,1,0),controls,strict=True):
            row=comparisons[bits,control]
            primary=control in ("source_equal","fixed")
            low=row["primary_family_ci_low"] if primary else row["ci_low"]
            high=row["primary_family_ci_high"] if primary else row["ci_high"]
            d=row["difference_pp"]
            ax.hlines(y,low,high,color=color,lw=2.0,linestyle="solid" if primary else "dashed")
            ax.vlines([low,high],y-.065,y+.065,color=color,lw=1.3)
            ax.plot(d,y,marker="o",ms=6,mfc=color if primary else "white",mec=color)
            ax.annotate(f"{d:+.3f}",(d,y),xytext=(0,7),textcoords="offset points",
                        ha="center",color=color,fontweight="bold")
        ax.set(yticks=[2,1,0],yticklabels=labels,ylim=(-.40,2.52),title=f"W4A{bits}")
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",alpha=.13)
    fig.suptitle(f"Salience weighting at fixed rank on {data['questions']:,} independent questions",
                 fontsize=13,fontweight="bold")
    fig.supxlabel("Five-task mean difference from the same-bit control (percentage points)",fontsize=10)
    fig.text(.5,-.04,"Solid bars show 98.75% paired intervals for four primary comparisons. Dashed bars show 95% paired intervals.",
             ha="center",fontsize=8,color="#454545")
    save(fig,folder,"salience-matched-precision")


def main(args):
    folder=ROOT/"results/figures"
    prefix=""
    if args.backend=="upstream":
        folder=folder/"upstream"
        prefix="upstream-"
    folder.mkdir(exist_ok=True,parents=True)
    for bits in (8,6):
        dest=folder if bits==8 else folder/"W4A6"
        a=ROOT/"results"/(prefix+"diagnostics")/f"E2-w4a{bits}"
        b=ROOT/"results"/(prefix+"diagnostics")/f"E5-w4a{bits}"
        if (a/"summary.json").exists() and (b/"summary.json").exists():
            dest.mkdir(exist_ok=True)
            cases(a,b,ROOT/".cache/pilot",dest)
            held=ROOT/"results"/(prefix+"holdout-diagnostics")
            if all((held/n/"summary.json").is_file() for n in (a.name,b.name,f"protected-mlp-w4a{bits}")):
                layers(held/a.name,held/b.name,dest)
            else:
                layers(a,b,dest)
        p=ROOT/".cache/fits"/f"{prefix}w4a{bits}-g05"/"ranks-dynamic-r0.02-floor32-g4.json"
        if p.exists():
            dest.mkdir(exist_ok=True)
            rank_map(p,dest)
    if args.scope=="auto":
        if not sweep("full",folder,prefix):
            sweep("pilot24",folder,prefix)
    else:
        sweep(args.scope,folder,prefix)
    receipt=ROOT/"results/salience_validation.json"
    if args.backend=="upstream" and receipt.is_file():
        salience_comparison(folder,receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scope",choices=["auto","pilot24","full"],default="auto")
    p.add_argument("--backend",choices=["upstream","compact"],default="upstream")
    main(p.parse_args())
