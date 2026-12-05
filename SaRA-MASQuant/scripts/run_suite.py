"""Run or resume the 3B experiment matrix on one GPU."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("scienceqa", "mmmu", "ocrbench", "textvqa", "vizwiz")
SIZES = dict(scienceqa=2017, mmmu=900, ocrbench=1000, textvqa=5000, vizwiz=4319)


def variants():
    yield ("E0", "dense", 0, 0., .02, False)
    for bits in (8, 6):
        for num, method, gamma in ((1, "smoothquant", 0.), (2, "fixed", 0.),
                                    (3, "fixed", .5), (4, "dynamic", 0.), (5, "dynamic", .5)):
            yield (f"E{num}-w4a{bits}", method, bits, gamma, .02, False)
    yield ("E6-w4a6", "dynamic", 6, .5, .02, True)
    for ratio in (.01, .05, .08):
        for method, gamma in (("fixed", 0.), ("dynamic", .5)):
            yield (f"E7-{method}-r{ratio}", method, 6, gamma, ratio, False)
    for gamma in (.3, .7, .9):
        yield (f"E8-g{gamma}", "dynamic", 8, gamma, .02, False)
    yield ("G1-w4a8", "reference", 8, 0., .02, False)
    yield ("cap-check-w4a8", "dynamic-cover-fixed", 8, .5, .02, False)
    yield ("protected-mlp-w4a8", "dynamic-block1-mlp-floor", 8, .5, .02, False)
    yield ("protected-mlp-w4a6", "dynamic-block1-mlp-floor", 6, .5, .02, False)
    yield ("release-cmc-same-input", "fixed", 8, 0., .02, False)
    yield ("release-cmc-same-input-w4a6", "fixed", 6, 0., .02, False)
    for bits in (8, 6):
        yield (f"release-quantlinear-w4a{bits}", "reference", bits, 0., .02, False)
    yield ("release-example-r0.02", "fixed", 8, 0., .02, False)
    yield ("release-example-reference-r0.02", "reference", 8, 0., .02, False)
    yield ("release-example-r0.2", "fixed", 8, 0., .2, False)
    yield ("release-example-w4a6-r0.02", "fixed", 6, 0., .02, False)


def fit_folder(bits, gamma, qa, backend="compact"):
    g = str(gamma).replace(".", "").rstrip("0") or "0"
    prefix = "upstream-" if backend=="upstream" else ""
    return ROOT / ".cache/fits" / (prefix + f"w4a{bits}-g{g}" + ("-qa" if qa else ""))


def run(cmd, tag):
    log = ROOT / ".cache/logs" / (tag + ".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error", PYTHONUTF8="1")
    if os.name=="nt" and str(cmd[0]).endswith("eval.py"):
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF","garbage_collection_threshold:0.8")
    print("Running", tag, flush=True)
    with log.open("a", encoding="utf8") as f:
        child = subprocess.Popen([sys.executable, "-u", *map(str, cmd)], cwd=ROOT, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding="utf8", errors="replace", bufsize=1)
        for line in child.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
        status = child.wait()
    if status:
        raise RuntimeError(f"{tag} exited with status {status}; see {log}")


def main(args):
    if args.published_decoding and (args.scope!="full" or args.stage!="eval" or args.backend!="upstream" or args.batch not in (None,1)):
        raise ValueError("Use the separate release-protocol evaluation with --scope full --stage eval --backend upstream and batch 1")
    subset=None
    if args.scope=="holdout100":
        subset=(24,100)
    elif args.scope=="salience-validation":
        if args.stage!="eval" or args.backend!="upstream":
            raise ValueError("The independent salience validation uses upstream evaluation")
        protocol=json.loads((ROOT/"results/salience_validation_protocol.json").read_text(encoding="utf8"))
        subset=(protocol["offset"],protocol["span"])
    catalog = {v[0]: v for v in variants()}
    unknown = set(args.runs or []) - catalog.keys()
    if unknown:
        raise ValueError(f"unknown run IDs {unknown}")
    runs = [catalog[k] for k in args.runs] if args.runs else list(catalog.values())
    for name,method,bits,gamma,ratio,qa in runs:
        fit = fit_folder(bits,gamma,qa,args.backend)
        loss="paper"
        release_zero=(args.unweighted_cmc=="release" and bits and gamma==0 and
                      method in ("fixed","dynamic","reference") and not name.startswith("release-"))
        if (name.startswith("release-") or release_zero) and args.backend!="upstream":
            raise ValueError("the release comparisons require --backend upstream")
        if name.startswith("release-example-"):
            fit=fit.with_name(fit.name+"-release-loss")
            loss="release"
        if bits and not (fit/"complete.json").exists():
            run(["-m","sara.fit","--n",128,"--epochs",2,"--bits",bits,"--gamma",gamma,
                 "--backend",args.backend,"--loss",loss,"--out",fit] + (["--qa"] if qa else []), "fit-"+fit.name)
        if name.startswith("release-") or release_zero:
            view="vision-only" if name.startswith("release-example-") else "text-vision"
            adapters=fit.with_name(fit.name+"-release-cmc-"+view)
            if not (adapters/"complete.json").is_file():
                run(["scripts/release_cmc.py","--fit",fit,"--out",adapters,"--view",view],"cmc-"+adapters.name)
            fit=adapters
        section = ("upstream-" if args.backend=="upstream" and bits else "") + ("confirm100" if args.scope=="holdout100" else args.scope)
        if args.published_decoding:
            section="published-protocol-full"
        output_name=name
        if release_zero:
            output_name="release-cmc-same-input" if name=="E2-w4a8" else name+"-release-cmc"
        out = ROOT / "results" / section / (output_name if args.floor==32 else output_name+f"-floor{args.floor}")
        if args.stage in ("eval", "both"):
            batch=1 if args.published_decoding else (args.batch or (2 if args.scope=="pilot24" else 8))
            if subset and subset[0]%batch:
                raise ValueError("confirmation offset must be aligned to a full-run parent batch")
            manifest=out/"run.json"
            if manifest.exists():
                previous=json.loads(manifest.read_text(encoding="utf8"))
                expected=(method,batch,ratio if bits else None,args.scope!="pilot24")
                actual=(previous["method"],previous["batch"],previous["ratio"],"task_generation" in previous)
                if actual!=expected:
                    raise ValueError(f"existing results have different generation settings at {out}")
                if subset and (previous.get("sample_offset"),previous.get("sample_count"))!=subset:
                    raise ValueError(f"existing results have different holdout questions at {out}")
                if bits:
                    rank_file=fit/f"ranks-{method}-r{ratio}-floor{args.floor}-g4.json"
                    allocation=json.loads(rank_file.read_text(encoding="utf8"))
                    digest=hashlib.sha256(json.dumps(allocation,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                    if digest!=previous["calibration"]["hash"]:
                        raise ValueError(f"existing results have different calibration at {out}")
            tasks = []
            for task in args.tasks:
                needed = SIZES[task] if args.scope=="full" else (subset[1] if subset else 24)
                score = out / (task + ".score.json")
                if not manifest.is_file() or not score.is_file() or json.loads(score.read_text())["n"] != needed:
                    tasks.append(task)
            if tasks:
                spec = ["scripts/eval.py","--method",method,"--out",out,"--batch",batch,
                        "--data",ROOT/(".cache/pilot" if args.scope=="pilot24" else ".cache/bench")]
                if args.scope=="pilot24":
                    spec.extend(["--limit",24])
                elif subset:
                    spec.extend(["--offset",subset[0],"--limit",subset[1],"--parent-batch","--task-generation"])
                else:
                    spec.append("--task-generation")
                if args.published_decoding:
                    spec.append("--published-decoding")
                if bits:
                    spec.extend(["--fit",fit,"--ratio",ratio,"--floor",args.floor,
                                 "--vision-cache",args.vision_cache])
                    if method!="reference":
                        spec.append("--fast-aq")
                # A fresh process releases WDDM and CUDA allocations between full datasets.
                groups=[(task,) for task in tasks] if args.scope=="full" or subset else [tasks]
                for group in groups:
                    invocation=[*spec,"--tasks",*group]
                    segmented=(os.name=="nt" and args.scope=="full" and group[0] in ("ocrbench","textvqa","vizwiz"))
                    if not segmented:
                        run(invocation,section+"-"+out.name)
                        continue
                    task=group[0]
                    predictions=out/(task+".jsonl")
                    score_path=out/(task+".score.json")
                    while not score_path.is_file() or json.loads(score_path.read_text())["n"]!=SIZES[task]:
                        previous_size=predictions.stat().st_size if predictions.is_file() else 0
                        run([*invocation,"--rows-per-pass",512],section+"-"+out.name)
                        if not score_path.is_file() and predictions.stat().st_size<=previous_size:
                            raise RuntimeError(f"{task} produced no new predictions")
        if bits and method in ("fixed","dynamic","dynamic-cover-fixed","dynamic-block1-mlp-floor") and args.stage in ("diagnostics","both"):
            held=args.scope=="holdout100"
            diag_section=("upstream-" if args.backend=="upstream" else "")+("holdout-diagnostics" if held else "diagnostics")
            diag = ROOT/"results"/diag_section/out.name
            if not (diag/"summary.json").is_file():
                run(["scripts/diagnostics.py","--fit",fit,"--method",method,"--ratio",ratio,"--floor",args.floor,
                     "--out",diag]+(["--data",ROOT/".cache/bench","--offset",24,"--no-cases"] if held else []),
                    diag_section+"-"+out.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope",choices=["pilot24","holdout100","salience-validation","full"],required=True)
    p.add_argument("--stage",choices=["eval","diagnostics","both"],default="eval")
    p.add_argument("--runs",nargs="+")
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--batch",type=int)
    p.add_argument("--floor",type=int,default=32)
    p.add_argument("--backend",choices=["compact","upstream"],default="upstream")
    p.add_argument("--published-decoding",action="store_true",help="run the batch-one 128-token VL evaluation controls in a separate result directory")
    p.add_argument("--unweighted-cmc",choices=["plan","release"],default="plan",
                   help="CMC for gamma=0: FP64 damped plan or the released BF16 sufficient statistics and direct SVD")
    p.add_argument("--vision-cache",type=Path,default=Path(os.environ.get("MASQUANT_VISION_CACHE",
                   "D:/Work/masquant-vision-cache" if os.name=="nt" else ROOT/".cache/vision")))
    main(p.parse_args())
