"""Validate matched item hashes, recompute all reported scores and paired intervals."""
import csv
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["mmmu", "ocrbench", "vizwiz", "scienceqa", "textvqa"]
SIZES = [900, 1000, 4319, 2017, 5000]
HEADER = ["实验", "MMMU", "OCRBench", "VizWiz", "ScienceQA-IMG", "TextVQA", "五项均分", "CMC 参数"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@lru_cache(maxsize=10)
def canonical_ids(full,task):
    path=ROOT/".cache"/("bench" if full else "pilot")/(task+".jsonl")
    if not path.is_file():
        return None
    rows=(json.loads(s) for s in path.read_text(encoding="utf8").splitlines())
    return [hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True).encode()).hexdigest() for row in rows]


def read_run(path, scope):
    if not (path/"run.json").exists():
        return
    tasks = []
    for t,n in zip(TASKS,SIZES):
        score = path/(t+".score.json")
        if not score.is_file():
            return
        summary = read(score)
        rows = [json.loads(line) for line in (path/(t+".jsonl")).read_text(encoding="utf8").splitlines()]
        held=scope.endswith("confirm100")
        expected = n if scope.endswith("full") else (100 if held else 24)
        if len(rows)!=expected or summary["n"]!=expected:
            return
        values = np.asarray([r["points"] for r in rows],dtype=float)
        ids = [r["input_hash"] for r in rows]
        canonical=canonical_ids(scope.endswith("full") or held,t)
        if held and canonical is not None:
            canonical=canonical[24:124]
        if (len(set(ids))!=expected or abs(values.mean()*100-summary["accuracy_pct"])>1e-8 or
            summary["full"]!=scope.endswith("full") or (canonical is not None and ids!=canonical[:expected])):
            raise ValueError(f"invalid score file {score}")
        tasks.append((ids,values))
    return read(path/"run.json"), tasks


def boot_delta(base, other, replicates=3000, tails=(.025,.975)):
    rng=np.random.default_rng(2)
    result=np.zeros(replicates)
    nwin=nloss=ntie=0
    for (a,x),(b,y) in zip(base,other):
        if a!=b:
            raise ValueError("paired evaluation input hashes differ")
        d=y-x
        nwin+=int((d>0).sum()); nloss+=int((d<0).sum()); ntie+=int((d==0).sum())
        for start in range(0,len(result),100):
            block=result[start:start+100]
            block+=rng.choice(d,(len(block),len(d))).mean(1)*20
    return dict(ci_low=float(np.quantile(result,tails[0])),ci_high=float(np.quantile(result,tails[1])),
                higher=nwin,lower=nloss,tied=ntie)


def table(data):
    return ["| "+" | ".join(map(str,row))+" |" for row in [HEADER,["---"]*len(HEADER),*data]]


def published_mmmu_comparison(results):
    name="release-example-r0.02"
    original=results/"published-protocol-full"/name
    course=results/"upstream-full"/name
    notes=["## 发布版生成设置对 MMMU 的影响","",
           "作者的视觉语言评测封装逐题生成，统一允许 128 个新 token。遇到多图题，封装展开图像列表后取首图。课程五项基线保留全部图片，MMMU 最多生成 16 个新 token，父批大小为 8。复测使用发布式 0.02 秩组的同一份模型、平滑向量、补偿因子、分辨率和 lmms 计分器。两组均在本机使用 SDPA，作者发布的模型加载器选择 FlashAttention 2。[生成上限](https://github.com/alibaba/EfficientAI/blob/3d32ae427eec57166ea67f3018cd4568be84496f/masquant/main.py#L493-L504) · [批大小](https://github.com/alibaba/EfficientAI/blob/3d32ae427eec57166ea67f3018cd4568be84496f/masquant/models/LMMClass.py#L76-L97) · [图像装配](https://github.com/alibaba/EfficientAI/blob/3d32ae427eec57166ea67f3018cd4568be84496f/masquant/models/LMMClass.py#L207-L253)",""]
    if not (original/"mmmu.score.json").is_file():
        return notes
    if read(course/"run.json")["calibration"]!=read(original/"run.json")["calibration"]:
        raise ValueError("MMMU protocol comparison changed calibration")
    def rows(path):
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    questions=rows(ROOT/".cache/bench/mmmu.jsonl")
    previous=rows(course/"mmmu.jsonl")
    published=rows(original/"mmmu.jsonl")
    if len(questions)!=SIZES[0] or read(original/"mmmu.score.json")["n"]!=SIZES[0]:
        raise ValueError("incomplete MMMU protocol comparison")
    for q,a,b in zip(questions,previous,published,strict=True):
        first_only=dict(q,images=q["images"][:1])
        hashes=[hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest() for data in (q,first_only)]
        if hashes!=[a["input_hash"],b["input_hash"]] or a["id"]!=b["id"] or b["effective_batch"]!=1:
            raise ValueError("MMMU protocol comparison does not match source images and questions")
    multi=np.asarray([len(q["images"])>1 for q in questions])
    before=np.asarray([a["points"] for a in previous]); after=np.asarray([b["points"] for b in published])
    identical=np.asarray([a["prediction"]==b["prediction"] for a,b in zip(previous,published,strict=True)])
    notes+=["| MMMU 题目 | 题数 | 课程设置得分 | 发布版生成设置得分 | 差值（百分点） | 生成文本逐字一致 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label,mask in (("单图题",~multi),("多图题",multi),("全部",np.ones(len(multi),dtype=bool))):
        notes.append(f"| {label} | {mask.sum()} | {100*before[mask].mean():.2f} | {100*after[mask].mean():.2f} | {100*(after[mask]-before[mask]).mean():+.2f} | {identical[mask].sum()}/{mask.sum()} |")
    return notes+["","这项对照只改变评测封装。多图题同时受到图像选择、批大小和生成上限的影响。五项复刻主表继续使用事先固定的协议。",""]


def matched_precision_table(data):
    names={"fixed":"固定秩 MASQuant（课程 FP64 白化）",
           "release_example":"发布示例的校准与白化，固定秩",
           "upstream_reference":"同校准损失与图文输入，原始 QuantLinear 和发布版白化",
           "joint":"显著性加权＋动态秩"}
    rows=["## 同一压缩强度下，我们的方法和原方法差多少","",
          "每个比较都固定权重位宽、激活位宽、0.02 目标秩和 54,706,176 个补偿参数的上限。W4A8 与 W4A6 的主权重同为 4 位，两种设置测量的是激活从 8 位降到 6 位的影响。缩减补偿参数的 E7 实验另在每个秩比例内比较两种方法。两种激活位宽复用相同的 128 条校准数据、相同的 500 道留出题和相同的生成设置。表内的差值均以所在行的本机同位宽对照为起点，区间为逐题配对的 95% bootstrap 区间。","",
          "| 压缩设置 | 同位宽对照 | 对照均分 | 联合方法相对对照（分） | 加 MLP 秩下限后相对对照（分） | 修正组与对照实际批大小一致 |",
          "| --- | --- | ---: | ---: | ---: | ---: |"]
    for bits,record in data["bits"].items():
        pairs={(item["before"],item["after"]):item for item in record["comparisons"]}
        for method,label in names.items():
            if method not in record["methods"]:
                continue
            cells=[]
            for after in ("joint","protected"):
                pair=pairs.get((method,after))
                cells.append("自身" if pair is None else f"{pair['difference_pp']:+.2f} [{pair['ci_low']:+.2f}, {pair['ci_high']:+.2f}]")
            n=pairs[method,"protected"]["matching_effective_batches"]
            rows.append(f"| {bits} | {label} | {record['methods'][method]['mean_pct']:.2f} | {cells[0]} | {cells[1]} | {n}/500 |")
    component_rows=[]
    for bits,record in data["bits"].items():
        pairs={(item["before"],item["after"]):item for item in record["comparisons"]}
        for tag,caption in (("salience","只加显著性，固定秩"),("rank_only","只改动态秩，均匀权重")):
            if tag not in record["methods"]:
                continue
            cells=[]
            for baseline in ("fixed","release_example","upstream_reference"):
                pair=pairs.get((baseline,tag))
                cells.append("待核对" if pair is None else f"{pair['difference_pp']:+.2f} [{pair['component_family_ci_low']:+.2f}, {pair['component_family_ci_high']:+.2f}]")
            component_rows.append(f"| {bits} | {caption} | {record['methods'][tag]['mean_pct']:.2f} | "+" | ".join(cells)+" |")
    if component_rows:
        rows+=["","两种单项改动也按相同的压缩强度做配对比较。这组补充消融沿用预实验既定的 γ 和秩分配规则，复用此前比较固定秩、联合方法和秩保护的 500 题。对每个对照组同时检验两种改动和两种位宽，共四项比较。以下使用每项 98.75% 的配对 bootstrap 区间，按 Bonferroni 分配整体 5% 错误率，每项重采样 30,000 次。逐项 95% 区间另存入原始记录。","",
               "| 位宽 | 改动 | 本机均分 | 相对课程固定秩 | 相对发布式固定秩 | 相对原始 QuantLinear 固定秩 |","| --- | --- | ---: | ---: | ---: | ---: |",*component_rows]
    rows+=["","课程固定秩对照和改进方法都使用 FP64 白化，以隔离显著性和秩分配的影响。原始 QuantLinear 对照复用课程固定组训练出的平滑向量，随后使用发布版白化和作者推理算子。发布示例对照还采用视觉损失权重 0.5 与仅图像白化。不同基线之间的实现区别会影响绝对分数。","",
           "判断更低位宽会不会让改进更有效，先在 W4A6 内计算改进组减对照，再减去 W4A8 内同一改动的效果。两种位宽都使用相同的 500 道题，正值表示改动在 6 位激活时带来的收益更大。","",
           "| 比较 MLP 秩保护方案与哪个同位宽对照 | W4A6 内的改进减去 W4A8 内的改进（百分点） | 配对 95% 区间 |","| --- | ---: | ---: |"]
    for item in data["lower_minus_higher_precision_effect"]:
        if item["after"]=="protected":
            rows.append(f"| {names[item['before']]} | {item['difference_of_differences_pp']:+.2f} | [{item['ci_low']:+.2f}, {item['ci_high']:+.2f}] |")
    for bits in (8,6):
        q=data.get(f"w4a{bits}_source_forward_check")
        if q:
            rows+=["",f"W4A{bits} 另用原始 QuantLinear 与本机推理实现分别加载同一套发布式因子进行比较。实际批大小、生成文本和得分逐题一致的数量分别为 {q['identical_batch']}/{q['questions']}、{q['identical_text']}/{q['questions']} 和 {q['identical_score']}/{q['questions']}。"]
    return rows+["","每种方法的逐项得分、实际参数数、校准摘要、运行目录和配对结果都可核对。[同位宽比较原始记录](matched_precision.json)",""]


def independent_salience_table(results):
    protocol_file=results/"salience_validation_protocol.json"
    if not protocol_file.is_file():
        return []
    plan=read(protocol_file)
    rows=["## 固定秩显著性加权的独立图像复测","",
          f"前一批 500 题中，保持固定秩、只加显著性在两种位宽上相对同实现固定秩组都得到较高的点估计。为检验这个现象，在对改进模型生成新答案前锁定另 {plan['total_questions']:,} 道题，每个任务 400 题，沿用 γ=0.5、秩比例 0.02、种子 2 与已有的全部模型参数。","",
          f"从每个任务固定排列的第 129 题起顺序取题。排除前 128 题在五项任务中涉及的 {plan['prior_prefix_images']} 张图，也排除新题之间的重复图像，按输入 JPEG 的 SHA-256 识别。新题共使用 {plan['selected_distinct_images']:,} 张图。生成保留原始八题父批次，每项连续生成 {plan['span']} 题，统计预先选定的 400 题。[事先锁定的问题摘要与位置](salience_validation_protocol.json)",""]
    result_file=results/"salience_validation.json"
    if not result_file.is_file():
        return rows
    data=read(result_file)
    labels={"fixed":"同数值实现、无加权固定秩","source_equal":"相同校准损失与图文输入、作者白化","release_example":"发布示例的校准与白化"}
    sample=data["methods"]["W4A6"]["salience"]
    rank_note=""
    if "rank_layout_sha256" in sample:
        rank_note=f"八组配置的 {sample['projections']} 个投影逐一核对后，分配的秩全部一致，其中 {sample['projections_with_cmc']} 个投影使用补偿。"
    rows+=[f"两种位宽均将改进组与同位宽固定秩组配对。前两种基线各测 W4A8、W4A6，四项主比较采用 98.75% 的配对 bootstrap 区间，同时列出逐项 95% 区间。发布示例作为另外的校准配方单列。三类基线与改进组均实际使用 {sample['actual_cmc_parameters']:,} 个补偿参数。{rank_note}","",
           "| 激活设置 | 同位宽固定秩对照 | 对照均分 | 只加显著性均分 | 差值（百分点） | 逐项 95% 区间 | 主比较 98.75% 区间 | 实际批大小相同 |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in data["comparisons"]:
        bits=f"W4A{item['bits']}"
        baseline=item["baseline"]
        methods=data["methods"][bits]
        adjusted=f"[{item['primary_family_ci_low']:+.2f}, {item['primary_family_ci_high']:+.2f}]" if "primary_family_ci_low" in item else "补充对照"
        rows.append(f"| {bits} | {labels[baseline]} | {methods[baseline]['mean_pct']:.3f} | {methods['salience']['mean_pct']:.3f} | {item['difference_pp']:+.3f} | [{item['ci_low']:+.2f}, {item['ci_high']:+.2f}] | {adjusted} | {item['matching_effective_batches']:,}/{data['questions']:,} |")
    rows+=["","下表按任务展开。前述区间估计的是在这一份校准模型上更换评测题带来的波动。每项任务的分数和差值用于观察变化集中在哪些任务。","",
           "| 位宽 | 固定秩只加显著性 | MMMU | OCRBench | VizWiz | ScienceQA-IMG | TextVQA |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for bits,methods in data["methods"].items():
        scores=methods["salience"]["per_task_pct"]
        rows.append("| "+bits+" | 得分 | "+" | ".join(f"{scores[t]:.2f}" for t in TASKS)+" |")
        for control in ("fixed","source_equal"):
            original=methods[control]["per_task_pct"]
            rows.append("| "+bits+" | 相对"+labels[control]+" | "+" | ".join(f"{scores[t]-original[t]:+.2f}" for t in TASKS)+" |")
    interaction=data["lower_minus_higher_precision_effect"]["fixed"]
    source=data["lower_minus_higher_precision_effect"]["source_equal"]
    rows+=["",f"将 W4A6 的同位宽增益减去 W4A8 的同位宽增益，使用同数值实现固定秩作对照时得到 {interaction['difference_pp']:+.3f} 个百分点，配对 95% 区间 [{interaction['ci_low']:+.2f}, {interaction['ci_high']:+.2f}]。使用相同校准条件下的作者白化作对照时得到 {source['difference_pp']:+.3f} 个百分点，区间 [{source['ci_low']:+.2f}, {source['ci_high']:+.2f}]。作者白化组的实现另用原始 QuantLinear 在前一批 500 题上核对生成文本、得分与批大小。[逐项比较与算子一致性记录](salience_validation.json)",""]
    alignment=data.get("batch_alignment")
    if alignment and alignment["parents"]:
        datasets="、".join(dict.fromkeys(r["task"].upper() for r in alignment["parents"]))
        rows+=[f"逐题核对实际推理批大小时，{datasets} 共 {alignment['questions_with_initial_mismatch']} 道题出现差异。按原始题序重新生成涉及的批次后，八组配置在全部 {alignment['all_eight_models_matched']:,} 道题上逐题匹配。上表采用匹配后的预测，原始全量预测与复测原文均保留。[复测原文](salience-batch-replays/)",""]
    if (results/"figures/upstream/salience-matched-precision.pdf").is_file():
        rows+=["图中每个点代表同位宽下显著性加权组与对照组的均分差。横线给出配对区间，竖直零线表示两组得分相同。[高清 PNG](figures/upstream/salience-matched-precision.png) · [矢量 PDF](figures/upstream/salience-matched-precision.pdf)",""]
    return rows


def main():
    res=ROOT/"results"
    report=["# SaRA-MASQuant 实验记录","",
            "本表从逐题预测重新计算。五项均分为五个任务得分的算术平均，TextVQA 和 VizWiz 使用 VQA 软评分。",""]
    all_stats=[]
    for scope,label in (("upstream-full","上游算子校准 · 五个完整评测集"),
                        ("full","首轮分模态行计算 · 五个完整评测集"),
                        ("upstream-confirm100","同预算修正的独立复测 · 每个任务另取 100 题"),
                        ("upstream-pilot24","上游算子校准 · 每个任务 24 题"),
                        ("pilot24","首轮分模态行计算 · 每个任务 24 题")):
        folder=res/scope
        if not folder.is_dir():
            continue
        runs={}
        for path in sorted(folder.iterdir()):
            if path.is_dir() and (r:=read_run(path,scope)):
                runs[path.name]=r
        report.extend(["## "+label,""])
        if scope.endswith("full"):
            partial=[]
            for p in sorted(folder.iterdir()):
                if not p.is_dir() or p.name in runs:
                    continue
                for t in TASKS:
                    path=p/(t+".score.json")
                    if path.exists() and (s:=read(path))["full"]:
                        partial.append(f"| {p.name} | {t} | {s['n']:,} | {s['accuracy_pct']:.2f} |")
            if partial:
                report.extend(["以下任务已完成整个评测划分，同一配置的五项均分将在全部任务结束后计算。","",
                               "| 配置 | 已完成任务 | 题数 | 得分 |","| --- | --- | --- | --- |",*partial,""])
        if scope.startswith("upstream-"):
            dense = read_run(res/scope.removeprefix("upstream-")/"E0",scope)
            if dense:
                runs={"E0":dense,**runs}
        if not runs:
            report.extend(["本栏仅在同一配置的五个任务全部完成后列出均分。",""])
            continue
        values=[]
        intervals=[]
        for name,(settings,entries) in runs.items():
            scores=[float(x.mean()*100) for _,x in entries]
            avg=float(np.mean(scores))
            params=(settings["calibration"] or {}).get("used",0)
            values.append([name,*[f"{v:.2f}" for v in scores+[avg]],f"{params:,}"])
            record=dict(scope=scope,run=name,**dict(zip(TASKS,scores)),avg_pct=avg,lowrank_params=params)
            bits=settings["bits"]
            baseline=f"E2-w4a{bits}" + ("-floor1" if name.endswith("-floor1") else "")
            if name=="E6-w4a6":
                baseline="E5-w4a6"
            if name.startswith("E8-"):
                baseline="E4-w4a8"
            if name=="cap-check-w4a8":
                baseline="E5-w4a8"
            if name.startswith("protected-mlp-"):
                baseline=f"E5-w4a{bits}"
            if name=="G1-w4a8-release-cmc":
                baseline="release-cmc-same-input"
            if name=="release-example-reference-r0.02":
                baseline="release-example-r0.02"
            if name!=baseline and baseline in runs and name.startswith(("E3-","E4-","E5-","E6-","E8-","G1-","cap-check-","release-","protected-")):
                base=runs[baseline][1]
                d=avg-float(np.mean([x.mean()*100 for _,x in base]))
                pair=boot_delta(base,entries)
                record.update(delta_pp=d,**pair)
                intervals.append(f"| {name} 对 {baseline} | {d:+.2f} | [{pair['ci_low']:+.2f}, {pair['ci_high']:+.2f}] | {pair['higher']} / {pair['lower']} / {pair['tied']} |")
                fixed_name=f"E2-w4a{bits}"
                if name.startswith("protected-mlp-") and fixed_name in runs:
                    fixed=runs[fixed_name][1]
                    diff=avg-float(np.mean([x.mean()*100 for _,x in fixed]))
                    fixed_ci=boot_delta(fixed,entries)
                    record.update(delta_vs_fixed=diff,ci_low_vs_fixed=fixed_ci["ci_low"],ci_high_vs_fixed=fixed_ci["ci_high"])
                    intervals.append(f"| {name} 对 {fixed_name} | {diff:+.2f} | [{fixed_ci['ci_low']:+.2f}, {fixed_ci['ci_high']:+.2f}] | {fixed_ci['higher']} / {fixed_ci['lower']} / {fixed_ci['tied']} |")
            all_stats.append(record)
        report.extend(table(values)+[""])
        if scope.endswith("confirm100"):
            report+=["按固定排列从每个任务取第 25 至 124 题，共 500 题。挑选需要保护的投影时只用前 24 题的消融与其中 12 张图的逐层诊断。这 500 题与诊断题零重叠。三种模型复用全量评测的批大小、视觉编码、生成上限和计分器。最后一个批次保留完整上下文，只统计规定的 100 题。早期统一 128 token 的固定组性能试跑另存，未计入本表。",""]
            for fixed_name in ("E2-w4a8","E2-w4a6"):
                full_dir=res/"upstream-full"/fixed_name
                if fixed_name not in runs or not all((full_dir/(t+".score.json")).is_file() for t in TASKS):
                    continue
                exact=equal=same_batch=total=0
                for t in TASKS:
                    all_rows=[json.loads(l) for l in (full_dir/(t+".jsonl")).read_text(encoding="utf8").splitlines()]
                    sample=[json.loads(l) for l in (folder/fixed_name/(t+".jsonl")).read_text(encoding="utf8").splitlines()]
                    for a,b in zip(all_rows[24:124],sample,strict=True):
                        if a["input_hash"]!=b["input_hash"]:
                            raise ValueError("confirmation input differs from full baseline")
                        same_batch+=a["effective_batch"]==b["effective_batch"]
                        exact+=a["prediction"]==b["prediction"]
                        equal+=a["points"]==b["points"]
                        total+=1
                report+=[f"独立重跑 {fixed_name}，将这 {total} 题与同组全量运行逐题复核。实际批大小相同 {same_batch}/{total}，生成文本逐字一致 {exact}/{total}，得分一致 {equal}/{total}。",""]
            task_effects=[]
            for bits in (6,8):
                names=[f"E2-w4a{bits}",f"E5-w4a{bits}",f"protected-mlp-w4a{bits}"]
                if not all(name in runs for name in names):
                    continue
                fixed,joint,guard=(runs[name][1] for name in names)
                for label,baseline,proposal,changed in zip(HEADER[1:6],fixed,joint,guard,strict=True):
                    comparisons=[]
                    for ids,points in (baseline,proposal):
                        if ids!=changed[0]:
                            raise ValueError("per-task rank-floor comparison changed questions")
                        delta=100*(changed[1]-points)
                        rng=np.random.default_rng(2)
                        draws=np.concatenate([rng.choice(delta,(1000,len(delta))).mean(1) for _ in range(30)])
                        low,high=np.quantile(draws,[.005,.995])
                        comparisons.append(f"{delta.mean():+.2f} [{low:+.2f}, {high:+.2f}]")
                    task_effects.append(f"| W4A{bits} | {label} | {comparisons[0]} | {comparisons[1]} |")
            if task_effects:
                report+=["**保护两个 MLP 投影后，哪些任务的得分改善**","",
                         "每项来自同样的 100 道题，数值为改动后的分数差（百分点）。每种位宽、每个对照组同时查看五项任务，表中给出各任务的 99% 配对 bootstrap 区间，采用 Bonferroni 分配 5% 的整体错误率。每项重采样 30,000 次，种子为 2。上面的五项均分仍使用预定的 95% 区间。","",
                         "| 激活位宽 | 任务 | 相对固定秩 MASQuant，差值 [99% 区间] | 相对原计划联合方案，差值 [99% 区间] |","| --- | --- | ---: | ---: |",*task_effects,""]
            image_receipt=res/"holdout_image_audit.json"
            if image_receipt.is_file():
                audit=read(image_receipt)
                shared=len(audit["distinct_shared_images"])
                reused=sum(item["reason"]=="earlier_heldout" for item in audit["removed"])
                count=sum(audit["retained_per_task"].values())
                report+=[f"按图像文件摘要再核对一次，选层的 12 张 TextVQA 图出现在这 500 题中的数量为 {len(audit['selector_images_shared'])}。全部 120 道预实验题与留出题之间有 {shared} 张同图，属于 OCRBench 的不同问题。留出题内部还有 {reused} 道重复用图的 OCR 题。事后仅按图像摘要剔除重复用图，保留 {count} 题，仍对五个任务等权计算。主表沿用预先确定的 500 题。[逐题核查与复算](holdout_image_audit.json)","",
                         f"| {count} 题图像去重复算 | 五项均分差（百分点） | 配对 95% 区间 |","| --- | ---: | ---: |"]
                for record in audit["comparisons"]:
                    if record["after"].startswith("protected-mlp"):
                        report.append(f"| {record['after']} 对 {record['before']} | {record['delta_pp']:+.2f} | [{record['ci_low']:+.2f}, {record['ci_high']:+.2f}] |")
                report+=[""]
        if intervals:
            report.extend(["按任务独立重采样并保持每道题配对，固定种子 2，共 3,000 次 bootstrap。区间仅反映本次评测样本的抽样变异。","",
                           "| 比较 | 五项均分差（百分点） | 配对 95% 区间 | 逐题分数升 / 降 / 平 |",
                           "| --- | --- | --- | --- |",*intervals,""])
        if scope=="upstream-full" and "E0" in runs:
            contrasts=[("FP16", "E0", "统一平滑 W4A8", "E1-w4a8", 57.4-70.1),
                       ("FP16", "E0", "固定秩 W4A8", "E2-w4a8", 64.7-70.1),
                       ("FP16", "E0", "固定秩 W4A6", "E2-w4a6", 59.9-70.1),
                       ("统一平滑 W4A8", "E1-w4a8", "固定秩 W4A8", "E2-w4a8", 64.7-57.4)]
            rows=[]
            for initial,before,final,after,paper_delta in contrasts:
                if before in runs and after in runs:
                    left,right=runs[before][1],runs[after][1]
                    delta=100*np.mean([(b-a).mean() for (_,a),(_,b) in zip(left,right,strict=True)])
                    interval=boot_delta(left,right)
                    rows.append(f"| {initial} → {final} | {delta:+.2f} | [{interval['ci_low']:+.2f}, {interval['ci_high']:+.2f}] | {paper_delta:+.1f} |")
            if rows:
                report+=["**相同题目上的量化损失和方法增益**","",
                         "两个本机配置使用相同的 13,236 道题，先逐题相减，再对五个任务等权求平均。本表固定秩组沿用课程的 0.02 秩和 FP64 白化。论文列由表 1 的均分相减。","",
                         "| 从哪个配置切换到哪个配置 | 本机均分变化（百分点） | 本机配对 95% 区间 | 论文均分变化（百分点） |",
                         "| --- | ---: | ---: | ---: |",*rows,""]
            if "E2-w4a8" in runs:
                fp16=runs["E0"][1]
                quantized=runs["E2-w4a8"][1]
                impact={task:100*(q-f).mean() for task,(_,f),(_,q) in zip(TASKS,fp16,quantized,strict=True)}
                report+=[f"从 FP16 到固定秩 W4A8，TextVQA 在本机变化 {impact['textvqa']:+.2f} 分，论文为 −8.7 分（77.9→69.2）。MMMU 在本机变化 {impact['mmmu']:+.2f} 分，论文为 +4.5 分（42.2→46.7）。VizWiz 在本机变化 {impact['vizwiz']:+.2f} 分，论文为 −6.4 分（69.1→62.7）。",""]
        if "E2-w4a8" in runs and "E5-w4a8" in runs:
            pairs=list(zip(runs["E2-w4a8"][1],runs["E5-w4a8"][1]))
            changes=[float((v[1]-u[1]).mean()*100) for u,v in pairs]
            report.extend(["W4A8 联合方案相对固定秩基线的逐任务差值（百分点）为 "
                           +"，".join(f"{k} {d:+.2f}" for k,d in zip(HEADER[1:6],changes))+"。",""])
        for bits in (8,6):
            cells=[f"E{i}-w4a{bits}" for i in (2,3,4,5)]
            if not all(name in runs for name in cells):
                continue
            effects=[]
            for before,after in ((cells[0],cells[1]),(cells[2],cells[3])):
                effect=[]
                for (ids,base),(other,changed) in zip(runs[before][1],runs[after][1],strict=True):
                    if ids!=other:
                        raise ValueError("factorial cells must use identical questions")
                    effect.append((ids,changed-base))
                effects.append(effect)
            means=[100*np.mean([v.mean() for _,v in e]) for e in effects]
            ci=boot_delta(*effects)
            report+=[f"W4A{bits} 的四格消融可以比较显著性加权与秩分配的交互。在固定秩下，加权的效果为 {means[0]:+.2f} 个百分点（E3−E2），在动态秩下为 {means[1]:+.2f} 个百分点（E5−E4）。两项差值之差为 {means[1]-means[0]:+.2f} 个百分点，逐题配对 95% 区间 [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]。",""]
        if "G1-w4a8" in runs and "E2-w4a8" in runs:
            deltas=[100*float((ref[1]-port[1]).mean()) for ref,port in zip(runs["G1-w4a8"][1],runs["E2-w4a8"][1])]
            exact=0
            total=0
            for t in TASKS:
                def answers(name):
                    return [json.loads(line)["prediction"] for line in (folder/name/(t+".jsonl")).read_text(encoding="utf8").splitlines()]
                left,right=answers("G1-w4a8"),answers("E2-w4a8")
                exact+=sum(a==b for a,b in zip(left,right,strict=True))
                total+=len(left)
            report.extend([f"使用相同平滑参数与固定秩因子，逐线性层调用上游推理实现进行配对校验。相较合并主分支的实现，五项平均差 {np.mean(deltas):+.2f} 个百分点，单任务绝对差的最大值 {max(abs(d) for d in deltas):.2f} 个百分点。生成文本逐字相同 {exact}/{total} 题。",""])
        if "release-cmc-same-input" in runs and "E2-w4a8" in runs:
            changes=[100*(public[1]-planned[1]).mean() for planned,public in zip(runs["E2-w4a8"][1],runs["release-cmc-same-input"][1])]
            report.extend([f"保持平滑向量、输入和预算相同，改用发布版白化算术后，五项均分变化 {np.mean(changes):+.2f} 个百分点。各任务绝对差最大 {max(abs(d) for d in changes):.2f} 个百分点。G1 的指标阈值为 0.10 个百分点，矩阵数值等价性另见下方逐投影核验。",""])
        if "release-example-r0.02" in runs and "release-example-r0.2" in runs:
            small,large=(runs["release-example-r"+size] for size in ("0.02","0.2"))
            small_budget,large_budget=(x[0]["calibration"]["used"] for x in (small,large))
            difference=100*np.mean([(hi[1]-lo[1]).mean() for lo,hi in zip(small[1],large[1],strict=True)])
            ci=boot_delta(small[1],large[1])
            same_batch=total=0
            for task in TASKS:
                with (folder/"release-example-r0.02"/(task+".jsonl")).open(encoding="utf8") as lower, (folder/"release-example-r0.2"/(task+".jsonl")).open(encoding="utf8") as upper:
                    for a,b in zip(lower,upper,strict=True):
                        same_batch+=json.loads(a)["effective_batch"]==json.loads(b)["effective_batch"]
                        total+=1
            report+=[f"同一份发布式校准只把秩比例从 0.02 调到 0.2，实际补偿参数从 {small_budget:,} 增至 {large_budget:,}，为原来的 {large_budget/small_budget:.2f} 倍。五项均分变化 {difference:+.2f} 个百分点，配对 95% 区间 [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]。逐题核对，两种配置的实际生成批大小相同 {same_batch:,}/{total:,} 题。课程 G0 使用 0.02 的结果。",""]
        for original,course,setup in (("G1-w4a8-release-cmc","release-cmc-same-input","等模态损失与图文白化输入"),
                                     ("release-example-reference-r0.02","release-example-r0.02","发布示例损失与仅图像白化输入")):
            if original not in runs or course not in runs:
                continue
            delta=[100*(x[1]-y[1]).mean() for x,y in zip(runs[original][1],runs[course][1])]
            exact=total=0
            for t in TASKS:
                def texts(n):
                    return [json.loads(line)["prediction"] for line in (folder/n/(t+".jsonl")).read_text(encoding="utf8").splitlines()]
                u,v=texts(original),texts(course)
                total+=len(u)
                exact+=sum(a==b for a,b in zip(u,v,strict=True))
            report+=[f"在{setup}的对照中，γ=0 直接使用发布版无权重白化路径。用同一批发布算术生成的因子，比较课程推理和原始 QuantLinear，逐字相同 {exact}/{total} 题，五项平均差 {np.mean(delta):+.2f} 个百分点，单任务最大绝对差 {max(abs(d) for d in delta):.2f} 个百分点。",""]
        if "E4-w4a8" in runs and any(n.startswith("E8-") for n in runs):
            report.extend(["W4A8 显著性系数扫描使用动态秩，目标比例固定为 0.02。端点 γ=0 和默认 γ=0.5 分别复用 E4 和 E5 的同一配置。","",
                           "| γ | 五项均分 | TextVQA | VizWiz | OCRBench | 12 张诊断图视觉 SQNR（dB） | 相对 γ=0（百分点） | 配对 95% 区间 |","| --- | --- | --- | --- | --- | ---: | ---: | ---: |"])
            unweighted=runs["E4-w4a8"][1]
            zero_score=100*np.mean([v.mean() for _,v in unweighted])
            for g,n in [(0.,"E4-w4a8"),(.3,"E8-g0.3"),(.5,"E5-w4a8"),(.7,"E8-g0.7"),(.9,"E8-g0.9")]:
                if n in runs:
                    y=next(r for r in all_stats if r["run"]==n and r["scope"]==scope)
                    ci=boot_delta(unweighted,runs[n][1])
                    diagnostics=res/("upstream-diagnostics" if scope.startswith("upstream") else "diagnostics")/n/"summary.json"
                    sqnr=f"{read(diagnostics)['mean_layer_db']:.2f}" if diagnostics.is_file() else "待测"
                    report.append(f"| {g:.1f} | {y['avg_pct']:.2f} | {y['textvqa']:.2f} | {y['vizwiz']:.2f} | {y['ocrbench']:.2f} | {sqnr} | {y['avg_pct']-zero_score:+.2f} | [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}] |")
            report+=[""]
        if any(n.startswith("E7-") for n in runs):
            report+=["W4A6 每个秩预算下分别比较固定秩和带显著性的动态秩。区间按同一题配对重采样。","",
                     "| 目标秩比例 | 固定 / 动态参数 | 固定 / 动态均分 | 动态相对固定（百分点） | 配对 95% 区间 |",
                     "| ---: | ---: | ---: | ---: | ---: |"]
            for ratio in (.01,.02,.05,.08):
                lhs="E2-w4a6" if ratio==.02 else f"E7-fixed-r{ratio}"
                rhs="E5-w4a6" if ratio==.02 else f"E7-dynamic-r{ratio}"
                if lhs not in runs or rhs not in runs:
                    continue
                left,r0=runs[lhs]; right,r1=runs[rhs]
                v0,v1=[100*np.mean([v.mean() for _,v in side]) for side in (r0,r1)]
                ci=boot_delta(r0,r1)
                report.append(f"| {ratio:.2f} | {left['calibration']['used']:,} / {right['calibration']['used']:,} | {v0:.2f} / {v1:.2f} | {v1-v0:+.2f} | [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}] |")
            report+=[""]
        if scope.endswith("full") and "E2-w4a8" in runs:
            a=next(r["avg_pct"] for r in all_stats if r["scope"]==scope and r["run"]=="E2-w4a8")
            report.extend([f"G0 以论文表 1 的 64.7 为目标，容许范围 63.2 至 66.2。本次五项均分 {a:.2f}，差值 {a-64.7:+.2f} 个百分点，{'通过' if 63.2<=a<=66.2 else '未通过'}。",""])
        if scope.endswith("full") and "release-example-r0.02" in runs:
            avg=float(np.mean([a.mean() for _,a in runs["release-example-r0.02"][1]])*100)
            report+=[f"按发布示例的训练损失、视觉白化输入和分解算术，在课程指定 0.02 秩预算上的五项均分为 {avg:.2f}，相对论文 {avg-64.7:+.2f} 个百分点，G0 {'通过' if 63.2<=avg<=66.2 else '未通过'}。",""]
    for scope in ("full","pilot24"):
        compact=read_run(res/scope/"E2-w4a8",scope)
        native=read_run(res/("upstream-"+scope)/"E2-w4a8",scope)
        if compact and native:
            changes=[100*float((b[1]-a[1]).mean()) for a,b in zip(compact[1],native[1])]
            interval=boot_delta(compact[1],native[1])
            sample="13,236 题" if scope=="full" else "120 题预实验"
            report+=[f"## 固定秩 W4A8 更换训练与推理算子的影响 · {sample}","",
                     f"保持图像、题目、种子、量化位数、参数预算和白化方法相同。上游训练前向与修正的推理算子相较首轮计算，五项均分变化 {np.mean(changes):+.2f} 个百分点，配对 95% 区间 [{interval['ci_low']:+.2f}, {interval['ci_high']:+.2f}]。",
                     "","，".join(f"{name} {difference:+.2f}" for name,difference in zip(HEADER[1:6],changes))+"。",""]
    display=[]
    for prefix,label in (("upstream-","上游算子"),("","首轮算子")):
        full=read_run(res/(prefix+"full")/"E2-w4a8",prefix+"full")
        pilot=read_run(res/(prefix+"pilot24")/"E2-w4a8",prefix+"pilot24")
        if not full or not pilot:
            continue
        same,early,original,population=[],[],[],[]
        for t,(full_ids,full_points),(pilot_ids,pilot_points) in zip(TASKS,full[1],pilot[1],strict=True):
            lookup=dict(zip(full_ids,full_points,strict=True))
            same.append(100*np.mean([lookup[h] for h in pilot_ids]))
            original.append(100*pilot_points.mean())
            population.append(100*full_points.mean())
            path=res/(prefix+"full")/"E2-w4a8"/(t+".jsonl")
            indices=[json.loads(line)["index"] for line in path.read_text(encoding="utf8").splitlines()]
            if sorted(indices)!=list(range(len(full_ids))):
                raise ValueError(f"unexpected source indices at {path}")
            early.append(100*full_points[np.asarray(indices)<math.ceil(.1*len(full_ids))].mean())
        display.append(f"| {label} | {np.mean(original):.2f} | {np.mean(same):.2f} | {np.mean(early):.2f} | {np.mean(population):.2f} |")
    if display:
        report+=["## 同一模型对评测样本和生成设置的敏感性","",
                 "对固定秩 W4A8，把 120 道预实验题按原始输入摘要逐题匹配回全量运行。第二、第三列使用完全相同的题目，可观察批大小、生成上限等设置合在一起造成的影响。第四列按数据源原始顺序取每项前 10%（向上取整，共 1,324 题），第五列使用全部 13,236 题。后三列使用同一份全量生成文本。","",
                 "| 实现 | 120 题预实验 | 相同 120 题、全量设置 | 数据源前 10%、全量设置 | 全集 |","| --- | ---: | ---: | ---: | ---: |",*display,"",
                 "作者的训练示例对 TextVQA 和 ScienceQA 设置了 10% 的抽样上限。此处把相同规则应用到五个任务以测量子集变化。检查原始数据顺序，MMMU 前 90 题只含会计、农业、建筑与工程三门学科，全量共 30 门。OCRBench 前 100 题由规则与不规则文字识别各 50 题组成，全量共十类。表 1 的逐题清单未公开，G0 始终按完整五项计算。[上游 W4A8 训练示例](https://github.com/alibaba/EfficientAI/blob/3d32ae427eec57166ea67f3018cd4568be84496f/masquant/examples/qwen2_5_vl/2_train_and_eval_w4a8.sh)",""]
    source=ROOT/".cache/bench/ocrbench.jsonl"
    if source.is_file():
        categories=[json.loads(l)["meta"]["question_type"] for l in source.read_text(encoding="utf8").splitlines()]
        groups=np.asarray(categories)
        ocr={}
        for scope,name in (("full","E0"),("upstream-full","E1-w4a8"),("upstream-full","E2-w4a8"),("upstream-full","E5-w4a8")):
            folder=res/scope/name
            if (folder/"ocrbench.score.json").is_file() and read(folder/"ocrbench.score.json")["full"]:
                rows=[json.loads(line) for line in (folder/"ocrbench.jsonl").read_text(encoding="utf8").splitlines()]
                if [r["input_hash"] for r in rows]!=canonical_ids(True,"ocrbench"):
                    raise ValueError(f"OCRBench input mismatch at {folder}")
                ocr[name]=np.asarray([r["points"] for r in rows])
        if ocr:
            report+=["## OCRBench 的十种题型","","按数据集自带标签汇总全部 1,000 道题，分数为该类正确题数除以该类题数（%）。","",
                     "| 题型 | 题数 | "+" | ".join(ocr)+" |","| --- | ---: | "+" | ".join(["---:"]*len(ocr))+" |"]
            for category in sorted(set(categories)):
                mask=groups==category
                report.append(f"| {category} | {mask.sum()} | "+" | ".join(f"{100*p[mask].mean():.1f}" for p in ocr.values())+" |")
            report+=[""]
    for prefix,bits in ((p,b) for p in ("upstream-","") for b in (8,6)):
        dirs=[res/(prefix+"diagnostics")/f"E{x}-w4a{bits}"/"summary.json" for x in (2,5)]
        if all(p.exists() for p in dirs):
            a,b=map(read,dirs)
            sample_db=[np.load(p.parent/"signal-noise.npz")["visual_token_db"].mean(1) for p in dirs]
            declined=int(np.sum(sample_db[1]<sample_db[0]))
            backend_label="上游算子校准" if prefix else "首轮分模态行计算"
            report.extend([f"## {backend_label} · W4A{bits} 逐层误差","",
                f"同一批 {a['n']} 张留出的 TextVQA 图像上，对每个视觉 token 先计算 SQNR，再依次对图像和 36 个解码块取均值。固定秩为 {a['mean_layer_db']:.3f} dB，联合方案为 {b['mean_layer_db']:.3f} dB，差值 {b['mean_layer_db']-a['mean_layer_db']:+.3f} dB。逐张比较，{declined}/{a['n']} 张的跨层平均视觉 SQNR 下降。","",
                "| TextVQA 题号 | 第 18 层固定秩 patch RMSE | 联合方案 patch RMSE | 最高显著性四分位固定秩 RMSE | 对应联合方案 RMSE |",
                "| --- | --- | --- | --- | --- |"])
            for x,y in zip(a["cases"],b["cases"]):
                assert x["id"]==y["id"]
                report.append(f"| {x['id']} | {x['mean_rmse']:.3f} | {y['mean_rmse']:.3f} | {x['salient_quartile_rmse']:.3f} | {y['salient_quartile_rmse']:.3f} |")
            report+=[""]
            raw=[res/(prefix+"pilot24")/f"E{k}-w4a{bits}/textvqa.jsonl" for k in (2,5)]
            if all(p.is_file() for p in raw):
                items=[{r["id"]:r for r in map(json.loads,p.read_text(encoding="utf8").splitlines())} for p in raw]
                report+=["| 同一图像的问题 | 固定秩回答（软分） | 联合方案回答（软分） |","| --- | --- | --- |"]
                for c in a["cases"]:
                    x,y=(m[c["id"]] for m in items)
                    question=c["prompt"].splitlines()[0]
                    report.append(f"| {c['id']} · {question} | {x['prediction']}（{x['points']:.1f}） | {y['prediction']}（{y['points']:.1f}） |")
                report+=[""]
    diag=res/"upstream-diagnostics"
    names=["E2-w4a8","E3-w4a8","E4-w4a8","E5-w4a8","protected-mlp-w4a8"]
    if all((diag/n/"summary.json").is_file() for n in names[:4]):
        report+=["## 第二个解码块的 MLP 秩下限","","在最初 12 张 TextVQA 诊断图上，只加显著性、只改秩和联合改变的结果如下。块编号从 0 开始。","",
                 "| W4A8 配置 | 第 0 块视觉 SQNR | 第 1 块视觉 SQNR | 36 块视觉 SQNR 均值 |","| --- | ---: | ---: | ---: |"]
        for n in names:
            f=diag/n/"summary.json"
            if f.is_file():
                d=read(f)
                report.append(f"| {n} | {d['layer_db'][0]:.2f} dB | {d['layer_db'][1]:.2f} dB | {d['mean_layer_db']:.2f} dB |")
        report+=["","全局分配使第 1 块 gate 和 up 的秩从固定组的各 40 降到联合组的各 4。依据这次诊断增加一个同预算对照，先给这两个投影各保留 40 秩，剩余预算仍按相同的边际能量分配。沿用联合组的平滑向量、白化因子、其余投影上限与总预算。500 题复测另取与选层诊断无重叠的题目。",""]
        protocol=res/"protected_mlp_protocol.json"
        if protocol.is_file():
            p=read(protocol)
            report+=[f"原联合组使用 {p['original_dynamic_params']:,} 个补偿参数，保留秩下限后使用 {p['protected_dynamic_params']:,} 个，总预算 {p['common_budget']:,}。调整后校准目标中保留的归一化能量相对变化 {p['relative_proxy_change_pct']:+.4f}%。",""]
    held=res/"upstream-holdout-diagnostics"
    for bits in (8,6):
        compare=[f"E2-w4a{bits}",f"E5-w4a{bits}",f"protected-mlp-w4a{bits}"]
        if not all((held/n/"summary.json").is_file() for n in compare):
            continue
        info=[read(held/n/"summary.json") for n in compare]
        initial=read(diag/"E5-w4a8"/"summary.json")
        if len(set(info[0]["ids"]))!=12 or set(initial["ids"])&set(info[0]["ids"]) or any(x["ids"]!=info[0]["ids"] for x in info[1:]):
            raise ValueError("independent SQNR sample does not match the protocol")
        report+=[f"## W4A{bits} 在另外 12 张 TextVQA 图上的重构误差","","使用 500 题复测中预先指定的前 12 张 TextVQA 图，与选层所用图像无重叠。","",
                 "| 配置 | 第 1 块视觉 SQNR | 36 块视觉 SQNR 均值 |","| --- | ---: | ---: |"]
        for n,x in zip(compare,info):
            report.append(f"| {n} | {x['layer_db'][1]:.2f} dB | {x['mean_layer_db']:.2f} dB |")
        old=np.load(held/compare[1]/"signal-noise.npz")["visual_token_db"]
        new=np.load(held/compare[2]/"signal-noise.npz")["visual_token_db"]
        report+=["",f"改用 MLP 秩下限后，第 1 块 SQNR 在 {int((new[:,1]>old[:,1]).sum())}/12 张图上提高，36 块均值在 {int((new.mean(1)>old.mean(1)).sum())}/12 张图上提高。",""]
        if bits==6:
            report+=["W4A6 沿用了在 W4A8 诊断图上选定的两个投影和各 40 秩的下限。两种位宽复用同一组 500 道题和同一组 12 张诊断图，可直接比较该规则在两种激活位宽下的表现。[迁移复测协议](protected_mlp_w4a6_protocol.json)",""]
    budget_file=res/"rank_budgets.csv"
    if budget_file.exists():
        with budget_file.open(encoding="utf8") as f:
            all_budgets=list(csv.DictReader(f))
        budgets=[r for r in all_budgets if r["fit"]=="w4a8-g0" and r["ratio"]=="0.02"]
        timings=[r for r in all_budgets if r["fit"]=="upstream-w4a6-g05" and r["floor"]=="32" and r["method"]=="dynamic" and r.get("allocate_ranks_ms")]
        if timings:
            report+=["## 候选缓存与秩分配耗时","",
                     f"在本机 CPU 上读取 W4A6、γ=0.5 的 36 个层文件并提取奇异值与能量，单次经过 {float(timings[0]['read_layer_caches_s']):.2f} 秒。复用内存数据，在 216 个可补偿投影之间分配秩的耗时如下。导出时补入 36 个固定为零的 down 投影。操作系统文件缓存可能影响读取时间。模型挂载与下游生成分别执行。","",
                     "| 目标秩比例 | 离线分配（ms） | 实际 CMC 参数 |","| ---: | ---: | ---: |"]
            for item in timings:
                report.append(f"| {float(item['ratio']):.2f} | {float(item['allocate_ranks_ms']):.1f} | {int(item['used']):,} |")
            report+=[""]
        if len(budgets)>=4:
            report.extend(["## 秩下限改变了实验的含义","",
                "Qwen 的 K、V 投影输出维度为 256。目标比例 0.02 对应固定秩 5，开源代码的最小秩规则会把它抬到 32。按计划的动态上限和四秩步长，这两类投影的最大动态秩为 20。因此开源固定秩配置超出了动态分配器对 K、V 设置的可行范围。","",
                "下表取同一份 128 条校准数据和同一套 γ=0 奇异值谱。dynamic-cover-fixed 让每种投影的上限至少覆盖它的固定秩，继续按相同成本与收益规则分配。最后一列是每个模块保留的奇异值平方和除以该模块浮点输出能量，再对 216 个模块取均值。它衡量校准时实际保留的残差能量。","",
                "| 固定正秩下限 | 配置 | 实际 CMC 参数 | 平均保留能量 / 输出能量 |","| --- | --- | --- | --- |"])
            for r in budgets:
                report.append(f"| {r['floor']} | {r['method']} | {int(r['used']):,} | {100*float(r['mean_captured_normalized_energy']):.3f}% |")
            report+=[""]
            check=next((r for r in all_stats if r["scope"]=="pilot24" and r["run"]=="cap-check-w4a8"),None)
            old=res/"diagnostics/E5-w4a8/summary.json"
            new=res/"diagnostics/cap-check-w4a8/summary.json"
            if check and old.is_file() and new.is_file():
                before,after=read(old),read(new)
                report.extend([f"在首轮 γ=0.5 的独立对照中，只放宽 K、V 的秩上限后，12 张留出图像的平均视觉 SQNR 从 {before['mean_layer_db']:.3f} 变为 {after['mean_layer_db']:.3f} dB。同一套 120 题的五项均分变化 {check['delta_pp']:+.2f} 个百分点，配对 95% 区间 [{check['ci_low']:+.2f}, {check['ci_high']:+.2f}]。",""])
    native=res/"native_calibration_block0.json"
    certificates=sorted((res/"ranks").glob("*/optimality.json"))
    if certificates:
        report+=["## 动态分配离最优预算分配有多远","",
                 "Qwen2.5-VL-3B 的四秩块只有三种参数成本。同一成本组取收益最大的前 k 块即可。枚举其中两组的块数，第三组取剩余预算允许的最高收益前缀，就能求得该候选范围内的精确最优值。本表固定目标比例 0.02、开源正秩下限 32 和计划的局部上限。","",
                 "| 校准配置 | 贪心平均保留能量 | 精确最优值 | 相对最优值差距 | 两种解的秩不同的投影数 |",
                 "| --- | --- | --- | --- | --- |"]
        for path in certificates:
            result=read(path)
            case=next(c for c in result["cases"] if c["floor"]==32 and not c["cover_fixed"])
            report.append(f"| {result['fit']} | {case['greedy_mean_energy']:.8f} | {case['optimal_mean_energy']:.8f} | {100*case['greedy_relative_gap']:.6f}% | {case['changed_modules']} |")
        report+=["","这个最优值衡量校准谱在预算内能保留的归一化残差能量。下游准确率通过上面的逐题评测测量。",""]
    if native.is_file():
        audit=read(native)
        max_scale=max(v for pair in audit["scale_relative_l2"].values() for v in pair.values())
        report.extend(["## 上游训练路径核验","",
                       f"对第 0 层用上游 QuantLinear 训练前向独立重做完整的 128 样本 × 2 轮拟合。与首轮分模态行计算相比，六个投影两套平滑尺度的最大相对 L2 差为 {100*max_scale:.3f}%。在相同尺度和输入协方差下，K 投影的秩 32 补偿与直接 SVD 的白化输出相对误差为 {100*audit['key_projection_whitened_rank32_relative_error_against_direct_svd']:.3f}%。",""])
        if "corrected_checkpoint" in audit:
            check=audit["corrected_checkpoint"]
            report.extend([f"改用上游训练算子后，将第 0 层保存的平滑向量与独立拟合结果逐元素校验。SHA-256 相同 {check['matching_vectors']}/{check['vectors']} 个，最大相对 L2 差 {check['max_relative_l2']:.4g}。",""])
        if "release_cmc_same_inputs" in audit:
            cmc=audit["release_cmc_same_inputs"]
            report.extend([f"在同一批输入与修正后的同一份尺度上，单独复算发布版的 BF16 协方差累计、BF16 残差相减和直接 SVD。第 0 层 K 投影上，规划书 FP64 带阻尼分解与发布版的秩 32 旁路，其视觉输出相对 L2 差为 {100*cmc['visual_output_relative_l2']:.3f}%。这个对照仅改变因子求解。",""])
    projection=res/"native_inference_projection.json"
    if projection.is_file():
        check=read(projection)
        report.extend([f"用第 0 层的真实模型权重、校准尺度与补偿因子，分别测试七类投影、三种混合序列形状和单 token 解码。保持上游偏置相加顺序，并对抽出的视觉行补零以保持 GEMM 形状后，{len(check['comparisons'])} 次比较中有 {check['corrected_mismatches']:,}/{check['values']:,} 个 BF16 输出元素与上游前向不同。纯文本解码直接跳过旁路。",""])
    for path in sorted((ROOT/".cache/fits").glob("*release-cmc-*/upstream-projection-check.json")):
        check=read(path)
        report+=[f"对 {path.parent.name} 的第 0 层 K 投影，使用固定版本原文件中的 _svd 与 _low_rank 函数独立重算。秩 {check['rank']}，两边都将因子保存为 BF16 后，白化输出相对 L2 差为 {check['weighted_output_relative_l2']:.3g}。",""]
    for prefix,label in (("upstream-","上游训练前向"),("","首轮分模态行计算")):
        formal=res/(prefix+"full")/"E2-w4a8"
        calib=ROOT/".cache/fits"/(prefix+"w4a8-g0")/"complete.json"
        if not (formal/"run.json").is_file() or not calib.is_file():
            continue
        c=read(calib)
        stored=sum(x.stat().st_size for x in calib.parent.glob("layer-*.pt"))/2**30
        report.extend(["## 本机资源实测 · "+label,"",
            f"{read(formal/'run.json')['hardware']} 完成 W4A8 的 36 层拟合和分解，逐层阶段耗时 {c['seconds']/60:.2f} 分钟，PyTorch 峰值已分配显存 {c['peak_allocated_gib']:.2f} GiB。36 个逐层文件共 {stored:.2f} GiB，包含平滑尺度、奇异值和比例上限 0.25 的候选因子，可重切所有计划秩预算。首次读取模型和提取图文输入另计。","",
            "| 已完成的全量任务 | 实际生成批大小（题数） | 已记录进程的峰值已分配显存 | 分段资源日志覆盖题数 |","| --- | --- | --- | --- |"])
        for t in TASKS:
            sf=formal/(t+".score.json")
            if sf.is_file() and (s:=read(sf))["full"]:
                lines=(formal/(t+".jsonl")).read_text(encoding="utf8").splitlines()
                counts=Counter(json.loads(l).get("effective_batch") for l in lines)
                batches="，".join(f"{k}（{n}）" for k,n in sorted(counts.items()) if k is not None)
                coverage=f"{s['resource_rows']:,}/{s['n']:,}" if "resource_rows" in s else "早期进程记录"
                report.append(f"| {t} | {batches} | {s['peak_allocated_gib']:.2f} GiB | {coverage} |")
        report+=["","显存列取已记录进程的 PyTorch 分配峰值。部分任务在首次断点恢复之后才开始分段记录，较早的题目仍计入精度。共享进程的峰值也可能来自之前的任务。本机显卡报告的专用显存为 24,455 MiB（23.88 GiB），Windows 的分配计数可以超过此值。",""]
    timed=res/"upstream-full/release-example-r0.02"
    if all((timed/(t+".score.json")).is_file() and (timed/(t+".passes.jsonl")).is_file() for t in TASKS):
        segments=[[json.loads(line) for line in (timed/(t+".passes.jsonl")).read_text(encoding="utf8").splitlines()] for t in TASKS]
        if [sum(v["end"]-v["first"] for v in group) for group in segments]==SIZES:
            minutes=[sum(v["seconds"] for v in group)/60 for group in segments]
            report+=[f"在同一张 5090 D v2 上，0.02 秩的发布式 W4A8 评测复用了 BF16 图像嵌入缓存。五项完整任务逐段记录的生成与计分时间合计 {sum(minutes):.1f} 分钟，覆盖 13,236 题。分项为 "+"、".join(f"{t} {m:.1f} 分钟" for t,m in zip(HEADER[1:6],minutes,strict=True))+"。模型装载、进程重启和最初生成图像缓存的时间另计。",""]
    wddm=res/"wddm-memory.jsonl"
    if wddm.is_file():
        samples=[json.loads(line) for line in wddm.read_text(encoding="utf-8-sig").splitlines()]
        peak=max(samples,key=lambda e:e["shared_usage_bytes"])
        report+=["## Windows 专用与共享 GPU 内存","",
                 f"用 Windows GPU Process Memory 计数器直接采样全量 {peak['task']} 评测进程，同时记录到专用 {peak['dedicated_usage_bytes']/2**30:.2f} GiB、共享 {peak['shared_usage_bytes']/2**30:.2f} GiB。两项均按进程计数，包含驱动与缓存分配。后续全量配置按数据集启动独立进程，任务结束后释放分配。",""]
        fresh=next((s for s in samples if s.get("fresh_task_process")),None)
        if fresh:
            report+=[f"另一次在独立的 {fresh['task']} 进程内采样，专用 {fresh['dedicated_usage_bytes']/2**30:.2f} GiB、共享 {fresh['shared_usage_bytes']/2**30:.2f} GiB。两次采样的图像和计算批次不同。",""]
        reclaim=next((s for s in samples if s.get("periodic_cache_release")),None)
        if reclaim:
            report+=[f"对可变长度输入定期检查缓存。预留量超过专用显存的 78% 且已闲置部分超过容量的 25% 时，释放闲置 CUDA 缓存。VizWiz 评测到第 {reclaim['completed_rows']:,} 题时的独立采样为专用 {reclaim['dedicated_usage_bytes']/2**30:.2f} GiB、共享 {reclaim['shared_usage_bytes']/2**30:.2f} GiB。上表另列 PyTorch 进程已分配峰值。",""]
    interrupt=res/"benchmark-interruption.json"
    if interrupt.is_file():
        pause=read(interrupt)
        report+=[f"Windows 电源事件记录显示，全量 {pause['task']} 期间因系统空闲休眠 {pause['seconds']/60:.2f} 分钟。评测日志的经过时间包含该暂停。逐题输出在唤醒后续写，计分脚本复核了输入摘要、题数与唯一性。",""]
    annotation=res/"annotation_hash_audit.json"
    if annotation.is_file():
        check=read(annotation)
        report+=["## 逐题输入与评分审计","",
                 f"TextVQA 和 VizWiz 的官方计分函数会就地规范化标注答案。首版程序在计分后记录摘要，影响了断点校验。修正后在计分前记录原始摘要，并把标注的独立副本交给计分器。对已有 {check['predictions_rescored']:,} 条预测按原始标注重新评分，{check['metadata_restored']:,} 条恢复了计分前的标注与摘要，分数变化 {check['score_changes']} 条。旧文件的压缩备份和逐文件校验值均已保留。",""]
    integrity=res/"prediction_integrity.json"
    if integrity.is_file():
        check=read(integrity)
        report+=[f"最近一次重新计分覆盖 {check['files']} 个逐题文件，共 {check['rows_rescored']:,} 条模型预测，得分不一致 {check['score_mismatches']} 条。记录数包含不同方法在相同题目上的多次预测，以及保留的早期性能试跑。[逐文件校验值](prediction_integrity.json)",""]
    report.extend(["## 实验口径","",
        "模型为 Qwen2.5-VL-3B-Instruct，校准集为官方 ShareGPT4V/COCO 的前 128 条图文提示。平滑因子训练 2 轮，文本与视觉的模态平均绝对误差权重均为 1。量化组的基底为 BF16，采用 W4 逐输出通道和 A8/A6 逐 token 对称伪量化。E0 采用 FP16。","",
        "论文对照采用表 1 报告的固定秩 MASQuant W4A8 均分 64.7 和 W4A6 均分 59.9。本文固定目标比例为 0.02，上游示例对补偿秩设最小值 32。六个投影参与补偿，down 投影进行量化，补偿秩为 0。动态组按同一固定组的实际参数预算分配，每步 4 秩。正权重仍可能得到秩亏协方差，分解使用相对阻尼 1e-6。不同投影每个秩的成本不同，收益密度排序是一种启发式分配。","",
        "生成使用固定题目顺序、greedy decoding 和模型原始图像像素上限。预实验统一最多 128 个新 token。正式全量评测按 lmms-eval 0.4 的任务配置，MMMU 与 ScienceQA 最多 16 个，其余任务最多 128 个。逐题保留生成文本、标注、软分及输入摘要。ScienceQA-IMG 的带图划分按发布版本逐题比对。各变体可复用相同输入形状、精度和设备的原始视觉编码器输出。","",
        "完整集共有 13,236 道题。预实验为每个任务独立固定抽取 24 道题，共 120 道题，其五项均分单列。数值核验及程序级分支测试见 numerical_checks.json，不能替代独立官方模型的整套端到端 G1 验收。","",
        "论文与代码见 [MASQuant 原文](https://arxiv.org/abs/2603.04800) 和 [EfficientAI 固定版本](https://github.com/alibaba/EfficientAI/tree/3d32ae427eec57166ea67f3018cd4568be84496f/masquant)。"])
    provenance=res/"provenance.json"
    if provenance.exists():
        snapshot=read(provenance)
        residual=snapshot.get("w4a6_residual_ablation")
        if residual:
            report+=["","## W4A6 全量化感知残差改变了哪些量","",
                     f"对 E5 和 E6 逐层比较文本与视觉的平滑向量，{residual['fitted_scale_vectors']} 个已拟合向量中有 {len(residual['changed_scale_vectors'])} 个数值不同。改为同时拟合权重和激活量化误差后，谱分配器在 {residual['projections']} 个投影中改变了 {residual['changed_ranks']} 个秩。统一参数上限为 {residual['budget']:,}，E5 和 E6 实际分别使用 {residual['weight_residual_params']:,} 和 {residual['activation_residual_params']:,} 个补偿参数。"]
            diagnostics=[res/"upstream-diagnostics"/n/"summary.json" for n in ("E5-w4a6","E6-w4a6")]
            if all(p.is_file() for p in diagnostics):
                before,after=map(read,diagnostics)
                if before["ids"]!=after["ids"]:
                    raise ValueError("residual diagnostics must use the same images")
                report+=["",f"同一批 {before['n']} 张 TextVQA 诊断图上，36 层平均视觉 SQNR 由 {before['mean_layer_db']:.3f} dB 变为 {after['mean_layer_db']:.3f} dB。"]
        counts=snapshot["calibration"].get("prompt_counts")
        if counts:
            report+=["","## 校准提示与文字问答","",
                f"复核校准清单，{sum(counts.values())} 条图文样本使用 {len(counts)} 种提示，内容都是概述图像、描述细节或解释整幅场景。训练时计算的文本到视觉注意力因而对应通用描述。TextVQA 需要根据问题定位具体文字。校准提示的差异是一个可以通过配对实验检验的解释。"]
        by_count=snapshot.get("images_per_question",{}).get("mmmu",{})
        if by_count:
            multiple=sum(count for images,count in by_count.items() if int(images)>1)
            report+=["","## MMMU 的多图输入","",
                     f"本次 900 道 MMMU 中有 {multiple} 道含多张图片，每道题保留其全部图片。作者发布的 LMMClass 会先展开批内图像列表，然后按题目位置取图。遇到多图题时，两种装配方式可能产生不同输入。表 1 没有逐题预测可用于测定这项差异对论文分数的影响。[上游评测封装](https://github.com/alibaba/EfficientAI/blob/3d32ae427eec57166ea67f3018cd4568be84496f/masquant/models/LMMClass.py#L207-L245)"]
    report.extend(["",*published_mmmu_comparison(res)])
    mmmu_audit=res/"mmmu_scoring_audit.json"
    if mmmu_audit.is_file():
        report+=["","## MMMU 开放题计分敏感性","",
                 "主表固定使用同学项目所用的 lmms-eval 0.4.0。其 MMMU 包装器把开放题候选列表的首项转为字符串，随后评分函数会遍历这个字符串。MMMU 原始评分器遍历完整候选列表，并保留数值类型。使用相同生成文本，只更换 53 道开放题的计分方法，847 道选择题沿用主表分数。[MMMU 原始评分实现](https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py#L177-L216)","",
                 "| 运行 | lmms 开放题正确 | 原始评分器开放题正确 | MMMU 总分变动 | 五项均分变动 |",
                 "| --- | --- | --- | --- | --- |"]
        audited_runs=read(mmmu_audit)["runs"]
        for audit in audited_runs:
            report.append(f"| {audit['scope']}/{audit['run']} | {audit['lmms_open_correct']}/{audit['open_n']} | {audit['benchmark_open_correct']}/{audit['open_n']} | {audit['mmmu_delta_pp']:+.2f} | {audit['five_task_delta_pp']:+.2f} |")
        if audited_runs and all("fallback_count" in audit for audit in audited_runs):
            report+=["","MMMU 的选择题解析器遇到无法提取选项的生成文本时，会在给定选项中等概率随机选一个。逐题恢复原种子，复算每道选择题并记录随机分支。期望答对数按每道题的实际选项数计算。","",
                     "| 运行 | 触发随机选项的题数（共 847 道选择题） | 实际答对 | 随机选择的期望答对数 |","| --- | ---: | ---: | ---: |"]
            for audit in audited_runs:
                report.append(f"| {audit['scope']}/{audit['run']} | {audit['fallback_count']} | {audit['fallback_correct']} | {audit['fallback_expected']:.2f} |")
    lead=["## 当前结论",""]
    primary={r["run"]:r for r in all_stats if r["scope"]=="upstream-full"}
    if "E0" in primary and "E2-w4a8" in primary:
        dense_score=primary["E0"]["avg_pct"]
        quant_loss=dense_score-primary["E2-w4a8"]["avg_pct"]
        lead.append(f"- 本机 FP16 五项均分为 **{dense_score:.2f}**，相对论文的 70.1 分为 {dense_score-70.1:+.2f} 分。以各自浮点模型为起点，课程固定秩 W4A8 的量化损失为 {quant_loss:.2f} 分，论文为 5.4 分。")
    if "E1-w4a8" in primary and "E2-w4a8" in primary:
        smooth=primary["E1-w4a8"]["avg_pct"]
        gain=primary["E2-w4a8"]["avg_pct"]-smooth
        lead.append(f"- 本机统一平滑 W4A8 的五项均分为 **{smooth:.2f}**，课程固定秩 MASQuant 相对它的变化为 {gain:+.2f} 个百分点。论文两种方法的均分差为 +7.3 个百分点。配对区间和分任务得分列在全量基线表中。")
    if "E2-w4a6" in primary:
        score=primary["E2-w4a6"]["avg_pct"]
        statement=f"- 同一组 13,236 道题上，课程固定秩 W4A6 得 **{score:.2f}**，相对论文的 59.9 分为 {score-59.9:+.2f} 分。"
        if "release-example-w4a6-r0.02" in primary:
            alternate=primary["release-example-w4a6-r0.02"]["avg_pct"]
            statement+=f"保持 0.02 秩预算，使用发布式校准与白化后，均分为 **{alternate:.2f}**。"
        lead.append(statement)
    independent=res/"salience_validation.json"
    if independent.is_file():
        cohort=read(independent)
        independent_lead=[]
        for bits in (6,8):
            comparisons={r["baseline"]:r for r in cohort["comparisons"] if r["bits"]==bits}
            uniform,source=comparisons["fixed"],comparisons["source_equal"]
            methods=cohort["methods"][f"W4A{bits}"]
            for label,method in methods.items():
                row=dict(scope="upstream-independent400",run=Path(method["source"]).name,
                         **method["per_task_pct"],avg_pct=method["mean_pct"],
                         lowrank_params=method["actual_cmc_parameters"])
                if label=="salience":
                    row.update(delta_pp=uniform["difference_pp"],ci_low=uniform["ci_low"],ci_high=uniform["ci_high"],
                               delta_vs_source_equal=source["difference_pp"],
                               primary_family_ci_low=uniform["primary_family_ci_low"],primary_family_ci_high=uniform["primary_family_ci_high"])
                all_stats.append(row)
            result=methods["salience"]["mean_pct"]
            independent_lead.append(f"- 在另外 2,000 道图像无重叠的问题上，固定秩只加显著性的 W4A{bits} 均分为 **{result:.3f}**，相对同数值实现固定秩 {uniform['difference_pp']:+.3f} 分，相对相同校准条件下的作者白化固定秩 {source['difference_pp']:+.3f} 分。两项主比较的 98.75% 区间分别为 [{uniform['primary_family_ci_low']:+.2f}, {uniform['primary_family_ci_high']:+.2f}] 和 [{source['primary_family_ci_low']:+.2f}, {source['primary_family_ci_high']:+.2f}]。")
            if bits==6:
                alternate=comparisons["release_example"]
                independent_lead[-1]+=f"对照改用发布示例的校准与白化，差值为 {alternate['difference_pp']:+.3f} 分，逐项 95% 区间为 [{alternate['ci_low']:+.2f}, {alternate['ci_high']:+.2f}]。"
        lead[2:2]=independent_lead
    for row in all_stats:
        if row["run"]=="E2-w4a8" and row["scope"].endswith("full"):
            kind="上游训练前向" if row["scope"].startswith("upstream") else "首轮分模态行计算"
            score=row["avg_pct"]
            lead.append(f"- {kind}的固定秩 W4A8 在完整 13,236 题上的五项均分为 **{score:.2f}**，相对论文 {score-64.7:+.2f} 个百分点。G0 {'通过' if 63.2<=score<=66.2 else '未通过'}。")
    for bits in (8,6):
        method=f"E5-w4a{bits}"
        pair=next((r for r in all_stats if r["scope"]=="upstream-full" and r["run"]==method),None)
        if pair is None:
            pair=next((r for r in all_stats if r["scope"]=="upstream-confirm100" and r["run"]==method),None)
        if pair is None:
            pair=next((r for r in all_stats if r["scope"]=="upstream-pilot24" and r["run"]==method),None)
        if pair and "delta_pp" in pair:
            sample={"upstream-full":"13,236 题","upstream-confirm100":"500 题独立复测","upstream-pilot24":"120 题预实验"}[pair["scope"]]
            lead.append(f"- 上游训练前向 W4A{bits}，{sample}，联合方案相对同组固定秩 {pair['delta_pp']:+.2f} 个百分点，配对 95% 区间 [{pair['ci_low']:+.2f}, {pair['ci_high']:+.2f}]。")
    for bits in (8,6):
        protected=next((r for r in all_stats if r["scope"]=="upstream-confirm100" and r["run"]==f"protected-mlp-w4a{bits}"),None)
        if protected and "delta_vs_fixed" in protected:
            lead.append(f"- W4A{bits} 在相同 500 道题上，给第二个解码块的两个 MLP 投影保留原秩，均分为 **{protected['avg_pct']:.2f}**，相对同位宽的联合方案 {protected['delta_pp']:+.2f} 个百分点，配对 95% 区间 [{protected['ci_low']:+.2f}, {protected['ci_high']:+.2f}]。相对固定秩 {protected['delta_vs_fixed']:+.2f} 个百分点，区间 [{protected['ci_low_vs_fixed']:+.2f}, {protected['ci_high_vs_fixed']:+.2f}]。")
    release=next((r for r in all_stats if r["scope"]=="upstream-full" and r["run"]=="release-example-r0.02"),None)
    same_input=next((r for r in all_stats if r["scope"]=="upstream-full" and r["run"]=="release-cmc-same-input"),None)
    if same_input:
        score=same_input["avg_pct"]
        paired=""
        if "delta_pp" in same_input:
            paired=f"相对课程 FP64 白化 {same_input['delta_pp']:+.2f} 分，配对 95% 区间 [{same_input['ci_low']:+.2f}, {same_input['ci_high']:+.2f}]。"
        lead.append(f"- 保持课程固定秩组的平滑参数和图文输入，单独改用发布版白化，完整五项均分为 **{score:.2f}**。{paired}相对论文 {score-64.7:+.2f} 分，G0 {'通过' if 63.2<=score<=66.2 else '未通过'}。")
    if release:
        score=release["avg_pct"]
        lead.append(f"- 采用发布示例的视觉误差权重 0.5 和仅图像的白化输入，沿用课程 0.02 秩，得到 **{score:.2f}**，相对论文 {score-64.7:+.2f} 个百分点。G0 {'通过' if 63.2<=score<=66.2 else '未通过'}。")
        if "release-example-r0.2" in primary:
            larger=primary["release-example-r0.2"]
            lead.append(f"- 作者 W4A8 示例使用 0.2 秩。使用同一套平滑与白化，补偿参数增至 {larger['lowrank_params']:,} 个，本机全量均分为 **{larger['avg_pct']:.2f}**，相对 0.02 秩为 {larger['avg_pct']-score:+.2f} 个百分点。")
    milestones=res/"milestones.json"
    if milestones.is_file():
        gates=read(milestones)
        if gates["status"]=="full_m3_withheld_by_gate":
            lead.append("- M0 完整基线已完成，G0 的结果未达到正式 M3 全量矩阵的启动条件。E3–E8 有每个任务 24 题的预实验，E2–E5 及 MLP 秩保护在两种位宽上另有同一组 500 题的配对比较。固定秩显著性的独立复测单列。[各项验收数据](milestones.json)")
        elif gates["status"]=="full_m3_complete":
            lead.append(f"- 以 {gates['formal_anchor']} 作为发布算术对照，完整五项通过 G0 与逐任务 G1。E0–E8 的全量矩阵已完成。[各项验收数据](milestones.json)")
    lead+=["","E0 为 FP16，E1 为统一平滑，E2 为固定秩 MASQuant，E3 只加显著性，E4 只用动态秩，E5 同时启用两项。E6 进一步补偿激活量化残差。E7 和 E8 分别扫描秩比例和显著性权重。",""]
    reference=next((r for r in all_stats if r["scope"]=="upstream-full" and r["run"]=="E2-w4a8"),None)
    if reference:
        params=reference["lowrank_params"]
        lead+=[f"0.02 固定秩组的补偿因子有 {params:,} 个参数，每个 BF16 参数占 2 字节，因子本身占 {2*params/2**20:.2f} MiB。预填充时，一个视觉 token 在全部有效投影上的理论补偿计算量为 {params:,} 次乘累加。纯文本解码跳过补偿分支。本机实测总显存还包含主模型、激活与缓存，任务得分来自 PyTorch 伪量化。",""]
    if any(r["run"].startswith("release-") for r in all_stats):
        lead+=["release-cmc-same-input 固定同一批图文输入、平滑向量与秩，单独改用发布代码的 BF16 协方差累计、BF16 权重残差与直接 SVD。release-example 采用发布训练示例的损失权重及仅图像的白化输入。秩 0.02 取自课程计划，秩 0.2 取自作者的 W4A8 示例，两者占用的参数预算不同。W4A6 发布式对照使用作者的 W4A6 训练设置，并把 W4A8 推理示例的白化设置沿用于 6 位激活。",""]
    lead.extend(independent_salience_table(res))
    precision=res/"matched_precision.json"
    if precision.is_file():
        lead.extend(matched_precision_table(read(precision)))
    lead+=["## 论文表 1 的 Qwen2.5-VL-3B 参照值","",
           "| 论文方法 | MMMU | OCRBench | VizWiz | ScienceQA | TextVQA | 五项均分 |",
           "| --- | --- | --- | --- | --- | --- | --- |",
           "| FP16 | 42.2 | 79.3 | 69.1 | 81.9 | 77.9 | 70.1 |",
           "| SmoothQuant W4A8 | 25.6 | 66.9 | 57.5 | 72.1 | 63.9 | 57.4 |",
           "| MASQuant W4A8 | 46.7 | 67.2 | 62.7 | 77.9 | 69.2 | 64.7 |",
           "| SmoothQuant W4A6 | 22.5 | 66.7 | 52.9 | 69.9 | 55.9 | 53.6 |",
           "| MASQuant W4A6 | 40.0 | 66.7 | 56.2 | 71.2 | 65.3 | 59.9 |","",
           "论文行采用原文报告的一位小数。下列本机运行均分从原始逐题得分计算，再四舍五入至两位小数。[原文表 1](https://arxiv.org/html/2603.04800v1#S4.T1)",""]
    report[4:4]=lead
    figures=[("A-spatial-error","图 A，两张 TextVQA 图的注意力与局部重构误差"),
             ("B-rank-allocation","图 B，36 个解码块的动态秩分配"),
             ("C-rank-sweep","图 C，W4A6 的秩预算、视觉 SQNR 与五项均分"),
             ("D-layer-sqnr","图 D，逐层视觉与全序列 SQNR")]
    links=[]
    for stem,description in figures:
        base=Path("figures/upstream")/stem
        if (res/base.with_suffix(".png")).is_file() and (res/base.with_suffix(".pdf")).is_file():
            links.append(f"- {description}。[PNG]({base.as_posix()}.png) · [PDF]({base.as_posix()}.pdf)")
    if links:
        report+=["","## 实测图表","",*links]
    (res/"实验结果.md").write_text("\n".join(report)+"\n",encoding="utf8")
    (res/"summary.json").write_text(json.dumps(all_stats,ensure_ascii=False,indent=2),encoding="utf8")
    if all_stats:
        cols=list(dict.fromkeys(k for r in all_stats for k in r))
        with (res/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,cols); w.writeheader(); w.writerows(all_stats)


if __name__=="__main__":
    main()
