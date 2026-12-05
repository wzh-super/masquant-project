"""Measure the effect of retaining the MMMU benchmark's typed open-answer candidates."""
import ast
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vendor.lmms import mmmu

REFERENCE="https://raw.githubusercontent.com/MMMU-Benchmark/MMMU/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py"
SHA="cc1a89b4a27f697702d340bc6a7578b5237135754ddaa9ef105239a3d9847367"
FUNCTIONS={"parse_open_response","eval_open","normalize_str","check_is_number","extract_numbers"}


def parse_tree(source):
    result={}
    for node in ast.parse(source).body:
        if isinstance(node,ast.FunctionDef) and node.name in FUNCTIONS:
            if ast.get_docstring(node):
                node.body=node.body[1:]
            result[node.name]=ast.dump(node,include_attributes=False)
    return result


def main():
    path=ROOT/".cache/mmmu-official-eval-utils.py"
    if not path.exists():
        import requests
        response=requests.get(REFERENCE,timeout=30)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=SHA:
            raise ValueError("unrecognized scoring source")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("invalid stored benchmark scorer")
    original=parse_tree(path.read_text(encoding="utf8"))
    if set(original)!=FUNCTIONS or original!=parse_tree(Path(mmmu.__file__).read_text(encoding="utf8")):
        raise ValueError("open response functions no longer match the pinned benchmark")
    data=[json.loads(l) for l in (ROOT/".cache/bench/mmmu.jsonl").read_text(encoding="utf8").splitlines()]
    results=[]
    for section in ("full","upstream-full","published-protocol-full"):
        for f in sorted((ROOT/"results"/section).glob("*/mmmu.jsonl")):
            rows=[json.loads(l) for l in f.read_text(encoding="utf8").splitlines()]
            if len(rows)!=len(data):
                continue
            seed=json.loads((f.parent/"run.json").read_text(encoding="utf8"))["seed"]
            total=base=opened=base_open=fixed_open=0
            fallback_count=fallback_correct=0
            fallback_expected=0.
            changes=[]
            for row,answer in zip(data,rows,strict=True):
                assert row["id"]==answer["id"]
                published=int(answer["points"])
                alternative=published
                if row["meta"]["question_type"]=="open":
                    parsed=mmmu.parse_open_response(answer["prediction"])
                    alternative=int(mmmu.eval_open(row["meta"]["answer"],parsed))
                    opened+=1
                    base_open+=published
                    fixed_open+=alternative
                    if published!=alternative:
                        changes.append(dict(id=row["id"],reference=row["meta"]["answer"],prediction=answer["prediction"],
                                            lmms=published,benchmark=alternative))
                else:
                    options,letters=mmmu.get_multi_choice_info(ast.literal_eval(row["meta"]["options"]))
                    random.seed(seed+row["index"])
                    previous_state=random.getstate()
                    parsed=mmmu.parse_multi_choice_response(answer["prediction"],letters,options)
                    if int(mmmu.eval_multi_choice(row["meta"]["answer"],parsed))!=published:
                        raise ValueError(f"multiple-choice score changed for {row['id']}")
                    # random.choice is reached only when the published parser cannot extract an answer.
                    if random.getstate()!=previous_state:
                        fallback_count+=1
                        fallback_correct+=published
                        fallback_expected+=sum(mmmu.eval_multi_choice(row["meta"]["answer"],letter) for letter in letters)/len(letters)
                total+=alternative
                base+=published
            results.append(dict(scope=section,run=f.parent.name,n=len(data),open_n=opened,
                lmms_open_correct=base_open,benchmark_open_correct=fixed_open,lmms_correct=base,
                fallback_count=fallback_count,fallback_correct=fallback_correct,fallback_expected=fallback_expected,
                benchmark_open_rescored_total_correct=total,mmmu_delta_pp=100*(total-base)/len(data),
                five_task_delta_pp=20*(total-base)/len(data),changed_open_questions=changes))
    out=ROOT/"results/mmmu_scoring_audit.json"
    out.write_text(json.dumps(dict(source=REFERENCE,source_sha256=SHA,ast_verified=sorted(FUNCTIONS),
                    unchanged_multiple_choice=True,runs=results),ensure_ascii=False,indent=2),encoding="utf8")
    print([(r["scope"],r["run"],r["benchmark_open_correct"],r["open_n"]) for r in results])


if __name__=="__main__":
    main()
