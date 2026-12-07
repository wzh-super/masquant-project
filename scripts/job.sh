#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --partition=GPU80G
#SBATCH --time=5-00:00:00
set -euo pipefail

# Submit from the repository root. Slurm copies this script into its spool.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
repo=$PWD
set -a
source hpc.env
set +a
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
: "${MASQUANT_PYTHON:?}" "${MASQUANT_DATA_ROOT:?}" "${MASQUANT_MODEL_ROOT:?}" "${MASQUANT_OUTPUT_ROOT:?}" "${HF_HOME:?}"
[[ $MASQUANT_PYTHON = /* && -x $MASQUANT_PYTHON ]] || { echo "Set MASQUANT_PYTHON to an absolute executable path" >&2; exit 2; }

if [[ ${1:-} == submit ]]; then
    shift
    gpus=${GPUS:-1}
    [[ $gpus =~ ^[1-4]$ ]] || { echo "GPUS must be 1 to 4" >&2; exit 2; }
    if [[ ${SMOKE:-0} == 1 ]]; then TIME=${TIME:-01:00:00}; fi
    exec sbatch --partition="${PARTITION:-GPU80G}" --gres="gpu:$gpus" --cpus-per-task="$((16*gpus))" \
        --time="${TIME:-5-00:00:00}" scripts/job.sh "$@"
fi

stage=${1:?stage: all, scales, gen_grad, search, mas, cmc, eval or dominance}
model=${2:?use the Hugging Face model directory name}
bits=${3:-W4A8}
method=${4:-cmc}
gamma=0
default_white=
case "$model" in
    Qwen2.5-VL-[37]B-Instruct)
        gamma=${SALIENCE_GAMMA:-0}
        dataset=text-vision
        default_white=vision-audio-only  # Upstream VL CMC script whitens on images only.
        sqnr_data=sharegpt
        default_tasks=mmmu_val,ocrbench,vizwiz_vqa_val,scienceqa_img,textvqa_val
        ;;
    Qwen2.5-Omni-[37]B)
        dataset=text-audio-vision
        sqnr_data=omnibench
        default_tasks=mmmu_val,libri_test_other,wenetspeech_test_net,omnibench
        ;;
    *) echo "Unknown model $model" >&2; exit 2 ;;
esac
tasks=${5:-$default_tasks}
dataset=${CALIB_DATA:-$dataset}
case "$bits" in
    W4A16|W8A8|W4A8|W4A6|W4A4) ;;
    *) echo "Unknown bit configuration $bits" >&2; exit 2 ;;
esac
wbits=${bits:1:1}
abits=${bits#*A}
export inference_mode=split_scales
case "$method" in
    uniform|smoothquant|rtn|awq|mbq) export inference_mode=merged_scales ;;
    mas|cmc|dense) ;;
    *) echo "Unknown method $method" >&2; exit 2 ;;
esac
case "$method/$bits" in
    mbq/W4A4) echo "No $method row at $bits in Tables 1 and 2" >&2; exit 2 ;;
    awq/W4A16|mbq/*) export PYTHONPATH="$repo/mbq${PYTHONPATH:+:$PYTHONPATH}" ;;
    awq/*) echo "AWQ requires W4A16" >&2; exit 2 ;;
esac

samples=${NSAMPLES:-128}
epochs=${EPOCHS:-2}
limit=${LIMIT:-"-1"}
mm_limit=${LIMIT_MULTIMODAL:-1}
if [[ ${SMOKE:-0} == 1 ]]; then
    samples=2
    epochs=1
    limit=2
    mm_limit=0.01
fi
rank=${RANK_RATIO:-0.2}  # Upstream VL CMC script.
rank_mode=${RANK_MODE:-fixed}
cmc_target=${CMC_TARGET:-weight}
white=${WHITENING:-${default_white:-$dataset}}
lt=${LAMBDA_TEXT:-1}
lv=${LAMBDA_VISION:-1}
la=${LAMBDA_AUDIO:-1}
loss=${MODALITY_LOSS:-release}
run=${RUN_ID:-${SLURM_JOB_ID:-local}}
out="$MASQUANT_OUTPUT_ROOT/$run/$model/$dataset-n$samples-${MASQUANT_ATTN:-flash_attention_2}"
fit="$out/$bits/$inference_mode-$loss-e$epochs-t$lt-v$lv-a$la"
if awk -v gamma="$gamma" 'BEGIN { exit (gamma == 0) }'; then fit+="-g$gamma"; fi
cmc="$fit/cmc-$white-r$rank"
white_path="$fit/white-$white.pt"
if [[ $rank_mode != fixed ]]; then cmc+="-$rank_mode"; fi
if [[ $cmc_target != weight ]]; then cmc+="-$cmc_target"; fi
if [[ $rank_mode != fixed || $cmc_target != weight ]]; then white_path="$cmc/white.pt"; fi
result="$fit/$method"
if [[ $method == cmc ]]; then result=$cmc; fi
job="$result/${SLURM_JOB_ID:-local}"
mkdir -p "$cmc" "$job/cache"
cd "$repo/masquant"
common=(--model "$MASQUANT_MODEL_ROOT/$model" --cache_dir "$job/cache" --salience-gamma "$gamma")
act="$out/$model-$dataset-$samples.pt"
params="$fit/mas_parameters.pth"
quant=(--wbits "$wbits" --abits "$abits")
if [[ $abits == 16 ]]; then quant+=(--group_size 128); else quant+=(--symmetric --group_size 0); fi
main=(main.py "${common[@]}" "${quant[@]}" --output_dir "$job" --dataset-type "$dataset" --nsamples "$samples")
zero_epoch=("${main[@]}" --epochs 0)
searched="$out/$bits/$method-scales.pt"
generated="$out/mbq-gradients.pt"
case "$model" in
    Qwen2.5-Omni-3B) default_grad="$repo/masquant/grad_info/qwen2.5-omni-3b-grad.pth" ;;
    Qwen2.5-Omni-7B) default_grad="$repo/masquant/grad_info/qwen2.5-omni-7b-grad-128-sample.pth" ;;
    *) default_grad=$generated ;;
esac
grad_file=${MBQ_GRADIENTS:-$default_grad}
infer=(infer_mas.py "${common[@]}" --abits "$abits" --wbits "$wbits"
       --scales_path "$params" --mode infer --quantize --LR --n_cali_samples "$samples"
       --rank "$rank" --rank-mode "$rank_mode" --cmc-target "$cmc_target"
       --cali_data_type "$white" --save_white_matrix_path "$white_path"
       --save_low_rank_adapters "$cmc/adapters.pt" --output_dir "$job")
if [[ -n ${CMC_FACTOR_BITS:-} ]]; then infer+=(--cmc-factor-bits "$CMC_FACTOR_BITS"); fi

scales() {
    "$MASQUANT_PYTHON" generate_act_scale_shift.py "${common[@]}" --dataset-type "$dataset" \
        --nsamples "$samples" --scales-output-path "$out" --activation-example "$out/activation_example.pt"
}
train_mas() {
    "$MASQUANT_PYTHON" "${main[@]}" --let --epochs "$epochs" --act-scales "$act" \
        --loss_multi_modal_mae_alpha --modality-loss "$loss" --lambda-text "$lt" --lambda-vision "$lv" --lambda-audio "$la" \
        --parameters-out "$params"
}
gen_grad() {
    [[ $method == mbq ]] || { echo "gen_grad requires method mbq" >&2; return 2; }
    "$MASQUANT_PYTHON" "${zero_epoch[@]}" --write-mbq-gradients "$generated"
}
search() {
    local args=()
    case "$method" in
        mbq) args+=(--grad_info_path "$grad_file") ;;
        awq) ;;
        *) echo "search requires method awq or mbq" >&2; return 2 ;;
    esac
    "$MASQUANT_PYTHON" "${zero_epoch[@]}" --scale-search "$method" --baseline-scales "$searched" "${args[@]}"
}
compensate() {
    "$MASQUANT_PYTHON" "${infer[@]}" --rank-result "$cmc/ranks.csv"
    # Evaluation loads adapters.pt. The whitening matrices take 7 to 40 GB per fit.
    rm -f "$white_path"
}
evaluate() {
    local cmd=("${zero_epoch[@]}")
    case "$method" in
        cmc) cmd=("${infer[@]}") ;;
        mas|uniform) cmd+=(--let --resume "$params") ;;
        smoothquant) cmd+=(--act-scales "$act") ;;
        awq|mbq) cmd+=(--baseline-scales "$searched") ;;
        dense) cmd+=(--wbits 16 --abits 16) ;;
    esac
    local visual=() args=() split_tasks
    IFS=, read -ra split_tasks <<< "$tasks"
    for task in "${split_tasks[@]}"; do
        case "$task" in
            ppl) args+=(--eval_ppl --ppl_result "$job/ppl.csv") ;;
            sqnr) args+=(--eval_sqnr --sqnr_result "$job/sqnr.csv" --input_file "$MASQUANT_DATA_ROOT/jsonls/$sqnr_data.jsonl") ;;
            omnibench|libri_test_other|wenetspeech_test_net|wenetspeech_test_net_every12)
                [[ $model == *Omni* ]] || { echo "$task requires Omni" >&2; return 2; }
                "$MASQUANT_PYTHON" "${cmd[@]}" --limit "$limit" --eval_omni_task \
                    --input_file "$MASQUANT_DATA_ROOT/jsonls/$task.jsonl" --output_file "$job/$task.jsonl"
                "$MASQUANT_PYTHON" "$repo/scripts/score_omni.py" "$task" "$job/$task.jsonl" | tee "$job/$task.json"
                ;;
            *) visual+=("$task") ;;
        esac
    done
    if [[ -n ${EVAL_PROCS:-} ]] && (( ${#visual[@]} )); then
        [[ $model == *VL* ]] || { echo "EVAL_PROCS supports Qwen2.5-VL only" >&2; return 2; }
        local part=${EVAL_PART:-0/1} parts answers="$job/answers"
        parts=${part#*/} part=${part%/*}
        if (( parts > 1 )); then answers="$result/answers"; fi  # Shared by the jobs of one run.
        parallel_visual "$(IFS=,; echo "${visual[*]}")" "${cmd[@]}"
        touch "$answers/done-$part"
        local finished=("$answers"/done-*)
        if (( ${#finished[@]} < parts )); then
            echo "Part $part of $parts answered; the last part to finish scores all answers"
            visual=()
        fi
        export EVAL_ANSWERS=$answers  # The pass below scores the saved answers.
    fi
    if (( ${#visual[@]} )); then
        local IFS=,
        args+=(--tasks_multimodal "${visual[*]}" --limit_multimodal "$mm_limit")
    fi
    if (( ${#args[@]} )); then "$MASQUANT_PYTHON" "${cmd[@]}" --limit "$limit" "${args[@]}"; fi
}
# EVAL_PROCS=3 runs three evaluation processes on each of the job's GPUs. Process i of n answers
# documents with doc_id % n == i, one at a time, so answers match a serial run. EVAL_PART=a/b
# splits the processes over b jobs with the same GPUS; the first job to start fits the adapters.
parallel_visual() {
    local visual_tasks=$1 gpus pids=() i n
    shift
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
    # device_map="auto" would split the model over all visible GPUs. The fit and the scoring pass use one.
    export CUDA_VISIBLE_DEVICES=${gpus[0]}
    if [[ $method == cmc ]]; then
        if [[ ! -f $cmc/adapters.pt ]] && mkdir "$cmc/fit.lock" 2>/dev/null; then
            compensate
            touch "$cmc/fit.done"
        fi
        local waited=0  # Another job holds the lock while it writes adapters.pt.
        while [[ -d $cmc/fit.lock && ! -f $cmc/fit.done ]]; do
            (( waited++ < 180 )) || { echo "Timed out waiting for the adapter fit in $cmc" >&2; return 1; }
            sleep 30
        done
    fi
    local k=$((EVAL_PROCS * ${#gpus[@]}))
    n=$((k * parts))
    mkdir -p "$answers"
    echo "Part $part of $parts: shards $((part * k)) to $((part * k + k - 1)) of $n on GPUs ${gpus[*]}"
    for ((i = part * k; i < part * k + k; i++)); do
        mkdir -p "$job/p$i"
        EVAL_ANSWERS=$answers EVAL_SHARD="$i/$n" CUDA_VISIBLE_DEVICES=${gpus[i % ${#gpus[@]}]} \
            OMP_NUM_THREADS=$((16 / EVAL_PROCS)) "$MASQUANT_PYTHON" "$@" --limit "$limit" \
            --tasks_multimodal "$visual_tasks" --limit_multimodal "$mm_limit" \
            --output_dir "$job/p$i" --cache_dir "$job/p$i/cache" > "$job/p$i/eval.log" 2>&1 &
        pids+=($!)
    done
    # wait -n misses children that exit between calls, so poll and collect each status with wait PID.
    local left=("${pids[@]}") still pid
    while (( ${#left[@]} )); do
        sleep 20
        still=()
        for pid in "${left[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                still+=("$pid")
            elif ! wait "$pid"; then
                kill "${pids[@]}" 2>/dev/null || true
                echo "An evaluation process failed; see $job/p*/eval.log" >&2
                return 1
            fi
        done
        left=("${still[@]}")
    done
}

case "$stage" in
    scales) scales ;;
    gen_grad) gen_grad ;;
    search) search ;;
    mas) train_mas ;;
    cmc) compensate ;;
    eval) evaluate ;;
    dominance)
        if [[ ! -f $act ]]; then scales; fi
        "$MASQUANT_PYTHON" data_analysis/dominance.py "$act" "$out"
        ;;
    all)
        case "$method" in
            mbq|awq)
                if [[ $method == mbq && $grad_file == "$generated" && ! -f $generated ]]; then gen_grad; fi
                search
                ;;
            smoothquant) scales ;;
            mas|uniform|cmc)
                scales
                train_mas
                if [[ $method == cmc ]]; then compensate; fi
                ;;
        esac
        evaluate
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
echo "Results in $job"
