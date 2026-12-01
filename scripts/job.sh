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

stage=${1:?stage: all, scales, mas, cmc, eval or dominance}
model=${2:?use the Hugging Face model directory name}
bits=${3:-W4A8}
method=${4:-cmc}
case "$model" in
    Qwen2.5-VL-[37]B-Instruct)
        dataset=text-vision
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
    uniform|smoothquant|rtn) export inference_mode=merged_scales ;;
    mas|cmc|dense) ;;
    *) echo "Unknown method $method" >&2; exit 2 ;;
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
rank=${RANK_RATIO:-0.1}
white=${WHITENING:-$dataset}
lt=${LAMBDA_TEXT:-1}
lv=${LAMBDA_VISION:-1}
la=${LAMBDA_AUDIO:-1}
loss=${MODALITY_LOSS:-release}
run=${RUN_ID:-${SLURM_JOB_ID:-local}}
out="$MASQUANT_OUTPUT_ROOT/$run/$model/$dataset-n$samples-${MASQUANT_ATTN:-sdpa}"
fit="$out/$bits/$inference_mode-$loss-e$epochs-t$lt-v$lv-a$la"
cmc="$fit/cmc-$white-r$rank"
result="$fit/$method"
if [[ $method == cmc ]]; then result=$cmc; fi
job="$result/${SLURM_JOB_ID:-local}"
mkdir -p "$cmc" "$job/cache"
cd "$repo/masquant"
common=(--model "$MASQUANT_MODEL_ROOT/$model" --cache_dir "$job/cache")
act="$out/$model-$dataset-$samples.pt"
params="$fit/mas_parameters.pth"
quant=(--wbits "$wbits" --abits "$abits")
if [[ $abits == 16 ]]; then quant+=(--group_size 128); else quant+=(--symmetric --group_size 0); fi
main=(main.py "${common[@]}" "${quant[@]}" --output_dir "$job" --dataset-type "$dataset" --nsamples "$samples")
infer=(infer_mas.py "${common[@]}" --abits "$abits" --wbits "$wbits"
       --scales_path "$params" --mode infer --quantize --LR --n_cali_samples "$samples"
       --rank "$rank" --cali_data_type "$white" --save_white_matrix_path "$fit/white-$white.pt"
       --save_low_rank_adapters "$cmc/adapters.pt" --output_dir "$job")

scales() {
    "$MASQUANT_PYTHON" generate_act_scale_shift.py "${common[@]}" --dataset-type "$dataset" \
        --nsamples "$samples" --scales-output-path "$out" --activation-example "$out/activation_example.pt"
}
train_mas() {
    "$MASQUANT_PYTHON" "${main[@]}" --let --epochs "$epochs" --act-scales "$act" \
        --loss_multi_modal_mae_alpha --modality-loss "$loss" --lambda-text "$lt" --lambda-vision "$lv" --lambda-audio "$la" \
        --parameters-out "$params"
}
compensate() {
    "$MASQUANT_PYTHON" "${infer[@]}" --rank-result "$cmc/ranks.csv"
}
evaluate() {
    local cmd=("${main[@]}" --epochs 0)
    case "$method" in
        cmc) cmd=("${infer[@]}") ;;
        mas|uniform) cmd+=(--let --resume "$params") ;;
        smoothquant) cmd+=(--act-scales "$act") ;;
        dense) cmd+=(--wbits 16 --abits 16) ;;
    esac
    local visual=() args=() split_tasks
    IFS=, read -ra split_tasks <<< "$tasks"
    for task in "${split_tasks[@]}"; do
        case "$task" in
            ppl) args+=(--eval_ppl --ppl_result "$job/ppl.csv") ;;
            sqnr) args+=(--eval_sqnr --sqnr_result "$job/sqnr.csv" --input_file "$MASQUANT_DATA_ROOT/jsonls/$sqnr_data.jsonl") ;;
            omnibench|libri_test_other|wenetspeech_test_net)
                [[ $model == *Omni* ]] || { echo "$task requires Omni" >&2; return 2; }
                "$MASQUANT_PYTHON" "${cmd[@]}" --limit "$limit" --eval_omni_task \
                    --input_file "$MASQUANT_DATA_ROOT/jsonls/$task.jsonl" --output_file "$job/$task.jsonl"
                "$MASQUANT_PYTHON" "$repo/scripts/score_omni.py" "$task" "$job/$task.jsonl" | tee "$job/$task.json"
                ;;
            *) visual+=("$task") ;;
        esac
    done
    if (( ${#visual[@]} )); then
        local IFS=,
        args+=(--tasks_multimodal "${visual[*]}" --limit_multimodal "$mm_limit")
    fi
    if (( ${#args[@]} )); then "$MASQUANT_PYTHON" "${cmd[@]}" --limit "$limit" "${args[@]}"; fi
}

case "$stage" in
    scales) scales ;;
    mas) train_mas ;;
    cmc) compensate ;;
    eval) evaluate ;;
    dominance)
        if [[ ! -f $act ]]; then scales; fi
        "$MASQUANT_PYTHON" data_analysis/dominance.py "$act" "$out"
        ;;
    all)
        if [[ $method != rtn && $method != dense ]]; then scales; fi
        if [[ $method == mas || $method == uniform || $method == cmc ]]; then train_mas; fi
        if [[ $method == cmc ]]; then compensate; fi
        evaluate
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
echo "Results in $job"
