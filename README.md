# MASQuant reproduction on Slurm

Run AWQ, MBQ, RTN, SmoothQuant, modality-aware smoothing (MAS) and cross-modal compensation (CMC) through one calibration and evaluation launcher. It supports Qwen2.5-VL-3B/7B-Instruct and Qwen2.5-Omni-3B/7B at W4A16, W8A8, W4A8 and W4A6. On Omni, quantization replaces projections in the Thinker **language decoder**. The vision and audio encoders retain their loaded weights. Accuracy experiments use PyTorch fake quantization. Every method has run end to end on A100s at smoke scale for Qwen2.5-VL-3B/7B and Qwen2.5-Omni-3B. Full-scale numbers against the paper are in progress. [Paper](https://arxiv.org/abs/2603.04800) · [upstream source](https://github.com/alibaba/EfficientAI/tree/3d32ae4)

## Environment

On the connected data node, create a Python 3.10 environment on shared storage. Copy the example below and replace the project path in `hpc.env`. Keep the model directory basenames shown below because the upstream loaders use them for dispatch. The login and compute nodes need the same mounts.

```bash
cp hpc.env.example hpc.env
# Edit hpc.env before sourcing it.
set -a
source hpc.env
set +a
python3.10 -m venv "${MASQUANT_PYTHON%/bin/python}"
req=$(mktemp)
sed '/^flash_attn==/d' masquant/requirements.txt > "$req"
"$MASQUANT_PYTHON" -m pip install -r "$req" more-itertools==10.8.0 matplotlib==3.10.7
"$MASQUANT_PYTHON" -m pip check
rm "$req"
```

Run the entry points from the checkout. The upstream editable-install metadata pins sacrebleu 1.5.0, while its environment freeze pins 2.5.1. The commands above use the freeze.

The release freeze pins PyTorch/torchaudio 2.9.0, torchvision 0.24.0, CUDA 12.8 runtime libraries, transformers 4.52.4, lmms-eval 0.4.0, datasets 4.4.1, qwen-vl-utils 0.0.14 and qwen-omni-utils 0.0.8. The driver must support this CUDA build. FlashAttention 2 is the default, as in the upstream release, which hard-codes `flash_attention_2`. With SDPA the vision encoders materialize a full attention mask and run out of memory on large MMMU and OmniBench images, even on 80 GB. Install `flash_attn==2.8.3` with the environment's Python and `--no-build-isolation` after installing torch, or a prebuilt wheel matching torch 2.9 and CUDA 12.8. Select SDPA with `MASQUANT_ATTN=sdpa`. The jobs need an `ffmpeg` binary on `PATH`: nine OmniBench clips are AAC in M4A containers despite their `.mp3` names, and librosa decodes them through audioread. [Pinned requirements](masquant/requirements.txt)

## Downloads for offline compute nodes

Run these commands **on a connected node** after sourcing `hpc.env` with export enabled as above. Keep `HF_HOME` on shared storage. Run the environment's HF CLI once with `auth login` so the OCRBench and ScienceQA task YAMLs can use their configured `token: true`. All four model downloads are complete snapshots, including processors, chat templates, tokenizer files, weights and Omni's speaker dictionary.

```bash
hf="${MASQUANT_PYTHON%/python}/hf"
"$hf" auth login
for model in Qwen2.5-VL-{3,7}B-Instruct Qwen2.5-Omni-{3,7}B; do
    "$hf" download "Qwen/$model" --local-dir "$MASQUANT_MODEL_ROOT/$model"
done
mkdir -p "$MASQUANT_DATA_ROOT/coco"
curl -fL --retry 3 -C - -o "$MASQUANT_DATA_ROOT/train2017.zip" https://images.cocodataset.org/zips/train2017.zip
unzip -nq "$MASQUANT_DATA_ROOT/train2017.zip" -d "$MASQUANT_DATA_ROOT/coco"
curl -fL --retry 3 -C - -o "$MASQUANT_DATA_ROOT/test-other.tar.gz" https://www.openslr.org/resources/12/test-other.tar.gz
tar -xzf "$MASQUANT_DATA_ROOT/test-other.tar.gz" -C "$MASQUANT_DATA_ROOT"
"$hf" download --repo-type dataset m-a-p/OmniBench --include 'data/train-*.parquet' --local-dir "$MASQUANT_DATA_ROOT/OmniBench"
"$hf" download --repo-type dataset TwinkStart/WenetSpeech --include 'data/test_net-*.parquet' --local-dir "$MASQUANT_DATA_ROOT/WenetSpeech"
"$MASQUANT_PYTHON" masquant/prepare_data.py
```

| Input | Split and files consumed |
|---|---|
| [COCO 2017](https://cocodataset.org/#download) and [ShareGPT4V](https://huggingface.co/datasets/Lin-Chen/ShareGPT4V) | Extract `coco/train2017/*.jpg`. Use the **shipped** `masquant/dataset/sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json`. Its 50,027 rows determine the image and prompt order. COCO annotations and a separate HF ShareGPT download are unnecessary. |
| [LibriSpeech](https://www.openslr.org/12/) | Official `test-other.tar.gz`. Read each `LibriSpeech/test-other/<speaker>/<chapter>/*.trans.txt` and matching utterance `.flac`. Sort transcript paths and preserve line order. |
| [OmniBench](https://huggingface.co/datasets/m-a-p/OmniBench) | HF `m-a-p/OmniBench`, config `default`, split `train` (the published benchmark). Read all three `data/train-0000{0,1,2}-of-00003.parquet` shards. Use embedded audio and image bytes, question, options, answer and index. |
| [WenetSpeech TEST_NET](https://huggingface.co/datasets/TwinkStart/WenetSpeech) | Segmented Mandarin test-net audio (Opus) and references from `TwinkStart/WenetSpeech` (revision `ec930f77`, the UltraEval-Audio redistribution), files `data/test_net-0000{0,1}-of-00002.parquet`, 24,774 utterances as in the official TEST_NET. The official WenetSpeech release is license-gated. |

The builder writes portable media paths under `jsonls/` and extracts embedded media under `media/` relative to the data root. Use `--only sharegpt|libri_test_other|omnibench|wenetspeech_test_net|mas_mix_dataset` to rebuild one manifest. The mixed manifest needs the first three source manifests. It interleaves one ShareGPT image/text, one LibriSpeech audio/text and one OmniBench image/audio/text prompt per round until the shortest stream ends. This is a reconstruction of the release's “balanced mixed dataset”. The release supplies neither its rows nor its exact proportions.

Dense Qwen2.5-Omni-3B needs about three GPU hours for all 24,774 WenetSpeech records, and fake-quantized decoding is roughly 2.5 times slower. To score every 12th record (2,065 utterances) instead, run `awk 'NR % 12 == 1' jsonls/wenetspeech_test_net.jsonl > jsonls/wenetspeech_test_net_every12.jsonl` in the data root, then pass the task `wenetspeech_test_net_every12`.

VL calibration uses the **first N** shipped ShareGPT rows, the last human turn with the image marker and newlines removed, and the named COCO image. VL MBQ includes the GPT caption from that row for gradient supervision and the caption-token reconstruction loss. Other methods use the user prompt. Omni calibration uses the first N OmniBench prompts by default. The release selects prefixes without shuffling. Its OmniBench calibration therefore overlaps the full evaluation and the first 32 SQNR inputs. Omni calibration reads only prompt content, including when regenerating MBQ gradients. The original evaluation prompts, subsets and ASR normalization were unpublished.

### Hugging Face cache for evaluation

| Task argument | HF ID and config | Evaluated split and source shards |
|---|---|---|
| `mmmu_val` | [lmms-lab/MMMU](https://huggingface.co/datasets/lmms-lab/MMMU), default merged subjects | `validation`, `data/validation-00000-of-00001.parquet` |
| `ocrbench` | [echo840/OCRBench](https://huggingface.co/datasets/echo840/OCRBench), default | `test`, `data/test-00000-of-00001.parquet` |
| `vizwiz_vqa_val` | [lmms-lab/VizWiz-VQA](https://huggingface.co/datasets/lmms-lab/VizWiz-VQA), default | `val`, all five `data/val-0000?-of-00005-*.parquet` shards |
| `scienceqa_img` | [lmms-lab/ScienceQA](https://huggingface.co/datasets/lmms-lab/ScienceQA), `ScienceQA-IMG` | `test`, `ScienceQA-IMG/test-00000-of-00001.parquet` |
| `textvqa_val` | [lmms-lab/textvqa](https://huggingface.co/datasets/lmms-lab/textvqa), default | `validation`, `data/validation-0000{0,1,2}-of-00003.parquet` |
| `ppl` | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-2-raw-v1` | Loader reads `train` and `test` from `wikitext-2-raw-v1/{train,test}-00000-of-00001.parquet`. PPL scores the test text in non-overlapping 2,048-token blocks. |

Warm the **datasets cache** using the exact task IDs and all splits of each selected config. lmms-eval opens a DatasetDict before selecting the scoring split. Preserve the printed revisions, resolved filenames, the model download metadata and this HF cache with the experiment. These commands use the repository IDs in the pinned task YAMLs, including IDs which the Hub redirects. [Task definitions at the 0.4 release](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/8895505b3fb087bdfc91cb5f0a1b3a6a6a0c0914/lmms_eval/tasks)

```bash
"$MASQUANT_PYTHON" - <<'PY'
from datasets import load_dataset
from huggingface_hub import HfApi
for repo, config in [
    ("lmms-lab/MMMU", "default"), ("echo840/OCRBench", "default"),
    ("lmms-lab/VizWiz-VQA", "default"), ("lmms-lab/ScienceQA", "ScienceQA-IMG"),
    ("lmms-lab/textvqa", "default"), ("Salesforce/wikitext", "wikitext-2-raw-v1"),
]:
    info = HfApi().dataset_info(repo)
    print(repo, config, info.sha, flush=True)
    ds = load_dataset(repo, config)  # cache the same default revision used by the task
    print(ds, sorted(ds[next(iter(ds))].info.download_checksums or {}), flush=True)
PY
```

## First cluster jobs

From the repository root on the login node, submit one smoke job per model family. Each job collects two calibration examples, trains for one epoch, fits CMC, and evaluates. A value of 0.01 limits lmms-eval to 1% per task. The direct PPL, SQNR, ASR and OmniBench evaluators use two examples or blocks. Look for the Slurm exit status, `mas_parameters.pth`, `adapters.pt`, `ranks.csv`, `sqnr.csv`, `ppl.csv`, `lmms_results.json` and the scored Omni JSON files.

```bash
SMOKE=1 bash scripts/job.sh submit all Qwen2.5-VL-3B-Instruct W4A8 cmc mmmu_val,ppl,sqnr
SMOKE=1 bash scripts/job.sh submit all Qwen2.5-Omni-3B W4A8 cmc mmmu_val,libri_test_other,wenetspeech_test_net,omnibench,ppl,sqnr
```

For the new baselines, submit these four smoke jobs. Each searches on two examples and runs one paper metric. VL MBQ also generates caption gradients. Omni MBQ loads the released 3B gradients. Look for `awq-scales.pt` or `mbq-scales.pt` under the bit configuration, then `lmms_results.json` (VL) or `omnibench.json` (Omni) in the evaluation output.

```bash
SMOKE=1 bash scripts/job.sh submit all Qwen2.5-VL-3B-Instruct W4A16 awq mmmu_val
SMOKE=1 bash scripts/job.sh submit all Qwen2.5-VL-3B-Instruct W4A8 mbq mmmu_val
SMOKE=1 bash scripts/job.sh submit all Qwen2.5-Omni-3B W4A16 awq omnibench
SMOKE=1 bash scripts/job.sh submit all Qwen2.5-Omni-3B W4A8 mbq omnibench
```

The default request is one A100 on GPU80G, one task, and 16 CPUs. The `submit` command requests one hour with `SMOKE=1` and five days otherwise. Set `TIME` to override either limit, up to `5-00:00:00`. Jobs set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`. The script invokes the configured absolute Python path directly. For another allocation use, for example, `PARTITION=GPU40G GPUS=1 bash scripts/job.sh submit eval Qwen2.5-VL-3B-Instruct W4A8 rtn ppl`. The submit mode calculates 16 CPUs per GPU for N=1–4. The paper pipeline runs one model process on one device. Extra allocated GPUs do not shard its calibration or SVD. Use GPU80G first for SQNR, which keeps a floating reference as well as the quantized model.

## Stages and controls

```text
bash scripts/job.sh submit STAGE MODEL BITS METHOD [COMMA_SEPARATED_TASKS]
```

| Stage | Inputs and outputs |
|---|---|
| `scales` | Collect per-channel maxima by modality using `generate_act_scale_shift.py`. |
| `gen_grad` | Generate MBQ gradient statistics from the selected calibration rows. Write `mbq-gradients.pt` under the model, dataset, sample count and attention directory. |
| `search` | Search AWQ or MBQ scales and write `<bits>/<method>-scales.pt`. MBQ reads gradient statistics. |
| `mas` | Load activation maxima and fit `mas_parameters.pth` with `main.py`. `METHOD=uniform` shares a smoothing vector across modalities. |
| `cmc` | Read split MAS parameters. `infer_mas.py` and `quantize/svd_utils.py` collect the Gram matrices, compute whitening and factor the modality residual. Persist adapters and per-projection effective ranks, then delete the whitening matrices (7 to 40 GB per fit), so each CMC job recomputes them. |
| `eval` | Evaluate the named method. CMC reuses adapters when available and builds them from MAS parameters on first use. |
| `dominance` | Use existing activation scales or collect them. Write channel shares and pairwise range ratios. |
| `all` | Run each prerequisite and the selected evaluations in order. RTN and dense evaluate directly. SmoothQuant collects scales. MAS and uniform fit scales. CMC runs all four stages. AWQ searches then evaluates. MBQ first loads or generates gradients. |

`NSAMPLES=128`, `EPOCHS=2`, `RANK_RATIO=0.2`, `LAMBDA_TEXT=1`, `LAMBDA_VISION=1`, `LAMBDA_AUDIO=1` are the defaults, taken from the upstream example scripts. Set `MODALITY_LOSS=paper` to train with Eq. 13. The paper does not identify one rank for every table row. The upstream VL CMC script uses 0.2. The upstream Omni script uses 1.0 (full rank), so the launcher uses 0.2 for Omni as well. Results produced before this change used 0.1. The release floors positive ranks at 32. W4A16 uses asymmetric weight groups of 128. The other configurations use symmetric per-output-channel weights and per-token activation quantization. Every method, dense included, loads the model in BF16 as upstream does. FP16 overflows in dense Qwen2.5-VL-3B decoding.

`RANK_MODE=fixed` uses the release rank rule. Set `RANK_MODE=dynamic` to probe each vision adapter on the first 16 calibration samples (or all available samples for smaller runs). It allocates ranks in blocks of four within the fixed parameter budget. The per-module KL, ranks and parameter counts are in `adapters-allocation.csv` next to `adapters.pt`. `CMC_TARGET=weight` fits the original weight residual. Set `CMC_TARGET=act` to include per-token activation quantization in the vision fit. You can combine both options. For example, `RANK_MODE=dynamic CMC_TARGET=act` adds `-dynamic-act` to the CMC output directory.

`CMC_FACTOR_BITS=16` (default) loads the stored vision and audio factors at their original precision. Set it to 2–15 to balance and fake-quantize the factors at load time using the same `adapters.pt`.

For Qwen2.5-VL, `SALIENCE_GAMMA` blends uniform image-token weights with weights from full-precision attention. The default `0` disables weighting. Set a value up to `1` (for example, `0.5`) to weight the vision term in the release MAS loss and the vision Gram in CMC whitening. Use the same value across stages. Weighted fits have a directory suffix such as `-g0.5`.

`EVAL_PROCS=3` runs three Qwen2.5-VL evaluation processes on each of the job's GPUs (`GPUS`). Process i of n answers the documents with `doc_id % n == i` and saves its answers; a final pass scores them all into `lmms_results.json`. `EVAL_PART=a/b` spreads the processes over b jobs with the same settings: the first job to start fits the adapters, and the last to finish scores all answers. On an A100 80 GB, three processes answer about 1.4 times as many questions per hour as one, with identical answers. `EVAL_BATCH` sets the questions per generate call (default 1, as upstream). Larger batches barely help these image-heavy prompts and change about a fifth of TextVQA answers. `LIMIT=-1` and `LIMIT_MULTIMODAL=1` select full evaluation. `LIMIT` counts raw JSONL records or PPL blocks. SQNR caps at 32 examples. `CALIB_DATA=mas_mix_dataset` selects the reconstructed mix for Omni. `WHITENING=no-white` disables whitening. As in the upstream CMC scripts, Qwen2.5-VL whitens on images without text (`vision-audio-only`), and Qwen2.5-Omni whitens on the MAS dataset. Set `WHITENING=text-vision` to whiten Qwen2.5-VL on the image tokens of the image–question samples. In both cases the statistics cover image tokens only. Dynamic-rank probes always use samples with text after the image. Salience weights the whitening only when the whitening samples contain text. The launcher passes paths explicitly. Direct Python entry points also accept `--model`, `--data-root` and `--attn_implementation`, defaulting from `MASQUANT_MODEL`, `MASQUANT_DATA_ROOT`, and `MASQUANT_ATTN`.

For Qwen2.5-VL evaluation, set `VISION_CACHE=<dir>` to share exact image embeddings across jobs, methods and bit widths. `FAST_AQ=1` uses a fused CUDA kernel for symmetric, ungrouped BF16 per-token activation quantization at 6 or 8 bits. On first use it checks both precisions against PyTorch and stops on any mismatch. `EVAL_PROFILE=1` logs average milliseconds per question for CPU preprocessing, image encoding or cache access, and the rest of generation. All three options default to off.

Each submission gets an output tree under `MASQUANT_OUTPUT_ROOT/<Slurm job ID>`. To share artifacts across stages, **export the same RUN_ID** and keep model, data, precision, attention, sample count, epochs, loss mode and loss weights consistent. Finish producer jobs before submitting dependent stages, or use Slurm `--dependency=afterok:<job-id>`. Use a new run ID when changing the snapshots or raw records. Detailed results and response JSONL are under the method and job ID. Each LMMS metrics file is in the timestamped evaluation log directory.

## Paper tables and figures

Define these variables and the submission function in Bash on the login node. Each command in the table can then be run from the repository root. Tables 1 and 2 use full labeled splits. The upstream examples also show limited evaluations. The exact subset used for each published score is unknown.

```bash
V=Qwen2.5-VL-3B-Instruct
O=Qwen2.5-Omni-3B
bits=(W4A16 W8A8 W4A8 W4A6)
job() { bash scripts/job.sh submit "$@"; }
baseline_rows() {
    for m in "$@"; do
        job all "$m" W4A16 awq
        for b in "${bits[@]}"; do job all "$m" "$b" mbq; done
    done
}
bench() {
    baseline_rows "$@"
    for m in "$@"; do
        job all "$m" W4A8 dense
        for b in "${bits[@]}"; do
            for method in rtn smoothquant cmc; do job all "$m" "$b" "$method"; done
        done
    done
}
```

To submit just the AWQ and MBQ rows, run one command per table.

```bash
baseline_rows Qwen2.5-VL-{3,7}B-Instruct  # Table 1
baseline_rows Qwen2.5-Omni-{3,7}B         # Table 2
```

| Paper item | Command or derivation | Measurement |
|---|---|---|
| Table 1, visual benchmarks | `bench Qwen2.5-VL-{3,7}B-Instruct` | Five lmms-eval metrics in the cache table. Use an unweighted mean of the five percentage accuracies. The OCRBench result in JSON is correct answers divided by 1,000. Multiply it by 100 to get the full-split percentage. |
| Table 2, omni benchmarks | `bench Qwen2.5-Omni-{3,7}B` | MMMU accuracy, two corpus WERs and OmniBench choice accuracy. |
| Table 3, uniform/MAS × fixed/learned | `for e in 0 2; do for method in uniform mas; do EPOCHS=$e job all "$V" W4A8 "$method" textvqa_val,mmmu_val; EPOCHS=$e job all "$O" W4A8 "$method" libri_test_other,omnibench; done; done` | Zero epochs initializes and saves the fixed factors. Two epochs optimize the same initialization. |
| Table 4, modality loss weights | `for pair in 1,1 1,0.5 1,0.1 0.5,1; do LAMBDA_TEXT=${pair%,*} LAMBDA_VISION=${pair#*,} job all "$V" W4A8 mas ppl,mmmu_val,textvqa_val,scienceqa_img; done` | Sweep the text and vision lambda multipliers with the default release loss. |
| Table 5, training epochs | `for e in 1 2 5 10; do EPOCHS=$e job all "$V" W4A8 mas ppl,mmmu_val,textvqa_val,scienceqa_img; done` | Table 5 likely mislabels MMMU as **MMLU**. Its epoch-2 score of 37.8 matches Table 4’s MMMU score at equal lambda weights. |
| Figure 1, motivation | `job dominance "$O" W4A8; for method in smoothquant cmc; do job all "$O" W4A8 "$method" sqnr,ppl; done` | The scales stage saves layer-0, per-channel peak absolute activations for the first prompt. Plot these for panel (a). The evaluation jobs yield per-layer SQNR and test PPL for panels (b) and (c). The paper does not identify its illustrated prompt. |
| Figure 2, smoothing misalignment | `for b in W4A8 W4A6 W4A4; do for method in smoothquant mas; do EPOCHS=0 job all "$O" "$b" "$method" sqnr; done; done` | Unified versus modality-specific initialization, 32 OmniBench prompts, per-layer token SQNR. W4A4 is available for the third curve. |
| Figure 3, architecture | `job all "$V" W4A8 cmc ppl` | Runs the illustrated MAS/CMC workflow. The decoder path is in `quantize/int_linear.py`. |
| Figure 4, dominance and range ratios | `for m in "$O" "$V"; do job dominance "$m" W4A8; done` | `data_analysis/dominance.py` exports modality shares and channel ratios. Ties split a channel's contribution equally. |
| Figure 5, effective rank | `for m in "$V" "$O"; do job all "$m" W4A8 cmc sqnr; done` | `ranks.csv` contains entropy-based effective ranks before and after whitening for each compensated projection and modality. Normalize by the recorded minimum matrix dimension. |
| Figure 6, SQNR versus rank | `for r in 0 0.02 0.04 0.08 0.1 0.2 0.4 0.6 0.8 1; do for w in no-white text-audio-vision; do RANK_RATIO=$r WHITENING=$w job all "$O" W4A6 cmc sqnr; done; done; job all "$O" W4A6 mas sqnr` | `rank_sqnr.csv` gives one point per CMC job. Use the final decoder-layer mean SQNR. The final MAS job supplies the independent-scales reference. Use `job all "$O" W4A6 mbq sqnr` for the MBQ reference. |
| Table 6, analytical decode cost | Evaluate the paper's expressions for hidden size `d`, rank `r`, and `m` extra modalities. Text base gives computation `d` and extra memory `0`. Another base gives `d+2*r*d` and `2*m*r*d`. | The text decode path skips the low-rank products for a single generated token. |
| Table 7, RTX 4090 fused W4A4 latency | Requires the authors' fused kernel and RTX 4090 benchmark. This release contains the fake-quantized PyTorch projections. | Phase 1 supplies accuracy and reconstruction measurements. The published kernel speedup cannot be measured with this release. |

In `sqnr.csv`, each example occupies one row. The last row is the arithmetic mean across examples for each layer. Each example averages token-wise SQNR in dB with the release's noise-power floor of 1e-5. The FP reference uses the same inputs and attention backend. `data_analysis/plot.py` renders the exported measurements. For example, after setting the shell variables below to the CSVs from the relevant jobs, run these commands.

```bash
plot=masquant/data_analysis/plot.py
"$MASQUANT_PYTHON" "$plot" activation figure1a.png "Omni=$ACTIVATION_EXAMPLE_PT"
"$MASQUANT_PYTHON" "$plot" layers figure2.png "Unified W4A8=$SQ_CSV" "MAS W4A8=$MAS_CSV"
"$MASQUANT_PYTHON" "$plot" dominance figure4.png "VL=$VL_DOMINANCE" "Omni=$OMNI_DOMINANCE"
"$MASQUANT_PYTHON" "$plot" ranks figure5.png "VL=$VL_RANKS" "Omni=$OMNI_RANKS"
points=()
for f in "$MASQUANT_OUTPUT_ROOT"/*/"$O"/*/W4A6/*/cmc-*/*/rank_sqnr.csv; do
    label=CMC
    [[ $f == */cmc-no-white-* ]] && label=Unwhitened
    points+=("$label=$f")
done
"$MASQUANT_PYTHON" "$plot" sweep figure6.png "${points[@]}" "MAS=$MAS_SQNR_CSV"
```

Use one sweep per input selection when collecting curve points. The upstream helpers also accept paths directly. `show_act_scale.py SCALES` summarizes tensor ranges, `show_grid_info.py GRAD_FILE` inspects the supplied Omni gradient dictionaries, and `show_sqnr_diff.py CSV1 CSV2` compares last columns. These utilities live in `masquant/data_analysis/`.

## Changes from upstream MBQ

- Both baselines use the imported Qwen projection groups, the 20-point channel-scale grid and the upstream scale-folding functions. Search scores attention, the gated MLP and its down projection on each calibration row with its own attention mask and rotary embeddings. The four paper models use grouped-query attention, so the upstream shape rule skips the attention output scale. [Imported MBQ source](mbq/qmllm/methods/mbq/quantize/auto_scale.py)
- AWQ minimizes squared reconstruction error over all prompt tokens. MBQ minimizes absolute error weighted by each modality’s gradient relative to text. Each ratio has the upstream cross-layer median as its lower bound. Omni adds audio to both the loss and the gradient statistics. The Qwen configs disable distorted inputs, few-shot packing and Pile-val interleaving. The first N framework rows are used directly. No Pile-val download is needed. [Upstream Qwen configs](mbq/configs/qwen2_vl/MBQ_search) · [MBQ paper](https://arxiv.org/abs/2412.19509)
- VL MBQ supervises the final assistant turn of the staged ShareGPT4V conversation. Omni MBQ reads the shipped 3B or 7B gradient dictionary and applies its layer ratio to both attention and MLP. Optional `gen_grad` uses the same gradient hooks on either family and writes separate attention-output and MLP-output statistics. On Omni, non-media prompt tokens supply the text targets. Benchmark answers are excluded. The imported `gen_grad.py` was empty. The upstream hook and median rule are in [pre_quant.py](mbq/qmllm/methods/mbq/quantize/pre_quant.py).
- To reuse a gradient file, set `MBQ_GRADIENTS` to its absolute path for `search` or `all`. For example, after a full Omni `gen_grad` job with a fixed `RUN_ID`, use `MBQ_GRADIENTS="$MASQUANT_OUTPUT_ROOT/$RUN_ID/$O/text-audio-vision-n128-sdpa/mbq-gradients.pt"`. Set a new run ID when changing gradient sources. The original Omni files do not record their calibration row IDs.
- Search quantizes the scaled weight and inversely scaled input with the framework’s configured quantizers. Evaluation folds every named scale, including the up-to-down projection scale, into the dense language decoder before the standard zero-epoch fake-quant evaluation. The MASQuant release’s positional converter replaces the down-projection scale with ones. [Scale search and loading](masquant/quantize/baseline_search.py)
- **These baselines need no extra pip packages.** The launcher imports the vendored search directly. The existing environment supplies PyTorch, transformers 4.52.4, Accelerate and tqdm. The existing evaluation pipeline uses lmms-eval 0.4.0. Skip the upstream MBQ requirements installer and the LLaVA-NeXT and lmms-eval submodules.

## Changes from upstream MASQuant and interpretation

- Raised the pinned transformers from 4.52.0 to the 4.52.4 patch release. In 4.52.0 `from_pretrained` overwrites `device_map` with `None` when no tensor-parallel plan is given, so `device_map='auto'` silently loads every model on the CPU.
- CMC SVDs use the cuSOLVER `gesvd` driver. The default Jacobi driver stalls on the rank-deficient covariances from small calibration sets (7B CMC 33 min → 17 min at two samples). The factorization is the same; effective ranks and PPL matched the default driver within run-to-run noise.
- Replaced private paths, missing JSONL inputs, a nonexistent VL inference script, unsupported `--modalities`, and fixed GPU IDs. The numbered examples now call the shared launcher.
- Fixed the VL calibration processor and nested prompt list, dense VL SDPA projection calls, multi-image handling, and attention selection in both the model loader and the replaced quantized decoder. The Omni benchmark adapter now uses the loaded quantized Thinker.
- Fixed a baseline ambiguity. RTN uses `main.py --mode train --epochs 0`, merged scales initialized to one, and no activation file. SmoothQuant adds `--act-scales` with merged scales, zero epochs, no resume and no LET optimization. Upstream silently ignored that file without `--let`. MAS uses split scales and the `--let` parameter fit. Uniform uses the same optimizer with a shared scale.
- `--modality-loss release` (default) pools masked errors with the upstream weights. `--modality-loss paper` implements Eq. 13 by summing the lambda-weighted mean errors of present modalities.
- LibriSpeech and WenetSpeech prompts use the Qwen2.5-Omni speech-recognition system prompt "You are a speech recognition model." with "Transcribe the English audio into text without any punctuation marks." or "请将这段中文语音转换为纯文本，去掉标点符号。" With the virtual-human system prompt the dense model chats about the audio instead of transcribing it. The mixed calibration manifest inherits the LibriSpeech prompt.
- Added generation scoring behind `--eval_omni_task`. `scripts/score_omni.py` reproduces the WER of Qwen2-Audio `eval_audio/evaluate_asr.py`, the protocol Qwen2.5-Omni ASR results are usually checked against: corpus edit distance over total reference tokens. English applies the Whisper English and basic normalizers and scores words. Mandarin applies the speechio `cn_tn` normalizer and scores characters. The normalizers are copied unchanged into `scripts/qwen2_audio_eval/`. OmniBench expects a leading option letter. The paper does not state its ASR normalization.
- Fixed limited-PPL normalization, an extra zero SQNR column, tuple indexing of hidden states, truncated Omni visual answers and lmms-eval CLI context. CMC handles singular calibration matrices with a pseudoinverse. Its adapter files retain inference precision. Effective ranks and sweep points are machine-readable.
- MiniCPM-V-2.6 remains an upstream experimental path with placeholder vision-token handling. Its metrics are outside this Qwen run matrix.

## License

Apache License 2.0 ([LICENSE](LICENSE)), the license of the upstream MASQuant release. Vendored code keeps its own license: `mbq/` is MIT ([mbq/LICENSE](mbq/LICENSE)); `scripts/qwen2_audio_eval/` holds the openai/whisper normalizers (MIT) and speechio `cn_tn.py` (Apache-2.0), see [SOURCE.md](scripts/qwen2_audio_eval/SOURCE.md).
