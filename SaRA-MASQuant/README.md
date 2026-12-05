# SaRA-MASQuant 课程实验

在同一批 2,000 道独立留出题上，固定各投影的秩、只在校准时加入显著性加权，相对相同校准条件下的作者白化对照，W4A6 的五项均分提高 3.855 个百分点，W4A8 的均分变化为 −0.980 个百分点。报告中列出置信区间、另一套发布配方的对照和逐任务结果。[实验报告](results/实验结果.md) · [同位宽对照图](results/figures/upstream/salience-matched-precision.pdf) · [实验计划](masquant_optimization_plan.md)

实验使用 Qwen2.5-VL-3B-Instruct。分数、秩预算与生成原文分别保存在 `results/实验结果.md`、`results/rank_budgets.csv` 和各运行目录的 JSONL 中。每条预测都含样本 ID、输入摘要和得分。完整评测与每项 24 题的预实验独立存放。

## 从 MASQuant 到这组实验

设一层的输出为 $Y=XW$。SmoothQuant 利用恒等式 $XW=(XS^{-1})(SW)$，逐通道压小激活中的极值，把一部分量化难度转移到权重。视觉与文本 token 经过同一组线性层，但两者的极值分布有明显差异。用所有 token 计算一套平滑尺度，数值大的模态就会主导尺度的选择。W4A8 表示权重采用 4 位量化网格、激活采用 8 位量化网格。位数越少，这种折中造成的误差越容易影响输出。

MAS 为文本、视觉分别拟合尺度 $S_t,S_v$，让量化后的解码块输出接近浮点输出。两套尺度会对应两套平滑权重。为共用一套主权重，CMC 选择文本权重 $Q(S_tW)$，再用低秩因子近似视觉侧缺少的部分 $S_vW-Q(S_tW)$。对视觉校准激活做白化，相当于给实际输入中更影响输出的方向更高权重。生成文本时沿用文本主分支，只有视觉 token 执行低秩补偿。论文的 3B 模型在 W4A8 上得到 SmoothQuant 57.4、MASQuant 64.7、FP16 70.1 的五项均分。TextVQA 上 MASQuant 得 69.2，同表 MBQ 得 73.4，说明视觉细节问答仍有改进空间。[论文第 4 节与表 1](https://arxiv.org/html/2603.04800v1)

把视觉激活写作 $A=X_vS_v^{-1}$，视觉侧理想权重与共享量化权重的差写作 $D=S_vW-Q(S_tW)$。同样大小的权重误差，落在校准输入很少激活的方向，和落在经常激活的方向，对输出影响不同。因此作者直接最小化输出误差 $\|A(D-L_1L_2)\|_F^2$。取 $T^\top T=A^\top A$，这个目标就等于 $\|T(D-L_1L_2)\|_F^2$。保留 $TD$ 的前 $r$ 个奇异方向，再变换回原坐标，就得到两个补偿因子。一个 $d_{\rm in}\times d_{\rm out}$ 的完整差值矩阵由 $r(d_{\rm in}+d_{\rm out})$ 个参数近似。最优性对应固定校准激活、给定秩和这项平方误差，问答准确率仍要实测。[公式 22–29](https://arxiv.org/html/2603.04800v1#S4.SS3)

推理时一次输入会同时包含图像和问题文本。文本计算 $Q(X_tS_t^{-1})Q(S_tW)$，视觉计算 $Q(A)Q(S_tW)+AL_1L_2$。两者共用的主权重只存一份。后续自回归每一步送入的是新生成的文本 token，可以跳过视觉旁路。预填充仍要处理视觉补偿，因此论文对预填充、解码和参数量分别讨论。表 2 还展示了模态失配更严重的例子。Omni-3B 的 W4A8 在 LibriSpeech 上用统一平滑时词错率为 77.4，改用 MASQuant 为 3.6，原始浮点模型为 3.9。本次课程实验选择视觉语言 3B 模型。[公式 29、表 2 与表 6](https://arxiv.org/html/2603.04800v1)

本实验改变两件事。第一，根据问题中位于图像之后的文本对各视觉 token 的注意力，对平滑损失和白化协方差加权。第二，在全网总补偿参数预算内，按单位参数能够保留的归一化奇异值能量重新分配秩。E3 和 E4 分别单独改变一件事，E5 同时改变两件事。与同学仓库对照时还须核对秩比例、损失模式和评测划分，其课程默认比例为 0.1，本实验按计划取 0.02。同学的仓库提供了校准、适配器拟合、评测及作业提交入口，已公开的命令本身无法确定某次全量实验的分数。[同学仓库的运行设置](https://github.com/wzh-super/masquant-project#stages-and-controls)

论文表 1 在 3B 模型上给出的五项均分如下。低比特下，MASQuant 相对统一平滑的优势较大。对更强的 MBQ，五项均分接近，任务之间的差距更值得分析。例如 W4A8 的 MMMU 分别为 46.7 和 41.2，TextVQA 分别为 69.2 和 73.4。[原文表 1](https://arxiv.org/html/2603.04800v1#S4.T1)

| 论文方法 | W4A8 五项均分 | W4A6 五项均分 |
| --- | ---: | ---: |
| SmoothQuant | 57.4 | 53.6 |
| MBQ | 64.6 | 59.7 |
| MASQuant | 64.7 | 59.9 |

论文表 1 和表 2 的数据另存为交互图，下载 HTML 后可按模型、位宽和任务切换视图。[论文 PDF](MASQuant.pdf) · [论文指标交互图](results/figures/masquant-paper-benchmarks.html)

论文另在 RTX 4090 上用定制 CUDA 算子测了 7B 模型的 W4A4 预填充性能。序列长 2,048、batch 1、秩比例 0.02 时，FP16 为 191.82 ms，MASQuant 为 72.89 ms，约 2.63 倍。此处 3B 模型的 PyTorch 伪量化实验测量任务分数、重构误差和资源占用，二者的模型、位宽和执行内核分别记录。[原文表 7](https://arxiv.org/html/2603.04800v1#S5.T7)

同学仓库重建了从校准数据到计分的流水线，还补充了 AWQ 和 MBQ 的对照入口。作者在 README 中说明，各方法已在 A100 上用小样本跑通 Qwen2.5-VL-3B、VL-7B 和 Omni-3B，完整论文对照仍在进行。仓库把这类冒烟测试设为两条校准样本、一个 epoch、每项抽取 1%。核查 master 的 e1c19c98 版本，261 个受 Git 跟踪的文件中没有正式评测 CSV、逐题 JSONL、运行日志或 lmms_results 文件。要判断同学某次复现与论文差几分，还需要对应作业目录的五项指标或逐题预测。[同学仓库的固定版本与运行说明](https://github.com/wzh-super/masquant-project/tree/e1c19c98fe9640fca0d23aaa493450f350056dd8)

在获准核对的课程服务器上，已有同一课程项目的副本。它的正式对照表有 328 行，所有行的状态都是 pending，实测分数字段均为空。冒烟目录里能核验三组预测，VL-3B FP16 在 OCRBench 上答对 1/2，Omni-3B FP16 在 OmniBench 上答对 0/2，Omni-7B FP16 在相同两题上答对 2/2。VL-3B W4A8 有平滑参数及补偿器校准目录。这能确认部分校准与计分代码跑通过。两题的浮点评测不足以判断 W4A8 复现精度。[项目副本逐题核对记录](results/peer_smoke_audit.json)

## 在本机复跑

新检出分支后，在 `SaRA-MASQuant` 目录运行以下命令。第一步将确切的数据集版本、128 条校准记录、各投影秩和运行顺序放入脚本所用的目录。后续命令下载并校验公开的评测分片，重建题目清单，重算已有逐题预测的分数和 500 题同位宽对照。软件版本记录在报告中。[依赖与数据版本](results/provenance.json) · [逐题文件校验值](results/prediction_integrity.json)

```sh
python -c "from shutil import copytree; copytree('reproduce/inputs', '.cache', dirs_exist_ok=True)"
python scripts/fetch_bench.py
python scripts/prepare.py
python scripts/prepare.py --output .cache/pilot --limit 24
python scripts/canonicalize_inputs.py
python scripts/matched_precision.py --require-complete
```

重新运行 GPU 推理时，将模型及处理器的固定版本 `66285546d2b821cf421d4f5eb2576359d3770cd3` 下载到 `.cache/models/Qwen2.5-VL-3B-Instruct`，并按图像清单把 128 张原始 COCO train2017 图放入 `.cache/data/coco/train2017`。Windows 上可从本目录执行 `./reproduce/run-experiments.ps1`，它读取 `.cache/experiment-steps.json` 并按任务检查已有输出。[模型固定版本](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) · [校准图像及 SHA-256](reproduce/inputs/data/vl-images-manifest.json) · [实验运行顺序](reproduce/inputs/experiment-steps.json)

本项目的 Windows 环境位于 `.venv/Scripts/python.exe`。基础 PyTorch 采用 CUDA 12.8，设备为 24 GB 的 RTX 5090 D v2。模型、校准图片、轻量数据清单与经过校验的原始分片在 `.cache`。各包版本、模型和数据集版本见 `results/provenance.json`。Linux 可在同样目录结构下使用 CUDA PyTorch 与相同 Transformers 版本。

```powershell
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python scripts/check_math.py
& $python scripts/run_suite.py --scope full --backend upstream --runs E2-w4a8
& $python scripts/check_forward.py
& $python scripts/run_suite.py --scope pilot24 --backend upstream --runs E0 E1-w4a8 E2-w4a8 G1-w4a8 E3-w4a8 E4-w4a8 E5-w4a8
& $python scripts/run_suite.py --scope pilot24 --backend upstream --stage diagnostics --runs E2-w4a8 E5-w4a8
& $python scripts/rank_audit.py
& $python scripts/report.py
& $python scripts/plot_analysis.py --backend upstream
```

`run_suite.py` 默认串行使用一张 GPU，可通过 `--runs` 选择 E0 至 E8 的具体配置。缺少的校准产物会自动生成。正式评测包含 MMMU 900 题、OCRBench 1,000 题、VizWiz 4,319 题、ScienceQA-IMG 2,017 题与 TextVQA 5,000 题。评测中断后使用相同配置重跑，程序会验证逐题摘要并继续。校准按层保存。比较同一组方法时保持种子、分辨率、解码上限、题目集合和批大小一致。

首轮分模态提取行计算的结果保存在 `results/full` 与 `results/pilot24`。复测使用 `--backend upstream`，训练前向直接调用固定版本的 QuantLinear，白化仍采用规划书的 FP64 协方差与相对阻尼。相应结果保存在 `results/upstream-full` 与 `results/upstream-pilot24`。复测的混合推理会给抽出的视觉 token 补零以保持发布版 BF16 GEMM 的形状，纯文本解码直接跳过低秩分支。分数均来自伪量化模型。显存占用与执行时间按本机实际运行记录。

在 24 GB Windows 卡上，长图像序列会触发 WDDM 共享内存分配。全量 OCRBench、TextVQA 和 VizWiz 以完整批次为单位，每累计约 512 题释放整个评测进程，再验证逐题摘要并从下一批继续。每段的完成行号、经过时间、显存分配和预留峰值保存在相应的 `.passes.jsonl` 文件。在同一数据集上比较各方法时，种子、图像、生成规则和计分器均相同。

## 实现与核验

- `sara/fit.py` 依次处理 36 个解码块，在完整的 128 条图文输入上训练平滑参数。每层收集共享输入的协方差，只缓存截断的低秩候选。显著性采用图像之后文本查询对所有因果可见键的注意力，在各层间做 EMA。
- `sara/core.py` 实现带权重构、白化与跨模块秩分配。候选和统计均来自实际模型。SVD 通过较小一侧的对称特征分解实现，计算采用 FP64，投影因子落盘采用 BF16。在 W4A6 使用 `--qa_residual` 可切换为包含激活量化误差的残差目标。
- `--floor 32` 对齐开源代码的最小正秩。`--floor 1` 对齐规划书的预算公式。预算只计六种实际拥有 CMC 的投影，导出的 252 项同时列出 36 个秩为零的 down 投影。
- `scripts/diagnostics.py` 在预先选定的 TextVQA 样本上对比 BF16 参考模型，保存逐层逐 token SQNR、原始信号/误差能量及第 18 层的 patch RMSE。图中的注意力和误差图均来自前向计算。
- `scripts/eval.py` 在未修改的 Hugging Face 语言解码器结构上挂载伪量化投影。视觉编码器与输出头保留浮点。重复评测可缓存完全相同的一批输入的视觉嵌入，缓存默认存于 `D:/Work/masquant-vision-cache`，可用 `--vision-cache` 指定位置。`--fast-aq` 仅融合 BF16 激活伪量化的逐元素操作，每次启用时先与上游实现逐元素比对。
- `--method reference` 通过开源的 `QuantLinear.forward_mas_infer` 测试相同平滑参数和补偿因子的推理路径。`--loss release` 可单独测试发布示例的损失加权。正式比较默认采用规划书的两个模态等权损失。
- `scripts/run_suite.py --scope pilot24 --backend upstream --runs release-cmc-same-input` 固定同一份已训练的平滑尺度、题目和预算，改用发布版的 BF16 协方差与直接 SVD。`release-example-r0.02` 和 `release-example-r0.2` 另外采用发布示例的训练损失与仅图像白化输入。
- `--unweighted-cmc release` 显式选择严格的 γ=0 退化路径。在这个模式下，无显著性权重时调用发布版白化算术，启用显著性后使用带阻尼的 FP64 加权白化。用 `--runs E2-w4a8 G1-w4a8` 可以对照本机和上游原始推理。默认的 `--unweighted-cmc plan` 让有权重与无权重的消融都沿用 FP64，以单独测量显著性效果。选择和已有预测的校准摘要均记录在相应运行中。
- `scripts/run_gated_full.py` 在完整五项基线上核验 G0。两项发布算术对照均固定 0.02 的秩比例，首选发布示例的损失与白化输入，另一项沿用计划的模态等权和图文输入。满足 64.7 ± 1.5 分后，再用完整五项逐任务比较同组原始 QuantLinear 与课程推理，最大绝对差需小于 0.10 分。通过两项检查后运行正式 E0–E8 全量矩阵。0.2 秩的结果单独用于测量预算敏感性。原始配置、分数与判定写入 `results/milestones.json`。
- 第 1 块是从零编号的第二个解码块。12 张 TextVQA 诊断图显示，在该块动态分配把 gate 和 up 的秩都从 40 压到 4，视觉 SQNR 急降。补充对照 `protected-mlp-w4a8` 先在原预算中给这两个投影各保留 40 秩，其余分配规则完全相同。`scripts/run_suite.py --scope holdout100 --backend upstream --stage both --runs E2-w4a8 E5-w4a8 protected-mlp-w4a8` 在与选层诊断零重叠的 500 道题上作三方配对比较，另取其中 12 张图复核 SQNR。按数据源固定排列选每项第 25 至 124 题，保留 13,236 题正式运行的完整批次和任务生成设置。分数存于 `results/upstream-confirm100`。选层规则、实际预算和各任务样本摘要见 [复测协议](results/protected_mlp_protocol.json)。
- 在 W4A6 上复用同样两个投影、各 40 秩的下限和原总预算。将上一条命令的三个运行名称改为 `E2-w4a6 E5-w4a6 protected-mlp-w4a6` 即可复跑。两种位宽的配对比较使用同一批 500 道题。图 D 展示这批题中 12 张留出 TextVQA 图的逐层误差，图 C 的误差带来自逐图或按任务逐题抽样的 95% 区间。[W4A6 迁移协议](results/protected_mlp_w4a6_protocol.json)
- `scripts/rank_optimum.py upstream-w4a8-g0` 在真实奇异值谱上枚举三种参数成本，给出可行秩范围内的精确最优值。`scripts/audit_mmmu.py` 使用相同生成文本，对照官方 MMMU 开放题评分与 lmms-eval 0.4.0。两项均可在 CPU 上完成。
- `scripts/run_suite.py --scope full --backend upstream --published-decoding --tasks mmmu --runs release-example-r0.02` 在完整 900 道 MMMU 上复核作者评测封装的三个设置，逐题生成、上限 128 个新 token、多图题只取首图。结果单列在 `results/published-protocol-full`，可与同一份 0.02 秩模型的课程设置逐题对照。
- `scripts/run_suite.py --scope holdout100 --backend upstream --runs release-quantlinear-w4a8 release-quantlinear-w4a6 E3-w4a8 E4-w4a8 E3-w4a6 E4-w4a6` 用作者的原始 QuantLinear 推理及发布版白化复测两种位宽，并在同一组 500 道题上测量仅加显著性和仅改动态秩的效果。运行 `scripts/matched_precision.py --require-complete` 和 `scripts/report.py` 可逐位宽核对校准样本、题目、生成设置与补偿预算，计算各改进相对同位宽基线的差值，并计算两种位宽之间的改进差异。
- 对固定秩显著性单项另做图像去重的 2,000 题验证。`scripts/confirm_salience.py --prepare` 仅从原始题目和图片摘要确定每项 400 题，排除此前用过的图像，保存选题协议。先运行 `scripts/run_suite.py --scope holdout100 --backend upstream --runs release-cmc-same-input-w4a6` 核对发布版因子的推理一致性，再运行 `scripts/confirm_salience.py --run` 与 `scripts/report.py` 生成同压缩强度对照。新题沿用既定的显著性权重、秩和原始父批次。程序核对八组配置的逐题实际批大小。若显存回退导致某批大小不同，按原始题序从对应模型重新生成该批，复测原文保存在 `results/salience-batch-replays`。作者白化以及同数值实现的无加权方案分别作同位宽基线。

上游算法版本为 [EfficientAI 3d32ae4](https://github.com/alibaba/EfficientAI/tree/3d32ae427eec57166ea67f3018cd4568be84496f/masquant)。计分逻辑取自已发布的 [lmms-eval 0.4.0 软件包](https://pypi.org/project/lmms-eval/0.4.0/)。论文主表见 [MASQuant，CVPR 2026](https://arxiv.org/html/2603.04800v1#S4.T1)。
