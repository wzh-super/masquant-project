# 实验结果

主实验汇总表见 [W4A8](figures/w4a8_table.md) 和 [W4A6](figures/w4a6_table.md)。[超算补充实验](supplement.md)收录 VL-7B、Omni 全量语音评测、训练记录、逐题输出、诊断与测速结果，并单列中断和小样本测试。

按作业查找 [原始结果和文件校验值](archive.csv) 或 [Omni 评分明细](omni_scores.csv)。课件在 `slides/`。下面的共同设置适用于主实验。

## 共同设置

- 模型按 BF16 加载，注意力用 FlashAttention 2。
- 校准用 128 条样本，MAS 训练 2 轮，损失用发布代码的形式（`MODALITY_LOSS=release`）。
- 评测用全部题目，一次一道题，最多生成 128 个词，与作者代码一致。
- 除动态秩两行外，下表 MASQuant 的补偿秩都是 0.1，白化用图文数据。仓库默认值已改为作者脚本的设置：秩 0.2，VL 白化只用图像。

## 作业索引

均分为 VL 五项的平均（MMMU、OCRBench、VizWiz、ScienceQA、TextVQA）。Omni 四项依次为 LibriSpeech WER、WenetSpeech WER（每 12 条取 1 条）、MMMU、OmniBench。

| 作业 | 模型 | 位宽 | 方法 | 说明 | 结果 | 代码提交 |
| --- | --- | --- | --- | --- | --- | --- |
| 17772907 | VL-3B | BF16 | 原始模型 | | 均分 70.2 | c7ed73c |
| 17772913 | VL-3B | W4A8 | SmoothQuant | | 均分 61.5 | c7ed73c |
| 17772909 | VL-3B | W4A8 | MBQ | | 均分 65.4 | c7ed73c |
| 17744632 | VL-3B | W4A8 | MASQuant | 秩 0.1 | 均分 61.9 | e1c19c9 |
| 17772911 | VL-3B | W4A8 | 只用 MAS | 撞 24 小时时限，只剩 OCRBench | OCRBench 72.8 | c7ed73c |
| 17777173 | VL-3B | W4A8 | MASQuant + INT8 补偿矩阵 | 复用 17744632 的补偿矩阵，加载时逐列 INT8；目录 `l1l2-17744632` | 均分 61.9 | 7aceada |
| 17797599、17797601 | VL-3B | W4A8 | MASQuant 动态秩 | 补偿参数与秩 0.2 相同；复用 17744632 的平滑系数，白化只用图像；两个作业各答一半题，后完成的打分；目录 `dynrank-17744632` | 均分 62.5 | 292c218 |
| 17797603、17797605 | VL-3B | W4A8 | MASQuant 动态秩 | 同上，补偿参数与秩 0.1 相同 | 均分 62.3 | 292c218 |
| 17772934 | VL-3B | W4A8 | RTN | 输出乱码，只测完 OCRBench 后停止 | OCRBench 0.1（1000 题对 1 题） | c7ed73c |
| 17776909 | VL-3B | W4A6 | SmoothQuant | | 均分 57.2 | c7ed73c |
| 17776910 | VL-3B | W4A6 | MBQ | | 均分 59.5 | c7ed73c |
| 17776911 | VL-3B | W4A6 | MASQuant | 秩 0.1；TextVQA、VizWiz 出现复读 | 均分 48.7 | c7ed73c |
| 17777128 | VL-3B | W4A6 | 方向 B 检查 | 复用 17776911 的平滑系数，在 ShareGPT 第 1001–1032 条留出数据上测末层 SQNR；目录 `bcheck-17776911` | 原补偿 5.70 dB，方向 B 5.71 dB | ca95cb2 |
| 17772908 | Omni-3B | BF16 | 原始模型 | | 4.5 / 6.4 / 44.1 / 42.2 | c7ed73c |
| 17772914 | Omni-3B | W4A8 | SmoothQuant | 撞 24 小时时限，只跑完 LibriSpeech；WenetSpeech 测了 261 / 2065 条 | LibriSpeech 290.2，WenetSpeech* 954.4 | c7ed73c |
| 17772935 | Omni-3B | W4A8 | RTN | 输出乱码，LibriSpeech 测了 2760 / 2939 条后停止 | LibriSpeech* 111.4 | c7ed73c |
| 17772910 | Omni-3B | W4A8 | MBQ | | 5.5 / 8.5 / 37.8 / 37.1 | c7ed73c |
| 17744633 | Omni-3B | W4A8 | MASQuant | 秩 0.1 | 5.6 / — / 34.7 / 33.8 | e1c19c9 |
| 17772915 | Omni-3B | W4A8 | MASQuant | 复用 17744633，只测 WenetSpeech；结果在 `raw/17744633/` 下 | WenetSpeech 10.3 | c7ed73c |
| 17772912 | Omni-3B | W4A8 | 只用 MAS | | 5.8 / 12.7 / 36.7 / 33.6 | c7ed73c |
| 17722847、17722851 | Omni-3B、Omni-7B | FP16 | 原始模型 | 早期 OmniBench 结果，用于检查校准集重叠 | 见 `figures/omnibench_holdout.md` | — |

RTN 在两个模型上都量化崩溃，每题输出乱码直到长度上限，作业已停。没测完的项在汇总表和课件中沿用论文数字，标 †；带 * 的是部分题目上的 WER，逐条输出在对应作业的 `*.jsonl`，可用 `scripts/score_omni.py` 重算。

## 补偿矩阵量化的离线分析

对 17744632 的补偿矩阵逐个量化，比较 L×R 乘积的相对误差（中位数）：

| 方式 | 相对误差 |
| --- | --- |
| INT8，逐列，先平衡 L、R 尺度 | 2.3% |
| INT8，逐列，不平衡 | 3.9% |
| INT8，每 128 个一组 | 1.3% |
| INT4，逐列，平衡 / 不平衡 | 37% / 60% |
| INT4，每 128 / 64 / 32 个一组 | 23% / 20% / 17% |

INT4 误差太大，只对 INT8 做了任务评测（17777173）。

## 文件说明

- VL：`lmms_results.json` 是五项指标，`results/ocrbench_results.txt` 是 OCRBench 分类明细，`submissions/textvqa_submission_*.json` 是 TextVQA 逐题答案。
- Omni：`libri_test_other.json`、`wenetspeech_test_net_every12.json`、`omnibench.json` 是评分结果；`omnibench.jsonl` 是逐题输出。
- `adapters-allocation.csv` 是动态秩给每个投影分到的秩和参数量，并列出固定秩的对应值。
- `ranks.csv` 是每个投影白化前后的有效秩，`sqnr.csv` 是 SQNR 检查结果。
