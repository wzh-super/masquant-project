# 超算补充实验

主表以 3B 模型为主。这里补充 7B 模型、全量语音测试、早期调试、动态秩逐题输出和测速记录。查看 [原有主表](README.md)、[文件索引](archive.csv)、[Omni 评分明细](omni_scores.csv) 和 [MAS 训练记录](mas_training.csv)。

## 可以引用的全量结果

Qwen2.5-VL-7B-Instruct 使用 W4A8、固定秩比例 0.1 和 128 条校准样本，训练 2 轮。五项等权均分按未舍入的指标计算。

| 模型与作业 | MMMU | OCRBench | VizWiz | ScienceQA-IMG | TextVQA | 均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [VL-7B MASQuant](raw/17744634/lmms_results.json)（17744634） | 42.2 | 62.8 | 67.6 | 81.4 | 73.7 | 65.55 |

下面是早期 **FP16 原始模型** 用 FlashAttention 2 跑出的结果。LibriSpeech 按英文词计算错误率，WenetSpeech 按中文字计算错误率。两者均为越低越好。MMMU 和 OmniBench 为准确率。各项单位均为百分比。

| 模型 | LibriSpeech 2,939 条 | WenetSpeech 24,774 条 | MMMU 900 题 | OmniBench 1,142 题 |
| --- | ---: | ---: | ---: | ---: |
| Omni-3B | [4.52](raw/17722845/libri_test_other.json) | [6.14](raw/17722846/wenetspeech_test_net.json) | [44.56](raw/17722848/lmms_results.json) | [42.38](raw/17722847/omnibench.json) |
| Omni-7B | [3.45](raw/17722849/libri_test_other.json) | [5.59](raw/17722850/wenetspeech_test_net.json) | [48.33](raw/17722852/lmms_results.json) | [48.42](raw/17722851/omnibench.json) |

主表的原始模型使用 BF16，WenetSpeech 每 12 条抽 1 条，共 2,065 条。比较量化方法时应使用主表中的同条件对照。早期 SDPA 另有完整的 LibriSpeech 结果，见 [3B](raw/17722499/libri_test_other.json) 和 [7B](raw/17722503/libri_test_other.json)。

## 调试结果与中断范围

- **语音评分。** 早期脚本对英文做基础清洗，对中文用 jieba 分词。现行脚本使用 Qwen2-Audio 规范化，中文按字计分。10 份早期评分用[历史脚本](https://github.com/wzh-super/masquant-project/blob/2e7522311348c8d8ff5818d717484a3e6d867f34/scripts/score_omni.py)复核。前 300 条重算后，Omni-3B 的 LibriSpeech 和 WenetSpeech 分别为 6.41%、7.56%，Omni-7B 分别为 5.10%、7.16%（作业 17721918、17721919）。这两项作业随后在 OmniBench 中断。
- **不完整评测。** SDPA 的两次 WenetSpeech 只生成了 7,720 和 6,797 条，OmniBench 两次各生成 680 条。RTN 和 SmoothQuant 也有中断输出。以评分明细中的 `samples` 为准。显著性加权 W4A6 在取消前仅留下 [OCRBench 632/1000](raw/17785440/ocrbench_results.txt) 和有效秩，不能填作五项均分。
- **小样本检查。** 文件索引中 `smoke` 表示小样本流水线测试。包含 [默认 CMC](raw/17777098/)、[动态秩加激活感知补偿](raw/17777099/)、[显著性加权](raw/17777100/) 和 [单独动态秩](raw/17777443/)。这些实验的 VL 评测仅抽取约 1% 的题，OCRBench 仍按 1,000 题作分母，分数不适合与全量比较。

## 训练、补偿矩阵和测速

[MAS 训练记录](mas_training.csv)汇总了 20 个作业的 940 条逐层记录，包括轮次、损失、梯度范数和截至该轮的峰值显存（MiB）。训练结束后仍可能发生评测中断，作业状态见文件索引。

- **动态秩。** [秩比例 0.2 的预算](raw/17797601/)和[秩比例 0.1 的预算](raw/17797603/)各有 6 个答案分片，每组 13,236 题，无重复题号或空答案。最终成绩用目录顶层的 `lmms_results.json`。子目录 `shards/` 是进程局部结果，不能直接平均。两组各由两个作业共享拟合，按最终打分作业归档。
- **补偿误差。** [逐列量化](raw/17777143/measurements.txt)与[分组量化](raw/17777174/measurements.txt)保留相对误差的中位数、均值和最大值。491 和 245 MiB 是按参数位数估算的存储量。INT8 任务评测使用伪量化。
- **测速。** [单进程](raw/17793461/timing/)的批大小为 1 时约 0.88 题/秒。[三进程](raw/17793542/timing/)各自批大小为 1 时合计约 1.26 题/秒，和单进程重合的 320 道题回答全部一致。吞吐量用合计题数除以最慢进程的秒数。首次作业完成单进程测试后，多进程阶段失败。这里测的是 TextVQA 评测吞吐量。另附 [SVD 求解器记录](raw/17711954/measurements.txt)。

## 如何核对归档

[文件索引](archive.csv)逐行列出超算结果相对路径、Slurm 状态、仓库路径和 SHA-256。作业状态覆盖整项作业，已完成的单项指标仍保留。275 个源文件中，65 个复用已有内容，208 个补入仓库，2 个空文件只留记录。另有 3 份日志摘录。作业 17722502、17722506 显存不足，17744631 在计算时出现非有限值，三者没有可用评分。原始数据集、模型、训练检查点和缓存按 [复现步骤](../README.md) 另行准备。

新增 OmniBench 记录保留题号、选项答案和模型输出。新增语音记录保留样本 ID、模型输出、编辑距离和参考长度，省去提示词、媒体路径和参考转写。按整个文件求和后，用总编辑距离除以总参考长度，再乘 100 得到当前错误率。若要重新运行 [评分脚本](../scripts/score_omni.py)，先按 ID 从对应数据集补回 `reference`。动态秩评测的 6 条回答中，疑似联系方式已替换为占位符，汇总分沿用原始输出的评分。

[Omni 评分明细](omni_scores.csv)中，`current_pct` 为现行口径，`original_pct` 为作业原始结果。标为 `unscored` 的 6 份中断输出仅按已生成样本重算，空文件不计分。
