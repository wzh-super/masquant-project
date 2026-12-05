# SaRA-MASQuant：面向《视觉与语言》大作业的复刻与优化执行规划

> [!IMPORTANT]
> **致执行 AI（Execution Agent）的任务指令说明**：本规划书是一份可直接落地编码与实验的技术规范（Specification）。你的目标是基于阿里云开源仓库 [alibaba/EfficientAI](https://github.com/alibaba/EfficientAI) 中的 `masquant` 模块与本地论文 [MASQuant.pdf](MASQuant.pdf)，先完成基准复刻，再以最小侵入式代码改动实现 **SaRA-MASQuant（Salience-guided & Rank-Adaptive MASQuant）**——融合**方向一（视觉显著性引导的平滑与白化）**与**方向二（跨层/跨模块奇异值谱动态秩分配）**，并输出完整的消融实验表格与论文级可视化图表。

---

## 1. 项目定位与整体故事线（Storyline）

### 1.1 原论文短板精准溯源
[MASQuant.pdf](MASQuant.pdf) 通过 **MAS（模态感知平滑）** 和 **CMC（跨模态低秩补偿）** 解决了跨模态激活量级失配问题，但在空间（Token 级）和深度（Layer/Module 级）两个维度均采用了粗放的**均匀假设**：

1. **空间维度缺陷（对应方向一）**：
   - **实验反常证据**：原论文第 6 页 Table 1（`Qwen2.5-VL-3B`）中，MASQuant 在偏文本逻辑推理的 MMMU 上大幅领先 MBQ（`W4A8`: 46.7 vs. 41.2），但在依赖局部细粒度视觉特征的 **TextVQA**（`W4A8`: 69.2 vs. 73.4，落后 **4.2 分**；`W4A6`: 65.3 vs. 69.1，落后 **3.8 分**）和 **VizWiz**（`W4A8`: 62.7 vs. 65.0；`W4A6`: 56.2 vs. 60.5，落后 **4.3 分**）上显著退化。
   - **根因**：原论文公式 (14) 的 MAE 重构损失与公式 (23) 的视觉激活协方差矩阵将所有图像 Patch Token 等权对待。海量冗余背景 Patch 主导了白化协方差的主奇异子空间，导致真正决定图文问答成败的少量前景/文字 Patch 特征在低秩截断时被当作次要噪声丢弃。
2. **深度维度缺陷（对应方向二）**：
   - **实验反常证据**：原论文第 4 页 Figure 2 与第 7 页 Figure 5 表明，不同 Transformer 层（Layer 0–35）及不同投影模块（`q/k/v/o` vs. `gate/up/down`）的 SQNR 退化幅度（从 20 dB 跌至 3 dB）和白化后有效秩比例（0.18 至 0.45+）差异悬殊；但原论文在全模型所有线性层一刀切采用固定秩比例（Uniform Rank Ratio，如全局固定 `0.02`），造成浅层/低冲突模块参数浪费，而深层/高冲突模块补偿不足。

### 1.2 联合优化框架：SaRA-MASQuant
我们将方向一与方向二深度耦合为一个**双层资源自适应分配框架（Bi-Level Adaptive Framework）**，且**保持推理期总参数量、总显存、Decoding 阶段零额外延迟与原版 MASQuant 100% 一致**：

```mermaid
flowchart LR
    A["多模态校准集 (Image + Text)"] --> B["跨模态注意力提取器 (提取视觉 Token 显著性 w_t)"]
    B --> C["方向一: 显著性加权 MAS (优化各模态对角平滑矩阵 S_m)"]
    C --> D["方向一: 显著性加权白化 SVD (生成各层候选低秩谱与归一化收益)"]
    D --> E["方向二: 全局奇异值背包分配器 (在同等总参数预算下动态分配各层秩 r_m)"]
    E --> F["统一伪量化推理引擎 (共享 Q(S_t W) + 动态秩旁路 L1 L2)"]
```

---

## 2. 数学设计规范（Mathematical Specification）

> [!WARNING]
> **矩阵转置约定提醒**：[MASQuant.pdf](MASQuant.pdf) 采用行向量右乘约定 $\mathbf{Y} = \mathbf{X}\mathbf{W}$，其中激活 $\mathbf{X} \in \mathbb{R}^{N \times D_{\text{in}}}$，权重 $\mathbf{W} \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$。而在 PyTorch `nn.Linear` 中，`layer.weight` 的形状为 `(D_out, D_in)`，即 $\mathbf{W} = \text{layer.weight}^\top$。实现 SVD 与平滑矩阵乘法时务必严格对齐维度，并在单元测试中做前向等价性断言！

### 2.1 方向一：视觉显著性引导的平滑与白化（Salience-Guided MAS & Whitening）

#### 步骤 1.1：兼容 SDPA / FlashAttention 的轻量跨模态显著性提取
在校准集前向传播经过第 $l$ 个 Transformer Block 的 Self-Attention 时，无需开启全序列 `output_attentions=True`（避免长序列显存爆炸或与 `sdpa` 冲突），仅截取旋转位置编码（RoPE）之后的**图像后文本 Query** 与**视觉 Key** 计算子块注意力：

1. 对单条校准样本 $b$，设视觉 Token 索引集合为 $\mathcal{I}_{v,b}$（长度为 $M_b$），位于视觉片段之后的文本 Token 索引集合为 $\mathcal{I}_{t,b}^{\text{post}}$（若为空则退化为视觉 Token 自注意力的列均值或特征 L2 范数）。
2. 计算多头平均的跨模态注意力得分（在 GQA 展开后对头维度 $H$ 和文本查询维度求均值）：
   $$\tilde{a}_{b,t}^{(l)} = \frac{1}{H \cdot |\mathcal{I}_{t,b}^{\text{post}}|} \sum_{h=1}^{H} \sum_{q \in \mathcal{I}_{t,b}^{\text{post}}} \text{Softmax}_{k \le q}\left(\frac{\mathbf{Q}_{h,q}^{(l)} (\mathbf{K}_{h,k}^{(l)})^\top}{\sqrt{d_h}}\right)_{t}, \quad t \in \mathcal{I}_{v,b}$$
3. **跨层指数移动平均（Layer-wise EMA）**（抑制最浅层注意力噪声，默认 $\beta_{\text{ema}} = 0.5$）：
   $$\bar{a}_{b,t}^{(l)} = \beta_{\text{ema}} \bar{a}_{b,t}^{(l-1)} + (1 - \beta_{\text{ema}}) \tilde{a}_{b,t}^{(l)}, \quad (\bar{a}_{b,t}^{(0)} = \tilde{a}_{b,t}^{(0)})$$
4. **样本内均值归一化与均匀先验插值（防止协方差矩阵秩亏的关键设计！）**：
   先将单张图像内的视觉显著性归一化到均值 1：
   $$\hat{a}_{b,t}^{(l)} = \frac{\bar{a}_{b,t}^{(l)}}{\frac{1}{M_b} \sum_{j \in \mathcal{I}_{v,b}} \bar{a}_{b,j}^{(l)} + \epsilon}$$
   再与均匀权重 `1.0` 做凸组合，并对极端峰值做上界截断（默认超参 $\gamma = 0.5$，$c_{\max} = 5.0$）：
   $$w_{b,t}^{(l)} = (1 - \gamma) \cdot 1.0 + \gamma \cdot \min\left(\hat{a}_{b,t}^{(l)}, c_{\max}\right)$$
   - **性质验证**：当 $\gamma = 0$ 时，$w_{b,t}^{(l)} \equiv 1$，算法严格退化为原版 MASQuant；当 $0 < \gamma < 1$ 时，所有背景 Token 至少保留 $(1-\gamma)$ 的基础权重，严格保证后续视觉协方差矩阵满秩良态，同时前景关键 Token 获得最高 $1 - \gamma + \gamma c_{\max}$ 倍聚焦权重。

#### 步骤 1.2：显著性加权 MAS 平滑因子优化
拼接所有校准样本的视觉激活得到 $\mathbf{X}_v \in \mathbb{R}^{N_v \times D_{\text{in}}}$ 及其对应权重向量 $\mathbf{w}_v \in \mathbb{R}^{N_v}$（构造对角矩阵 $\mathbf{D}_w = \text{diag}(\mathbf{w}_v)$，文本模态保持单位权重）。将原论文公式 (14) 中非文本模态的重构损失升级为显著性加权 MAE 损失：

$$\mathcal{L}_{\text{w-MAE}}(\mathbf{S}_v) = \frac{1}{N_v D_{\text{out}}} \sum_{t=1}^{N_v} w_{v,t} \left\| Q(\mathbf{x}_{v,t} \mathbf{S}_v^{-1}) \cdot Q(\mathbf{S}_v \mathbf{W}) - \mathbf{x}_{v,t} \mathbf{W} \right\|_1$$

其余优化设置保持与原论文一致（初始值按公式 12 计算，$\lambda_t = \lambda_v = 1.0$，训练 2 个 epoch）。

#### 步骤 1.3：显著性加权白化与全量化感知残差分解（升级定理 2）
设平滑后的视觉激活为 $\tilde{\mathbf{X}}_v = \mathbf{X}_v \mathbf{S}_v^{-1} \in \mathbb{R}^{N_v \times D_{\text{in}}}$，定义显著性缩放激活 $\mathbf{Z}_v = \mathbf{D}_w^{1/2} \tilde{\mathbf{X}}_v$。我们的目标是求解秩不超过 $r$ 的补偿矩阵 $\mathbf{L}$，最小化显著性加权输出误差：

$$\min_{\text{rank}(\mathbf{L}) \le r} \left\| \mathbf{D}_w^{1/2} \left( \tilde{\mathbf{X}}_v \mathbf{L} - \mathbf{R}_v \right) \right\|_F^2$$

这里提供两种残差目标供消融切换（通过配置项 `qa_residual: bool` 控制）：
- **模式 A（对齐原论文公式 22，纯权重残差）**：$\mathbf{R}_v = \tilde{\mathbf{X}}_v \Delta \mathbf{W}$，其中 $\Delta \mathbf{W} = \mathbf{S}_v \mathbf{W} - Q(\mathbf{S}_t \mathbf{W})$。
- **模式 B（全量化感知残差，修复原论文公式 22 与 29 之间的激活量化误差断层，推荐在 `W4A6` 开启）**：
  $$\mathbf{R}_v = \mathbf{X}_v \mathbf{W} - Q(\tilde{\mathbf{X}}_v) \cdot Q(\mathbf{S}_t \mathbf{W})$$
  此时通过最小二乘投影得到等效目标矩阵 $\Delta \mathbf{W}_{\text{eff}} = (\mathbf{Z}_v^\top \mathbf{Z}_v + \lambda_{\text{reg}}\mathbf{I})^{-1} \mathbf{Z}_v^\top (\mathbf{D}_w^{1/2} \mathbf{R}_v)$，模式 A 是其在无激活量化误差时的特例。

**数值稳定的白化分解步骤（必须使用 `torch.float64` 执行）**：
1. 计算加权协方差矩阵 $\mathbf{\Sigma}_w = \mathbf{Z}_v^\top \mathbf{Z}_v = \tilde{\mathbf{X}}_v^\top \mathbf{D}_w \tilde{\mathbf{X}}_v \in \mathbb{R}^{D_{\text{in}} \times D_{\text{in}}}$。
2. 对对称半正定矩阵 $\mathbf{\Sigma}_w$ 使用 `torch.linalg.eigh` 分解（比 `svd` 快且对称性更好）：$\mathbf{\Sigma}_w = \mathbf{P} \mathbf{\Lambda} \mathbf{P}^\top$。
3. **特征值阻尼截断（防止逆矩阵数值爆炸）**：令 $\lambda_{\max} = \max_i \Lambda_{ii}$，将所有特征值下界截断为 $\tilde{\Lambda}_{ii} = \max(\Lambda_{ii}, \delta \cdot \lambda_{\max})$，其中 $\delta = 10^{-6}$。
4. 构造白化矩阵与逆白化矩阵：
   $$\mathbf{T}_w = \tilde{\mathbf{\Lambda}}^{1/2} \mathbf{P}^\top, \quad \mathbf{T}_w^{-1} = \mathbf{P} \tilde{\mathbf{\Lambda}}^{-1/2}$$
5. 对白化残差矩阵做 SVD 分解：
   $$\mathbf{U}, \mathbf{\Sigma}, \mathbf{V}^\top = \text{SVD}\left(\mathbf{T}_w \Delta \mathbf{W}\right)$$
   其中奇异值按降序排列 $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$。若分配给当前模块的秩为 $r$，则最优低秩补偿矩阵对为：
   $$\mathbf{L}_1 = \mathbf{T}_w^{-1} \mathbf{U}_{:, :r} \in \mathbb{R}^{D_{\text{in}} \times r}, \quad \mathbf{L}_2 = \text{diag}(\sigma_{1:r}) \mathbf{V}_{:, :r}^\top \in \mathbb{R}^{r \times D_{\text{out}}}$$

---

### 2.2 方向二：跨层与跨模块奇异值谱动态秩分配（Spectrum-Aware Dynamic Rank Allocation）

#### 步骤 2.1：跨层尺度不变的边际收益密度定义
不同层、不同模块（如 `mlp.up` 与 GQA 中的 `self_attn.k`）具有截然不同的输出能量量级和单秩参数成本，**严禁直接将原始奇异值放到一起做全局排序**！

设全模型共有 $M$ 个待量化的线性模块（例如 `Qwen2.5-VL-3B` 共 36 层 × 7 个线性层 = 252 个模块）。对于第 $m$ 个模块（输入输出维度为 $D_{\text{in}}^{(m)}, D_{\text{out}}^{(m)}$）：
1. **归一化输出基准能量**：计算该模块在显著性加权下的理想输出能量：
   $$E_{\text{out}}^{(m)} = \left\| \mathbf{D}_w^{1/2} \mathbf{X}_v^{(m)} \mathbf{W}^{(m)} \right\|_F^2 + \epsilon$$
   每保留一个奇异分量 $\sigma_k^{(m)}$，该模块的**相对均方误差（Normalized MSE，直接决定 SQNR 增益）**减少量为 $(\sigma_k^{(m)})^2 / E_{\text{out}}^{(m)}$。
2. **单秩参数与计算代价**：为模块 $m$ 每增加 1 个秩，新增的低秩矩阵参数量（以及每 Token 乘加计算量比例）为：
   $$c^{(m)} = D_{\text{in}}^{(m)} + D_{\text{out}}^{(m)}$$
3. **单位参数边际收益密度（Marginal Utility Density）**：
   $$\rho_k^{(m)} = \frac{\left(\sigma_k^{(m)}\right)^2}{E_{\text{out}}^{(m)} \cdot \left(D_{\text{in}}^{(m)} + D_{\text{out}}^{(m)}\right)}, \quad k = 1, 2, \dots, r_{\max}^{(m)}$$

> [!TIP]
> **全局最优性理论保证**：由于每个模块内部奇异值天然单调递减（$\sigma_1^{(m)} \ge \sigma_2^{(m)} \ge \dots$），边际收益密度 $\rho_k^{(m)}$ 关于秩 $k$ 严格单调非增，即总相对误差减少量是关于各模块秩 $r_m$ 的可分凹函数（Separable Concave Function）。因此，按 $\rho_k^{(m)}$ 全局贪心选择（Greedy Knapsack）能够严格取得参数预算约束下的全局理论近似最优解！

#### 步骤 2.2：公平总预算对齐与硬件友好步长分配
给定目标平均秩比例 $\alpha_{\text{target}}$（如 `0.01`, `0.02`, `0.05`）：
1. 计算原版固定秩 MASQuant 的全模型精确总低秩参数预算：
   $$B_{\text{total}} = \sum_{m=1}^{M} c^{(m)} \cdot \max\left(1, \left\lfloor \alpha_{\text{target}} \cdot \min(D_{\text{in}}^{(m)}, D_{\text{out}}^{(m)}) \right\rfloor\right)$$
2. 为兼顾 GPU 矩阵乘对齐并控制单模块上界，以粒度 $g = 4$（每次分配 4 个秩为一个候选块，块收益密度取块内 4 个 $\rho_k^{(m)}$ 的均值）构建全局候选池，设置单模块最大秩比例上界 $\alpha_{\max} = \min(4 \cdot \alpha_{\text{target}}, 0.25)$，最小秩下界为 `0`（即允许 $r_m^* = 0$，在前向传播时直接跳过无用旁路！）。
3. 将所有模块的所有候选块按块均值收益密度从大到小排序，依次装入预算桶直至剩余预算不足以装入下一个块，输出最终动态秩配置表 $\{r_m^*\}_{m=1}^{M}$，严格满足：
   $$\sum_{m=1}^{M} c^{(m)} r_m^* \le B_{\text{total}}$$

---

## 3. 防爆显存的单遍校准工程架构（Single-Pass Memory-Safe Pipeline）

> [!CAUTION]
> **关键内存陷阱预警**：`Qwen2.5-VL-3B` 共有 252 个线性层。如果为了做全局秩分配而在内存中保留全部 252 个层的完整未截断 SVD 矩阵，将消耗超过 20 GB 内存导致 OOM；而如果分两遍跑模型校准又会使运行时间翻倍。请严格采用下述**“候选截断缓存 + 离线秒级重切片”**架构！

```python
# 核心架构参考伪代码（供执行 AI 对接 EfficientAI/masquant 代码库）
from dataclasses import dataclass
import torch

@dataclass
class CMCCandidateRecord:
    module_name: str
    d_in: int
    d_out: int
    e_out: float                  # 归一化分母 E_out^(m)
    sigmas: torch.Tensor          # shape: [r_max], float32, CPU
    L1_cand: torch.Tensor         # shape: [d_in, r_max], bfloat16/float16, CPU
    L2_cand: torch.Tensor         # shape: [r_max, d_out], bfloat16/float16, CPU

def compute_salience_cmc_candidate(
    X_v: torch.Tensor,            # [N_v, d_in]
    w_v: torch.Tensor,            # [N_v], 显著性权重 (均值约为 1)
    S_v: torch.Tensor,            # [d_in], 视觉平滑对角向量
    S_t: torch.Tensor,            # [d_in], 文本平滑对角向量
    W: torch.Tensor,              # [d_in, d_out], 原始 FP16 权重 (layer.weight.T)
    quantize_weight_fn,           # 原仓库权重量化函数 Q(.)
    alpha_max: float = 0.12,      # 候选最大秩比例（总 CPU 缓存 < 1.2 GB）
    damping: float = 1e-6,
) -> CMCCandidateRecord:
    device = W.device
    X_v_f64 = X_v.to(device=device, dtype=torch.float64)
    w_v_f64 = w_v.to(device=device, dtype=torch.float64)
    S_v_f64 = S_v.to(device=device, dtype=torch.float64)
    W_f64 = W.to(device=device, dtype=torch.float64)

    # 1. 计算显著性加权理想输出能量 E_out
    Y_ideal = X_v_f64 @ W_f64
    e_out = float(torch.sum((Y_ideal ** 2) * w_v_f64.unsqueeze(-1)).item()) + 1e-12
    del Y_ideal

    # 2. 构造显著性加权平滑激活协方差并执行阻尼 eigh 白化
    X_tilde = X_v_f64 / S_v_f64.unsqueeze(0)
    Z_v = X_tilde * torch.sqrt(w_v_f64).unsqueeze(-1)
    cov = Z_v.T @ Z_v                                       # [d_in, d_in]
    eigvals, P = torch.linalg.eigh(cov)
    eigvals_clamped = torch.clamp(eigvals, min=damping * eigvals.max())

    T_w = torch.sqrt(eigvals_clamped).unsqueeze(-1) * P.T   # [d_in, d_in]
    T_w_inv = P * (1.0 / torch.sqrt(eigvals_clamped)).unsqueeze(0)

    # 3. 计算跨模态权重残差并白化 SVD
    W_q_base = quantize_weight_fn(S_t.unsqueeze(-1) * W).to(torch.float64)
    delta_W = (S_v_f64.unsqueeze(-1) * W_f64) - W_q_base
    U, sigmas, Vh = torch.linalg.svd(T_w @ delta_W, full_matrices=False)

    # 4. 仅截取前 r_max 个候选分量转存至 CPU
    d_in, d_out = W.shape
    r_max = max(4, (int(alpha_max * min(d_in, d_out)) // 4) * 4)
    r_max = min(r_max, sigmas.numel())

    L1_cand = (T_w_inv @ U[:, :r_max]).to(dtype=W.dtype, device="cpu").contiguous()
    L2_cand = (sigmas[:r_max].unsqueeze(-1) * Vh[:r_max, :]).to(dtype=W.dtype, device="cpu").contiguous()

    return CMCCandidateRecord(
        module_name="",
        d_in=d_in,
        d_out=d_out,
        e_out=e_out,
        sigmas=sigmas[:r_max].to(dtype=torch.float32, device="cpu"),
        L1_cand=L1_cand,
        L2_cand=L2_cand,
    )
```

**该架构的巨大工程优势**：
只需运行**一次**校准前向与白化分解，将 `CMCCandidateRecord` 字典保存为磁盘快照（约 1 GB），之后测试任意平均秩预算（`0.01`, `0.02`, `0.05`, `0.08`）或对比“固定秩 vs. 动态秩”时，**无需重新校准模型**，1 秒钟即可完成切片挂载并直接开始下游评测！

---

## 4. 分阶段实施路线图与验收门禁（Milestones & Gates）

执行 AI 必须严格按以下 5 个阶段顺序推进，每通过一个阶段的验收门禁（Gate）再进入下一阶段：

### 阶段 M0：环境搭建、代码摸底与原版基线复刻
1. 克隆 `https://github.com/alibaba/EfficientAI`，安装依赖与 `masquant` 模块，阅读其校准集构造、伪量化算子包装类（QuantLinear）、MAS 训练循环、CMC 白化函数及评测入口（`lmms-eval` 或 `VLMEvalKit`）。
2. 下载或配置目标基座模型 **`Qwen/Qwen2.5-VL-3B-Instruct`**（若显存 ≥ 24GB 充足，后续可加测 `Qwen2.5-Omni-3B` 做泛化加分项）。
3. 跑通 `FP16`、`SmoothQuant (W4A8)` 与 **原版 `MASQuant (W4A8, W4A6)`**，记录在 5 个核心评测集（`MMMU_VAL`, `OCRBench`, `TextVQA_VAL`, `VizWiz_VAL`, `ScienceQA_IMG`）上的基准分数。
- **验收门禁 G0**：原版 `MASQuant (W4A8)` 在 `Qwen2.5-VL-3B` 上的平均准确率与论文 Table 1（`64.7%`）偏差在合理校准随机波动范围内（±1.5% 以内），且固定全局随机种子以保证后续所有消融 100% 可复现。

### 阶段 M1：实现方向一（视觉显著性引导校准与白化）
1. 在校准数据加载与 Block Hook 中准确识别 `Qwen2.5-VL` 的视觉起止特殊 Token（`<|vision_start|>` 与 `<|vision_end|>`），验证模态掩码与原仓库提取的视觉/文本 Token 掩码完全一致。
2. 实现轻量跨模态注意力显著性计算函数（含 Layer EMA 与参数 $\gamma$ 插值），暴露命令行参数 `--salience_gamma`（默认 `0.5`）与 `--qa_residual`（默认关闭，单独做消融）。
3. 将显著性权重接入 MAS 的重构损失函数与 CMC 的 `compute_salience_cmc_candidate` 函数。
- **验收门禁 G1（退化一致性校验）**：当设置 `--salience_gamma 0.0` 且关闭动态秩时，生成的平滑因子 $\mathbf{S}_m$ 与低秩矩阵误差须与原版代码保持数值等价（评测指标差异 `< 0.1%`）；开启 `--salience_gamma 0.5` 后，重点观察 `TextVQA` 和 `VizWiz` 指标提升。

### 阶段 M2：实现方向二（全局奇异值谱动态秩分配）
1. 实现 `CMCCandidateRecord` 缓存机制与全局贪心背包分配器 `allocate_dynamic_ranks(records, target_rank_ratio, block_size=4)`。
2. 修改量化线性层前向逻辑：当某模块分配到 $r_m^* = 0$ 时，设置 `self.enable_cmc = False`，前向传播直接跳过旁路矩阵乘法；当 $r_m^* > 0$ 时挂载对应切片 `L1[:, :r_m^*]` 与 `L2[:r_m^*, :]`。
3. 导出全模型 252 个线性层的秩分配统计 JSON 文件（供后续画热力图）。
- **验收门禁 G2（严格预算守恒断言）**：在代码中写入硬断言 `assert actual_lowrank_params <= baseline_uniform_lowrank_params`，确保动态分配绝不通过偷加参数量来涨点；同时断言文本模态输入（`m == "text"`）时绝不触发低秩分支。

### 阶段 M3：完整消融实验与超参敏感度评测
固定校准集与随机种子，在 `Qwen2.5-VL-3B` 上完成以下标准实验矩阵：

| 实验编号 | 方法配置 | 量化比特 | 目标平均秩比例 | 核心验证目的 |
| :---: | :--- | :---: | :---: | :--- |
| E0 | Dense Baseline | FP16 | - | 无损精度上界 |
| E1 | SmoothQuant | W4A8 / W4A6 | - | 验证统一平滑失配现象 |
| E2 | Vanilla MASQuant（复刻基线） | W4A8 / W4A6 | 0.02 | 核心对比基准 |
| E3 | MASQuant + 方向一（Salience Only） | W4A8 / W4A6 | 0.02 | 单独验证视觉显著性对细粒度 VQA 的提升 |
| E4 | MASQuant + 方向二（Dynamic Rank Only） | W4A8 / W4A6 | 0.02 | 单独验证跨层动态秩分配在同等预算下的收益 |
| E5 | **SaRA-MASQuant（方向一 + 方向二）** | W4A8 / W4A6 | 0.02 | 完整方法主表结果 |
| E6 | SaRA-MASQuant + 全量化感知残差（可选加分） | W4A6 | 0.02 | 验证低比特激活误差联合补偿效果 |
| E7 | 秩比例扫描（Vanilla vs. SaRA） | W4A6 | 0.01 / 0.02 / 0.05 / 0.08 | 绘制帕累托精度-参数曲线（对标原论文图 6） |
| E8 | 显著性系数扫描 $\gamma \in \{0, 0.3, 0.5, 0.7, 0.9\}$ | W4A8 | 0.02 | 超参数鲁棒性消融（对标原论文表 4） |

### 阶段 M4：自动化生成大作业报告图表与总结文档
编写独立绘图脚本 `scripts/plot_analysis.py`，基于实验日志自动输出 4 张高分辨率（300 DPI PDF/PNG）学术图表：
1. **图 A（空间显著性案例可视化）**：选取 2 张包含小字或小目标的校准/测试图像（如 TextVQA 街景招牌），并排展示“原图 → 提取的跨模态显著性热力图 → 原版 MASQuant vs. SaRA-MASQuant 各 Patch 激活量化重构误差热力图”，直观证明前景关键区域误差显著下降。
2. **图 B（跨层与跨模块动态秩分配热力图）**：横轴为 Transformer Layer `0 ~ 35`，纵轴为 7 个投影模块（`q, k, v, o, gate, up, down`），颜色表示动态分配后的实际秩比例 $r_m^* / \min(D_{\text{in}}, D_{\text{out}})$，直观回应原论文 Figure 5 的有效秩非均匀分布。
3. **图 C（精度/SQNR vs. 平均秩预算曲线）**：横轴为平均秩比例 `0.01 ~ 0.08`，对比原版固定秩与 SaRA-MASQuant 的平均 SQNR 及下游准确率，展示达到相同精度可节省多少倍低秩参数。
4. **图 D（逐层 SQNR 恢复对比图）**：对标原论文 Figure 2，展示逐层输出 SQNR 曲线在引入双层自适应前后的提升。

---

## 5. 常见工程踩坑与兜底预案（Troubleshooting Guide）

1. **视觉与文本混合序列中的动态 Mask 处理**：
   - 在 `Qwen2.5-VL` 的 Prefill 阶段，一条序列内同时包含视觉 Token 和文本 Token（以及可能的视觉合并特殊标记）。修改线性层前向函数时，切勿把整条序列拆散成多次小矩阵乘法再拼回（会导致索引错乱）；应复用原仓库 `masquant` 的 `modality_mask` 索引机制：`out = Q(X_scaled) @ Q(S_t * W)` 全局算一次，再仅抽出 `X_scaled[vis_mask]` 计算 `(X_scaled[vis_mask] @ L1) @ L2` 并通过 `out[vis_mask] += ...` 原地累加。
2. **校准集样本选择**：
   - 如果校准集全部是纯粗粒度描述图片，TextVQA 的显著性特征覆盖可能不足。建议校准集（如 128 条样本）采用均衡多任务混合采样（例如从 COCO Caption、ScienceQA、TextVQA 训练集各随机抽取若干条，与原版基线使用**完全相同的一批校准数据**以确保绝对公平）。
3. **关于底层 CUDA 算子（Nunchaku）**：
   - 原论文第 5.5 节的定制 CUDA 算子仅用于测试 `W4A4` 极限吞吐延迟（Table 7），而核心精度对比实验（Table 1–6）均基于 PyTorch 伪量化（Fake Quantization）完成。本次大作业聚焦算法精度与参数效率优化，**全程在 PyTorch 伪量化层实现即可，无需重新编译底层 C++/CUDA 扩展**；若需汇报理论计算量与访存收益，直接根据原论文 Table 6 公式统计实际激活的 $\sum_m c^{(m)} r_m^*$ FLOPs 和显存字节数即可。
