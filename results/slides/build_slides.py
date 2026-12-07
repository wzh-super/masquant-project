"""用 python-pptx 生成 MASQuant 课程汇报，导出 PDF 和 60 dpi 逐页预览。"""
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PAPER = ROOT / "docs/paper/figures"
OURS = ROOT / "results/figures"
PREVIEW = OUT / "preview"
PPTX = OUT / "masquant_report.pptx"
work = TemporaryDirectory(prefix=".render-", dir=OUT)
scratch = Path(work.name)
os.environ["MPLCONFIGDIR"] = str(scratch / "matplotlib")
os.environ["TMPDIR"] = str(scratch)

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image

mpl.use("Agg")
mpl.rcParams.update({"mathtext.fontset": "stix", "savefig.transparent": True})

W, H = 16, 9
LEFT, RIGHT = .72, 15.28
BLUE, INK, GRAY = "257DE0", "20242A", "515963"
MUTED, RULE, LIGHT, WHITE = "707780", "D4D8DC", "F4F5F6", "FFFFFF"
LATIN, CJK = "Arial", "Microsoft YaHei"
FOOT = "MASQuant 论文解读、复现与改进 · 视觉与语言课程汇报"
PAPER_TITLE = "MASQuant: Modality-Aware Smoothing Quantization for Multimodal Large Language Models"
FIG3 = PAPER / "MASQuant_new.png"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
prs.core_properties.title = PAPER_TITLE
prs.core_properties.subject = "论文解读、复现与改进"
prs.core_properties.author = "视觉与语言课程汇报"
prs.core_properties.last_modified_by = "视觉与语言课程汇报"
prs.core_properties.comments = ""


def color(hexcode):
    return RGBColor.from_string(hexcode)


def style_run(run, size, bold=False, ink=INK):
    run.font.name, run.font.size = LATIN, Pt(size)
    run.font.bold, run.font.color.rgb = bold, color(ink)
    props = run._r.get_or_add_rPr()
    props.set("lang", "zh-CN")
    east = OxmlElement("a:ea")
    east.set("typeface", CJK)
    props.append(east)


def fill_text(frame, content, size, bold=False, ink=INK, align=PP_ALIGN.LEFT,
              anchor=MSO_ANCHOR.MIDDLE, wrap=True, leading=1.08, cited=False):
    frame.clear()
    frame.auto_size, frame.word_wrap = MSO_AUTO_SIZE.NONE, wrap
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for index, line in enumerate(content.split("\n")):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.alignment, p.line_spacing = align, leading
        p.space_before = p.space_after = Pt(0)
        # cited 表格中，括号内的论文值和带 † 的沿用论文值用灰色，与复现值区分。
        for fragment in re.split("(（[^）]*）|[\\d.]+†)", line) if cited else [line]:
            if fragment:
                run = p.add_run()
                run.text = fragment
                gray = cited and (fragment.startswith("（") or fragment.endswith("†"))
                style_run(run, size, bold, MUTED if gray else ink)


def text(slide, x, y, w, h, content, size=21, **style):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_text(shape.text_frame, content, size, **style)
    return shape


def rect(slide, x, y, w, h, fill=WHITE, edge=None, dashed=False):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.shadow.inherit = False
    box._element.xpath("./p:style/a:effectRef")[0].set("idx", "0")
    box.fill.solid()
    box.fill.fore_color.rgb = color(fill)
    if edge:
        box.line.color.rgb, box.line.width = color(edge), Pt(1)
        if dashed:
            box.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        box.line.fill.background()
    return box


def sources(slide, content, y=7.98, h=.44):
    text(slide, LEFT, y, RIGHT - LEFT, h, "来源：" + content, 12.5, ink=GRAY,
         anchor=MSO_ANCHOR.BOTTOM, leading=1.0)


def page():
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(WHITE)
    rect(slide, LEFT, 8.46, RIGHT - LEFT, .012, RULE)
    text(slide, LEFT, 8.55, 12.4, .24, FOOT, 11.3, ink=GRAY)
    text(slide, 14.4, 8.53, .88, .27, str(len(prs.slides)), 12,
         bold=True, ink=GRAY, align=PP_ALIGN.RIGHT)
    return slide


def title(section, claim):
    slide = page()
    text(slide, LEFT, .30, 14.5, .29, section, 15, bold=True, ink=BLUE)
    text(slide, LEFT, .76, 14.65, .68, claim, 34, bold=True)
    return slide


def heading(slide, x, y, w, content):
    text(slide, x, y, w, .40, content, 21, bold=True)


def bullets(slide, x, y, w, items, step=.74, size=21):
    for i, item in enumerate(items):
        row_y = y + i * step
        rect(slide, x, row_y + .16, .07, .07, BLUE)
        text(slide, x + .24, row_y, w - .24, step - .07, item, size,
             anchor=MSO_ANCHOR.TOP)


def note(slide, time, content):
    fill_text(slide.notes_slide.notes_text_frame, f"建议用时 {time}\n{content}", 17,
              anchor=MSO_ANCHOR.TOP)


def add_image(slide, stream, x, y, w, h):
    im = Image.open(stream)
    scale = min(w / im.width, h / im.height)
    iw, ih = im.width * scale, im.height * scale
    if hasattr(stream, "seek"):
        stream.seek(0)
    slide.shapes.add_picture(stream, Inches(x + (w-iw)/2), Inches(y + (h-ih)/2),
                             width=Inches(iw), height=Inches(ih))


def figure(slide, path, x, y, w, h, caption, crop=None):
    source = str(path)
    if crop:
        with Image.open(path) as im:
            source = BytesIO()
            coords = [round(a*b) for a, b in zip(crop, (im.width, im.height)*2)]
            im.crop(coords).save(source, "PNG")
            source.seek(0)
    add_image(slide, source, x, y, w, h - .32)
    text(slide, x, y + h - .30, w, .28, caption, 12, ink=GRAY, align=PP_ALIGN.CENTER)


def equation(slide, latex, x, y, w, h, size=34):
    png = BytesIO()
    math_to_image(f"${latex}$", png, prop=FontProperties(size=size), dpi=300,
                  format="png", color="#" + INK)
    png.seek(0)
    add_image(slide, png, x, y, w, h)


def table(slide, x, y, widths, heights, data, size=18, leftcols=(0,), highlight=(), cited=False):
    tab = slide.shapes.add_table(len(data), len(widths), Inches(x), Inches(y),
                                 Inches(sum(widths)), Inches(sum(heights))).table
    for col, width in zip(tab.columns, widths):
        col.width = Inches(width)
    tab.first_row = tab.banded_rows = False
    for i, (row, values, height) in enumerate(zip(tab.rows, data, heights)):
        row.height = Inches(height)
        for j, value in enumerate(values):
            cell = tab.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(LIGHT if i == 0 else WHITE)
            cell.margin_left = cell.margin_right = Inches(.075)
            cell.margin_top = cell.margin_bottom = Inches(.005)
            fill_text(cell.text_frame, value, size, bold=(i == 0 or i in highlight),
                      ink=(BLUE if i in highlight and j == 0 else INK),
                      align=(PP_ALIGN.LEFT if j in leftcols else PP_ALIGN.CENTER),
                      leading=1.00, cited=cited and i > 0 and j > 0)
            cell.margin_left = cell.margin_right = Inches(.075)
            cell.margin_top = cell.margin_bottom = Inches(.005)
            # 只保留横线，使并列数值便于比较。
            props = cell._tc.get_or_add_tcPr()
            for side in ("L", "R", "T", "B"):
                line = OxmlElement("a:ln" + side)
                line.set("w", "7000")
                if side == "B":
                    solid = OxmlElement("a:solidFill")
                    rgb = OxmlElement("a:srgbClr")
                    rgb.set("val", RULE)
                    solid.append(rgb)
                    line.append(solid)
                else:
                    line.append(OxmlElement("a:noFill"))
                props.append(line)
    return tab


def placeholder(slide, x, y, w, h, label):
    rect(slide, x, y, w, h, WHITE, RULE, dashed=True)
    text(slide, x+.15, y+.08, w-.3, h-.16, label, 20, ink=MUTED, align=PP_ALIGN.CENTER)


def band(slide, x, y, w, h, content, size=20):
    rect(slide, x, y, w, h, LIGHT)
    rect(slide, x, y, .045, h, BLUE)
    text(slide, x+.25, y+.05, w-.47, h-.10, content, size)


def source(n):
    return f"图源：MASQuant 论文图 {n}"


# 1　封面
s = page()
text(s, LEFT, 1.14, 14.5, .45, "CVPR 2026   ·   arXiv 2603.04800", 21,
     bold=True, ink=BLUE)
text(s, LEFT, 2.02, 14.5, 2.12, PAPER_TITLE.replace(" for Multimodal", "\nfor Multimodal"),
     39, bold=True, leading=1.01)
text(s, LEFT, 4.52, 14.5, .70, "论文解读、复现与改进", 34, bold=True)
text(s, LEFT, 5.48, 14.5, .45, "阿里云团队  ·  2026 年 3 月发布预印本，代码已开源", 20, ink=GRAY)
rect(s, LEFT, 6.73, 14.56, .014, RULE)
text(s, 9.1, 7.08, 6.18, .55, "2026-12-08", 21, align=PP_ALIGN.RIGHT)
note(s, "0:30", "这篇论文研究多模态大模型中的通道平滑和训练后量化。先用一个离群值说明为什么需要平滑，再看视觉、文本和音频共用平滑因子时会遇到什么问题。最后对照论文结果与我们的复现实验，讨论改进方向。")

# 2　对称逐 token 量化示例
s = title("量化基础", "一个离群值就能让同一行的小值舍入为零")
heading(s, LEFT, 1.83, 7.2, "按 token 量化的激活矩阵")
data = [["", "通道 1", "通道 2", "通道 3", "通道 4"],
        ["token 1", "0.5", "−1.2", "100", "0.1"],
        ["token 2", "0.8", "0.4", "86", "−0.3"],
        ["token 3", "−0.4", "0.7", "92", "0.2"]]
tab = table(s, LEFT, 2.47, [1.27, 1.16, 1.16, 1.16, 1.16], [.52,.66,.66,.66], data, 20)
for i in range(4):
    for run in tab.cell(i, 3).text_frame.paragraphs[0].runs:
        run.font.color.rgb, run.font.bold = color(BLUE), True
text(s, LEFT, 5.19, 5.92, 1.05, "示例中，3 个 token 的最大绝对值\n都出现在通道 3。", 20, ink=GRAY)
heading(s, 7.10, 1.83, 8.1, "以第一行为例")
bullets(s, 7.10, 2.48, 8.10, [
    "对称 INT4 取整数 −7 至 7。该行的量化步长为 100 / 7 ≈ 14.3。",
    "除以步长 → 四舍五入 → 截断至整数范围 → 乘回步长。",
    "还原后得到 [0, 0, 100, 0]。权重则按输出通道分别确定步长。"
], step=1.14, size=21)
band(s, LEFT, 6.98, 14.56, .94, "7B 个权重按 FP16 存储约需 14 GB，按 INT4 约需 3.5 GB（仅计权重本体）。")
note(s, "1:00", "FP16 每个权重占 2 字节，INT4 占半个字节，支持低精度整数矩阵乘法的硬件还能利用这种表示加速计算。例子里，第一行的最大值决定整行步长，三个小数全部舍入为零。大模型的激活离群值常集中在少数通道，这就给逐通道平滑提供了切入点。")

# 3　通过单通道算例说明公式
s = title("量化基础", "SmoothQuant 在保持乘积的同时缩小激活范围")
equation(s, r"\mathbf{Y}=\mathbf{X}\mathbf{W}=(\mathbf{X}\mathbf{S}^{-1})(\mathbf{S}\mathbf{W})",
         1.8, 1.72, 12.4, .64)
text(s, LEFT, 2.63, 14.56, .49, "S 是逐通道的对角缩放矩阵。取第 i 个通道的因子 s = 10。", 21)
# 蓝色列与蓝色行对应同一个输入通道。
for x, label, axis, calculation in [
    (LEFT, "激活 X 的第 i 列", "column", "100 ÷ 10 = 10"),
    (7.99, "权重 W 的第 i 行", "row", "1 × 10 = 10")
]:
    heading(s, x, 3.50, 6.78, label)
    rows, cols = (3, 4) if axis == "column" else (4, 3)
    dx, dy = 2.04 / cols, 1.26 / rows
    for row in range(rows):
        for col in range(cols):
            selected = col == 1 if axis == "column" else row == 1
            rect(s, x + col*dx, 4.22 + row*dy, dx-.045, dy-.045, BLUE if selected else "E5E8EB")
    text(s, x+2.43, 4.12, 4.01, .42, "该通道的最大绝对值", 17, ink=GRAY)
    text(s, x+2.43, 4.68, 4.31, .66, calculation, 32, bold=True)
text(s, LEFT+.04, 6.02, 14.45, .61, "当 β = 0.5 时，s = √(激活最大绝对值 / 权重最大绝对值)，两侧的范围相等。", 22)
band(s, LEFT, 7.03, 14.56, .91, "可融合的相邻层中，S 预先乘入权重，S⁻¹ 并入前一层 RMSNorm，推理时无需单独缩放。", 20)
note(s, "1:00", "同一通道的激活除以十，再把权重乘以十，完整精度下的线性层输出相同。这样激活和权重的最大绝对值从一百和一，变成十和十，缩放后的两端再分别量化。平滑因子可以提前融合进相邻算子。")

# 4　方法对照
s = title("论文方法对照", "MASQuant 为每种模态单独学习平滑因子")
table(s, LEFT, 1.96, [2.68, 6.47, 5.41], [.65,.91,.91,.91,.91,.98], [
    ["方法", "如何处理量化误差", "平滑因子如何确定"],
    ["RTN", "直接舍入到最近的量化值。", "无平滑因子"],
    ["AWQ", "放大重要通道的权重，主要用于仅权重量化。", "用激活统计量计算，搜索指数 β"],
    ["SmoothQuant", "缩小激活离群通道，放大对应权重。", "用公式计算，固定指数 β"],
    ["MBQ", "在重建误差中为不同模态赋予不同权重。", "按加权误差搜索 β，各模态共用 S"],
    ["MASQuant", "按模态优化重建误差，再补偿跨模态权重差。", "梯度优化，每种模态各有一个 Sₘ"]
], 19, leftcols=(0,1,2), highlight=(5,))
text(s, LEFT, 7.62, 14.56, .35, "依据：MASQuant 论文第 4.1–4.3 节。", 15, ink=GRAY)
note(s, "1:00", "RTN 提供直接舍入的基线，AWQ 和 SmoothQuant 根据统计量计算平滑因子。MBQ 把模态差异纳入重建损失，但最后仍共用一组因子。MASQuant 直接优化各模态自己的逐通道因子。")

# 5　完整的论文图 1
s = title("平滑错位", "同一张卡车图片在两种 W4A8 方案下得到不同答案")
figure(s, PAPER/"Figure1.png", .92, 1.69, 14.16, 5.53, source(1))
band(s, LEFT, 7.32, 14.56, .77, "图中 FP16 与 MASQuant 均回答 Coca-Cola，MBQ + SmoothQuant 回答 Fox。", 21)
note(s, "1:15", "图中问题要求读出卡车上红底白字的品牌，原模型答对了 Coca-Cola。图 1(a) 的注意力输出投影由文本主导，而 MLP 由视觉主导，主导模态会随模块改变。右侧的统一平滑方案把答案改成了 Fox，MASQuant 在同一例子上答对。")

# 6　左侧为两通道例子和定理，右侧为两组测量
s = title("平滑错位", "通道间的模态范围比越不均匀，共用因子的代价越高")
heading(s, LEFT, 1.68, 7.4, "两个通道，文本激活均为 [1, 1]")
text(s, LEFT, 2.22, 7.20, .84, "为说明机制，取各通道的视觉范围作为除数。", 20)
table(s, LEFT, 3.16, [1.70, 2.34, 2.81], [.59,.72,.72], [
    ["范围比", "视觉范围", "缩放后的文本"],
    ["相同", "[100, 100]", "[0.01, 0.01]"],
    ["不同", "[100, 10]", "[0.01, 0.1]"]], 18)
text(s, LEFT, 5.48, 6.85, 1.25, "第二行的文本通道相差 10 倍。按 token 确定步长时，较小通道更容易产生舍入误差。", 20)
band(s, LEFT, 7.01, 6.86, 1.06, "定理 1：在其近似条件下，各通道范围比相同时，SQNR 无损失。", 17)
heading(s, 7.90, 1.68, 7.35, "查询和 MLP 上投影多由视觉主导")
for x, name, model in [(7.93,"fig_2.png","Omni-3B"), (11.65,"modality_dominance_vl.png","VL-3B")]:
    text(s, x, 2.12, 3.52, .32, model, 16, bold=True, align=PP_ALIGN.CENTER)
    figure(s, PAPER/name, x, 2.46, 3.55, 1.98, source(4), crop=(0,0,1,.592))
rect(s, 7.86, 4.50, 7.36, .012, RULE)
figure(s, PAPER/"MASQuant_Introduction_SQNR_per_token_new.png",
       7.85, 4.62, 4.78, 3.58, source(2))
text(s, 12.79, 4.61, 2.46, 3.01, "Omni-3B\n\n32 条样本的逐层平均值。SQNR 越高，量化噪声越小。", 17)
note(s, "1:45", "两个例子的文本完全一样，视觉范围的通道间比例不同，导致第二种缩放拉大了文本通道之间的差距。定理 1 用范围比解释了弱势模态的信号量化噪声比损失，各通道范围比相等时损失为零。图 4 给出主导模态分布，图 2 比较了统一平滑与逐模态最优平滑的逐层 SQNR。")

# 7　图 3(a) 左侧
s = title("模态感知平滑（MAS）", "每种模态用自己的 token 优化重建误差")
heading(s, LEFT, 1.90, 6.05, "按模态拆分通道缩放")
figure(s, FIG3, 1.14, 2.47, 5.26, 4.94, source(3), crop=(.008,.016,.381,.402))
heading(s, 7.10, 1.90, 8.11, "从通道统计量开始学习")
bullets(s, 7.10, 2.57, 8.05, [
    "初始化时，仅用本模态 token 的通道范围计算 SmoothQuant 因子。",
    "用梯度更新各模态的 Sₘ，使量化输出接近原始输出。论文以平均绝对误差衡量偏差。"
], step=1.12, size=21)
text(s, 7.10, 4.99, 8.1, .35, "单个模态 m 的损失（论文式 14）", 17, bold=True, ink=GRAY)
equation(s, r"\mathcal{L}_m=\left\Vert Q(\mathbf{X}_m\mathbf{S}_m^{-1})\,Q(\mathbf{S}_m\mathbf{W})-\mathbf{X}_m\mathbf{W}\right\Vert",
         7.12, 5.50, 8.06, .63)
band(s, 7.10, 6.67, 8.12, 1.13, "各模态的 SₘW 不同。直接部署时，每种模态都要存一份量化权重。", 19)
note(s, "2:00", "左图把文本和视觉 token 分开统计，各自得到一组通道平滑因子。训练从本模态的 SmoothQuant 初始化出发，用校准数据直接更新因子，目标是减小量化前后的输出误差。这样做解决了平滑错位，但同时产生多份量化权重，引出下一步的跨模态补偿。")

# 8　图 3(a) 右侧
s = title("跨模态补偿（CMC）", "共享文本量化权重，用低秩分支补偿视觉残差")
figure(s, FIG3, LEFT, 1.70, 6.71, 4.43, source(3), crop=(.382,.007,.998,.485))
heading(s, 7.83, 1.96, 7.45, "保留一份主权重")
bullets(s, 7.83, 2.60, 7.45, [
    "各模态共用文本量化权重 Q(SₜW)。视觉分支补偿它与视觉目标权重的差。",
    "当主权重为 d × d 时，两个补偿矩阵的形状分别为 d × r 和 r × d。",
    "逐 token 生成文本时只使用主权重，解码阶段无需执行补偿分支（论文表 6）。"
], step=1.25, size=20)
equation(s, r"\Delta\mathbf{W}=\mathbf{S}_v\mathbf{W}-Q(\mathbf{S}_t\mathbf{W})\approx\mathbf{L}_1\mathbf{L}_2",
         .90, 6.24, 6.37, .55)
band(s, LEFT, 7.25, 14.56, .76, "秩比例 r/d：论文图 6 在 0–1 间扫描，作者脚本取 0.2；复现用了 0.2、0.1、0.02 三档", 21)
note(s, "1:00", "使用文本主权重时，视觉目标权重与它之间有一个差矩阵。CMC 用两个小矩阵的乘积近似这项差异，额外参数随秩 r 增加。文本解码不经过补偿分支，因此选文本作为基准模态。")

# 9　定理 2 的适用目标及两条推理路径
s = title("跨模态补偿（CMC）", "白化后截断 SVD，使给定秩下的输出残差最小")
heading(s, LEFT, 1.74, 6.80, "从权重误差转向输出误差")
text(s, LEFT, 2.29, 6.76, .82, "直接分解 ΔW 只逼近权重。白化变换 T 来自校准激活，分解 TΔW 可计入输入方向的权重。", 19)
figure(s, PAPER/"effective_rank_3B.png", .95, 3.34, 6.08, 4.55, source(5))
heading(s, 7.72, 1.74, 7.55, "推理时按 token 选择计算分支")
text(s, 7.72, 2.29, 7.52, .82, "文本只走共享量化路径。视觉额外计算低秩分支，将两路输出相加。", 19)
figure(s, FIG3, 7.72, 3.34, 7.52, 3.72, source(3), crop=(.001,.507,.999,.997))
text(s, 7.72, 7.17, 7.50, .31, "视觉输出（v 表示视觉）", 16, bold=True, ink=GRAY)
equation(s, r"\mathbf{Y}_v=Q(\mathbf{X}_v\mathbf{S}_v^{-1})\,Q(\mathbf{S}_t\mathbf{W})+\mathbf{X}_v\mathbf{S}_v^{-1}\mathbf{L}_1\mathbf{L}_2",
         7.74, 7.63, 7.50, .44)
note(s, "1:30", "如果一个输入方向几乎没有激活，该方向的权重误差对输出的影响就小。定理 2 说明，在给定秩与校准激活的条件下，对加权残差做截断奇异值分解，可以最小化输出残差的平方和。右图的视觉 token 在共享主分支之外多走一条低秩旁路，两项相加得到视觉输出。")

# 10　论文表 1、2、7
s = title("论文结果", "Omni-3B 用 MASQuant 量化后，LibriSpeech 词错误率为 3.6%")
heading(s, LEFT, 1.77, 8.15, "Omni-3B · W4A8（论文表 2）")
text(s, LEFT, 2.23, 8.10, .39, "语音识别报告词错误率（WER），问答报告准确率。", 16.5, ink=GRAY)
table(s, LEFT, 2.89, [1.67,1.69,1.76,1.38,1.56], [.84,.59,.59,.59,.59,.59], [
    ["方法", "LibriSpeech\nWER ↓", "WenetSpeech\nWER ↓", "MMMU\n↑", "OmniBench\n↑"],
    ["原始模型", "3.9", "7.5", "43.3", "43.8"],
    ["RTN","109.7","105.6","28.9","29.7"],
    ["SQ","77.4","94.2","30.0","27.3"],
    ["MBQ","9.5","8.5","27.8","36.7"],
    ["MASQuant","3.6","8.7","36.7","41.4"]
], 17.5, highlight=(5,))
heading(s, 9.00, 1.77, 6.35, "VL · 五项平均准确率（论文表 1）")
text(s, 9.00, 2.23, 6.27, .39, "SQ 为 SmoothQuant；论文未报告 W4A6 下的 RTN。", 16.5, ink=GRAY)
table(s, 9.00, 2.89, [1.79,1.10,1.11,1.11,1.17], [.84]+[.7375]*4, [
    ["方法", "3B\nW8A8", "3B\nW4A8", "3B\nW4A6", "7B\nW4A8"],
    ["原始模型","70.1","70.1","70.1","74.5"],
    ["SQ","69.9","57.4","53.6","64.8"],
    ["MBQ","70.1","64.6","59.7","68.5"],
    ["MASQuant","70.9","64.7","59.9","69.0"]
], 17.5, highlight=(5,))
band(s, LEFT, 6.93, 14.56, .69, "VL-3B 的 W4A8 平均准确率为 64.7%（MASQuant）与 64.6%（MBQ），仅差 0.1 个百分点。", 19)
text(s, LEFT, 7.80, 14.56, .39, "论文表 7：VL-7B 在 RTX 4090 上运行 W4A4 时，预填充延迟比 MBQ 高约 5–10%，解码延迟相同。", 16)
note(s, "1:30", "音频激活范围较小，统一因子容易损害转写结果，LibriSpeech 上原模型、SmoothQuant、MBQ 和 MASQuant 的词错误率分别是 3.9%、77.4%、9.5% 和 3.6%。视觉语言任务上，W8A8 的均分接近原模型，VL-3B 在 W4A8 下的两个多模态方法仅差 0.1 个百分点。论文的融合算子在预填充时增加少量延迟，解码延迟相同。")

# 11　硬件、校准、评测和四项复现观察
s = title("我们的复现 · 实验设置", "两个 3B 模型均用 128 条样本校准，主设置为 W4A8")
heading(s, LEFT, 1.72, 9.38, "模型、校准与评测")
table(s, LEFT, 2.27, [1.65,7.71], [.45,.62,.62,.83,.75,1.06,.98,.77], [
    ["项目", "复现设置"],
    ["模型", "Qwen2.5-VL-3B-Instruct；Qwen2.5-Omni-3B 仅量化 Thinker LLM。"],
    ["量化", "PyTorch 伪量化。权重按输出通道对称量化，激活按 token 量化。"],
    ["校准数据", "VL 用 ShareGPT4V 的前 128 条 COCO 图像提示；Omni 按官方代码默认设置用 OmniBench 前 128 条。"],
    ["MAS / CMC", "MAS 训练 2 轮，λ = 1。CMC 秩比例：我们取 0.1；同学按作者脚本取 0.2，另测 0.02。"],
    ["VL 评测", "lmms-eval 0.4.0：MMMU val（900）、OCRBench（1000）、\nVizWiz val（4319）、ScienceQA-img（2017）、TextVQA val（5000）。"],
    ["Omni 评测", "MMMU val、LibriSpeech test-other（2939）、WenetSpeech test_net 每 12 条取 1 条（2065 / 24774）、OmniBench（1142）。"],
    ["运行环境", "我们：A100 80GB，BF16，FlashAttention 2。同学：独立实现，RTX 5090。"]
], 16.5, leftcols=(0,1))
rect(s, 10.40, 1.85, 4.88, 6.37, LIGHT)
text(s, 10.64, 2.02, 4.40, .40, "评测中影响解读的四项观察", 18, bold=True)
observations = [
    ("转写提示", "通用对话提示会让 Omni 评论音频，WER 达 74%–760%。改用 Qwen 官方 ASR 提示后可正常转写。", 2.62, 1.11),
    ("评分协议", "WenetSpeech 前 300 条的 WER：简单归一化 11.1%，Qwen2-Audio 的 evaluate_asr.py 为 7.6%；论文为 7.5%。", 4.03, 1.30),
    ("校准集重叠", "OmniBench 剔除校准用的 128 条后，原始模型 42.4→42.2，MASQuant 33.8→33.8。", 5.66, 1.02),
    ("论文披露范围", "论文未说明精度评测子集，也未给出主结果使用的秩比例。", 7.02, .78),
]
for label, detail, y, h in observations:
    text(s, 10.64, y, 4.40, .28, label, 16, bold=True, ink=BLUE)
    text(s, 10.64, y+.33, 4.40, h, detail, 16, anchor=MSO_ANCHOR.TOP, leading=1.00)
note(s, "1:00", "复现由我们和同学两边独立完成。两个模型各取 128 条校准样本，Omni 只量化 Thinker，MAS 训练两轮。CMC 的秩比例我们取 0.1，同学按作者脚本取 0.2，另测了 0.02。音频转写沿用 Qwen 官方提示和 Qwen2-Audio 的计分协议，前 300 条 WenetSpeech 上的协议差异就达到 3.5 个百分点。OmniBench 的校准样本与评测有重叠，剔除后两组分数变化很小。")

# 12　W4A8 复现与论文对照
WEIGHTING = "显著性加权"


def reproduction_tables(filename):
    groups = []
    for section in (OURS / filename).read_text().split("## ")[1:]:
        rows = [[field.strip() for field in line.strip("|").split("|")] for line in section.splitlines()
                if line.startswith("|") and "---" not in line]
        groups.append(rows)
    return groups


def rows_of(rows, *methods):
    return [rows[0]] + [row for row in rows[1:] if row[0] in methods]


def measured(rows, method):
    cells = next(row for row in rows[1:] if row[0] == method)
    return [cell.partition("（")[0] for cell in cells[1:]]


vl, omni = reproduction_tables("w4a8_table.md")
(w4a6,) = reproduction_tables("w4a6_table.md")
OURS_CMC = "MASQuant 秩 0.1"
LEGEND = "黑色为复现值，灰色括号内为论文值。"
TASK_WIDTHS = [3.20, 1.89, 1.89, 1.89, 1.89, 1.89, 1.91]

s = title("复现与论文对照 · W4A8", "两个模型上，复现的 MASQuant 都低于论文，也低于复现的 MBQ")
text(s, LEFT, 1.50, 14.55, .44, LEGEND[:-1] + "；灰色带 † 的格子没有测完，沿用论文值。", 18, ink=GRAY)
heading(s, LEFT, 2.04, 14.5, "Qwen2.5-VL-3B · 准确率（%）")
table(s, LEFT, 2.51, TASK_WIDTHS, [.37]+[.345]*6,
      rows_of(vl, "原始模型（BF16）", "RTN", "SmoothQuant", "MBQ", "MASQuant 秩 0.2（同学）", OURS_CMC),
      16, highlight=(5, 6), cited=True)
heading(s, LEFT, 5.15, 14.55, "Qwen2.5-Omni-3B · 语音识别与问答（%）")
omni_rows = rows_of(omni, "原始模型（BF16）", "RTN", "SmoothQuant", "MBQ", OURS_CMC)
omni_rows[0] = [omni_rows[0][0]] + [name + (" ↓" if "WER" in name else " ↑") for name in omni_rows[0][1:]]
table(s, LEFT, 5.63, [3.20, 2.90, 3.10, 2.60, 2.76], [.37]+[.345]*5, omni_rows, 16,
      highlight=(5,), cited=True)
sources(s, "VL 原始模型 17772907，RTN 17772934，SmoothQuant 17772913，MBQ 17772909，秩 0.2 为同学按作者 W4A8 示例设置跑的 "
       "release-example-r0.2，秩 0.1 为 17744632。Omni 原始模型 17772908，RTN 17772935，SmoothQuant 17772914，MBQ 17772910，"
       "MASQuant 17744633（WenetSpeech 为 17772915）。RTN 和 Omni 的 SmoothQuant 量化后输出乱码，每题近 30 秒，没有测完；"
       "* 为已测部分上的 WER（LibriSpeech 2760 / 2939 条，WenetSpeech 261 / 2065 条）。", y=7.76, h=.66)
note(s, "1:15", "上表是 VL-3B。原始模型均分 70.2，论文 70.1，说明模型和评测流程没问题。"
     "SmoothQuant 和 MBQ 也对上或高于论文，只有 MASQuant 对不上。"
     "我们按秩 0.1 跑出 61.9，同学按作者脚本的秩 0.2 跑出 62.6，都低于论文的 64.7，也低于复现的 MBQ 65.4。"
     "下表是 Omni-3B，MBQ 四项都优于 MASQuant。RTN 和 Omni 的 SmoothQuant 量化后崩溃，与论文一致，每题要近 30 秒，没有测完，"
     "灰色带 † 的格子沿用论文值。已测的部分也是崩溃：VL 的 RTN 在 OCRBench 上 1000 题只对 1 题，Omni 的 RTN 词错误率 111%，SmoothQuant 在 WenetSpeech 上达 954%。")

# 13　W4A6 复现与论文对照
s = title("复现与论文对照 · W4A6", "激活降到 6 位后，MASQuant 比论文低 6–11 分")
text(s, LEFT, 1.50, 14.55, .44, LEGEND, 18, ink=GRAY)
heading(s, LEFT, 2.04, 14.5, "Qwen2.5-VL-3B · 准确率（%）")
table(s, LEFT, 2.51, TASK_WIDTHS, [.37]+[.345]*4, w4a6, 16, highlight=(3, 4), cited=True)
rect(s, LEFT, 4.52, 14.56, .012, RULE)
heading(s, LEFT, 4.72, 7.6, "掉分集中在 VizWiz 和 TextVQA：模型会复读")
bullets(s, LEFT, 5.30, 7.6, [
    "例如答“22 22 22 …”，一直写到 128 个词的上限。",
    "这两项要求与标准答案完全一致，复读直接判错。",
    "OCRBench 只看是否包含答案，ScienceQA 只看选项，受影响小。",
], step=.62, size=17)
heading(s, 8.90, 4.72, 6.38, "TextVQA 的平均答案长度")
table(s, 8.90, 5.30, [3.80, 2.58], [.42, .40, .40], [
    ["方法", "平均词数"],
    ["MBQ", "1.5"],
    [OURS_CMC, "9.8"],
], 17)
band(s, LEFT, 7.16, 14.56, .74, "同学的独立实现在两种校准设置下也只有 52.0 和 53.7，差距不是某一份代码的问题。", 19)
sources(s, "SmoothQuant 17776909，MBQ 17776910，秩 0.02 为同学的 release-example-w4a6-r0.02，秩 0.1 为 17776911；"
       "52.0 为同学的 E2-w4a6。答案长度取自 17776910、17776911 的 TextVQA 逐题答案。")
note(s, "1:00", "激活降到 6 位，论文里 MASQuant 59.9，略高于 MBQ。我们复现的 MBQ 59.5，与论文一致；"
     "MASQuant 同学得 53.7，我们得 48.7，比 SmoothQuant 还低。"
     "掉分集中在 VizWiz 和 TextVQA。模型会复读，比如一直输出 22 22 22，写满 128 个词。"
     "这两项按完全匹配计分，复读直接算错：我们的 TextVQA 平均答案 9.8 个词，MBQ 只有 1.5 个词。"
     "同学的独立实现也只有 52 到 54 分，所以不是某一份代码的问题。")

# 14　诊断：只用 MAS 的消融与秩比例
s = title("复现 · 诊断", "差距出在 MAS 学到的平滑系数，不在补偿矩阵")
heading(s, LEFT, 1.70, 7.3, "证据一：不用补偿，分数也一样")
text(s, LEFT, 2.15, 7.3, .40, "Omni-3B · W4A8。只用 MAS：文本和图像各存一份量化权重。", 16, ink=GRAY)
ablation = [["方法", "LibriSpeech\nWER ↓", "WenetSpeech\nWER ↓", "MMMU\n↑", "OmniBench\n↑"]]
for name in ("MBQ", "只用 MAS", OURS_CMC):
    ablation.append([name.replace(" 秩 0.1", ""), *measured(omni, name)])
table(s, LEFT, 2.75, [1.55, 1.50, 1.75, 1.05, 1.45], [.66, .42, .42, .42], ablation, 16)
text(s, LEFT, 4.88, 7.3, .95, "两者互有高低、整体持平，都低于 MBQ。\n"
     f"VL 只测完 OCRBench：只用 MAS {measured(vl, '只用 MAS')[1]}，MASQuant {measured(vl, OURS_CMC)[1]}。",
     17, anchor=MSO_ANCHOR.TOP, leading=1.12)
heading(s, 8.30, 1.70, 6.98, "证据二：补偿缩到十分之一，只降 1.3 分")
text(s, 8.30, 2.15, 6.98, .40, "VL-3B · W4A8 五项均分。", 16, ink=GRAY)
table(s, 8.30, 2.75, [2.00, 1.65, 1.65, 1.68], [.66, .42, .42, .42], [
    ["秩比例", "补偿参数", "补偿内存", "五项均分"],
    ["0.2（同学）", "5.1 亿", "980 MiB", measured(vl, "MASQuant 秩 0.2（同学）")[-1]],
    ["0.1", "2.6 亿", "491 MiB", measured(vl, OURS_CMC)[-1]],
    ["0.02（同学）", "0.55 亿", "104 MiB", "61.3"],
], 16)
text(s, 8.30, 4.88, 6.98, .95, "补偿再大，也追不上论文的 64.7 和 MBQ 的 65.4。", 17,
     anchor=MSO_ANCHOR.TOP, leading=1.12)
sources(s, "Omni 的 MBQ 17772910，只用 MAS 17772912，MASQuant 17744633（WenetSpeech 为 17772915）；VL 只用 MAS 的 OCRBench 为 17772911。"
       "秩 0.2、0.02 为同学的 release-example-r0.2、release-example-r0.02，秩 0.1 为 17744632。")
band(s, LEFT, 6.10, 14.56, 1.55, "MASQuant = MAS 平滑 + CMC 补偿。去掉补偿或把它缩小，分数都变化不大。\n"
     "所以与论文、与 MBQ 的差距，主要来自 MAS 学到的平滑系数。改进方向也由此而来。", 20)
note(s, "1:10", "MASQuant 分两步，差距出在哪一步？我们用两组数据判断。"
     "左边是 Omni-3B 的消融：只用 MAS，文本和图像各存一份量化权重，不用补偿矩阵。它和 MASQuant 四项互有高低、整体持平，都低于 MBQ。"
     "右边是 VL-3B 的秩比例：补偿矩阵从 0.2 缩到 0.02，参数少了九成，均分只降 1.3 分；反过来补偿给得再多，也追不上论文和 MBQ。"
     "两条证据都说明，补偿这一步基本到位，差距来自 MAS 学到的平滑系数。")

# 15　改进动机与方法
BF16_MIB, INT8_MIB = 491, 245
s = title("我们的改进 · 动机与方法", "四个改进方向都在 VL-3B 上验证")
heading(s, LEFT, 2.13, 4.46, "白化后的有效秩")
figure(s, OURS/"fig_rank_heatmap.png", LEFT, 2.80, 4.40, 3.29,
       "解码层 × 投影类型（我们的复现）", crop=(0,.07,1,1))
text(s, LEFT, 6.36, 4.40, .87, "颜色越深，有效秩占维度的比例越高。", 18, ink=GRAY)
table(s, 5.41, 1.77, [1.53,2.56,5.78], [.51,1.85,1.95,1.02,1.17], [
    ["方向", "动机", "做法"],
    [WEIGHTING, "差距主要在平滑系数。图像 token 的重要性各不相同。",
     "取图像之后的文本 token 对各图像 token 的注意力，跨层做指数滑动平均，归一化后上限为 5。\n"
     "权重 = (1−γ) + γ × 归一化值，γ = 0.5。\n用它加权 MAS 损失的视觉项和白化统计量。"],
    ["动态秩", "各层、各投影的有效秩不同。固定比例让 K、V 投影都只分到下限 32 秩。",
     "在 16 条校准样本上逐个去掉补偿矩阵，以输出 KL 散度衡量重要性。"
     "每个矩阵先分 8 秩，再以 4 秩为一块，按“重要性 × 能量增益 / 参数量”贪心分配。"
     "总参数量等于固定秩 0.2 或 0.1。"],
    ["激活感知补偿\n（方向 B）", "原补偿只拟合权重差，忽略激活量化误差。",
     "用闭式最小二乘把激活量化误差纳入补偿目标，再做白化和截断 SVD。"],
    ["INT8\n补偿矩阵", f"秩比例为 0.1 时，BF16 补偿矩阵占 {BF16_MIB} MiB。",
     "先平衡每个秩分量 L、R 的尺度，再逐列做对称 INT8 量化。加载时反量化。"],
], 16, leftcols=(0,1,2))
note(s, "1:15", "上一页说明差距在平滑系数，所以第一项改进直接针对平滑系数：图像后面的问题文字更关注哪些图像 token，"
     "就给哪些 token 更高权重，同时用于 MAS 的视觉损失和白化统计量。"
     "第二项是动态秩。左边热图显示各层、各投影的有效秩差别很大，固定比例却一刀切。我们逐个移除补偿矩阵、测量输出分布的变化来衡量重要性，"
     "再按每个参数能带来的加权能量增益分秩。同学最初的版本有单矩阵上限、也不看重要性，这两处我们做了修正。"
     "第三项把激活量化误差也放进补偿目标。第四项把补偿矩阵存成 INT8，降低部署开销。")

# 16　改进结果
DYN = {"same": "62.5", "half": "62.3"}  # 作业 17797601、17797603 的五项均分。


s = title("我们的改进 · VL-3B 结果", "显著性加权在 W4A6 提升 3.3 分，INT8 补偿矩阵内存减半不掉分")
left_w, right_x = 8.60, 9.70
right_w = RIGHT - right_x
heading(s, LEFT, 1.69, left_w, f"{WEIGHTING} · 同学，2,000 道新题")
text(s, LEFT, 2.10, left_w, .35, "固定秩 0.02，五项均分（%）。", 16, ink=GRAY)
table(s, LEFT, 2.52, [1.60, 2.20, 2.40, 2.40], [.42, .42, .42], [
    ["位宽", "固定秩", f"+ {WEIGHTING}", "变化"],
    ["W4A8", "62.7", "62.0", "−0.7"],
    ["W4A6", "52.0", "55.3", "+3.3"],
], 17, highlight=(2,))
text(s, LEFT, 3.92, left_w, .70, "W4A6 逐项：MMMU +3.5，OCRBench +4.5，VizWiz +6.6，ScienceQA −0.3，TextVQA +2.2。",
     16, ink=GRAY, anchor=MSO_ANCHOR.TOP)

heading(s, right_x, 1.69, right_w, "动态秩（修正版）· W4A8")
text(s, right_x, 2.10, right_w, .35, "同一行补偿参数相同的两组互为对照。", 16, ink=GRAY)
table(s, right_x, 2.52, [2.55, 1.45, 1.58], [.42]+[.40]*4, [
    ["秩分配", "补偿参数", "五项均分"],
    ["固定 0.2（同学）", "5.1 亿", measured(vl, "MASQuant 秩 0.2（同学）")[-1]],
    ["动态 · 同预算", "5.1 亿", DYN["same"]],
    ["固定 0.1", "2.6 亿", measured(vl, OURS_CMC)[-1]],
    ["动态 · 半预算", "2.6 亿", DYN["half"]],
], 16)
text(s, right_x, 4.62, right_w, .55, "原版（同学 E4，500 题）：W4A8 −1.3，W4A6 −3.3。", 15, ink=GRAY)

bf16_scores = measured(vl, OURS_CMC)
heading(s, LEFT, 5.34, left_w, "INT8 补偿矩阵 · W4A8，秩 0.1")
table(s, LEFT, 5.92, [.85, .80, 1.25, .95, 1.30, 1.15, .80, 1.50], [.46, .48, .48], [
    ["存储", *vl[0][1:], "补偿内存"],
    ["BF16", *bf16_scores, f"{BF16_MIB} MiB"],
    ["INT8", "39.6", "69.5", "58.0", "77.4", "65.1", "61.9", f"{INT8_MIB} MiB"],
], 14)
text(s, LEFT, 7.40, left_w, .45, "INT4 分组量化后，L × R 的相对误差仍为 17%–23%，未做任务评测。", 16, ink=GRAY)

heading(s, right_x, 5.34, right_w, "激活感知补偿（方向 B）· W4A6")
text(s, right_x, 5.92, right_w, 1.05,
     "32 条留出样本上，末层 SQNR 从原补偿的 5.70 dB 变为 5.71 dB，因此未做全量评测。", 17, leading=1.03)
text(s, right_x, 7.05, right_w, .85,
     "只用 2 条校准样本时，方向 B 把量化噪声当作信号拟合，五项得分均为 0。", 16, leading=1.03)
sources(s, "显著性加权为同学在 2000 道新题上的结果；动态秩同预算 17797599 + 17797601，半预算 17797603 + 17797605，"
       "固定 0.2 为同学的 release-example-r0.2，固定 0.1 为 17744632；INT8 为 17777173；方向 B 为 17777128。")
note(s, "1:20", "左上是同学做的显著性加权，在 2000 道新题上测：6 位激活提升 3.3 分，8 位激活基本不变。"
     "6 位时量化误差大，保护重要的图像区域才有用；也印证了差距在平滑系数。"
     "右上是修正版动态秩：同预算 62.5，和固定秩 0.2 的 62.6 持平；半预算 62.3，比固定秩 0.1 高 0.4。动态秩两组复用秩 0.1 那次的平滑系数，白化只用图像，和对照组的设置不完全相同，差距都在 0.5 分以内，视为持平。"
     "同学的原版在 500 题上两种位宽都掉分，原因是 K、V 投影分到的秩反而更少，我们已修正。"
     f"左下，INT8 把补偿矩阵从 {BF16_MIB} MiB 减到 {INT8_MIB} MiB，五项均分不变；INT4 误差太大，没做评测。"
     "右下，方向 B 的末层 SQNR 几乎不变，校准样本太少时还会拟合噪声，所以排除。")

# 17　论文、复现与改进结论
s = title("总结", "MAS 按模态平滑，CMC 让各模态共享一份主权重")
headings = ["问题", "模态感知平滑（MAS）", "跨模态补偿（CMC）"]
messages = [
    "通道间的模态范围比不一致时，共用平滑因子会降低弱势模态的 SQNR（定理 1）。",
    "各模态分别学习通道因子，使量化后的输出接近原输出（式 13–14）。",
    "保留文本量化主权重，通过白化和低秩分解补偿其他模态的输出残差（定理 2）。"
]
for i, (label, message) in enumerate(zip(headings, messages)):
    y = 1.97 + i*1.02
    text(s, LEFT, y, 3.76, .68, label, 21, bold=True, ink=BLUE)
    text(s, 4.52, y, 10.75, .68, message, 20)
    rect(s, LEFT, y+.86, 14.56, .012, RULE)
heading(s, LEFT, 5.32, 7.05, "复现结论")
band(s, LEFT, 5.94, 7.05, 2.06,
     "原始模型、SmoothQuant、MBQ 与论文吻合或更高。MASQuant 在两个模型上都低于论文和 MBQ："
     "W4A8 按作者设置 62.6（论文 64.7），W4A6 因复读差距更大。差距来自 MAS 的平滑系数。", 17)
heading(s, 8.13, 5.32, 7.15, "改进结论")
band(s, 8.13, 5.94, 7.15, 2.06,
     f"{WEIGHTING}：W4A6 +3.3 分，W4A8 不变。INT8 补偿矩阵内存减半，均分不变。方向 B 无收益。\n"
     f"修正版动态秩：同预算 {DYN['same']}，半预算 {DYN['half']}，与固定秩相差不到 0.5 分。", 17)
note(s, "0:30", "论文用 MAS 分模态学习平滑系数，再用 CMC 共享一份主权重。"
     "复现中，原始模型和两个对照方法都对上了论文，MASQuant 低于论文和 MBQ，差距来自平滑系数。"
     "改进中，显著性加权在低比特下有效，INT8 补偿矩阵以一半存储保住了分数，动态秩与固定秩基本持平，方向 B 没有收益。")


prs.save(PPTX)
PREVIEW.mkdir(exist_ok=True)
# 将字体替代、字体缓存和 LibreOffice 的工作文件都限定在输出目录中。
font_config = scratch / "fonts.conf"
font_config.write_text(f'''<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <include>/etc/fonts/fonts.conf</include>
  <alias binding="strong"><family>Microsoft YaHei</family>
    <prefer><family>Noto Sans CJK SC</family></prefer></alias>
  <alias binding="strong"><family>Arial</family>
    <prefer><family>Liberation Sans</family></prefer></alias>
  <cachedir>{scratch}/fontcache</cachedir>
</fontconfig>''')
render_env = dict(os.environ, FONTCONFIG_FILE=str(font_config), SAL_USE_VCLPLUGIN="svp",
                  XDG_CACHE_HOME=str(scratch/"cache"), XDG_CONFIG_HOME=str(scratch/"config"),
                  XDG_DATA_HOME=str(scratch/"data"), XDG_RUNTIME_DIR=str(scratch))
office_cmd = ["soffice", "-env:UserInstallation=" + (scratch/"lo").as_uri(), "--headless",
              "--convert-to", "pdf", "--outdir", str(PREVIEW), str(PPTX)]
pdf = PREVIEW / "masquant_report.pdf"
if subprocess.run(office_cmd, env=render_env, cwd=scratch).returncode:
    # 受限环境不能绑定 LibreOffice 的单实例套接字。用同一 Impress 引擎在进程内导出。
    kit_export = """
import ctypes as c
import os, sys
from pathlib import Path

program = "/usr/lib/libreoffice/program"
kit = c.CDLL(program + "/libmergedlo.so")
kit.libreofficekit_hook_2.restype = c.c_void_p
kit.libreofficekit_hook_2.argtypes = [c.c_char_p, c.c_char_p]
office = kit.libreofficekit_hook_2(program.encode(), Path("kit").resolve().as_uri().encode())

def method(obj, slot, result, *args):
    # LibreOfficeKit 的公开 C 接口：前两项为结构体大小与 destroy 方法。
    address = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p))).contents[slot]
    return c.CFUNCTYPE(result, c.c_void_p, *args)(address)

load_document = method(office, 2, c.c_void_p, c.c_char_p)
doc = load_document(office, sys.argv[1].encode())
save_as = method(doc, 2, c.c_int, c.c_char_p, c.c_char_p, c.c_char_p)
saved = save_as(doc, sys.argv[2].encode(), b"pdf", None)
method(doc, 1, None)(doc)
method(office, 1, None)(office)
os._exit(0 if saved else 1)
"""
    subprocess.run([sys.executable, "-B", "-c", kit_export, PPTX.as_uri(), pdf.as_uri()],
                   env=render_env, cwd=scratch, check=True)
subprocess.run(["pdftoppm", "-r", "60", "-png", str(PREVIEW/"masquant_report.pdf"),
                str(PREVIEW/"slide")], env=render_env, check=True)
work.cleanup()
