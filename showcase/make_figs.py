"""生成展示前端用的静态图。

    python showcase/make_figs.py

输出：
    showcase/assets/arch_final.png   最终系统（双分支 + 类条件路由 + 记录级决策）
    showcase/assets/arch_ud.png      CAResNet-UD 单模型（在线诊断页用）
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".." / ".pylibs", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "assets"
BLUE, ORANGE, GREEN = "#2f5fa8", "#d95f02", "#2e7d32"
INK, GREY = "#1c1c1c", "#555555"
S_BLUE, S_ORANGE, S_GREEN = "#e8eef8", "#fdeee2", "#e8f5e9"


def box(ax, x, y, w, h, title, body="", tone="blue", fs=11.0, bfs=8.6, badge=""):
    edge, face = {"blue": (BLUE, S_BLUE), "orange": (ORANGE, S_ORANGE),
                  "green": (GREEN, S_GREEN)}[tone]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.3",
                                lw=1.5, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontsize=fs,
            fontweight="bold", color=INK, zorder=3)
    if body:
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=bfs,
                color="#333", linespacing=1.65, zorder=3)
    if badge:
        ax.text(x + 1.2, y + h - 1.2, badge, ha="left", va="top", fontsize=8.0, color="white",
                zorder=4, bbox=dict(boxstyle="circle,pad=0.3", fc=edge, ec="none"))


def arrow(ax, p0, p1, color=GREY, lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=14, lw=lw,
                                 color=color, shrinkA=2, shrinkB=2, zorder=1))


def poly(ax, pts, color=GREY, lw=1.6):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=1)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw)


def audit(fig, ax, texts):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    bad = []
    for t in texts:
        bb = t.get_window_extent(renderer=rend)
        if bb.x0 < -2 or bb.y0 < -2 or bb.x1 > W + 2 or bb.y1 > H + 2:
            bad.append("越界:" + t.get_text()[:20])
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a = texts[i].get_window_extent(renderer=rend)
            b = texts[j].get_window_extent(renderer=rend)
            ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
            iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
            if ix * iy > 0.30 * min(a.width * a.height, b.width * b.height):
                bad.append(f"重叠:{texts[i].get_text()[:12]}×{texts[j].get_text()[:12]}")
    return bad


# --------------------------------------------------------------------------- #
def draw_final(path: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(13.8, 7.6), dpi=190)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    t = [ax.text(50, 97.4, "最终系统：物理引导双分支 + 类条件路由 + 记录级决策",
                 ha="center", va="center", fontsize=16, fontweight="bold"),
         ax.text(50, 93.0, "蓝 = 波形分支 W　橙 = 物理分支 P　绿 = 决策层；所有结论标注窗口数与原始文件数",
                 ha="center", va="center", fontsize=9.0, color=GREY)]

    w, h = 22.0, 20.0
    y1, y2 = 63.0, 33.0

    box(ax, 1.5, y1, w, h, "振动信号 ch0",
        "40 条原始记录 @ 48 kHz\n窗长 2048 / 4096 / 8192\n逐窗 z-score", tone="blue")
    box(ax, 26.0, y1, w, h, "波形分支 W",
        "CAResNet（ECA 通道注意力）\nFlatten 1152 → 5 类\n40-file：test 64.9% / OOD 56.0%",
        tone="blue", badge="W")
    box(ax, 50.5, y1, w, h, "p_W（5 类概率）",
        "温度校准后输出\ncalib 上拟合 T\n记录级再聚合", tone="blue")
    box(ax, 75.0, y1, w, h, "类条件路由",
        "P 分支判为 broken /\nmissing_tooth / wear → 用 P\n否则用 W（规则固定，不学习）",
        tone="green", badge="R")

    box(ax, 1.5, y2, w, h, "转速信号 ch2",
        "名义转速一致性审计\n40/40 通过\n最大偏差 0.239%", tone="orange")
    box(ax, 26.0, y2, w, h, "阶次跟踪 + 三频带",
        "按转速做角度域对齐\n三频带物理证据\n24 窗口/文件（探索）", tone="orange")
    box(ax, 50.5, y2, w, h, "物理分支 P",
        "OOD 71.7% / wear recall 66.7%\n学习型标量门控仅 57.1%\n故改为类条件规则", tone="orange",
        badge="P")
    box(ax, 75.0, y2, w, h, "记录级决策 022",
        "分歧 / healthy 低置信 /\n物理证据无效 / 漂移高\n→ 自动接收 或 请求人工", tone="green")

    for a, b in [(1.5, 26.0), (26.0, 50.5)]:
        arrow(ax, (a + w, y1 + h / 2), (b, y1 + h / 2))
        arrow(ax, (a + w, y2 + h / 2), (b, y2 + h / 2))
    arrow(ax, (50.5 + w, y1 + h / 2), (75.0, y1 + h / 2))
    arrow(ax, (50.5 + w, y2 + h / 2), (75.0, y2 + h / 2))

    # 路由 → 决策
    poly(ax, [(75.0 + w, y2 + h / 2), (99.0, y2 + h / 2)])
    poly(ax, [(75.0 + w / 2, y1), (75.0 + w / 2, y2 + h)], color=GREEN)

    t.append(ax.text(50, 20.0,
                     "021 路由（24 窗口/文件，探索性）：OOD 窗口 81.7% · 文件 8/10 · wear recall 66.7% · 修复 69 窗 / 伤害 2 窗\n"
                     "对照：W 53.8% · P 71.7% · 学习型标量门控 57.1% —— 门控没有迁移，类条件互补才是可用的结构",
                     ha="center", va="center", fontsize=9.2, color="#222", linespacing=1.9,
                     bbox=dict(boxstyle="round,pad=0.7", fc="#f7f8fc", ec="#dcdce8")))

    t.append(ax.text(50, 9.4,
                     "口径：统计独立单位是原始文件（OOD 仅 10 条）；窗口来自同一记录，不能当独立样本；\n"
                     "test/OOD 此前已多次查看，021 属于探索性结果，确认需要新记录或 300 窗口/文件复跑",
                     ha="center", va="center", fontsize=8.6, color="#444", linespacing=1.9))
    t.append(ax.text(3.0, 2.4, "■ 波形分支", fontsize=8.6, color=BLUE, va="center"))
    t.append(ax.text(19.0, 2.4, "■ 物理分支", fontsize=8.6, color=ORANGE, va="center"))
    t.append(ax.text(35.0, 2.4, "■ 决策 / 路由", fontsize=8.6, color=GREEN, va="center"))

    issues = audit(fig, ax, t)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return issues


def draw_ud(path: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(13.6, 7.2), dpi=190)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    t = [ax.text(50, 97.4, "在线诊断用的单模型：CAResNet-UD（M5）",
                 ha="center", va="center", fontsize=16, fontweight="bold"),
         ax.text(50, 93.0, "展示「不确定性分解 + 拒判」的完整链路；最终系统已改为上面的双分支结构",
                 ha="center", va="center", fontsize=9.0, color=GREY)]

    w, h = 22.5, 22.0
    xs = [1.5, 25.8, 50.1, 74.4]
    y1, y2 = 62.0, 26.0

    box(ax, xs[0], y1, w, h, "① 振动信号",
        "ch0，窗长 2048\n步长 1024（重叠 50%）\n逐窗 z-score", tone="blue")
    box(ax, xs[1], y1, w, h, "② CAResNet",
        "ResECA × 2，3 段\nFlatten 6×192 = 1152", tone="blue")
    box(ax, xs[2], y1, w, h, "③ 双重不确定性",
        "偶然：每类 log σ²\n认知：MC 采样 T=12\nU_A / U_E 分开输出", tone="orange", badge="M1")
    box(ax, xs[3], y1, w, h, "④ 四尺度 FEM",
        "多尺度证据头\ntime / spectral 辅助损失", tone="orange", badge="M2")

    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y1 + h / 2), (b, y1 + h / 2))

    box(ax, xs[0], y2, w, h, "⑤ 特征门控",
        "g = f(U_A, U_E)\n逐通道缩放", tone="orange", badge="M3")
    box(ax, xs[1], y2, w, h, "⑥ 温度缩放",
        "p = softmax(z / T)\nT 只在 calib 拟合", tone="orange", badge="M4")
    box(ax, xs[2], y2, w, h, "⑦ hybrid 阈值",
        "覆盖 0.8 / 风险 0.1\n违约时显式标记", tone="orange", badge="M5")
    box(ax, xs[3], y2, w, h, "⑧ 可信决策",
        "熵 ≤ τ → 可信\n否则 → 人工复核", tone="green")

    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y2 + h / 2), (b, y2 + h / 2))
    poly(ax, [(xs[3] + w / 2, y1), (xs[3] + w / 2, y1 - 6.0),
              (xs[0] + w / 2, y1 - 6.0), (xs[0] + w / 2, y2 + h)])

    t.append(ax.text(50, 15.0,
                     "分解：H_total = H(mean p_t) · H_alea = mean H(p_t) · H_epi = max(H_total − H_alea, 0)\n"
                     "本机演示权重：1.47M 参数，test 65.4%，ECE 31.2% → 14.1%，T = 2.21，τ = 0.91",
                     ha="center", va="center", fontsize=9.0, color="#222", linespacing=1.9,
                     bbox=dict(boxstyle="round,pad=0.7", fc="#f7f8fc", ec="#dcdce8")))
    t.append(ax.text(50, 6.0, "在「研究路线」里可以看到：UD 重建与学习型门控没有形成稳定增益，这是这一页要诚实说明的部分。",
                     ha="center", va="center", fontsize=8.6, color="#444"))

    issues = audit(fig, ax, t)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return issues


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn, name in [(draw_final, "arch_final.png"), (draw_ud, "arch_ud.png")]:
        p = OUT / name
        issues = fn(p)
        print(f"{name:16s} {'OK' if not issues else issues}  {p.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
