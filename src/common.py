"""公共工具：路径、图表样式、小型统计函数。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"

# 配色：固定顺序的分类色（蓝=处理组，橙=对照组，青=第三组），文字一律用墨色
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def setup() -> None:
    """统一控制台编码和图表样式。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    for d in (DATA, OUT, FIG):
        d.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 2,
        "legend.frameon": False,
    })


def save(fig, name: str) -> str:
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    return f"outputs/figures/{name}"


def smd(x_t: np.ndarray, x_c: np.ndarray, w_c: np.ndarray | None = None) -> float:
    """标准化均值差 (Standardized Mean Difference)。|SMD| < 0.1 通常视为平衡。

    分母始终用匹配前两组的合并标准差由调用方保证一致；这里用传入样本计算。
    """
    m_t = x_t.mean()
    m_c = np.average(x_c, weights=w_c)
    v_t = x_t.var(ddof=1)
    v_c = np.average((x_c - m_c) ** 2, weights=w_c)
    return float((m_t - m_c) / np.sqrt((v_t + v_c) / 2))


def ci(est: float, se: float) -> list[float]:
    return [round(float(est - 1.96 * se), 3), round(float(est + 1.96 * se), 3)]


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
