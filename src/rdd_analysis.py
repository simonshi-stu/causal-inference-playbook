"""场景三 · 断点回归 (RDD)

业务问题：过去 90 天消费满 1000 元自动升级金卡（免配送费 + 月度券包）。
          金卡身份让用户未来 30 天多消费了多少？

分析步骤：
  1. 朴素对比（金卡 vs 非金卡）
  2. 分箱散点图：先用眼睛看断点处有没有跳
  3. 局部线性回归（三角核）估计跳跃幅度
  4. 稳健性：带宽敏感性、密度检验（有没有人凑单过线）、
     协变量连续性、安慰剂断点、甜甜圈
  5. 若安装了 rdrobust，用它的数据驱动带宽交叉验证
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import AXIS, BLUE, DATA, INK2, ORANGE, banner, ci, save, setup

X, Y, CUTOFF = "spend_prev_90d", "spend_next_30d", 1000.0


def local_linear(df: pd.DataFrame, y: str, cutoff: float, h: float, donut: float = 0.0, x: str = X) -> dict:
    """断点两侧各拟合一条直线，离断点越近权重越大（三角核），取截距之差。"""
    xc = df[x].to_numpy() - cutoff
    keep = (np.abs(xc) <= h) & (np.abs(xc) >= donut)
    xc, yy = xc[keep], df[y].to_numpy()[keep]
    d = (xc >= 0).astype(float)
    design = sm.add_constant(np.column_stack([d, xc, d * xc]))
    fit = sm.WLS(yy, design, weights=1 - np.abs(xc) / h).fit(cov_type="HC1")
    return {"est": float(fit.params[1]), "se": float(fit.bse[1]), "p": float(fit.pvalues[1]), "n": int(keep.sum())}


def density_test(df: pd.DataFrame, cutoff: float, window: float = 300, width: float = 20, x: str = X) -> dict:
    """简化版 McCrary 检验：断点两侧的人数分布是否连续。

    如果用户能精确操控消费额（凑单过线），断点右侧会多出一堆人，RDD 就不可信。
    做法：把分箱人数对 (是否过线, 距离, 交互) 做泊松回归，看“是否过线”的系数。
    """
    edges = np.arange(cutoff - window, cutoff + window + width, width)
    counts, _ = np.histogram(df[x], bins=edges)
    mid = (edges[:-1] + edges[1:]) / 2 - cutoff
    d = (mid >= 0).astype(float)
    design = sm.add_constant(np.column_stack([d, mid, d * mid]))
    fit = sm.GLM(counts, design, family=sm.families.Poisson()).fit()
    return {"log_jump": float(fit.params[1]), "p": float(fit.pvalues[1]), "mid": mid, "counts": counts}


def plot_main(df: pd.DataFrame, h: float, est: float) -> str:
    win = df[(df[X] >= CUTOFF - 400) & (df[X] <= CUTOFF + 400)]
    bins = np.arange(CUTOFF - 400, CUTOFF + 401, 20)
    g = win.groupby(pd.cut(win[X], bins, right=False), observed=True)[Y].mean()
    mids = (bins[:-1] + bins[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for side, color, label in [(mids < CUTOFF, ORANGE, "普通用户"), (mids >= CUTOFF, BLUE, "金卡用户")]:
        ax.scatter(mids[side], g.values[side], color=color, s=28, label=f"{label}（每 20 元一个分箱均值）")
        sub = win[(win[X] < CUTOFF) if color == ORANGE else (win[X] >= CUTOFF)]
        sub = sub[np.abs(sub[X] - CUTOFF) <= h]
        coef = np.polyfit(sub[X], sub[Y], 1, w=np.sqrt(1 - np.abs(sub[X] - CUTOFF) / h + 1e-9))
        xs = np.linspace(sub[X].min(), sub[X].max(), 50)
        ax.plot(xs, np.polyval(coef, xs), color=color)
    ax.axvline(CUTOFF, color=AXIS, ls="--", lw=1.2)
    ax.annotate(f"断点处跳跃 ≈ {est:.1f} 元", (CUTOFF, g.values[mids >= CUTOFF][0]), xytext=(-150, 34),
                textcoords="offset points", color=INK2, fontsize=10,
                arrowprops={"arrowstyle": "-", "color": AXIS})
    ax.set_xlabel("过去 90 天消费额（元），1000 元为金卡门槛")
    ax.set_ylabel("未来 30 天消费额（元）")
    ax.set_title("断点回归：刚过线和差一点过线的用户，消费出现断层")
    ax.legend(loc="upper left")
    return save(fig, "rdd_1_discontinuity.png")


def plot_checks(bw: pd.DataFrame, dens: dict, main_h: float) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    a.axhline(0, color=AXIS, lw=1)
    a.errorbar(bw.h, bw.est, yerr=1.96 * bw.se, color=BLUE, marker="o", ms=5, capsize=3, lw=1.5)
    a.set_xticks(bw.h)
    a.set_xlabel("带宽 h（元）")
    a.set_ylabel("估计的跳跃幅度（元）")
    a.set_title(f"带宽敏感性：换带宽，结论不应翻转（主带宽 {main_h:.0f}）", fontsize=10.5)
    left = dens["mid"] < 0
    b.bar(dens["mid"][left], dens["counts"][left], width=18, color=ORANGE, label="门槛以下")
    b.bar(dens["mid"][~left], dens["counts"][~left], width=18, color=BLUE, label="门槛以上")
    b.axvline(0, color=AXIS, ls="--", lw=1.2)
    b.set_xlabel("距离门槛的消费额（元）")
    b.set_ylabel("用户数")
    verdict = "门槛两侧人数连续，无凑单迹象" if dens["p"] > 0.05 else "门槛处人数不连续，疑似凑单"
    b.set_title(f"密度检验：{verdict}（p={dens['p']:.2f}）", fontsize=10.5)
    b.legend()
    fig.tight_layout()
    return save(fig, "rdd_2_robustness.png")


def run() -> dict:
    setup()
    banner("场景三 · RDD：金卡等级对用户消费的影响")
    df = pd.read_csv(DATA / "rdd_gold_tier.csv")
    naive = df.loc[df.is_gold == 1, Y].mean() - df.loc[df.is_gold == 0, Y].mean()
    print(f"样本 {len(df):,}，金卡占比 {df.is_gold.mean():.1%}")
    print(f"[朴素] 金卡 vs 非金卡 未来30天消费差 : {naive:+.1f} 元  ← 金卡本来就是高消费用户")

    main_h = 200.0
    main = local_linear(df, Y, CUTOFF, main_h)
    print(f"\n[局部线性 h={main_h:.0f}] 跳跃 = {main['est']:.1f} 元 "
          f"(稳健SE {main['se']:.1f}, 95%CI {ci(main['est'], main['se'])}, 窗口内 n={main['n']:,})")

    bw = pd.DataFrame([{"h": h, **local_linear(df, Y, CUTOFF, h)} for h in (100, 150, 200, 300, 400)])
    print("\n带宽敏感性：")
    print(bw.round(2).to_string(index=False))

    dens = density_test(df, CUTOFF)
    print(f"\n[密度检验] 门槛处人数对数跳跃 = {dens['log_jump']:+.3f} (p={dens['p']:.3f})"
          f"  → {'连续，未见操控' if dens['p'] > 0.05 else '不连续，疑似凑单'}")

    cov = {c: local_linear(df, c, CUTOFF, main_h) for c in ("tenure_months", "age")}
    for c, r in cov.items():
        print(f"[协变量连续性] {c:<14} 跳跃 = {r['est']:+.2f} (p={r['p']:.3f})")

    placebo = {}
    for c in (800.0, 900.0, 1100.0, 1200.0):  # 只用真断点同侧的数据，避免被真实跳跃污染
        side = df[df[X] < CUTOFF] if c < CUTOFF else df[df[X] >= CUTOFF]
        placebo[c] = local_linear(side, Y, c, 100.0)
        print(f"[安慰剂断点] {c:.0f} 元处跳跃 = {placebo[c]['est']:+.1f} (p={placebo[c]['p']:.3f})")
    n_sig = sum(r["p"] < 0.05 for r in placebo.values())
    big = max(abs(r["est"]) for r in placebo.values())
    print(f"  → {len(placebo)} 个假断点中 {n_sig} 个 p<0.05，最大假跳跃 {big:.1f} 元"
          f"（真断点 {main['est']:.1f} 元）。多重检验下偶尔出现一个显著是正常的，看量级。")

    donut = local_linear(df, Y, CUTOFF, main_h, donut=10.0)
    print(f"[甜甜圈] 剔除门槛 ±10 元内用户后跳跃 = {donut['est']:.1f} (SE {donut['se']:.1f})")

    rdr = None
    try:
        from rdrobust import rdrobust
        r = rdrobust(y=df[Y], x=df[X], c=CUTOFF)
        rdr = {"conventional": float(r.coef.iloc[0, 0]), "bias_corrected": float(r.coef.iloc[1, 0]),
               "robust_se": float(r.se.iloc[2, 0]), "bandwidth": float(r.bws.iloc[0, 0]),
               "robust_ci95": [round(float(r.ci.iloc[2, 0]), 3), round(float(r.ci.iloc[2, 1]), 3)]}
        print(f"\n[rdrobust 交叉验证] 数据驱动带宽 {rdr['bandwidth']:.0f}，常规估计 {rdr['conventional']:.1f}，"
              f"偏差校正 {rdr['bias_corrected']:.1f}，稳健95%CI {rdr['robust_ci95']}")
    except ImportError:
        print("\n（未安装 rdrobust，跳过交叉验证）")

    figs = [plot_main(df, main_h, main["est"]), plot_checks(bw, dens, main_h)]
    rnd = lambda r: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    return {
        "naive": round(naive, 3),
        "local_linear_h200": {**rnd(main), "ci95": ci(main["est"], main["se"])},
        "bandwidth_sensitivity": bw.round(3).to_dict("records"),
        "density_test": {"log_jump": round(dens["log_jump"], 4), "p": round(dens["p"], 4)},
        "covariate_continuity": {c: rnd(r) for c, r in cov.items()},
        "placebo_cutoffs": {str(int(c)): rnd(r) for c, r in placebo.items()},
        "donut_10": rnd(donut),
        "rdrobust": rdr,
        "final_estimate": round(main["est"], 3), "final_ci95": ci(main["est"], main["se"]),
        "figures": figs,
    }


if __name__ == "__main__":
    run()
