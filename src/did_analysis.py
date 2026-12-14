"""场景一 · 双重差分 (DiD)

业务问题：第 12 周起，24 个试点城市把免运费门槛从 39 元降到 29 元。
          这个政策让“每千活跃用户周订单数”提升了多少？

分析步骤（工业界的标准流程）：
  1. 先看朴素对比错在哪
  2. 手算 2×2 DiD，理解“差分的差分”
  3. 双向固定效应回归 (TWFE) + 城市聚类标准误
  4. 事件研究图 + 两种事前趋势检验 —— 发现对照组有问题
  5. 用业务知识修正对照组，重新估计
  6. 安慰剂检验
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import AQUA, AXIS, BLUE, DATA, INK, INK2, ORANGE, banner, ci, save, setup

Y = "orders_per_1k_users"


def twfe(df: pd.DataFrame, term: str = "policy_on"):
    """y = 城市固定效应 + 周固定效应 + β·政策生效 + ε，标准误按城市聚类。"""
    groups = df["city_id"].astype("category").cat.codes
    return smf.ols(f"{Y} ~ {term} + C(city_id) + C(week)", df).fit(
        cov_type="cluster", cov_kwds={"groups": groups})


def event_study(df: pd.DataFrame, launch: int) -> tuple[pd.DataFrame, float]:
    """把政策效应拆到每一个相对周 k，以 k=-1 为基准。

    k<0 的系数应该都接近 0（平行趋势）；k>=0 的系数是动态效应。
    """
    d = df.copy()
    ks = [k for k in range(d.week.min() - launch, d.week.max() - launch + 1) if k != -1]
    names = []
    for k in ks:
        name = f"ev_{'m' if k < 0 else 'p'}{abs(k)}"
        d[name] = ((d.pilot_city == 1) & (d.week - launch == k)).astype(int)
        names.append(name)
    m = twfe(d, " + ".join(names))
    tab = pd.DataFrame({"k": ks, "coef": m.params[names].values, "se": m.bse[names].values})
    tab = pd.concat([tab, pd.DataFrame({"k": [-1], "coef": [0.0], "se": [0.0]})]).sort_values("k")
    pre = [n for n, k in zip(names, ks) if k < 0]
    p_pre = float(m.wald_test(", ".join(f"{n} = 0" for n in pre), use_f=True, scalar=True).pvalue)
    return tab.reset_index(drop=True), p_pre


def linear_pretrend(df: pd.DataFrame, launch: int) -> tuple[float, float]:
    """只用政策前数据，检验两组的“线性趋势差”：试点 × 周 的系数是否为 0。

    联合 F 检验要同时检验十几个系数，检验力低；如果趋势差是一条斜线，
    直接检验斜率要灵敏得多。两个都看，再加上肉眼看图。
    """
    pre = df[df.week < launch].copy()
    pre["trend_gap"] = pre.pilot_city * pre.week
    m = twfe(pre, "trend_gap")
    return float(m.params["trend_gap"]), float(m.pvalues["trend_gap"])


def plot_trends(df: pd.DataFrame, launch: int) -> str:
    d = df.copy()
    d["group"] = np.where(d.pilot_city == 1, "试点城市",
                          np.where(d.city_launch_months < 12, "对照：新开城", "对照：成熟城市"))
    g = d.groupby(["group", "week"])[Y].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, color in [("试点城市", BLUE), ("对照：成熟城市", ORANGE), ("对照：新开城", AQUA)]:
        ax.plot(g.index, g[name], color=color, marker="o", ms=4, label=name)
        ax.annotate(name, (g.index[-1], g[name].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axvline(launch - 0.5, color=AXIS, ls="--", lw=1.2)
    ax.annotate("政策上线", (launch - 0.5, ax.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlim(-0.5, g.index[-1] + 4.2)
    ax.set_xticks(range(0, 20, 2))
    ax.set_xlabel("周")
    ax.set_ylabel("每千活跃用户周订单数")
    ax.set_title("三组城市的订单趋势：新开城的斜率明显不同")
    return save(fig, "did_1_trends.png")


def plot_event(es_all: pd.DataFrame, es_clean: pd.DataFrame, lin_all: tuple, lin_clean: tuple) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    panels = [(es_all, f"对照组含新开城：事前趋势差 {lin_all[0]:+.2f}/周（p={lin_all[1]:.3f}）"),
              (es_clean, f"只用成熟城市做对照：事前趋势差 {lin_clean[0]:+.2f}/周（p={lin_clean[1]:.3f}）")]
    for ax, (es, title) in zip(axes, panels):
        ax.axhline(0, color=AXIS, lw=1)
        ax.axvline(-0.5, color=AXIS, ls="--", lw=1.2)
        ax.fill_between(es.k, es.coef - 1.96 * es.se, es.coef + 1.96 * es.se, color=BLUE, alpha=0.15, lw=0)
        ax.plot(es.k, es.coef, color=BLUE, marker="o", ms=4)
        ax.set_xticks(range(-12, 8, 2))
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("相对政策上线的周数 k（k=-1 为基准）")
    axes[0].set_ylabel("相对基准周的处理组-对照组差异")
    fig.suptitle("事件研究图：点为系数，阴影为 95% 置信区间", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return save(fig, "did_2_event_study.png")


def run() -> dict:
    setup()
    banner("场景一 · DiD：降低免运费门槛对订单的影响")
    df = pd.read_csv(DATA / "did_city_week.csv")
    launch = int(df.loc[df.policy_on == 1, "week"].min())
    df["post"] = (df.week >= launch).astype(int)

    # 1. 朴素对比
    post = df[df.post == 1]
    naive_cross = post[post.pilot_city == 1][Y].mean() - post[post.pilot_city == 0][Y].mean()
    tr = df[df.pilot_city == 1]
    naive_ba = tr[tr.post == 1][Y].mean() - tr[tr.post == 0][Y].mean()
    print(f"[朴素] 政策期内 试点 vs 非试点          : {naive_cross:+.2f}  ← 试点城市本来就大")
    print(f"[朴素] 试点城市 政策后 vs 政策前        : {naive_ba:+.2f}  ← 混入了大盘增长和大促")

    # 2. 手算 2×2
    cell = df.groupby(["pilot_city", "post"])[Y].mean().unstack()
    did_2x2 = (cell.loc[1, 1] - cell.loc[1, 0]) - (cell.loc[0, 1] - cell.loc[0, 0])
    print("\n2×2 均值表（行=是否试点，列=政策前/后）：")
    print(cell.round(2).to_string())
    print(f"[DiD 手算] (试点后-试点前) - (对照后-对照前) : {did_2x2:+.2f}")

    # 3. TWFE，全部对照城市
    m_all = twfe(df)
    b_all, se_all = m_all.params["policy_on"], m_all.bse["policy_on"]
    print(f"\n[TWFE 全部对照] β = {b_all:.2f}  (聚类SE {se_all:.2f}, 95%CI {ci(b_all, se_all)})")

    # 4. 平行趋势检验
    es_all, p_all = event_study(df, launch)
    lin_all = linear_pretrend(df, launch)
    print(f"[平行趋势] 事前系数联合 F 检验 p = {p_all:.4f}  → {'未通过' if p_all < 0.05 else '没查出问题（检验力低）'}")
    print(f"[平行趋势] 事前线性趋势差 = {lin_all[0]:+.3f}/周 (p={lin_all[1]:.4f})"
          f"  → {'未通过，对照组有问题' if lin_all[1] < 0.05 else '通过'}")

    # 5. 修正对照组：剔除新开城（上线不足 12 个月，仍处爬坡期）
    clean = df[(df.pilot_city == 1) | (df.city_launch_months >= 12)].copy()
    m_clean = twfe(clean)
    b, se = m_clean.params["policy_on"], m_clean.bse["policy_on"]
    es_clean, p_clean = event_study(clean, launch)
    print(f"\n剔除 {df.city_id.nunique() - clean.city_id.nunique()} 个新开城后：")
    print(f"[TWFE 成熟对照] β = {b:.2f}  (聚类SE {se:.2f}, 95%CI {ci(b, se)})")
    lin_clean = linear_pretrend(clean, launch)
    print(f"[平行趋势] 事前系数联合 F 检验 p = {p_clean:.4f}  → {'未通过' if p_clean < 0.05 else '通过'}")
    print(f"[平行趋势] 事前线性趋势差 = {lin_clean[0]:+.3f}/周 (p={lin_clean[1]:.4f})"
          f"  → {'未通过' if lin_clean[1] < 0.05 else '通过'}")
    dyn = es_clean[es_clean.k >= 0]
    print("[动态效应] k=0..7 : " + "  ".join(f"{v:.1f}" for v in dyn.coef))

    # 6. 安慰剂：只用政策前数据，假装第 6 周上线
    pre = clean[clean.week < launch].copy()
    pre["fake_on"] = ((pre.pilot_city == 1) & (pre.week >= 6)).astype(int)
    m_pl = twfe(pre, "fake_on")
    b_pl, p_pl = m_pl.params["fake_on"], m_pl.pvalues["fake_on"]
    print(f"[安慰剂] 假设第 6 周上线：β = {b_pl:+.2f} (p={p_pl:.3f})  → {'应接近 0，通过' if p_pl > 0.05 else '显著，需警惕'}")

    figs = [plot_trends(df, launch), plot_event(es_all, es_clean, lin_all, lin_clean)]
    return {
        "naive_cross_section": round(naive_cross, 3),
        "naive_before_after": round(naive_ba, 3),
        "did_2x2_all_controls": round(did_2x2, 3),
        "twfe_all_controls": {"est": round(b_all, 3), "se": round(se_all, 3), "ci95": ci(b_all, se_all),
                              "pretrend_joint_p": round(p_all, 4),
                              "pretrend_slope": round(lin_all[0], 4), "pretrend_slope_p": round(lin_all[1], 4)},
        "twfe_mature_controls": {"est": round(b, 3), "se": round(se, 3), "ci95": ci(b, se),
                                 "pretrend_joint_p": round(p_clean, 4),
                                 "pretrend_slope": round(lin_clean[0], 4), "pretrend_slope_p": round(lin_clean[1], 4)},
        "placebo": {"est": round(b_pl, 3), "p": round(p_pl, 4)},
        "final_estimate": round(b, 3), "final_ci95": ci(b, se),
        "figures": figs,
    }


if __name__ == "__main__":
    run()
