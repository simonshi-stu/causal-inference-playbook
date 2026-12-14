"""真实公开数据版：三种方法各跑一份经典数据，并和已知结果对照。

用法：python -I run_real.py      （-I 让 Python 不从数据目录加载任何代码）

  DiD → Card & Krueger (1994) 新泽西最低工资，对照论文表 3 的结果
  PSM → Hillstrom 邮件营销随机实验：人为制造“挑客户发邮件”的偏差，
        看 PSM 能否找回随机实验的结果
  RDD → 美国参议院选举（rdrobust 官方示例数据），对照 rdrobust 的输出

数据需先下载到 data_real/，来源见 README。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

import psm_analysis as psm  # noqa: E402
import rdd_analysis as rdd  # noqa: E402
from common import AXIS, BLUE, INK, INK2, ORANGE, OUT, ROOT, banner, ci, save, setup  # noqa: E402

REAL = ROOT / "data_real"


# ------------------------------------------------------------------ DiD
CK_COLS = ("SHEET CHAIN CO_OWNED STATE SOUTHJ CENTRALJ NORTHJ PA1 PA2 SHORE NCALLS EMPFT EMPPT NMGRS WAGE_ST "
           "INCTIME FIRSTINC BONUS PCTAFF MEALS OPEN HRSOPEN PSODA PFRY PENTREE NREGS NREGS11 TYPE2 STATUS2 "
           "DATE2 NCALLS2 EMPFT2 EMPPT2 NMGRS2 WAGE_ST2 INCTIME2 FIRSTIN2 SPECIAL2 MEALS2 OPEN2R HRSOPEN2 "
           "PSODA2 PFRY2 PENTREE2 NREGS2 NREGS112").split()


def run_did() -> dict:
    banner("DiD · Card & Krueger (1994)：新泽西上调最低工资对快餐店就业的影响")
    df = pd.read_csv(REAL / "card_krueger" / "public.dat", sep=r"\s+", header=None, names=CK_COLS, na_values=".")
    # 全职等价雇员数 = 全职 + 0.5 × 兼职 + 经理（论文的定义）
    df["fte1"] = df.EMPFT + 0.5 * df.EMPPT + df.NMGRS
    df["fte2"] = df.EMPFT2 + 0.5 * df.EMPPT2 + df.NMGRS2
    df.loc[df.STATUS2 == 3, "fte2"] = 0.0  # 永久关店记为 0 人，暂时停业保持缺失
    print(f"门店 {len(df)} 家：新泽西 {int((df.STATE == 1).sum())}，宾夕法尼亚 {int((df.STATE == 0).sum())}")

    w = df.groupby("STATE")[["WAGE_ST", "WAGE_ST2"]].mean()
    print(f"[政策确实生效] 起薪均值  NJ {w.loc[1, 'WAGE_ST']:.2f} → {w.loc[1, 'WAGE_ST2']:.2f}，"
          f"PA {w.loc[0, 'WAGE_ST']:.2f} → {w.loc[0, 'WAGE_ST2']:.2f}")

    cell = df.groupby("STATE")[["fte1", "fte2"]].mean()
    did_avail = (cell.loc[1, "fte2"] - cell.loc[1, "fte1"]) - (cell.loc[0, "fte2"] - cell.loc[0, "fte1"])
    print("\n2×2 均值表（各格用全部可得样本）：")
    print(cell.rename(index={0: "PA(对照)", 1: "NJ(处理)"}, columns={"fte1": "调薪前", "fte2": "调薪后"}).round(2).to_string())
    print(f"[朴素] NJ 前后对比 : {cell.loc[1, 'fte2'] - cell.loc[1, 'fte1']:+.2f}")
    print(f"[DiD 手算]         : {did_avail:+.2f}")

    bal = df.dropna(subset=["fte1", "fte2"]).copy()
    bal["d_fte"] = bal.fte2 - bal.fte1
    m = smf.ols("d_fte ~ STATE", bal).fit(cov_type="HC1")
    b, se = float(m.params["STATE"]), float(m.bse["STATE"])
    print(f"[DiD 回归，两期都有数据的 {len(bal)} 家店] β = {b:.2f}  (稳健SE {se:.2f}, 95%CI {ci(b, se)}, p={m.pvalues['STATE']:.3f})")
    m2 = smf.ols("d_fte ~ STATE + C(CHAIN) + CO_OWNED", bal).fit(cov_type="HC1")
    b2, se2 = float(m2.params["STATE"]), float(m2.bse["STATE"])
    print(f"[加入连锁品牌、是否直营控制变量]      β = {b2:.2f}  (稳健SE {se2:.2f})")
    print("论文表 3 报告的 DiD 为 2.76（SE 1.36）。只有两期数据，平行趋势无法检验，这是本数据的硬伤。")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for st, color, name in [(1, BLUE, "新泽西（上调最低工资）"), (0, ORANGE, "宾夕法尼亚（对照）")]:
        ys = [cell.loc[st, "fte1"], cell.loc[st, "fte2"]]
        ax.plot([0, 1], ys, color=color, marker="o", ms=7)
        ax.annotate(f"{name} {ys[1]:.1f}", (1, ys[1]), xytext=(8, -7 if st == 1 else 7), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
        ax.annotate(f"{ys[0]:.1f}", (0, ys[0]), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", color=INK, fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["调薪前（1992 年 2–3 月）", "调薪后（1992 年 11–12 月）"])
    ax.set_xlim(-0.25, 1.75)
    ax.set_ylabel("每店全职等价雇员数")
    ax.set_title(f"Card-Krueger：对照州就业下降，处理州基本持平，DiD = {did_avail:+.2f}")
    fig_path = save(fig, "real_did_card_krueger.png")
    return {"did_all_available": round(float(did_avail), 3),
            "did_balanced": {"est": round(b, 3), "se": round(se, 3), "ci95": ci(b, se), "n": len(bal)},
            "did_with_controls": {"est": round(b2, 3), "se": round(se2, 3)},
            "published": {"est": 2.76, "se": 1.36, "source": "Card & Krueger (1994) 表 3"},
            "figure": fig_path}


# ------------------------------------------------------------------ PSM
H_COLS = ["recency", "log_history", "mens", "womens", "newbie", "zip_urban", "zip_rural", "ch_web", "ch_phone"]
H_LABELS = {"recency": "距上次购买月数", "log_history": "历史消费(对数)", "mens": "买过男装", "womens": "买过女装",
            "newbie": "近一年新客", "zip_urban": "城市", "zip_rural": "乡村", "ch_web": "网页渠道", "ch_phone": "电话渠道"}


def wmean_se(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    mu = np.average(y, weights=w)
    return float(mu), float(np.sqrt(np.sum(w**2 * (y - mu) ** 2)) / w.sum())


def run_psm() -> dict:
    banner("PSM · Hillstrom 邮件营销：人为制造选择偏差后，PSM 能否找回实验结果")
    df = pd.read_csv(REAL / "hillstrom" / "hillstrom.csv")
    df["email"] = (df.segment != "No E-Mail").astype(int)
    df["log_history"] = np.log(df.history)
    df["zip_urban"] = (df.zip_code == "Urban").astype(int)
    df["zip_rural"] = (df.zip_code == "Rural").astype(int)
    df["ch_web"] = (df.channel == "Web").astype(int)
    df["ch_phone"] = (df.channel == "Phone").astype(int)
    df["visit_pct"] = df.visit * 100.0  # 用百分点表示，读起来方便
    print(f"原始随机实验：{len(df):,} 名客户，{df.email.mean():.1%} 收到邮件")

    # 1) 随机实验的结果 = 真实答案
    def rct(y: str, w: np.ndarray) -> tuple[float, float]:
        t = df.email.to_numpy() == 1
        m1, s1 = wmean_se(df[y].to_numpy()[t], w[t])
        m0, s0 = wmean_se(df[y].to_numpy()[~t], w[~t])
        return m1 - m0, float(np.hypot(s1, s0))

    ones = np.ones(len(df))
    ate_v, se_v = rct("visit_pct", ones)
    ate_s, se_s = rct("spend", ones)
    print(f"[随机实验·全体] 邮件使两周内访问率 +{ate_v:.2f} 个百分点 (SE {se_v:.2f})，人均消费 +${ate_s:.2f} (SE {se_s:.2f})")

    # 2) 人为制造偏差：假装运营只给“高价值、近期活跃”的客户发邮件
    z = lambda v: (v - v.mean()) / v.std()
    p_sel = 1 / (1 + np.exp(-(-0.3 + 1.0 * z(df.log_history) - 0.8 * z(df.recency))))
    rng = np.random.default_rng(20261215)
    keep = (df.email == 0) | (rng.random(len(df)) < p_sel)
    obs = df[keep].reset_index(drop=True)
    print(f"\n制造偏差后的“观察性数据”：{len(obs):,} 名客户，收到邮件 {int(obs.email.sum()):,}，未收到 {int((obs.email == 0).sum()):,}")

    # 被选中发邮件的那类客户的真实效应：在完整实验里按入选概率加权，两组都加权
    bench_v, bse_v = rct("visit_pct", p_sel.to_numpy())
    bench_s, bse_s = rct("spend", p_sel.to_numpy())
    print(f"[实验基准·被选中的客户群] 访问率 +{bench_v:.2f} 个百分点 (SE {bse_v:.2f})，消费 +${bench_s:.2f} (SE {bse_s:.2f})")

    out = {}
    ps = np.clip(psm.propensity(obs, H_COLS, "email"), 0.01, 0.99)
    for y, unit, bench in [("visit_pct", "个百分点", bench_v), ("spend", "美元", bench_s)]:
        naive = obs.loc[obs.email == 1, y].mean() - obs.loc[obs.email == 0, y].mean()
        m = psm.match(obs, ps, tcol="email", ycol=y)
        ipw, dr = psm.ipw_and_dr(obs, ps, H_COLS, "email", y)
        se_ipw, se_dr = psm.bootstrap_se(obs, H_COLS, reps=100, tcol="email", ycol=y)
        print(f"\n结果变量 {y}（{unit}），实验基准 {bench:.2f}")
        print(f"  [朴素]     {naive:+.2f}")
        print(f"  [PSM 匹配] {m['att']:+.2f}  (SE {m['se']:.2f}, 95%CI {ci(m['att'], m['se'])})")
        print(f"  [IPW 加权] {ipw:+.2f}  (自助法SE {se_ipw:.2f})")
        print(f"  [双重稳健] {dr:+.2f}  (自助法SE {se_dr:.2f})")
        out[y] = {"benchmark": round(bench, 3), "naive": round(float(naive), 3),
                  "psm": {"est": round(float(m["att"]), 3), "se": round(float(m["se"]), 3), "ci95": ci(m["att"], m["se"])},
                  "ipw": {"est": round(ipw, 3), "se": round(se_ipw, 3)},
                  "doubly_robust": {"est": round(dr, 3), "se": round(se_dr, 3)}}
        if y == "visit_pct":
            m_visit = m

    bal = psm.balance_table(obs, m_visit, H_COLS, "email")
    print("\n协变量平衡表：")
    print(bal.assign(covariate=bal.covariate.map(H_LABELS)).round(3).to_string(index=False))
    print(f"匹配成功率 {m_visit['matched_share']:.1%}，匹配后最大 |SMD| = {bal.smd_after.abs().max():.3f}")

    b = bal.assign(a=bal.smd_before.abs()).sort_values("a")
    fig, ax = plt.subplots(figsize=(7.6, 4))
    ys = np.arange(len(b))
    ax.hlines(ys, b.smd_after.abs(), b.smd_before.abs(), color=AXIS, lw=1.5, zorder=1)
    ax.scatter(b.smd_before.abs(), ys, color=ORANGE, s=55, label="匹配前", zorder=2)
    ax.scatter(b.smd_after.abs(), ys, color=BLUE, s=55, label="匹配后", zorder=2)
    ax.axvline(0.1, color=INK2, ls="--", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([H_LABELS[c] for c in b.covariate])
    ax.set_xlabel("|标准化均值差 SMD|")
    ax.set_title("Hillstrom：匹配前后的协变量平衡（偏差为人为制造）")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return {"rct_full": {"visit_pct": [round(ate_v, 3), round(se_v, 3)], "spend": [round(ate_s, 3), round(se_s, 3)]},
            "benchmark_se": {"visit_pct": round(bse_v, 3), "spend": round(bse_s, 3)},
            "n_observational": len(obs), "outcomes": out,
            "max_abs_smd_after": round(float(bal.smd_after.abs().max()), 4),
            "figure": save(fig, "real_psm_hillstrom.png")}


# ------------------------------------------------------------------ RDD
def run_rdd() -> dict:
    banner("RDD · 美国参议院选举：这次险胜，对下次选举得票率的影响（在任优势）")
    from rdrobust import rdrobust
    raw = pd.read_csv(REAL / "senate" / "rdrobust_senate.csv")
    df = raw.dropna(subset=["vote", "margin"]).reset_index(drop=True)
    print(f"{len(df):,} 场选举。驱动变量 margin = 民主党本次得票差距（>0 即获胜），结果 vote = 民主党下次得票率")
    naive = df.loc[df.margin >= 0, "vote"].mean() - df.loc[df.margin < 0, "vote"].mean()
    print(f"[朴素] 获胜州 vs 落败州 下次得票率差 : {naive:+.1f} 个百分点")

    r = rdrobust(y=df.vote, x=df.margin, c=0)
    h = float(r.bws.iloc[0, 0])
    conv, rob_ci = float(r.coef.iloc[0, 0]), [round(float(r.ci.iloc[2, 0]), 3), round(float(r.ci.iloc[2, 1]), 3)]
    print(f"\n[rdrobust] 最优带宽 {h:.3f}，常规估计 {conv:.3f}，稳健95%CI {rob_ci}")
    hand = rdd.local_linear(df, "vote", 0.0, h, x="margin")
    print(f"[手写局部线性，同一带宽] {hand['est']:.3f}  (HC1 SE {hand['se']:.2f})"
          f"  → 与 rdrobust 相差 {abs(hand['est'] - conv):.4f}")

    bw = pd.DataFrame([{"h": hh, **rdd.local_linear(df, "vote", 0.0, hh, x="margin")} for hh in (5, 10, 15, 20, 25, 30)])
    print("\n带宽敏感性：")
    print(bw.round(2).to_string(index=False))

    dens = rdd.density_test(raw.dropna(subset=["margin"]), 0.0, window=50, width=2.5, x="margin")
    print(f"\n[密度检验] 断点处选举场次对数跳跃 = {dens['log_jump']:+.3f} (p={dens['p']:.3f})")
    cov = {}
    for c in ("population", "termshouse", "termssenate"):
        sub = raw.dropna(subset=[c, "margin"])
        cov[c] = rdd.local_linear(sub, c, 0.0, h, x="margin")
        print(f"[协变量连续性] {c:<12} 跳跃 = {cov[c]['est']:+.3f} (p={cov[c]['p']:.3f})")
    placebo = {}
    for c in (-20.0, -10.0, 10.0, 20.0):
        side = df[df.margin < 0] if c < 0 else df[df.margin >= 0]
        placebo[c] = rdd.local_linear(side, "vote", c, 10.0, x="margin")
        print(f"[安慰剂断点] margin={c:+.0f} 处跳跃 = {placebo[c]['est']:+.2f} (p={placebo[c]['p']:.3f})")

    win = df[df.margin.abs() <= 50]
    bins = np.arange(-50, 51, 2.5)
    g = win.groupby(pd.cut(win.margin, bins, right=False), observed=False).vote.mean()
    mids = (bins[:-1] + bins[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for side, color, label in [(mids < 0, ORANGE, "本次落败"), (mids >= 0, BLUE, "本次获胜")]:
        ax.scatter(mids[side], g.values[side], color=color, s=28, label=f"{label}（每 2.5 点一个分箱均值）")
        sub = df[(df.margin < 0) if color == ORANGE else (df.margin >= 0)]
        sub = sub[sub.margin.abs() <= h]
        coef = np.polyfit(sub.margin, sub.vote, 1, w=np.sqrt(1 - sub.margin.abs() / h + 1e-9))
        xs = np.linspace(sub.margin.min(), sub.margin.max(), 50)
        ax.plot(xs, np.polyval(coef, xs), color=color)
    ax.axvline(0, color=AXIS, ls="--", lw=1.2)
    ax.set_xlabel("民主党本次选举得票差距（百分点），0 为胜负线")
    ax.set_ylabel("民主党下次选举得票率（%）")
    ax.set_title(f"参议院选举：险胜使下次得票率跳升约 {conv:.1f} 个百分点")
    ax.legend(loc="upper left")
    rnd = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
    return {"naive": round(float(naive), 3),
            "rdrobust": {"bandwidth": round(h, 3), "conventional": round(conv, 3), "robust_ci95": rob_ci},
            "hand_local_linear": rnd(hand),
            "bandwidth_sensitivity": bw.round(3).to_dict("records"),
            "density_test": {"log_jump": round(dens["log_jump"], 4), "p": round(dens["p"], 4)},
            "covariate_continuity": {c: rnd(v) for c, v in cov.items()},
            "placebo_cutoffs": {str(int(c)): rnd(v) for c, v in placebo.items()},
            "figure": save(fig, "real_rdd_senate.png")}


def main() -> None:
    setup()
    res = {"did_card_krueger": run_did(), "psm_hillstrom": run_psm(), "rdd_senate": run_rdd()}
    (OUT / "results_real.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写入 outputs/results_real.json 和 outputs/figures/real_*.png")


if __name__ == "__main__":
    main()
