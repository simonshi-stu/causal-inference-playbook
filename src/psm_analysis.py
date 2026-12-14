"""场景二 · 倾向得分匹配 (PSM)

业务问题：付费会员（15 元/月）让用户未来 30 天多消费了多少？
          用户是自己决定买不买的，没有随机实验。

分析步骤：
  1. 朴素对比（会员 vs 非会员）错得有多离谱
  2. 逻辑回归估计倾向得分，检查共同支撑域
  3. 1:1 最近邻匹配（带卡钳、可放回），检查协变量平衡 (SMD)
  4. 估计 ATT，并用 IPW、双重稳健两种方法交叉验证
  5. 关键一课：漏掉一个混淆变量会怎样
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import AXIS, BLUE, DATA, INK2, ORANGE, banner, ci, save, setup, smd

T, Y = "is_member", "spend_next_30d"
X_BASIC = ["log_spend_90d", "orders_90d", "visits_30d", "tenure_months", "age", "is_ios", "city_tier"]
X_FULL = X_BASIC + ["cart_adds_7d"]
LABELS = {"log_spend_90d": "近90天消费(对数)", "orders_90d": "近90天订单数", "visits_30d": "近30天访问次数",
          "tenure_months": "注册月数", "age": "年龄", "is_ios": "iOS 用户", "city_tier": "城市等级",
          "cart_adds_7d": "近7天加购次数"}


def propensity(df: pd.DataFrame, cols: list[str], tcol: str = T) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=1000))
    model.fit(df[cols], df[tcol])
    return model.predict_proba(df[cols])[:, 1]


def match(df: pd.DataFrame, ps: np.ndarray, caliper_sd: float = 0.2, tcol: str = T, ycol: str = Y) -> dict:
    """在 logit(倾向得分) 上做 1:1 最近邻匹配，可放回，卡钳 = 0.2 个标准差。"""
    lp = np.log(ps / (1 - ps))
    t_idx, c_idx = np.where(df[tcol] == 1)[0], np.where(df[tcol] == 0)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(lp[c_idx].reshape(-1, 1))
    dist, pos = nn.kneighbors(lp[t_idx].reshape(-1, 1))
    keep = dist[:, 0] <= caliper_sd * lp.std()
    mt, mc = t_idx[keep], c_idx[pos[keep, 0]]
    y = df[ycol].to_numpy()
    diff = y[mt] - y[mc]
    att = diff.mean()
    # 可放回匹配：同一个对照被用 K 次，方差要按 K² 放大（Abadie-Imbens 思路的简化版）
    k = np.bincount(mc, minlength=len(df))[np.unique(mc)]
    s2 = np.var(diff, ddof=1) / 2
    se = np.sqrt(s2 * (len(mt) + (k**2).sum())) / len(mt)
    return {"att": att, "se": se, "t_idx": mt, "c_idx": mc,
            "matched_share": keep.mean(), "n_controls_used": len(k)}


def ipw_and_dr(df: pd.DataFrame, ps: np.ndarray, cols: list[str], tcol: str = T, ycol: str = Y) -> tuple[float, float]:
    """IPW-ATT 和双重稳健 ATT。对照组权重 = e/(1-e)，把对照组“重加权成处理组的样子”。"""
    t, y = df[tcol].to_numpy(), df[ycol].to_numpy()
    w = ps / (1 - ps)
    ipw = y[t == 1].mean() - np.average(y[t == 0], weights=w[t == 0])
    m0 = LinearRegression().fit(df.loc[t == 0, cols], y[t == 0]).predict(df[cols])
    r = y - m0  # 结果模型没解释掉的残差，再用权重修正一次
    dr = r[t == 1].mean() - np.average(r[t == 0], weights=w[t == 0])
    return float(ipw), float(dr)


def bootstrap_se(df: pd.DataFrame, cols: list[str], reps: int = 100, seed: int = 7,
                 tcol: str = T, ycol: str = Y) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        b = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        out.append(ipw_and_dr(b, np.clip(propensity(b, cols, tcol), 0.01, 0.99), cols, tcol, ycol))
    sd = np.std(out, axis=0, ddof=1)
    return float(sd[0]), float(sd[1])


def balance_table(df: pd.DataFrame, m: dict, cols: list[str], tcol: str = T) -> pd.DataFrame:
    t = df[tcol].to_numpy() == 1
    rows = []
    for c in cols:
        v = df[c].to_numpy(dtype=float)
        pooled = np.sqrt((v[t].var(ddof=1) + v[~t].var(ddof=1)) / 2)  # 前后用同一个分母，才可比
        rows.append({"covariate": c,
                     "smd_before": (v[t].mean() - v[~t].mean()) / pooled,
                     "smd_after": (v[m["t_idx"]].mean() - v[m["c_idx"]].mean()) / pooled})
    return pd.DataFrame(rows)


def plot_overlap(df: pd.DataFrame, ps: np.ndarray, tcol: str = T) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 41)
    t = df[tcol].to_numpy() == 1
    ax.hist(ps[~t], bins=bins, density=True, color=ORANGE, alpha=0.55, label="非会员", edgecolor="white", lw=0.6)
    ax.hist(ps[t], bins=bins, density=True, color=BLUE, alpha=0.55, label="会员", edgecolor="white", lw=0.6)
    ax.set_xlabel("倾向得分（模型预测的入会概率）")
    ax.set_ylabel("密度")
    ax.set_title("共同支撑域：两组的倾向得分分布有充分重叠，才能匹配")
    ax.legend()
    return save(fig, "psm_1_overlap.png")


def plot_balance(bal: pd.DataFrame) -> str:
    b = bal.assign(a=bal.smd_before.abs()).sort_values("a")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ys = np.arange(len(b))
    ax.hlines(ys, b.smd_after.abs(), b.smd_before.abs(), color=AXIS, lw=1.5, zorder=1)
    ax.scatter(b.smd_before.abs(), ys, color=ORANGE, s=55, label="匹配前", zorder=2)
    ax.scatter(b.smd_after.abs(), ys, color=BLUE, s=55, label="匹配后", zorder=2)
    ax.axvline(0.1, color=INK2, ls="--", lw=1)
    ax.annotate("0.1 平衡阈值", (0.1, len(b) - 0.6), xytext=(5, 0), textcoords="offset points",
                color=INK2, fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[c] for c in b.covariate])
    ax.set_xlabel("|标准化均值差 SMD|")
    ax.set_title("协变量平衡图：匹配后所有特征的差异都应落在 0.1 以内")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, "psm_2_balance.png")


def run() -> dict:
    setup()
    banner("场景二 · PSM：付费会员对用户消费的影响")
    df = pd.read_csv(DATA / "psm_members.csv")
    tcol, ycol = T, Y
    df["log_spend_90d"] = np.log(df.spend_90d)

    naive = df.loc[df[tcol] == 1, Y].mean() - df.loc[df[tcol] == 0, Y].mean()
    print(f"样本 {len(df):,}，会员占比 {df[tcol].mean():.1%}")
    print(f"[朴素] 会员 vs 非会员 未来30天消费差 : {naive:+.1f} 元  ← 会员本来就是高消费人群")

    res = {}
    for tag, cols in [("basic", X_BASIC), ("full", X_FULL)]:
        ps = np.clip(propensity(df, cols), 0.01, 0.99)
        m = match(df, ps)
        ipw, dr = ipw_and_dr(df, ps, cols)
        se_ipw, se_dr = bootstrap_se(df, cols)
        bal = balance_table(df, m, X_FULL)  # 始终检查全部特征，包括没进模型的
        res[tag] = {"ps": ps, "m": m, "bal": bal, "ipw": (ipw, se_ipw), "dr": (dr, se_dr)}
        name = "基础特征（漏掉近7天加购）" if tag == "basic" else "完整特征（含近7天加购）"
        print(f"\n--- {name} ---")
        print(f"匹配成功率 {m['matched_share']:.1%}，用到 {m['n_controls_used']:,} 个不同的对照用户")
        print(f"匹配后最大 |SMD| = {bal.smd_after.abs().max():.3f}"
              f"（{LABELS[bal.loc[bal.smd_after.abs().idxmax(), 'covariate']]}）")
        print(f"[PSM 匹配] ATT = {m['att']:.1f}  (SE {m['se']:.1f}, 95%CI {ci(m['att'], m['se'])})")
        print(f"[IPW 加权] ATT = {ipw:.1f}  (自助法SE {se_ipw:.1f})")
        print(f"[双重稳健] ATT = {dr:.1f}  (自助法SE {se_dr:.1f})")

    full, basic = res["full"], res["basic"]
    print("\n协变量平衡表（完整特征）：")
    print(full["bal"].assign(covariate=full["bal"].covariate.map(LABELS)).round(3).to_string(index=False))

    figs = [plot_overlap(df, full["ps"]), plot_balance(full["bal"])]

    def pack(r):
        return {"psm": {"est": round(r["m"]["att"], 3), "se": round(r["m"]["se"], 3),
                        "ci95": ci(r["m"]["att"], r["m"]["se"])},
                "ipw": {"est": round(r["ipw"][0], 3), "se": round(r["ipw"][1], 3)},
                "doubly_robust": {"est": round(r["dr"][0], 3), "se": round(r["dr"][1], 3)},
                "max_abs_smd_after": round(float(r["bal"].smd_after.abs().max()), 4),
                "matched_share": round(float(r["m"]["matched_share"]), 4)}

    return {
        "naive": round(naive, 3),
        "basic_covariates": pack(basic),
        "full_covariates": pack(full),
        "final_estimate": round(full["m"]["att"], 3),
        "final_ci95": ci(full["m"]["att"], full["m"]["se"]),
        "figures": figs,
    }


if __name__ == "__main__":
    run()
