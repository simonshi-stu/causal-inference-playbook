"""生成“鲜达”即时零售平台的三份模拟数据，并把真实因果效应写入 ground_truth.json。

为什么用模拟数据：真实业务里永远不知道真实效应，没法判断方法对不对。
这里的数据生成过程（DGP）是我们自己写的，所以每个估计值都能和“标准答案”对账。
分析脚本不读取 ground_truth.json，只有 run_all.py 在最后对账时才读。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import DATA, setup

SEED = 20261214


# ---------------------------------------------------------------- 场景一：DiD
def gen_did(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """城市 × 周 面板。第 12 周起，24 个城市把免运费门槛从 39 元降到 29 元。

    埋的坑：
    1. 试点城市是运营挑的大城市，基线订单本来就高（横向直接比会高估）。
    2. 全平台有共同增长趋势，第 15 周还有大促（前后直接比会高估）。
    3. 对照候选里混了 8 个“新开城”，它们自身在高速增长，不满足平行趋势。
    """
    n_weeks, launch = 20, 12
    ramp = [3.0, 4.5, 5.5]  # 政策效应：前两周爬坡，之后稳定在 5.5
    groups = ["treated"] * 24 + ["control_mature"] * 28 + ["control_new"] * 8
    rows, effects = [], []
    for i, g in enumerate(groups):
        if g == "treated":
            base, age = rng.normal(118, 10), int(rng.integers(36, 96))
        elif g == "control_mature":
            base, age = rng.normal(100, 10), int(rng.integers(30, 90))
        else:
            base, age = rng.normal(70, 8), int(rng.integers(3, 10))
        slope = 0.9 + rng.normal(0, 0.1) if g == "control_new" else 0.0
        users = int(rng.lognormal(12.2 if g != "control_new" else 10.8, 0.4))
        eps = 0.0
        for w in range(n_weeks):
            common = 0.5 * w + 4 * np.sin(2 * np.pi * w / 8) + (8 if w == 15 else 0)
            k = w - launch
            eff = ramp[min(k, 2)] if (g == "treated" and k >= 0) else 0.0
            eps = 0.5 * eps + rng.normal(0, 1.8)  # 城市内序列相关 → 需要聚类标准误
            y = base + common + slope * w + eff + eps
            rows.append({
                "city_id": f"C{i:03d}",
                "week": w,
                "pilot_city": int(g == "treated"),
                "policy_on": int(g == "treated" and k >= 0),
                "city_launch_months": age,
                "active_users": users,
                "orders_per_1k_users": round(y, 2),
            })
            if g == "treated" and k >= 0:
                effects.append(eff)
    truth = {
        "estimand": "ATT：试点城市在政策期内，每千活跃用户周订单数的平均提升",
        "true_att": round(float(np.mean(effects)), 4),
        "launch_week": launch,
        "note": "city_launch_months < 12 的 8 个新开城不满足平行趋势，应从对照组剔除",
    }
    return pd.DataFrame(rows), truth


# ---------------------------------------------------------------- 场景二：PSM
def gen_psm(rng: np.random.Generator, n: int = 40_000) -> tuple[pd.DataFrame, dict]:
    """用户截面。用户自己决定是否购买付费会员（自选择）。

    埋的坑：
    1. 高消费、高活跃用户更愿意买会员，他们不买也消费更多（朴素对比严重高估）。
    2. cart_adds_7d（近 7 天加购次数）代表“近期购买意图”，同时影响入会和消费。
       漏掉它，条件独立性就不成立，PSM 依然有偏。
    """
    z = rng.normal(size=n)  # 潜在的消费能力
    intent = rng.normal(size=n)  # 潜在的近期购买意图
    spend90 = np.exp(6.2 + 0.55 * z + rng.normal(0, 0.35, n))
    orders90 = rng.poisson(np.clip(spend90 / 75, 0.3, None))
    visits30 = rng.poisson(np.exp(2.2 + 0.25 * z + 0.25 * intent))
    cart7 = rng.poisson(np.exp(0.6 + 0.15 * z + 0.6 * intent))
    tenure = np.clip(rng.gamma(2.0, 9.0, n), 1, 96).round(0)
    age = np.clip(rng.normal(31, 8, n), 18, 65).round(0)
    is_ios = rng.binomial(1, 1 / (1 + np.exp(-(-0.4 + 0.5 * z))))
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.35, 0.40, 0.25])

    def zs(v):
        return (v - v.mean()) / v.std()

    logit = (-2.0 + 0.85 * zs(np.log(spend90)) + 0.45 * zs(visits30) + 0.70 * zs(cart7)
             + 0.25 * is_ios - 0.20 * (city_tier - 2) + 0.10 * zs(tenure))
    p = 1 / (1 + np.exp(-logit))
    member = rng.binomial(1, p)

    tau = np.clip(35 + 12 * zs(np.log(spend90)), 10, 80)  # 异质性效应：重度用户受益更多
    y0 = (40 + 9 * np.sqrt(spend90) + 2.5 * visits30 + 18 * cart7 + 6 * is_ios
          + 0.3 * tenure - 5 * (city_tier - 2) + rng.normal(0, 45, n))
    y = y0 + tau * member

    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "is_member": member,
        "spend_90d": spend90.round(2),
        "orders_90d": orders90,
        "visits_30d": visits30,
        "cart_adds_7d": cart7,
        "tenure_months": tenure.astype(int),
        "age": age.astype(int),
        "is_ios": is_ios,
        "city_tier": city_tier,
        "spend_next_30d": y.round(2),
    })
    truth = {
        "estimand": "ATT：已购会员用户，未来 30 天消费因会员身份带来的平均提升（元）",
        "true_att": round(float(tau[member == 1].mean()), 4),
        "true_ate": round(float(tau.mean()), 4),
        "note": "cart_adds_7d 是关键混淆变量，漏掉会高估",
    }
    return df, truth


# ---------------------------------------------------------------- 场景三：RDD
def gen_rdd(rng: np.random.Generator, n: int = 80_000) -> tuple[pd.DataFrame, dict]:
    """用户截面。过去 90 天消费满 1000 元自动升级金卡（免配送费 + 每月券包）。

    埋的坑：金卡用户本来就是高消费用户，金卡 vs 非金卡直接比毫无意义。
    """
    cutoff = 1000.0
    x = np.clip(np.exp(rng.normal(6.6, 0.55, n)), 50, 5000)
    gold = (x >= cutoff).astype(int)
    tau = 25 + 0.02 * (x - cutoff)  # 断点处的真实跳跃 = 25 元
    y = 60 + 0.24 * x - 0.00003 * x**2 + tau * gold + rng.normal(0, 60, n)
    # 协变量：随消费平滑变化，在断点处不应跳跃
    tenure = np.clip(10 + 0.008 * x + rng.normal(0, 8, n), 1, 96)
    age = np.clip(29 + 0.002 * x + rng.normal(0, 8, n), 18, 65)
    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "spend_prev_90d": x.round(2),
        "is_gold": gold,
        "tenure_months": tenure.round(0).astype(int),
        "age": age.round(0).astype(int),
        "spend_next_30d": y.round(2),
    })
    truth = {
        "estimand": "LATE：消费额恰在 1000 元门槛处的用户，金卡对未来 30 天消费的提升（元）",
        "true_late_at_cutoff": 25.0,
        "cutoff": cutoff,
        "note": "只对门槛附近用户成立，不能外推到全体金卡用户",
    }
    return df, truth


def main() -> None:
    setup()
    rng = np.random.default_rng(SEED)
    did, t1 = gen_did(rng)
    psm, t2 = gen_psm(rng)
    rdd, t3 = gen_rdd(rng)
    did.to_csv(DATA / "did_city_week.csv", index=False)
    psm.to_csv(DATA / "psm_members.csv", index=False)
    rdd.to_csv(DATA / "rdd_gold_tier.csv", index=False)
    (DATA / "ground_truth.json").write_text(
        json.dumps({"seed": SEED, "did": t1, "psm": t2, "rdd": t3}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"did_city_week.csv  {did.shape}")
    print(f"psm_members.csv    {psm.shape}  会员占比 {psm.is_member.mean():.1%}")
    print(f"rdd_gold_tier.csv  {rdd.shape}  金卡占比 {rdd.is_gold.mean():.1%}")


if __name__ == "__main__":
    main()
