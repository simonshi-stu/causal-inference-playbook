"""一键运行：生成数据 → 三个分析 → 与真实效应对账 → 输出 results.json 和 report.md。

用法：python run_all.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import did_analysis  # noqa: E402
import generate_data  # noqa: E402
import psm_analysis  # noqa: E402
import rdd_analysis  # noqa: E402
from common import DATA, OUT, banner, setup  # noqa: E402


def verdict(est: float, ci95: list[float], truth: float) -> str:
    return "覆盖" if ci95[0] <= truth <= ci95[1] else "未覆盖"


def main() -> None:
    setup()
    banner("生成模拟数据")
    generate_data.main()

    res = {"did": did_analysis.run(), "psm": psm_analysis.run(), "rdd": rdd_analysis.run()}
    truth = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    t = {"did": truth["did"]["true_att"], "psm": truth["psm"]["true_att"],
         "rdd": truth["rdd"]["true_late_at_cutoff"]}

    banner("对账：估计值 vs 真实效应")
    rows = [
        ("DiD", "免运费门槛 → 每千用户周订单", res["did"]["naive_before_after"], "did", "单"),
        ("PSM", "付费会员 → 未来30天消费", res["psm"]["naive"], "psm", "元"),
        ("RDD", "金卡等级 → 未来30天消费", res["rdd"]["naive"], "rdd", "元"),
    ]
    lines = ["| 方法 | 业务问题 | 朴素对比 | 因果估计 | 95% 置信区间 | 真实效应 | 区间是否覆盖真值 |",
             "|---|---|---|---|---|---|---|"]
    for name, q, naive, key, unit in rows:
        est, c = res[key]["final_estimate"], res[key]["final_ci95"]
        v = verdict(est, c, t[key])
        res[key]["truth"], res[key]["ci_covers_truth"] = t[key], v == "覆盖"
        print(f"{name}: 朴素 {naive:+.1f} | 估计 {est:.2f} {c} | 真实 {t[key]:.2f} | {v}")
        lines.append(f"| {name} | {q} | {naive:+.1f} {unit} | {est:.2f} {unit} | [{c[0]:.2f}, {c[1]:.2f}] "
                     f"| {t[key]:.2f} {unit} | {v} |")

    d, p, r = res["did"], res["psm"], res["rdd"]
    report = f"""# 分析结果报告（由 run_all.py 自动生成）

## 总览

{chr(10).join(lines)}

## 场景一 · DiD

- 朴素横向对比 {d['naive_cross_section']:+.2f}，朴素前后对比 {d['naive_before_after']:+.2f}，真实效应 {t['did']:.2f}。
- 对照组含新开城时：TWFE = {d['twfe_all_controls']['est']:.2f}，事前联合 F 检验 p = {d['twfe_all_controls']['pretrend_joint_p']:.4f}，事前线性趋势差 {d['twfe_all_controls']['pretrend_slope']:+.3f}/周（p = {d['twfe_all_controls']['pretrend_slope_p']:.4f}）。
- 只用成熟城市做对照：TWFE = {d['twfe_mature_controls']['est']:.2f}（聚类 SE {d['twfe_mature_controls']['se']:.2f}），事前联合 F 检验 p = {d['twfe_mature_controls']['pretrend_joint_p']:.4f}，事前线性趋势差 {d['twfe_mature_controls']['pretrend_slope']:+.3f}/周（p = {d['twfe_mature_controls']['pretrend_slope_p']:.4f}）。
- 安慰剂（假设第 6 周上线）：{d['placebo']['est']:+.2f}，p = {d['placebo']['p']:.3f}。

![趋势图](figures/did_1_trends.png)
![事件研究](figures/did_2_event_study.png)

## 场景二 · PSM

- 朴素对比 {p['naive']:+.1f} 元，真实 ATT {t['psm']:.1f} 元。
- 漏掉“近 7 天加购”：PSM = {p['basic_covariates']['psm']['est']:.1f}，IPW = {p['basic_covariates']['ipw']['est']:.1f}，双重稳健 = {p['basic_covariates']['doubly_robust']['est']:.1f}；匹配后最大 |SMD| = {p['basic_covariates']['max_abs_smd_after']:.3f}。
- 特征齐全：PSM = {p['full_covariates']['psm']['est']:.1f}（SE {p['full_covariates']['psm']['se']:.1f}），IPW = {p['full_covariates']['ipw']['est']:.1f}，双重稳健 = {p['full_covariates']['doubly_robust']['est']:.1f}；匹配后最大 |SMD| = {p['full_covariates']['max_abs_smd_after']:.3f}。

![共同支撑域](figures/psm_1_overlap.png)
![平衡图](figures/psm_2_balance.png)

## 场景三 · RDD

- 朴素对比 {r['naive']:+.1f} 元，断点处真实效应 {t['rdd']:.1f} 元。
- 局部线性（h=200）：{r['local_linear_h200']['est']:.1f} 元（SE {r['local_linear_h200']['se']:.1f}）。
- 密度检验 p = {r['density_test']['p']:.3f}；甜甜圈估计 {r['donut_10']['est']:.1f} 元。
- 安慰剂断点（800/900/1100/1200 元）的假跳跃：{'、'.join('%+.1f (p=%.3f)' % (v['est'], v['p']) for v in r['placebo_cutoffs'].values())}。
- rdrobust：{('常规 %.1f，稳健区间 %s，带宽 %.0f' % (r['rdrobust']['conventional'], r['rdrobust']['robust_ci95'], r['rdrobust']['bandwidth'])) if r['rdrobust'] else '未安装'}。

![断点图](figures/rdd_1_discontinuity.png)
![稳健性](figures/rdd_2_robustness.png)
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写入 outputs/report.md、outputs/results.json、outputs/figures/")


if __name__ == "__main__":
    main()
