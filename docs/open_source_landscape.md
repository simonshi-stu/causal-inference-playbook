# 因果推断开源工具与公开数据集（DiD / PSM / RDD）

> 核实日期：2026-12-14。版本号和发布时间取自 PyPI，许可证以 PyPI 元数据和 GitHub 仓库 LICENSE 为准。
> 这份清单由调研子任务用网络检索整理；主流程又对其中 24 个包的 PyPI 版本和发布日期做了抽查，23 个一致，pyfixest 那一次请求失败、未复核。
> 这些信息会过时，使用前请到 PyPI 或 GitHub 再确认。标“未核实”的条目表示没有找到一手来源。

本项目的三个脚本是手写版，用来看清每一步在算什么。真实工作中换成下面的成熟库：

- 回归类估计（DiD、固定效应、RDD 的局部回归）用专门的计量库。聚类标准误、带宽选择、交错处理这些细节它们已经处理好。
- 倾向得分和“不同用户效应不同”的问题用通用因果框架。
- 练手先用公开的随机实验数据（真实效应已知），再用观察性数据。

## 1. 通用因果推断框架

| 项目 | GitHub | pip 包名 | 维护方 | 许可证 | 最新发布 | 适用方法 | 什么时候选它 |
|---|---|---|---|---|---|---|---|
| DoWhy | https://github.com/py-why/dowhy | `dowhy` | PyWhy 社区（最初由微软发起） | MIT | 0.14（2025-11） | 因果图、识别、估计、反驳检验；内置 PSM、分层、IPW、IV、RDD 估计器 | 想把“画因果图、估计、做稳健性检验”串成一条流程 |
| EconML | https://github.com/py-why/EconML | `econml` | PyWhy 社区（来自微软研究院） | MIT | 0.17.1（2026-11） | 异质性效应：DML、DR-Learner、因果森林、元学习器 | 要估计“不同用户效应有多大”并据此定向投放 |
| CausalML | https://github.com/uber/causalml | `causalml` | Uber | Apache-2.0 | 0.18.0（2026-10） | Uplift 建模、元学习器、uplift 树、倾向得分模型、PSM（`causalml.match`） | 营销、补贴类场景，以及想要一个工业界常用的 PSM 实现 |
| DoubleML | https://github.com/DoubleML/doubleml-for-py | `doubleml` | DoubleML 团队（学界） | BSD-3-Clause | 0.11.5（2026-12） | 双重机器学习：PLR、IRM、IV，也支持 DiD 类模型 | 要严格按 DML 框架做推断 |
| CausalPy | https://github.com/pymc-labs/CausalPy | `causalpy` | PyMC Labs | Apache-2.0 | 0.9.0（2026-07） | 贝叶斯准实验：DiD、合成控制、RDD、中断时间序列 | 想要贝叶斯的不确定性表达，或团队已在用 PyMC |
| causallib | https://github.com/BiomedSciAI/causallib | `causallib` | IBM Research | Apache-2.0 | 0.10.0（2025-04） | IPW、标准化、双稳健、匹配，接口类似 scikit-learn | 偏医疗和观察性研究风格的加权与匹配 |

选型建议：入门先学 DoWhy，它把“假设、识别、估计、检验”讲得最清楚。做补贴定向常用 CausalML 或 EconML。DoWhy 本身不提供 DiD 估计器。

## 2. DiD、面板固定效应和合成控制

### 2.1 DiD 和面板回归

| 项目 | GitHub | pip 包名 | 维护方 | 许可证 | 最新发布 | 适用方法 | 什么时候选它 |
|---|---|---|---|---|---|---|---|
| pyfixest | https://github.com/py-econometrics/pyfixest | `pyfixest` | py-econometrics 社区 | MIT | 0.70.1（2026-12，未复核） | 高维固定效应 OLS/IV/泊松、聚类标准误；`feols`、`event_study`、`did2s`、`lpdid` | Python 里做 DiD 和事件研究的首选，语法照搬 R 的 fixest |
| linearmodels | https://github.com/bashtage/linearmodels | `linearmodels` | Kevin Sheppard | NCSA（BSD 类） | 7.1（2026-10） | `PanelOLS`、随机效应、IV/2SLS/GMM | 需要传统计量风格的面板回归和 IV |
| diff-diff | https://github.com/igerber/diff-diff | `diff-diff` | igerber 及贡献者 | MIT | 4.1.0（2026-11） | 经典 2x2、Callaway-Sant'Anna、Synthetic DiD、Honest DiD、事件研究；内置 Card-Krueger 数据 | 想要一个功能齐全的 DiD 专用包。项目较新，用于生产前建议和 R 结果对比 |
| moderndid | https://github.com/jordandeklerk/moderndid | `moderndid` | jordandeklerk | MIT | 0.4.1（2026-10） | Callaway-Sant'Anna、DRDiD、三重差分、连续处理 DiD、HonestDiD | 想用 R `did` 包体系的现代 DiD。需要 Python 3.12 及以上 |
| csdid | https://github.com/d2cml-ai/csdid | `csdid` | d2cml-ai | MIT | 0.4.5（2026-10） | Callaway-Sant'Anna 交错 DiD | 只需要这一个估计量，并想和 R `did` 包逐项对照 |
| differences | https://github.com/bernardodionisi/differences | `differences` | Bernardo Dionisi | GPL-3.0 | 0.3.0（2026-04） | Callaway-Sant'Anna 交错 DiD | 备选。GPL 许可证对商用分发有约束 |

### 2.2 合成控制、Synthetic DiD 和 CausalImpact

| 项目 | GitHub | pip 包名 | 维护方 | 许可证 | 最新发布 | 适用方法 | 什么时候选它 |
|---|---|---|---|---|---|---|---|
| pysyncon | https://github.com/sdfordham/pysyncon | `pysyncon` | sdfordham | MIT | 1.7.0（2026-09） | 合成控制及 robust、penalized、augmented 变体 | 只有一个或少数几个处理单元（比如单个城市上线新政策） |
| synthdid | https://github.com/d2cml-ai/synthdid.py | `synthdid` | d2cml-ai | MIT | 0.10.1（2024-06） | Synthetic DiD | 可用，发布不频繁；也可用 diff-diff 里的实现 |
| tfp-causalimpact | https://github.com/google/tfp-causalimpact | `tfp-causalimpact` | Google | Apache-2.0 | 0.2.0（2023-05） | 贝叶斯结构时间序列 | Google 官方的 Python 版 CausalImpact，评估单条时间序列的干预 |
| tfcausalimpact | https://github.com/WillianFuks/tfcausalimpact | `tfcausalimpact` | Willian Fuks | Apache-2.0 | 0.0.19（2026-09） | 同上 | 社区常用的移植版，API 接近 R 版 |

选型建议：标准 2x2 和事件研究用 pyfixest。各城市上线时间不同（交错 DiD）时，用 pyfixest 的 `did2s` 或 moderndid/csdid，并和 TWFE 结果对比。只有一两个处理城市时改用 pysyncon 或 CausalImpact。

## 3. PSM：匹配与加权

| 项目 | GitHub | pip 包名 | 维护方 | 许可证 | 最新发布 | 适用方法 | 什么时候选它 |
|---|---|---|---|---|---|---|---|
| psmpy | https://github.com/adriennekline/psmpy | `psmpy` | Adrienne Kline | MIT | 0.3.16（2025-11） | 逻辑回归估倾向得分、KNN 匹配、平衡性图 | 接口很小、专门做 PSM，适合入门演示 |
| causalinference | https://github.com/laurencium/causalinference | `causalinference` | Laurence Wong | BSD-3-Clause | 0.1.3.post1（2026-09） | 倾向得分估计、修剪、分层、匹配、加权 | 想按 Imbens-Rubin 教科书流程完整走一遍 |
| DoWhy 倾向得分估计器 | https://github.com/py-why/dowhy | `dowhy` | PyWhy | MIT | 见第 1 节 | PS 匹配、分层、加权、距离匹配 | 想让 PSM 和因果图、反驳检验放在同一流程 |
| CausalML 匹配模块 | https://github.com/uber/causalml/blob/master/causalml/match.py | `causalml` | Uber | Apache-2.0 | 见第 1 节 | `NearestNeighborMatch`（卡钳、放回、分组匹配）、`create_table_one` 平衡表 | 工业场景要卡钳、分组匹配和平衡表一起做 |
| causallib | https://github.com/BiomedSciAI/causallib | `causallib` | IBM Research | Apache-2.0 | 见第 1 节 | IPW、匹配、双稳健及评估图 | 更偏向加权方法 |
| MatchIt（R，参照） | https://github.com/kosukeimai/MatchIt | R 包 `MatchIt` | Noah Greifer、Kosuke Imai 等 | GPL (>= 2) | CRAN 4.8.2（2026-11） | 最近邻、最优、完全、CEM、遗传匹配 | 学界公认的标准实现。Python 结果有疑问时拿它对比 |

选型建议：Python 里没有和 MatchIt 同样全面的匹配库。常见做法是用 sklearn 或 CausalML 估倾向得分，用 `causalml.match` 做匹配和平衡检查，再用 DoWhy 做反驳检验。样本量够大时优先考虑 IPW 或双稳健估计。

## 4. RDD：rdpackages 系列

rdpackages 由 Cattaneo、Titiunik 等人维护，主页 https://rdpackages.github.io/ ，同一套方法有 R、Stata、Python 三个版本。

| 项目 | GitHub | pip 包名 | 许可证 | 最新发布 | 适用方法 | 什么时候选它 |
|---|---|---|---|---|---|---|
| rdrobust | https://github.com/rdpackages/rdrobust | `rdrobust` | GPL-3.0 | 2.1.2（2026-12） | 局部多项式估计、稳健偏差校正置信区间、最优带宽、RD 图；支持 sharp、fuzzy、kink | 任何 RDD 分析的默认选择（本项目已用它做交叉验证） |
| rddensity | https://github.com/rdpackages/rddensity | `rddensity` | GPL-3.0 | 3.0（2026-05） | 驱动变量在断点处的密度连续性检验 | 检查用户是否在门槛附近凑单，属于必做检验 |
| rdlocrand | https://github.com/rdpackages/rdlocrand | `rdlocrand` | GPL-3.0 | 3.0（2026-10） | 局部随机化框架下的推断和窗口选择 | 驱动变量离散或取值很少 |
| rdmulti | https://github.com/rdpackages/rdmulti | `rdmulti` | GPL-3.0 | 2.0.0（2026-05） | 多断点、累积断点、多驱动变量 | 业务里有多档门槛（满 99、199、299 减） |

选型建议：rdrobust 做估计，rddensity 做操纵检验，两者固定搭配。rdpackages 是 GPL-3.0，把代码嵌入闭源产品分发前要先评估合规；内部分析一般不受影响。

## 5. 公开练手数据集

### 5.1 三种方法的经典数据

| 数据集 | 对应方法 | 内容 | 获取方式 |
|---|---|---|---|
| LaLonde / NSW | PSM | 美国就业培训项目。经典问题：用观察性对照组能否复现随机实验的结果 | https://users.nber.org/~rdehejia/nswdata2.html ；Python 的 `causaldata` 包（`nsw_mixtape`、`cps_mixtape`） |
| Card & Krueger (1994) | DiD | 新泽西和宾夕法尼亚快餐店，最低工资上调前后的就业变化 | https://davidcard.berkeley.edu/data_sets.html （`njmin.zip`）；`diff-diff` 包的 `load_card_krueger()` |
| 选举 RDD（Lee 2008 及变体） | RDD | 以上次选举得票差距为驱动变量，估计在任优势 | rdrobust 仓库 `Python/` 目录的 `rdrobust_senate.csv`；`causaldata` 的 `close_elections_lmb`。Lee 2008 原始数据的一手下载地址未核实 |
| Castle Doctrine | 交错 DiD | 美国各州在不同年份通过“城堡法” | `causaldata` 包的 `castle` |

`causaldata`（https://github.com/NickCH-K/causaldata ，MIT，0.1.5）打包了 *The Effect* 和 *Causal Inference: The Mixtape* 两本书的数据，是 Python 里最省事的来源。

### 5.2 更贴近互联网场景的数据

| 数据集 | 场景 | 规模和字段 | 获取方式 | 许可证 |
|---|---|---|---|---|
| Criteo Uplift | 广告投放随机实验 | 约 1398 万行，12 个匿名特征，`treatment`、`visit`、`conversion`、`exposure` | https://ailab.criteo.com/criteo-uplift-prediction-dataset/ ；`sklift.datasets.fetch_criteo` | CC BY-NC-SA 4.0（不可商用） |
| Hillstrom 邮件营销 | 电商邮件随机实验 | 64,000 名客户，三组；结果是两周内访问、转化、消费 | https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html ；`sklift.datasets.fetch_hillstrom` | 未核实 |
| scikit-uplift 内置数据 | 零售、电信、电商 | `fetch_lenta`、`fetch_x5`、`fetch_megafon`、`fetch_lazada` 等 | https://github.com/maks-sh/scikit-uplift （MIT，0.7.1） | 各数据集不同，未逐一核实 |

选型建议：Hillstrom 最贴近本项目的电商场景，体量小，又是随机实验。可以从中人为制造选择偏差，再看 PSM 能否找回真实效应。

## 6. 工业界实践资料

| 公司 | 标题和链接 | 一句话概括 |
|---|---|---|
| Uber | [Using Causal Inference to Improve the Uber User Experience](https://www.uber.com/blog/causal-inference-at-uber/)（2019） | 总结实验方法和观察数据方法（PSM、IPTW、RDD、合成控制、DiD、IV），RDD 用加价门槛举例，DiD 用单城市上线举例 |
| Netflix | [A Survey of Causal Inference Applications at Netflix](https://netflixtechblog.com/a-survey-of-causal-inference-applications-at-netflix-b62d25175e6f)（2022） | 内部因果推断峰会综述，涉及 DiD、双重机器学习和推荐系统 |
| Airbnb | [Artificial Counterfactual Estimation (ACE)](https://medium.com/airbnb-engineering/artificial-counterfactual-estimation-ace-machine-learning-based-causal-inference-at-airbnb-ee32ee4d0512)（2022） | 用机器学习模型构造反事实，评估无法随机化的项目，用 A/A 测试校正偏差 |
| 美团 | [可信实验白皮书系列05：准实验](https://tech.meituan.com/2025/06/16/meituan-AB-Online-Controlled-Experiment-05.html)、[系列06：观察性研究](https://tech.meituan.com/2025/06/20/meituan-AB-Online-Controlled-Experiment-06.html)（2025） | 05 讲履约场景无法随机分流时怎么用 DiD；06 讲合成控制、匹配和 Causal Impact |

## 7. 按方法选库速查表

| 你要做的事 | 首选 | 备选 / 对照 | 本项目对应脚本 |
|---|---|---|---|
| 经典 2x2 DiD、TWFE | `pyfixest` | `linearmodels`、`diff-diff` | `src/did_analysis.py` |
| 事件研究和平行趋势检验 | `pyfixest.event_study` | `diff-diff` | `src/did_analysis.py` |
| 交错 DiD（上线时间不同） | `moderndid` 或 `csdid` | `pyfixest` 的 `did2s`；R 的 `did` | 练习题 |
| 处理单元很少 | `pysyncon` | `synthdid`、`CausalPy` | — |
| 单条时间序列的干预评估 | `tfp-causalimpact` / `tfcausalimpact` | `CausalPy` | — |
| 倾向得分匹配 | `causalml.match` | `psmpy`、`causalinference`；R 的 `MatchIt` | `src/psm_analysis.py` |
| IPW 和双稳健估计 | `DoWhy`、`EconML` | `causallib`、`DoubleML` | `src/psm_analysis.py` |
| 断点回归估计 | `rdrobust` | `CausalPy` | `src/rdd_analysis.py` |
| 断点操纵检验 | `rddensity` | — | `src/rdd_analysis.py`（简化版） |
| 多档门槛 | `rdmulti` / `rdlocrand` | — | 练习题 |
| 异质性效应和补贴定向 | `EconML` / `CausalML` | `scikit-uplift` | — |

许可证提醒：rdpackages 系列和 `differences` 是 GPL-3.0，Criteo 数据不可商用，其余主要库为 MIT、Apache-2.0 或 BSD 类。
