# 从淘汰记录估计观众票份额 · 反事实规则比较

观众投票未公开，团队利用评委分数和淘汰记录约束可能的投票份额。固定选手、评委分和观众支持率后，分别按比例制与名次制回放比赛，分析评分规则对淘汰人选的影响。

**2026 MCM Problem C · Honorable Mention**　团队项目，我参与建模与结果讨论。

[团队论文 PDF](docs/paper/team-paper.pdf) · [结果与原图](docs/results.md) · [票份额反演](src/q1_vote_inversion.py#L371-L410) · [规则对照](src/q2_rule_comparison.py#L175-L204) · [因素分析](src/q3_factor_analysis.py) · [动态评分](src/q4_dynamic_scoring.py) · [探索笔记](notebooks/README.md)

## 论文结果 · 规则改变了谁被淘汰

![团队论文图 5：比例制与名次制在各赛季淘汰最低观众票、最低评委分选手的频率。](docs/figures/paper-rules.png)

**固定票份额后，两种计分规则呈现不同的淘汰倾向。** 图中比例制更经常淘汰最低观众票选手，名次制通常更经常淘汰最低评委分选手。原图见终稿物理第 16 页／印刷第 12 页图 5；这是反事实规则回放，不能直接推出观众行为的因果变化。[结果定义、统计指标与复现范围](docs/results.md)

## 用代码验证规则

![同一组合成输入下，比例制淘汰 B，名次制淘汰 D。](docs/figures/voting-rules.png)

**比例制淘汰 B，名次制淘汰 D。** 这组四人合成示例中，B 与 D 的观众票份额相差 18 个百分点，在观众排名中只差一位。名次制舍去了票数差距，改变了最终的淘汰顺序。

以下为四名选手的**合成示例**。评委总分恰好为 100。比例制相加两类份额，合计最低者淘汰。名次制相加两项排名，名次和最大者淘汰。

| 选手 | 评委分 | 观众份额 | 比例制合计 | 名次和 |
|---|---:|---:|---:|---:|
| A | 30 | 42% | 0.72 | 1 + 1 = 2 |
| B | 27 | 6% | **0.33** | 2 + 4 = 6 |
| C | 24 | 28% | 0.52 | 3 + 2 = 5 |
| D | 19 | 24% | 0.43 | **4 + 3 = 7** |

<details>
<summary>用公开计分函数复算示例</summary>

从仓库根目录运行，依赖见 [requirements.txt](requirements.txt)。该示例直接调用两种规则，无需原始比赛数据。

```python
import numpy as np
from src.q2_rule_comparison import eliminate_under_percentage, eliminate_under_rank

judges = np.array([30, 27, 24, 19])
fans = np.array([0.42, 0.06, 0.28, 0.24])
by_share, totals = eliminate_under_percentage(judges, fans)
by_rank, ranks = eliminate_under_rank(judges, fans)
np.testing.assert_allclose(totals, [0.72, 0.33, 0.52, 0.43])
np.testing.assert_array_equal(ranks, [2, 6, 5, 7])
assert (by_share, by_rank) == (1, 3)
print("ABCD"[by_share], "ABCD"[by_rank])
```

</details>

## 技术方案 · 投票反演与反事实模拟

[公开脚本](src)整理了四个分析环节，[五份 Notebook](notebooks)包含 [Metropolis-Hastings 采样](notebooks/q1_vote_inversion.ipynb)与[混合效应和生存分析](notebooks/q3_lmm_cox.ipynb)等早期探索。下表对照 Python 脚本与论文采用的方法。

| 任务 | 仓库中的实现 | 论文方法 |
|---|---|---|
| 估计观众票份额 | [约束优化](src/q1_vote_inversion.py#L371-L410)结合上一周份额与评委分构造先验，使用 L2、最大熵或软排名求解 | 分层贝叶斯状态空间模型与 Metropolis 采样 |
| 比较淘汰规则 | [逐周回放](src/q2_rule_comparison.py#L279-L365)单人淘汰周，比较比例制、名次制及评委挽救规则 | 固定观众份额的反事实蒙特卡洛模拟 |
| 分析选手与舞伴因素 | [多元线性回归](src/q3_factor_analysis.py#L367-L400)、相关分析和分组方差分析 | 线性混合模型与 Cox 比例风险模型 |
| 调整评分权重 | [按周设置观众权重](src/q4_dynamic_scoring.py#L140-L183)，前三周 60%，第 4–6 周 50%，第 7 周起 40% | 对数阻尼与时间衰减 |

反事实比较假定计分规则变化后观众仍按原比例投票。它衡量规则本身对淘汰结果的影响，未涵盖观众得知新规则后的行为变化。

### 论文报告的结果

终稿式 (19) 的舞伴方差占比约 11.1% 可直接复算；Cox 系数 −1.68 的指数为 0.1864，原文近似写作 0.18。98.4% 是历史淘汰约束下的一致性指标。Top-3 挽救率“提高 14.92%”缺基线，不能确定是相对增幅还是百分点。完整页码、原式及边界见 [论文结果页](docs/results.md)。团队终稿与 AI 使用声明均随仓保留。

## 代码结构

| 路径 | 职责 |
|---|---|
| [src/q1_vote_inversion.py](src/q1_vote_inversion.py) | 从每周评委分和淘汰约束估计票份额 |
| [src/q2_rule_comparison.py](src/q2_rule_comparison.py) | 固定输入，切换淘汰规则，汇总各周分歧 |
| [src/q3_factor_analysis.py](src/q3_factor_analysis.py) | 整理选手与舞伴特征，执行回归和分组分析 |
| [src/q4_dynamic_scoring.py](src/q4_dynamic_scoring.py) | 按比赛阶段调整权重并回放赛果 |
| [notebooks](notebooks/README.md) | 五份团队探索记录，含采样、混合效应与生存分析 |

## 技术栈

- **建模与统计**　Python、NumPy、pandas、SciPy、scikit-learn、statsmodels。
- **分析与制图**　Jupyter Notebook、Matplotlib、seaborn。

## 数据与运行

1. 安装[依赖](requirements.txt)，自行取得 COMAP 赛题文件 `2026_MCM_Problem_C_Data.csv`。在数据副本中运行，脚本会生成 CSV 和图表。
2. 将数据放入仓库根目录的 `data/`，或设置环境变量 `MCM_DATA_DIR`。四个脚本导入时不会切换工作目录；运行产物写入当前目录，请在隔离副本中执行。
3. 运行 `python src/q1_vote_inversion.py` 生成 `Q1_fan_votes_all_seasons.csv`，再依次运行其余三个脚本。各分析环节的输出分别包括规则对照、选手特征和评分指标。
4. 在 Jupyter 中查看[早期探索记录](notebooks/README.md)时，按实验段执行。部分单元格重复定义函数，后执行的定义会覆盖先前版本。
