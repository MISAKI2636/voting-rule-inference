# Inferring Audience Vote Shares from Elimination Results
In this team project, I helped model audience vote shares consistent with past eliminations and discussed how rank-based and percentage-based voting rules affected the results.
# 从淘汰结果反演观众投票

2026 MCM Problem C，团队项目，Honorable Mention。我参与建模和结果讨论。题目给出了 Dancing with the Stars 的评委成绩和淘汰结果，观众票数不可直接观察。我们尝试找出与历史结果相容的投票份额，再固定同一组份额，比较名次制与比例制。

## 原始 Notebook

| 文件 | 阅读重点 |
|---|---|
| [Code1.ipynb](Code1.ipynb) | 从周评分矩阵和淘汰名单构造约束，采样观众票份额，回放不同规则。后续单元还保留多个分析版本 |
| [Code3.ipynb](Code3.ipynb) | 舞伴与选手特征分析，包含岭回归等方法 |
| [第四问.ipynb](第四问.ipynb) | 与 Code1 前半部分共享大部分方法，保留当时的独立工作本 |
| [Untitled.ipynb](Untitled.ipynb) | 模拟观众投票并比较规则，包含构造的票数 |
| [Untitled1.ipynb](Untitled1.ipynb) | 解析比赛持续时间、事件状态及选手特征 |

在 Jupyter 中打开相应文件，将自行取得的 COMAP 赛题数据 `2026_MCM_Problem_C_Data.csv` 放在工作目录。代码涉及 pandas、NumPy、SciPy、Matplotlib、seaborn、scikit-learn 和 statsmodels。多个单元重复定义同名函数，按各自实验段阅读，后执行的定义会覆盖之前的定义。

这些是团队工作本。归档时清除了单元输出、执行计数和环境元数据，保留原代码。采样中已经使用的淘汰名单只能用于检查一致性。要衡量预测能力，需要留出未参与约束构建的比赛周。
