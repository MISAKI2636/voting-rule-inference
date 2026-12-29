# 从淘汰结果反演观众投票

> **团队项目**　MCM Problem C，Honorable Mention。用分层贝叶斯状态空间模型与 MCMC 反演观众票份额。<br>
> **规则比较**　通过反事实蒙特卡洛模拟比较名次制、比例制和评委复活权，提出结合对数阻尼与时间衰减的评分机制。<br>
> **选手分析**　用线性混合模型估计技术分，再用 Cox 比例风险模型分析淘汰风险。<br>
> **我的贡献**　参与建模和结果讨论。个人分工以团队核对为准。<br>
> **公开范围**　notebooks/ 保留五份早期探索工作本（约束采样、岭回归等）；src/ 是整理后的四问实现脚本。

## 仓库结构

- [src/](src)　整理后的四问实现脚本：[第一问反演](src/q1_vote_inversion.py) · [第二问规则比较](src/q2_rule_comparison.py) · [第三问因子分析](src/q3_factor_analysis.py) · [第四问动态评分](src/q4_dynamic_scoring.py)
- [notebooks/](notebooks)　五份早期探索工作本，见下方「原始 Notebook」。

## 论文结果

论文使用 Metropolis 采样，共迭代 12,000 次，舍弃前 3,000 次，每 5 次保留一次。反事实模拟固定观众票份额，再替换计分或淘汰规则。

| 论文报告，本仓库未复现 | 指标含义与限制 |
|---|---|
| 一致率 98.4% | 反演结果与历史淘汰记录的一致程度。似然函数对淘汰结果设了硬约束，只有与淘汰记录一致的样本才被保留。该指标不能度量独立预测准确率 |
| 有效样本量均大于 400 | MCMC 后验样本考虑自相关后的有效样本量，用于评估采样效率 |
| 11.1% | 线性混合模型中，舞伴差异解释的技术分方差占比 |
| 淘汰风险降至原来的 18% | 按论文正文 Cox 模型的解释，平均技术分每高 1 分，当周淘汰风险比约为 0.18。该估计描述条件关联 |
| 精英选手挽救率提高 14.92% | 论文在新评分机制下报告的技术实力前三选手挽救率变化 |
| 相关性提高 2.69% | 论文在新评分机制下报告的排名与技术实力相关性变化 |

论文末尾声明使用了 ChatGPT 和 GitHub Copilot。

## 原始 Notebook

| 文件 | 阅读重点 |
|---|---|
| [q1_vote_inversion.ipynb](notebooks/q1_vote_inversion.ipynb) | 从周评分矩阵和淘汰名单构造约束，采样观众票份额，回放不同规则。后续单元还保留多个分析版本 |
| [q3_factor_analysis.ipynb](notebooks/q3_factor_analysis.ipynb) | 舞伴与选手特征分析，包含岭回归等方法 |
| [q4_dynamic_scoring.ipynb](notebooks/q4_dynamic_scoring.ipynb) | 与 Code1 前半部分共享大部分方法，保留当时的独立工作本 |
| [q2_rule_comparison.ipynb](notebooks/q2_rule_comparison.ipynb) | 模拟观众投票并比较规则，包含构造的票数 |
| [q3_lmm_cox.ipynb](notebooks/q3_lmm_cox.ipynb) | 解析比赛持续时间、事件状态及选手特征 |

在 Jupyter 中打开 `notebooks/` 下相应文件，将自行取得的 COMAP 赛题数据 `2026_MCM_Problem_C_Data.csv` 放在工作目录。代码涉及 pandas、NumPy、SciPy、Matplotlib、seaborn、scikit-learn 和 statsmodels。多个单元重复定义同名函数，按各自实验段阅读，后执行的定义会覆盖之前的定义。

这些是团队工作本。归档时清除了单元输出、执行计数和环境元数据，保留原代码。采样中已经使用的淘汰名单只能用于检查一致性。要衡量预测能力，需要留出未参与约束构建的比赛周。
