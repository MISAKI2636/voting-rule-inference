# 观众投票与淘汰机制的探索记录

[项目首页](../README.md) · [整理后的 Python 脚本](../src) · [依赖清单](../requirements.txt)

五份团队 Notebook 保留了不同阶段的建模尝试。部分方法和 [src](../src) 中的脚本采用不同实现，论文指标的解释见[结果说明](../README.md#论文报告的结果)。

| Notebook | 可核查的内容 |
|---|---|
| [投票反演](q1_vote_inversion.ipynb) | `DWTS_Bayesian_Sampler` 使用 Metropolis-Hastings 采样估计观众份额。后续单元包含区间可视化和规则回放。 |
| [规则比较](q2_rule_comparison.ipynb) | `DWTSSimulator` 比较淘汰规则，`generate_mock_fan_votes` 生成模拟票数。 |
| [因素分析](q3_factor_analysis.ipynb) | 岭回归、梯度提升与生存分析等探索，比较舞伴和选手特征。 |
| [混合效应与生存模型](q3_lmm_cox.ipynb) | 从赛果提取持续时间和淘汰事件，用 `mixedlm` 拟合技术分，用 `phreg` 分析淘汰风险。 |
| [评分机制探索](q4_dynamic_scoring.ipynb) | 与第一份 Notebook 共享投票采样、规则回放和敏感性分析代码。按周调整观众权重的实现见[动态评分脚本](../src/q4_dynamic_scoring.py#L140-L183)。 |

在 Jupyter 中打开相应文件，按单元格的读取路径准备 `2026_MCM_Problem_C_Data.csv`。部分工作本重复定义同名函数，建议在独立内核中按实验段运行。原始输出与执行计数已清除。

采样阶段用到的淘汰名单只能用于检查一致性。评估未来比赛周的预测能力，需要另外留出未参与约束构建的周次。
