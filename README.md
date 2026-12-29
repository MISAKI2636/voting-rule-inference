# Voting Rule Inference · 2026 MCM Problem C

**Inverting unobservable audience votes from elimination results — and redesigning a fairer scoring system for *Dancing with the Stars*.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Result](https://img.shields.io/badge/Result-Honorable%20Mention-success)]()

---

## Overview

*Dancing with the Stars* (DWTS) has repeatedly crowned technically mediocre contestants (e.g. **Bobby Bones, Season 27**) purely because of extreme fan popularity. The audience vote share is **never observed directly** — only the weekly judge scores and the elimination results are published.

This project builds a closed-loop pipeline that **inverts** those hidden votes, **measures** how different voting rules change the outcome, **attributes** the effect of contestant and partner characteristics, and finally **designs a fairer voting system** that balances entertainment with professional standards.

> English-first README. A Chinese summary is provided at the bottom (中文简介见文末).

---

## The four questions we solved

| # | Task | Model | Key result |
|---|------|-------|------------|
| 1 | Recover the hidden weekly audience votes and quantify their uncertainty | Hierarchical Bayesian state-space model + **MCMC** sampling | **98.4%** consistency accuracy, effective sample size > 400 |
| 2 | Compare the *rank-sum* vs *percentage-sum* elimination rules | Dual-track **counterfactual Monte Carlo** simulator | Percentage rule filters weak performers better but cannot restrain popularity; the *judges' save* cuts controversial survival to **0** |
| 3 | Quantify how contestant & partner features affect scores and survival | Two-stage mixed-effects framework (**LMM + Cox**) | Partner differences explain **11.1%** of score variance; +1 SD age → −0.66 pts; +1 pt score → elimination risk drops to **18%** |
| 4 | Propose a fairer, dynamic voting system | **Log-damping + time-decay** intervention scoring | Elite rescue rate **+14.92%**, ranking–skill correlation **+2.69%**, Season 27 controversy corrected |

The full methodology is written up in the competition paper (not redistributed here).

---

## Repository structure

```text
voting-rule-inference/
├── src/                         # Clean, runnable Python implementation (one file per question)
│   ├── q1_vote_inversion.py     #   Q1 · Bayesian/MCMC audience-vote inversion
│   ├── q2_rule_comparison.py    #   Q2 · Counterfactual rank vs percentage comparison
│   ├── q3_factor_analysis.py    #   Q3 · Contestant/partner factor attribution
│   ├── q4_dynamic_scoring.py    #   Q4 · Dynamic weighted voting system (DWVS)
│   └── __init__.py
├── notebooks/                   # Original team working notebooks (preserved verbatim)
│   ├── q1_vote_inversion.ipynb
│   ├── q2_rule_comparison.ipynb
│   ├── q3_factor_analysis.ipynb
│   ├── q3_lmm_cox.ipynb
│   └── q4_dynamic_scoring.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

- **src/** — the final, cleaned implementation, one script per question. Each script is self-contained (data loading → model → evaluation → plots) and runs with `python src/<file>.py`.
- **notebooks/** — the original exploratory notebooks, archived untouched so the full working process (including experimental variants) is preserved. See [notebooks/README.md](notebooks/README.md) for the mapping.

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Obtain the competition data (NOT redistributed here)
#    Download 2026_MCM_Problem_C_Data.csv from COMAP and place it in the
#    working directory next to the script you run.

# 3. Run a question end-to-end
python src/q1_vote_inversion.py
python src/q2_rule_comparison.py
python src/q3_factor_analysis.py
python src/q4_dynamic_scoring.py
```

Each script writes its result tables (`.csv`) and figures (`.png`) into the current directory.

---

## Skills demonstrated

- **Bayesian inference & MCMC** — hierarchical state-space priors, posterior sampling, convergence diagnostics.
- **Counterfactual simulation** — Monte Carlo replay of elimination rules under estimated/synthetic vote shares.
- **Attribution modeling** — linear mixed models (LMM), Cox proportional-hazards survival analysis, ridge regression, gradient boosting.
- **Data engineering** — regex parsing of messy elimination text, wide→long reshaping, missing-value and derived-feature handling.
- **Scientific Python** — NumPy, pandas, SciPy, scikit-learn, statsmodels, Matplotlib/Seaborn.

---

## Notes

- **Team project** for *2026 MCM/ICM Problem C*, result **Honorable Mention**.
- The COMAP-provided dataset is not redistributed here (see [.gitignore](.gitignore)); analysis is reproducible once you add the official CSV.
- The archived notebooks contain several experimental iterations (some cells redefine functions); read them as a working log, and treat `src/` as the canonical implementation.

---

## 中文简介

本项目为 **2026 年 MCM/ICM 数学建模竞赛 C 题**（团队项目，Honorable Mention）。《与星共舞》(Dancing with the Stars) 多次出现“技术平庸选手凭人气夺冠”的争议，而观众投票份额并不可直接观测。我们构建了一套闭环模型体系：

1. **问题一**：层次贝叶斯状态空间模型 + MCMC 反演隐藏的观众投票（一致性准确率 **98.4%**，有效样本量 > 400）；
2. **问题二**：双轨反事实蒙特卡洛模拟器，比较名次制与比例制淘汰规则；
3. **问题三**：LMM + Cox 混合效应框架，量化选手特征与舞伴效应（舞伴差异解释 **11.1%** 得分方差）；
4. **问题四**：对数衰减 + 时间衰减的动态加权评分系统，精英拯救率提升 **14.92%**，成功修正第 27 季争议。

代码位于 `src/`，原始团队工作本归档于 `notebooks/`。
