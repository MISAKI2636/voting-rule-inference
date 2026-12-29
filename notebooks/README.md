# Original working notebooks

These are the **original team notebooks**, preserved verbatim (only renamed for clarity).
They document the full exploratory process — including experimental variants where later
cells redefine functions defined earlier. Treat them as a working log; the canonical,
cleaned implementation lives in [`../src`](../src).

| Notebook | What it contains |
|---|---|
| [`q1_vote_inversion.ipynb`](q1_vote_inversion.ipynb) | Model 1 — construct constraints from weekly score matrices & elimination lists, sample audience vote shares (MCMC), and replay the two rules. Later cells also hold early versions of the Model 3 analysis. |
| [`q2_rule_comparison.ipynb`](q2_rule_comparison.ipynb) | Model 2 — simulate audience votes and compare the rank-sum vs percentage-sum elimination rules with a counterfactual engine. |
| [`q3_factor_analysis.ipynb`](q3_factor_analysis.ipynb) | Model 3 — Ridge regression + gradient boosting for partner/contestant feature attribution (sparse partner effects). |
| [`q3_lmm_cox.ipynb`](q3_lmm_cox.ipynb) | Model 3 (variant) — linear mixed model (LMM) and Cox survival analysis; parses survival duration and event status. |
| [`q4_dynamic_scoring.ipynb`](q4_dynamic_scoring.ipynb) | Model 4 — dynamic weighted voting system; shares the Model 1 vote-inversion front-end. |

## Running

Open a notebook in Jupyter and place the COMAP dataset `2026_MCM_Problem_C_Data.csv`
in the working directory. Dependencies are listed in [`../requirements.txt`](../requirements.txt).

> The elimination lists used during sampling can only be used to check **consistency**;
> to measure predictive power, hold out competition weeks that were not used to build the constraints.
