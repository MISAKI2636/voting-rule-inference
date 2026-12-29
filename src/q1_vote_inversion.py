# -*- coding: utf-8 -*-
"""
2026 MCM Problem C - Question 1 (COMPLETE VERSION WITH VISUALIZATION)
======================================================================

完整版本：估计粉丝投票数 + 全面可视化

问题1要求：
1. 估计每位选手每周的粉丝投票数
2. 一致性评估指标
3. 不确定性度量（是否在每位选手/每周都保持一致）

Author: MCM 2026 Team
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.optimize import minimize
from scipy import stats
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
import warnings

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# =============================
# 全局绘图风格设置
# =============================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'figure.dpi': 120,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3
})

# 配色方案
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'success': '#28A745',
    'warning': '#F18F01',
    'danger': '#C73E1D',
    'info': '#17A2B8',
    'dark': '#343A40',
    'light': '#F8F9FA',
    'percentage': '#3498DB',
    'rank': '#E74C3C',
    'gradient': ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe']
}

# =============================
# 0) 配置参数
# =============================
# 请根据实际路径修改
DATA_DIR = r"F:\26_1_30_MCMICM"  # 数据目录
CSV_PATH = os.path.join(DATA_DIR, "F:/26_1_30_MCMICM/2026_MCM_Problem_C_Data.csv")

# 切换工作目录
os.chdir(DATA_DIR)

# 是否保存图片（设为True会保存PNG文件）
SAVE_FIGURES = True
FIGURE_DIR = "Q1_figures"

BASE_TOTAL_VOTES = 10_000_000
SEASON_PEAK = 15
BETA_SMOOTH = 0.8
BOOTSTRAP_ENABLED = True
BOOT_N = 50
BOOT_NOISE_FRAC = 0.03

SHOW_SEASON = 27
SHOW_WEEK = 5


# =============================
# 1) 基础工具函数
# =============================
def safe_float(x):
    try:
        if pd.isna(x):
            return np.nan
        if isinstance(x, str) and x.strip().upper() == "N/A":
            return np.nan
        return float(x)
    except:
        return np.nan


def detect_max_week_and_judges(df):
    pat = re.compile(r"week(\d+)_judge(\d+)_score")
    max_week, max_judge = 0, 0
    for c in df.columns:
        m = pat.match(c)
        if m:
            max_week = max(max_week, int(m.group(1)))
            max_judge = max(max_judge, int(m.group(2)))
    return max_week, max_judge


def week_judge_cols(df, w, max_judge):
    cols = []
    for j in range(1, max_judge + 1):
        c = f"week{w}_judge{j}_score"
        if c in df.columns:
            cols.append(c)
    return cols


def get_voting_method(season):
    if season in [1, 2] or season >= 28:
        return "rank"
    return "percentage"


def softmax(x):
    x = np.asarray(x, float)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / ex.sum()


def ranks_with_ties(scores, higher_better=True):
    s = np.asarray(scores, float)
    order = np.argsort(-s) if higher_better else np.argsort(s)
    sorted_s = s[order]
    ranks = np.empty_like(s, dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def parse_elim_week(results_str):
    if pd.isna(results_str):
        return None
    s = str(results_str)
    m = re.search(r"Eliminated Week (\d+)", s)
    if m:
        return int(m.group(1))
    return None


# =============================
# 2) 数据预处理
# =============================
def compute_weekly_judge_totals(df, max_week, max_judge):
    for w in range(1, max_week + 1):
        cols = week_judge_cols(df, w, max_judge=max_judge)
        if not cols:
            df[f"week{w}_judge_total"] = np.nan
            df[f"week{w}_valid_judges"] = 0
            continue

        def row_total_and_count(row):
            vals = [safe_float(row.get(c)) for c in cols]
            valid = [v for v in vals if pd.notna(v) and v > 0]
            total = float(np.sum(valid)) if len(valid) > 0 else np.nan
            cnt = int(len(valid))
            return pd.Series([total, cnt])

        df[[f"week{w}_judge_total", f"week{w}_valid_judges"]] = df.apply(row_total_and_count, axis=1)
    return df


def infer_withdrew_week(row, max_week):
    if str(row.get("results", "")).strip().lower() != "withdrew":
        return row.get("elim_week")
    last = None
    for w in range(1, max_week + 1):
        jt = row.get(f"week{w}_judge_total", np.nan)
        if pd.notna(jt) and jt > 0:
            last = w
    return last


def get_week_active(df_season, w):
    col = f"week{w}_judge_total"
    if col not in df_season.columns:
        return None
    sub = df_season[(df_season[col].notna()) & (df_season[col] > 0)].copy()
    if sub.empty or len(sub) <= 1:
        return None
    return sub


# =============================
# 3) 总投票数估计模型
# =============================
def estimate_total_votes(season, week, n_contestants, max_week_in_season):
    season_factor = np.exp(-0.5 * ((np.log(season) - np.log(SEASON_PEAK)) / 0.5) ** 2)
    season_factor = 0.5 + 0.8 * season_factor
    progress = week / max(max_week_in_season, 1)
    week_factor = 0.8 + 0.7 * progress
    contestant_factor = 0.8 + 0.2 * (n_contestants / 12)
    total_votes = BASE_TOTAL_VOTES * season_factor * week_factor * contestant_factor
    return int(total_votes)


def estimate_total_votes_uncertainty(season, week, n_contestants, max_week, n_samples=100):
    base_estimate = estimate_total_votes(season, week, n_contestants, max_week)
    cv = 0.30
    sigma = np.sqrt(np.log(1 + cv ** 2))
    mu = np.log(base_estimate) - sigma ** 2 / 2
    samples = np.random.lognormal(mu, sigma, n_samples)
    return {
        'mean': np.mean(samples),
        'std': np.std(samples),
        'ci_low': np.percentile(samples, 2.5),
        'ci_high': np.percentile(samples, 97.5),
        'point_estimate': base_estimate
    }


# =============================
# 4) 粉丝投票份额反演
# =============================
def invert_percentage_L2(judge_totals, elim_mask, target_share, eps=1e-12, margin=1e-8):
    jt = np.asarray(judge_totals, float)
    n = len(jt)
    j = jt / jt.sum()
    E = np.where(elim_mask)[0]
    if len(E) != 1:
        return None
    k = int(E[0])
    target_share = np.asarray(target_share, float)
    target_share = np.clip(target_share, eps, 1.0)
    target_share = target_share / target_share.sum()

    def obj(v):
        return np.sum((v - target_share) ** 2)

    cons = [{"type": "eq", "fun": lambda v: np.sum(v) - 1.0}]
    for i in range(n):
        cons.append({"type": "ineq", "fun": (lambda v, i=i: v[i] - eps)})
    for i in range(n):
        if i == k:
            continue
        cons.append({"type": "ineq",
                     "fun": (lambda v, i=i: (j[i] + v[i]) - (j[k] + v[k]) - margin)})
    x0 = target_share.copy()
    res = minimize(obj, x0, method="SLSQP", constraints=cons,
                   options={"maxiter": 4000, "ftol": 1e-14})
    if not res.success:
        return None
    v = np.clip(res.x, eps, 1.0)
    return v / v.sum()


def invert_percentage_MaxEnt(judge_totals, elim_mask, eps=1e-12, margin=1e-8):
    jt = np.asarray(judge_totals, float)
    n = len(jt)
    j = jt / jt.sum()
    E = np.where(elim_mask)[0]
    if len(E) != 1:
        return None
    k = int(E[0])

    def neg_entropy(v):
        v = np.clip(v, eps, 1.0)
        return np.sum(v * np.log(v))

    cons = [{"type": "eq", "fun": lambda v: np.sum(v) - 1.0}]
    for i in range(n):
        cons.append({"type": "ineq", "fun": (lambda v, i=i: v[i] - eps)})
    for i in range(n):
        if i == k:
            continue
        cons.append({"type": "ineq",
                     "fun": (lambda v, i=i: (j[i] + v[i]) - (j[k] + v[k]) - margin)})
    x0 = np.ones(n) / n
    res = minimize(neg_entropy, x0, method="SLSQP", constraints=cons,
                   options={"maxiter": 4000, "ftol": 1e-14})
    if not res.success:
        return None
    v = np.clip(res.x, eps, 1.0)
    return v / v.sum()


def soft_rank_higher_better(x, tau=0.08):
    x = np.asarray(x, dtype=float)
    d = (x[None, :] - x[:, None]) / max(tau, 1e-9)
    s = 1.0 / (1.0 + np.exp(-d))
    np.fill_diagonal(s, 0.0)
    r = 1.0 + np.sum(s, axis=1)
    return r


def invert_rank_SoftRank_L2(judge_totals, elim_mask, target_share,
                            eps=1e-12, margin=0.05, tau_j=0.08, tau_v=0.08, lam=0.5):
    jt = np.asarray(judge_totals, float)
    n = len(jt)
    E = np.where(elim_mask)[0]
    if len(E) != 1:
        return None
    k = int(E[0])
    Rj = soft_rank_higher_better(jt, tau=tau_j)
    target_share = np.asarray(target_share, float)
    target_share = np.clip(target_share, eps, 1.0)
    target_share = target_share / target_share.sum()
    uniform = np.ones(n) / n

    def obj(v):
        v = np.clip(v, eps, 1.0)
        v = v / v.sum()
        return np.sum((v - target_share) ** 2) + lam * np.sum((v - uniform) ** 2)

    def combined_rank(v):
        Rv = soft_rank_higher_better(v, tau=tau_v)
        return Rj + Rv

    cons = [{"type": "eq", "fun": lambda v: np.sum(v) - 1.0}]
    for i in range(n):
        cons.append({"type": "ineq", "fun": (lambda v, i=i: v[i] - eps)})
    for i in range(n):
        if i == k:
            continue
        cons.append({"type": "ineq",
                     "fun": (lambda v, i=i: combined_rank(v)[k] - combined_rank(v)[i] - margin)})
    x0 = target_share.copy()
    res = minimize(obj, x0, method="SLSQP", constraints=cons,
                   options={"maxiter": 6000, "ftol": 1e-14})
    if not res.success:
        return None
    v = np.clip(res.x, eps, 1.0)
    return v / v.sum()


# =============================
# 5) Prior 构建
# =============================
def build_prior(prev_names, prev_share, names, judge_share, beta=BETA_SMOOTH, eps=1e-12):
    n = len(names)
    if prev_share is None:
        return np.ones(n) / n
    prev_map = dict(zip(prev_names, prev_share))
    base = np.array([prev_map.get(nm, 1e-6) for nm in names], float)
    base = base / base.sum()
    logits = np.log(base + eps) + beta * (judge_share - judge_share.mean())
    return softmax(logits)


# =============================
# 6) 单赛季估计
# =============================
def infer_season(df_all, season, max_week):
    method = get_voting_method(season)
    sdf = df_all[df_all["season"] == season].copy()
    max_week_in_season = 0
    for w in range(1, max_week + 1):
        active = get_week_active(sdf, w)
        if active is not None:
            max_week_in_season = w

    week_results = {}
    prev_names = None
    prev_share = None

    for w in range(1, max_week + 1):
        active = get_week_active(sdf, w)
        if active is None:
            continue
        names = active["celebrity_name"].tolist()
        jt = active[f"week{w}_judge_total"].values.astype(float)
        j_share = jt / jt.sum()
        elim_mask = (active["elim_week2"] == w).values
        n_contestants = len(names)
        v_prior = build_prior(prev_names, prev_share, names, j_share)
        applicable = (elim_mask.sum() == 1)

        if not applicable:
            fan_share = v_prior.copy()
        else:
            if method == "percentage":
                fan_share = invert_percentage_L2(jt, elim_mask, v_prior)
                if fan_share is None:
                    fan_share = invert_percentage_MaxEnt(jt, elim_mask)
                if fan_share is None:
                    fan_share = v_prior.copy()
            else:
                fan_share = invert_rank_SoftRank_L2(jt, elim_mask, v_prior)
                if fan_share is None:
                    fan_share = v_prior.copy()

        total_votes = estimate_total_votes(season, w, n_contestants, max_week_in_season)
        total_votes_unc = estimate_total_votes_uncertainty(season, w, n_contestants, max_week_in_season)
        fan_votes = (fan_share * total_votes).astype(int)
        diff = total_votes - fan_votes.sum()
        if diff != 0:
            max_idx = np.argmax(fan_votes)
            fan_votes[max_idx] += diff

        week_results[w] = {
            'season': season, 'week': w, 'names': names,
            'judge_totals': jt, 'judge_share': j_share,
            'fan_share': fan_share, 'fan_votes': fan_votes,
            'total_votes': total_votes, 'total_votes_uncertainty': total_votes_unc,
            'elim_mask': elim_mask, 'method': method, 'applicable': applicable
        }
        prev_names = names
        prev_share = fan_share.copy()

    return week_results


# =============================
# 7) 一致性评估
# =============================
def predict_elimination(method, judge_totals, fan_share):
    jt = np.asarray(judge_totals, float)
    v = np.asarray(fan_share, float)
    if method == "percentage":
        j = jt / jt.sum()
        combined = j + v
        return int(np.argmin(combined))
    else:
        jr = ranks_with_ties(jt, higher_better=True)
        fr = ranks_with_ties(v, higher_better=True)
        combined = jr + fr
        return int(np.argmax(combined))


def evaluate_consistency(week_results):
    correct = 0
    total = 0
    details = []
    for w, d in week_results.items():
        if not d['applicable']:
            continue
        total += 1
        actual_elim = np.where(d['elim_mask'])[0]
        pred_elim = predict_elimination(d['method'], d['judge_totals'], d['fan_share'])
        is_correct = pred_elim in actual_elim
        if is_correct:
            correct += 1
        details.append({
            'week': w,
            'actual': d['names'][actual_elim[0]] if len(actual_elim) > 0 else 'N/A',
            'predicted': d['names'][pred_elim],
            'correct': is_correct
        })
    accuracy = correct / total if total > 0 else np.nan
    return {'correct': correct, 'total': total, 'accuracy': accuracy, 'details': details}


# =============================
# 8) 不确定性度量
# =============================
def compute_share_uncertainty(week_results, method, n_boot=50, noise_frac=0.03):
    uncertainties = []
    for w, d in week_results.items():
        if not d['applicable']:
            continue
        jt = d['judge_totals']
        elim_mask = d['elim_mask']
        n = len(jt)
        sigma = np.std(jt) if np.std(jt) > 1e-9 else 1.0
        samples = []
        rng = np.random.default_rng(42)
        for _ in range(n_boot):
            noise = rng.normal(0.0, sigma * noise_frac, size=n)
            jt_pert = np.maximum(jt + noise, 1e-6)
            if method == "percentage":
                v = invert_percentage_L2(jt_pert, elim_mask, np.ones(n) / n)
            else:
                v = invert_rank_SoftRank_L2(jt_pert, elim_mask, np.ones(n) / n)
            if v is not None and np.all(np.isfinite(v)):
                samples.append(v)
        if len(samples) >= 10:
            S = np.asarray(samples)
            ci_widths = np.percentile(S, 97.5, axis=0) - np.percentile(S, 2.5, axis=0)
            uncertainties.append({
                'week': w,
                'ci_width_mean': np.mean(ci_widths),
                'ci_width_max': np.max(ci_widths),
                'ci_widths': ci_widths,
                'names': d['names'],
                'n_successful': len(samples)
            })
    return uncertainties


def format_results_table(week_results, season):
    rows = []
    for w, d in sorted(week_results.items()):
        for i, name in enumerate(d['names']):
            rows.append({
                'Season': season, 'Week': w, 'Contestant': name,
                'Judge_Total': d['judge_totals'][i],
                'Judge_Share': d['judge_share'][i],
                'Fan_Share': d['fan_share'][i],
                'Fan_Votes': d['fan_votes'][i],
                'Eliminated': 'Yes' if d['elim_mask'][i] else 'No',
                'Total_Votes': d['total_votes']
            })
    return pd.DataFrame(rows)


# =============================
# 9) 可视化函数
# =============================

def plot_overall_summary(season_stats, overall_correct, overall_total):
    """图1: 总体结果摘要仪表板"""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 1.1 总体一致性大数字展示
    ax1 = fig.add_subplot(gs[0, 0])
    accuracy = overall_correct / overall_total * 100
    ax1.text(0.5, 0.6, f'{accuracy:.1f}%', fontsize=48, fontweight='bold',
             ha='center', va='center', color=COLORS['primary'])
    ax1.text(0.5, 0.2, f'Overall Consistency\n({overall_correct}/{overall_total} weeks)',
             fontsize=12, ha='center', va='center', color=COLORS['dark'])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold', pad=10)

    # 1.2 方法对比饼图
    ax2 = fig.add_subplot(gs[0, 1])
    pct_correct = sum(s['correct'] for s in season_stats if s['method'] == 'percentage')
    pct_total = sum(s['total'] for s in season_stats if s['method'] == 'percentage')
    rank_correct = sum(s['correct'] for s in season_stats if s['method'] == 'rank')
    rank_total = sum(s['total'] for s in season_stats if s['method'] == 'rank')

    methods = ['Percentage\nMerge', 'Rank\nMerge']
    accuracies = [pct_correct/pct_total*100 if pct_total > 0 else 0,
                  rank_correct/rank_total*100 if rank_total > 0 else 0]
    colors = [COLORS['percentage'], COLORS['rank']]

    bars = ax2.bar(methods, accuracies, color=colors, edgecolor='white', linewidth=2)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel('Consistency (%)')
    ax2.set_title('By Voting Method', fontsize=14, fontweight='bold')
    for bar, acc in zip(bars, accuracies):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

    # 1.3 赛季数量统计
    ax3 = fig.add_subplot(gs[0, 2])
    n_pct = sum(1 for s in season_stats if s['method'] == 'percentage')
    n_rank = sum(1 for s in season_stats if s['method'] == 'rank')
    sizes = [n_pct, n_rank]
    explode = (0.05, 0.05)
    ax3.pie(sizes, explode=explode, labels=['Percentage\n(S3-27)', 'Rank\n(S1-2,28-34)'],
            colors=[COLORS['percentage'], COLORS['rank']], autopct='%1.0f%%',
            startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    ax3.set_title('Seasons Distribution', fontsize=14, fontweight='bold')

    # 1.4 各赛季一致性条形图
    ax4 = fig.add_subplot(gs[1, :])
    seasons = [s['season'] for s in season_stats]
    accs = [s['accuracy']*100 for s in season_stats]
    colors_bar = [COLORS['percentage'] if s['method'] == 'percentage' else COLORS['rank']
                  for s in season_stats]

    bars = ax4.bar(range(len(seasons)), accs, color=colors_bar, edgecolor='white', linewidth=0.5)
    ax4.set_xticks(range(len(seasons)))
    ax4.set_xticklabels([f'S{s}' for s in seasons], rotation=45, ha='right', fontsize=8)
    ax4.set_ylabel('Consistency (%)')
    ax4.set_xlabel('Season')
    ax4.set_ylim(0, 110)
    ax4.axhline(y=accuracy, color=COLORS['dark'], linestyle='--', linewidth=2, alpha=0.7,
                label=f'Overall: {accuracy:.1f}%')
    ax4.legend(loc='lower right')
    ax4.set_title('Consistency by Season', fontsize=14, fontweight='bold')

    # 添加图例
    pct_patch = mpatches.Patch(color=COLORS['percentage'], label='Percentage Merge')
    rank_patch = mpatches.Patch(color=COLORS['rank'], label='Rank Merge')
    ax4.legend(handles=[pct_patch, rank_patch], loc='upper right')

    # 1.5 总投票数趋势
    ax5 = fig.add_subplot(gs[2, :2])
    # 从season_stats提取
    total_votes_by_season = []
    for s in season_stats:
        if 'avg_total_votes' in s:
            total_votes_by_season.append((s['season'], s['avg_total_votes']))

    if total_votes_by_season:
        ss, vv = zip(*sorted(total_votes_by_season))
        ax5.fill_between(ss, vv, alpha=0.3, color=COLORS['primary'])
        ax5.plot(ss, vv, 'o-', color=COLORS['primary'], linewidth=2, markersize=6)
        ax5.set_xlabel('Season')
        ax5.set_ylabel('Avg Weekly Total Votes')
        ax5.set_title('Total Votes Trend Across Seasons', fontsize=14, fontweight='bold')
        ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))

    # 1.6 一致性分布直方图
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.hist(accs, bins=10, color=COLORS['info'], edgecolor='white', linewidth=1.5)
    ax6.axvline(x=accuracy, color=COLORS['danger'], linestyle='--', linewidth=2,
                label=f'Mean: {accuracy:.1f}%')
    ax6.set_xlabel('Consistency (%)')
    ax6.set_ylabel('Number of Seasons')
    ax6.set_title('Consistency Distribution', fontsize=14, fontweight='bold')
    ax6.legend()
    
    fig.suptitle('Question 1: Fan Vote Estimation - Overall Results',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig1_overall_summary.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig1_overall_summary.png")
    plt.show()


def plot_season_heatmap(week_results, season):
    """图2: 单赛季粉丝投票份额热力图"""
    if not week_results:
        print(f"No data for season {season}")
        return

    weeks = sorted(week_results.keys())
    all_names = []
    for w in weeks:
        for nm in week_results[w]['names']:
            if nm not in all_names:
                all_names.append(nm)

    # 构建矩阵
    mat = np.full((len(all_names), len(weeks)), np.nan)
    elim_mat = np.zeros((len(all_names), len(weeks)), dtype=bool)

    for c, w in enumerate(weeks):
        d = week_results[w]
        for nm, share, elim in zip(d['names'], d['fan_share'], d['elim_mask']):
            r = all_names.index(nm)
            mat[r, c] = share * 100
            elim_mat[r, c] = elim

    fig, ax = plt.subplots(figsize=(14, max(6, len(all_names) * 0.4)))

    # 使用自定义colormap
    cmap = sns.color_palette("YlOrRd", as_cmap=True)

    im = ax.imshow(mat, aspect='auto', cmap=cmap, vmin=0)

    # 标记淘汰者
    for r in range(len(all_names)):
        for c in range(len(weeks)):
            if elim_mat[r, c]:
                ax.scatter(c, r, marker='X', s=200, c='black', zorder=5)
                ax.scatter(c, r, marker='X', s=100, c='red', zorder=6)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Fan Vote Share (%)', fontsize=11)

    ax.set_yticks(range(len(all_names)))
    ax.set_yticklabels(all_names, fontsize=9)
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels([f'Week {w}' for w in weeks], fontsize=10)

    ax.set_xlabel('Week', fontsize=12)
    ax.set_ylabel('Contestant', fontsize=12)

    method = week_results[weeks[0]]['method'].upper()
    ax.set_title(f'Season {season} Fan Vote Share Heatmap ({method} Method)\n'
                 f'(X marks elimination)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig2_season{season}_heatmap.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig2_season{season}_heatmap.png")
    plt.show()


def plot_week_comparison(week_results, season, week):
    """图3: 单周评委vs粉丝对比"""
    if week not in week_results:
        print(f"Week {week} not found in season {season}")
        return

    d = week_results[week]
    names = d['names']
    judge_share = d['judge_share'] * 100
    fan_share = d['fan_share'] * 100
    elim_mask = d['elim_mask']

    # 按粉丝份额排序
    order = np.argsort(-fan_share)
    names = [names[i] for i in order]
    judge_share = judge_share[order]
    fan_share = fan_share[order]
    elim_mask = elim_mask[order]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 左图: 并列柱状图
    ax1 = axes[0]
    x = np.arange(len(names))
    width = 0.35

    bars1 = ax1.bar(x - width/2, judge_share, width, label='Judge Share',
                    color=COLORS['secondary'], edgecolor='white')
    bars2 = ax1.bar(x + width/2, fan_share, width, label='Fan Share',
                    color=COLORS['primary'], edgecolor='white')

    # 标记淘汰者
    for i, (is_elim, name) in enumerate(zip(elim_mask, names)):
        if is_elim:
            ax1.bar(x[i] - width/2, judge_share[i], width, color=COLORS['danger'],
                   edgecolor='black', linewidth=2)
            ax1.bar(x[i] + width/2, fan_share[i], width, color=COLORS['danger'],
                   edgecolor='black', linewidth=2, alpha=0.8)
            ax1.annotate('ELIMINATED', (x[i], max(judge_share[i], fan_share[i]) + 1),
                        ha='center', fontsize=9, fontweight='bold', color=COLORS['danger'])

    ax1.set_xticks(x)
    ax1.set_xticklabels([n.split()[0] for n in names], rotation=45, ha='right')
    ax1.set_ylabel('Share (%)')
    ax1.set_title(f'Judge vs Fan Share Comparison', fontsize=12, fontweight='bold')
    ax1.legend()

    # 右图: 差异图
    ax2 = axes[1]
    diff = fan_share - judge_share
    colors_diff = [COLORS['success'] if d > 0 else COLORS['danger'] for d in diff]

    bars = ax2.barh(range(len(names)), diff, color=colors_diff, edgecolor='white')
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([n.split()[0] for n in names])
    ax2.axvline(x=0, color='black', linewidth=1)
    ax2.set_xlabel('Fan Share - Judge Share (%)')
    ax2.set_title('Fan vs Judge Difference\n(Green: Fan Favorite, Red: Judge Favorite)',
                  fontsize=12, fontweight='bold')

    # 标记淘汰者
    for i, is_elim in enumerate(elim_mask):
        if is_elim:
            ax2.annotate('★', (diff[i], i), fontsize=16, color='black', ha='center', va='center')

    fig.suptitle(f'Season {season} Week {week} - Vote Analysis\n'
                 f'Total Votes: {d["total_votes"]:,}', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig3_S{season}W{week}_comparison.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig3_S{season}W{week}_comparison.png")
    plt.show()


def plot_votes_distribution(week_results, season, week):
    """图4: 单周投票数分布"""
    if week not in week_results:
        print(f"Week {week} not found")
        return

    d = week_results[week]
    names = d['names']
    fan_votes = d['fan_votes']
    elim_mask = d['elim_mask']

    # 排序
    order = np.argsort(-fan_votes)
    names = [names[i] for i in order]
    fan_votes = fan_votes[order]
    elim_mask = elim_mask[order]

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = [COLORS['danger'] if e else COLORS['primary'] for e in elim_mask]
    bars = ax.bar(range(len(names)), fan_votes, color=colors, edgecolor='white', linewidth=1.5)

    # 添加数值标签
    for bar, votes in zip(bars, fan_votes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50000,
                f'{votes/1e6:.2f}M', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.split()[0] for n in names], rotation=45, ha='right')
    ax.set_ylabel('Estimated Fan Votes')
    ax.set_xlabel('Contestant')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))

    # 图例
    legend_elements = [mpatches.Patch(facecolor=COLORS['primary'], label='Surviving'),
                       mpatches.Patch(facecolor=COLORS['danger'], label='Eliminated')]
    ax.legend(handles=legend_elements, loc='upper right')

    ax.set_title(f'Season {season} Week {week} - Estimated Fan Votes\n'
                 f'Total: {d["total_votes"]:,}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig4_S{season}W{week}_votes.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig4_S{season}W{week}_votes.png")
    plt.show()


def plot_uncertainty_analysis(all_results, season):
    """图5: 不确定性分析"""
    if season not in all_results:
        print(f"Season {season} not found")
        return

    week_results = all_results[season]
    method = get_voting_method(season)
    uncertainties = compute_share_uncertainty(week_results, method)

    if not uncertainties:
        print("No uncertainty data available")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 5.1 每周平均CI宽度
    ax1 = axes[0, 0]
    weeks = [u['week'] for u in uncertainties]
    ci_means = [u['ci_width_mean'] * 100 for u in uncertainties]
    ax1.bar(weeks, ci_means, color=COLORS['info'], edgecolor='white')
    ax1.set_xlabel('Week')
    ax1.set_ylabel('Avg 95% CI Width (%)')
    ax1.set_title('Share Uncertainty by Week', fontsize=12, fontweight='bold')

    # 5.2 选手间CI宽度箱线图
    ax2 = axes[0, 1]
    all_ci = []
    labels = []
    for u in uncertainties[:5]:  # 只取前5周避免太拥挤
        all_ci.append(u['ci_widths'] * 100)
        labels.append(f"W{u['week']}")
    if all_ci:
        bp = ax2.boxplot(all_ci, labels=labels, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor(COLORS['info'])
            patch.set_alpha(0.7)
    ax2.set_ylabel('95% CI Width (%)')
    ax2.set_title('Uncertainty Distribution Across Contestants', fontsize=12, fontweight='bold')

    # 5.3 总投票数不确定性
    ax3 = axes[1, 0]
    weeks_list = sorted(week_results.keys())
    point_est = [week_results[w]['total_votes'] for w in weeks_list]
    ci_low = [week_results[w]['total_votes_uncertainty']['ci_low'] for w in weeks_list]
    ci_high = [week_results[w]['total_votes_uncertainty']['ci_high'] for w in weeks_list]

    ax3.fill_between(weeks_list, ci_low, ci_high, alpha=0.3, color=COLORS['warning'])
    ax3.plot(weeks_list, point_est, 'o-', color=COLORS['warning'], linewidth=2, markersize=8)
    ax3.set_xlabel('Week')
    ax3.set_ylabel('Total Votes')
    ax3.set_title('Total Votes Estimation with 95% CI', fontsize=12, fontweight='bold')
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))

    # 5.4 CV分布
    ax4 = axes[1, 1]
    cvs = []
    for w in weeks_list:
        unc = week_results[w]['total_votes_uncertainty']
        cv = unc['std'] / unc['mean'] * 100
        cvs.append(cv)
    ax4.bar(weeks_list, cvs, color=COLORS['secondary'], edgecolor='white')
    ax4.axhline(y=30, color=COLORS['danger'], linestyle='--', label='Target CV: 30%')
    ax4.set_xlabel('Week')
    ax4.set_ylabel('Coefficient of Variation (%)')
    ax4.set_title('Total Votes Estimation CV', fontsize=12, fontweight='bold')
    ax4.legend()

    fig.suptitle(f'Season {season} - Uncertainty Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig5_S{season}_uncertainty.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig5_S{season}_uncertainty.png")
    plt.show()


def plot_contestant_trajectory(all_results, season, contestant_name):
    """图6: 单个选手的投票轨迹"""
    if season not in all_results:
        print(f"Season {season} not found")
        return

    week_results = all_results[season]

    weeks = []
    fan_shares = []
    judge_shares = []
    fan_votes = []
    was_eliminated = False
    elim_week = None

    for w, d in sorted(week_results.items()):
        if contestant_name in d['names']:
            idx = d['names'].index(contestant_name)
            weeks.append(w)
            fan_shares.append(d['fan_share'][idx] * 100)
            judge_shares.append(d['judge_share'][idx] * 100)
            fan_votes.append(d['fan_votes'][idx])
            if d['elim_mask'][idx]:
                was_eliminated = True
                elim_week = w

    if not weeks:
        print(f"Contestant {contestant_name} not found in season {season}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图: 份额轨迹
    ax1 = axes[0]
    ax1.plot(weeks, judge_shares, 'o-', color=COLORS['secondary'], linewidth=2,
             markersize=8, label='Judge Share')
    ax1.plot(weeks, fan_shares, 's-', color=COLORS['primary'], linewidth=2,
             markersize=8, label='Fan Share')
    if was_eliminated:
        ax1.axvline(x=elim_week, color=COLORS['danger'], linestyle='--', linewidth=2,
                    label=f'Eliminated (Week {elim_week})')
    ax1.set_xlabel('Week')
    ax1.set_ylabel('Share (%)')
    ax1.set_title('Vote Share Trajectory', fontsize=12, fontweight='bold')
    ax1.legend()

    # 右图: 投票数轨迹
    ax2 = axes[1]
    ax2.fill_between(weeks, fan_votes, alpha=0.3, color=COLORS['primary'])
    ax2.plot(weeks, fan_votes, 'o-', color=COLORS['primary'], linewidth=2, markersize=8)
    if was_eliminated:
        ax2.axvline(x=elim_week, color=COLORS['danger'], linestyle='--', linewidth=2)
    ax2.set_xlabel('Week')
    ax2.set_ylabel('Estimated Fan Votes')
    ax2.set_title('Fan Votes Trajectory', fontsize=12, fontweight='bold')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.2f}M'))

    status = f"ELIMINATED Week {elim_week}" if was_eliminated else "SURVIVED"
    fig.suptitle(f'{contestant_name} - Season {season} ({status})', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    if SAVE_FIGURES:
        safe_name = contestant_name.replace(' ', '_')
        plt.savefig(f'{FIGURE_DIR}/Fig6_S{season}_{safe_name}_trajectory.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig6_S{season}_{safe_name}_trajectory.png")
    plt.show()


def plot_method_comparison(season_stats):
    """图7: Percentage vs Rank 方法深度对比"""
    pct_stats = [s for s in season_stats if s['method'] == 'percentage']
    rank_stats = [s for s in season_stats if s['method'] == 'rank']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 7.1 准确率分布对比
    ax1 = axes[0, 0]
    pct_accs = [s['accuracy']*100 for s in pct_stats]
    rank_accs = [s['accuracy']*100 for s in rank_stats]

    positions = [1, 2]
    bp = ax1.boxplot([pct_accs, rank_accs], positions=positions, widths=0.6, patch_artist=True)
    bp['boxes'][0].set_facecolor(COLORS['percentage'])
    bp['boxes'][1].set_facecolor(COLORS['rank'])
    ax1.set_xticks(positions)
    ax1.set_xticklabels(['Percentage', 'Rank'])
    ax1.set_ylabel('Consistency (%)')
    ax1.set_title('Consistency Distribution by Method', fontsize=12, fontweight='bold')

    # 添加均值点
    ax1.scatter([1], [np.mean(pct_accs)], s=100, c='white', edgecolors='black', zorder=5)
    ax1.scatter([2], [np.mean(rank_accs)], s=100, c='white', edgecolors='black', zorder=5)

    # 7.2 各赛季准确率时间线
    ax2 = axes[0, 1]
    for s in pct_stats:
        ax2.scatter(s['season'], s['accuracy']*100, c=COLORS['percentage'], s=80, alpha=0.7)
    for s in rank_stats:
        ax2.scatter(s['season'], s['accuracy']*100, c=COLORS['rank'], s=80, alpha=0.7)

    # 趋势线
    all_seasons = [s['season'] for s in season_stats]
    all_accs = [s['accuracy']*100 for s in season_stats]
    z = np.polyfit(all_seasons, all_accs, 2)
    p = np.poly1d(z)
    x_smooth = np.linspace(min(all_seasons), max(all_seasons), 100)
    ax2.plot(x_smooth, p(x_smooth), '--', color=COLORS['dark'], alpha=0.5, linewidth=2)

    ax2.set_xlabel('Season')
    ax2.set_ylabel('Consistency (%)')
    ax2.set_title('Consistency Trend Over Seasons', fontsize=12, fontweight='bold')

    pct_patch = mpatches.Patch(color=COLORS['percentage'], label='Percentage')
    rank_patch = mpatches.Patch(color=COLORS['rank'], label='Rank')
    ax2.legend(handles=[pct_patch, rank_patch])

    # 7.3 统计摘要表格
    ax3 = axes[1, 0]
    ax3.axis('off')

    table_data = [
        ['Metric', 'Percentage', 'Rank'],
        ['Seasons', str(len(pct_stats)), str(len(rank_stats))],
        ['Mean Accuracy', f'{np.mean(pct_accs):.1f}%', f'{np.mean(rank_accs):.1f}%'],
        ['Std Dev', f'{np.std(pct_accs):.1f}%', f'{np.std(rank_accs):.1f}%'],
        ['Min', f'{np.min(pct_accs):.1f}%', f'{np.min(rank_accs):.1f}%'],
        ['Max', f'{np.max(pct_accs):.1f}%', f'{np.max(rank_accs):.1f}%'],
        ['100% Count', str(sum(1 for a in pct_accs if a >= 99.9)),
         str(sum(1 for a in rank_accs if a >= 99.9))]
    ]

    table = ax3.table(cellText=table_data, loc='center', cellLoc='center',
                      colWidths=[0.4, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # 设置表头样式
    for i in range(3):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    ax3.set_title('Statistical Summary', fontsize=12, fontweight='bold', pad=20)

    # 7.4 适用周数对比
    ax4 = axes[1, 1]
    pct_applicable = [s['total'] for s in pct_stats]
    rank_applicable = [s['total'] for s in rank_stats]

    ax4.hist(pct_applicable, bins=8, alpha=0.7, label='Percentage', color=COLORS['percentage'])
    ax4.hist(rank_applicable, bins=8, alpha=0.7, label='Rank', color=COLORS['rank'])
    ax4.set_xlabel('Applicable Weeks per Season')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Distribution of Applicable Elimination Weeks', fontsize=12, fontweight='bold')
    ax4.legend()

    fig.suptitle('Percentage vs Rank Method Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig7_method_comparison.png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [Saved] {FIGURE_DIR}/Fig7_method_comparison.png")
    plt.show()


# =============================
# 10) 主程序
# =============================
def main():
    print("=" * 90)
    print("2026 MCM Problem C - Q1 COMPLETE (Fan Vote Estimation with Visualization)")
    print("=" * 90)

    # 创建图片保存目录
    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        print(f"[INFO] Figures will be saved to: {FIGURE_DIR}/")

    # 读取数据
    df = pd.read_csv(CSV_PATH)
    max_week, max_judge = detect_max_week_and_judges(df)
    max_judge = max(4, max_judge)
    print(f"[INFO] Detected max_week={max_week}, max_judge={max_judge}")

    # 预处理
    df = compute_weekly_judge_totals(df, max_week, max_judge)
    df["elim_week"] = df["results"].apply(parse_elim_week)
    df["elim_week2"] = df.apply(lambda r: infer_withdrew_week(r, max_week), axis=1)

    seasons = sorted(df["season"].dropna().unique())

    # 存储结果
    all_results = {}
    season_stats = []
    overall_correct = 0
    overall_total = 0

    print("\n" + "=" * 90)
    print("SEASON-BY-SEASON ESTIMATION")
    print("=" * 90)

    for season in seasons:
        season = int(season)
        week_results = infer_season(df, season, max_week)
        if not week_results:
            continue

        all_results[season] = week_results
        cons = evaluate_consistency(week_results)
        overall_correct += cons['correct']
        overall_total += cons['total']

        method = get_voting_method(season)
        applicable = sum(1 for d in week_results.values() if d['applicable'])

        # 计算平均总投票数
        avg_total_votes = np.mean([d['total_votes'] for d in week_results.values()])

        season_stats.append({
            'season': season,
            'method': method,
            'weeks': len(week_results),
            'applicable': applicable,
            'correct': cons['correct'],
            'total': cons['total'],
            'accuracy': cons['accuracy'] if cons['total'] > 0 else 0,
            'avg_total_votes': avg_total_votes
        })

        if cons['total'] > 0:
            print(f"[Season {season:02d}] method={method}, "
                  f"weeks={len(week_results)}, applicable={applicable}, "
                  f"consistency={cons['correct']}/{cons['total']} ({cons['accuracy']*100:.1f}%)")

    # 总体一致性
    print("\n" + "=" * 90)
    print("OVERALL CONSISTENCY")
    print("=" * 90)
    overall_acc = overall_correct / overall_total if overall_total > 0 else 0
    print(f"Correct: {overall_correct}/{overall_total} = {overall_acc*100:.2f}%")

    # 保存结果
    all_rows = []
    for season, week_results in all_results.items():
        df_s = format_results_table(week_results, season)
        all_rows.append(df_s)

    if all_rows:
        df_all = pd.concat(all_rows, ignore_index=True)
        df_all.to_csv("Q1_fan_votes_all_seasons.csv", index=False)
        print("\n[Saved] Q1_fan_votes_all_seasons.csv")

    # =============================
    # 可视化部分
    # =============================
    print("\n" + "=" * 90)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 90)

    # 图1: 总体结果摘要
    print("\n[Figure 1] Overall Summary Dashboard...")
    plot_overall_summary(season_stats, overall_correct, overall_total)

    # 图2: 示例赛季热力图
    print(f"\n[Figure 2] Season {SHOW_SEASON} Heatmap...")
    if SHOW_SEASON in all_results:
        plot_season_heatmap(all_results[SHOW_SEASON], SHOW_SEASON)

    # 图3: 单周评委vs粉丝对比
    print(f"\n[Figure 3] Season {SHOW_SEASON} Week {SHOW_WEEK} Comparison...")
    if SHOW_SEASON in all_results:
        plot_week_comparison(all_results[SHOW_SEASON], SHOW_SEASON, SHOW_WEEK)

    # 图4: 单周投票分布
    print(f"\n[Figure 4] Season {SHOW_SEASON} Week {SHOW_WEEK} Vote Distribution...")
    if SHOW_SEASON in all_results:
        plot_votes_distribution(all_results[SHOW_SEASON], SHOW_SEASON, SHOW_WEEK)

    # 图5: 不确定性分析
    print(f"\n[Figure 5] Season {SHOW_SEASON} Uncertainty Analysis...")
    if SHOW_SEASON in all_results:
        plot_uncertainty_analysis(all_results, SHOW_SEASON)

    # 图6: Bobby Bones轨迹（争议冠军）
    print(f"\n[Figure 6] Bobby Bones Trajectory (Controversial Winner)...")
    if 27 in all_results:
        plot_contestant_trajectory(all_results, 27, "Bobby Bones")

    # 图7: 方法对比
    print("\n[Figure 7] Percentage vs Rank Method Comparison...")
    plot_method_comparison(season_stats)

    print("\n" + "=" * 90)
    print("[DONE] Q1 Complete with all visualizations!")
    print("=" * 90)


if __name__ == "__main__":
    main()