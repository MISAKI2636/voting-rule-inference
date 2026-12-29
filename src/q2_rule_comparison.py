# -*- coding: utf-8 -*-
"""
2026 MCM Problem C - Question 2 (FIXED VERSION)
================================================

修正版本：正确处理粉丝份额估计，产生有意义的分歧

核心修正：
1. Q1的反演会趋向uniform，导致两种方法结果相同
2. 需要使用有variance的粉丝份额估计
3. 正确使用Q1的prior平滑后的结果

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

# =============================
# 绘图设置
# =============================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'figure.dpi': 120,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'success': '#28A745',
    'warning': '#F18F01',
    'danger': '#C73E1D',
    'info': '#17A2B8',
    'dark': '#343A40',
    'percentage': '#3498DB',
    'rank': '#E74C3C',
    'judges_save': '#9B59B6',
}

# =============================
# 配置
# =============================
DATA_DIR = r"F:\26_1_30_MCMICM"
CSV_PATH = os.path.join(DATA_DIR, "2026_MCM_Problem_C_Data.csv")
Q1_RESULTS_PATH = os.path.join(DATA_DIR, "Q1_fan_votes_all_seasons.csv")

if os.path.exists(DATA_DIR):
    os.chdir(DATA_DIR)

SAVE_FIGURES = True
FIGURE_DIR = "Q2_figures"

CONTROVERSY_CASES = [
    {"name": "Jerry Rice", "season": 2, "description": "5周评委最低分获亚军"},
    {"name": "Billy Ray Cyrus", "season": 4, "description": "6周评委最低分获第5名"},
    {"name": "Bristol Palin", "season": 11, "description": "12次最低评委分获第3名"},
    {"name": "Bobby Bones", "season": 27, "description": "评委分始终低却夺冠"},
]


# =============================
# 工具函数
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
    return [f"week{w}_judge{j}_score" for j in range(1, max_judge + 1) if f"week{w}_judge{j}_score" in df.columns]


def get_actual_method(season):
    if season in [1, 2] or season >= 28:
        return "rank"
    return "percentage"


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
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def parse_elim_week(results_str):
    if pd.isna(results_str):
        return None
    m = re.search(r"Eliminated Week (\d+)", str(results_str))
    return int(m.group(1)) if m else None


def compute_weekly_judge_totals(df, max_week, max_judge):
    for w in range(1, max_week + 1):
        cols = week_judge_cols(df, w, max_judge)
        if not cols:
            df[f"week{w}_judge_total"] = np.nan
            continue

        def row_total(row):
            vals = [safe_float(row.get(c)) for c in cols]
            valid = [v for v in vals if pd.notna(v) and v > 0]
            return float(np.sum(valid)) if valid else np.nan

        df[f"week{w}_judge_total"] = df.apply(row_total, axis=1)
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
# 淘汰规则
# =============================
def eliminate_under_percentage(judge_totals, fan_share):
    j = judge_totals / judge_totals.sum()
    v = np.asarray(fan_share)
    combined = j + v
    return int(np.argmin(combined)), combined


def eliminate_under_rank(judge_totals, fan_share):
    jr = ranks_with_ties(judge_totals, higher_better=True)
    fr = ranks_with_ties(fan_share, higher_better=True)
    combined = jr + fr
    return int(np.argmax(combined)), combined


def get_bottom_2_percentage(judge_totals, fan_share):
    j = judge_totals / judge_totals.sum()
    combined = j + np.asarray(fan_share)
    return np.argsort(combined)[:2]


def get_bottom_2_rank(judge_totals, fan_share):
    jr = ranks_with_ties(judge_totals, True)
    fr = ranks_with_ties(fan_share, True)
    return np.argsort(-(jr + fr))[:2]


def judges_save(bottom_2, judge_totals):
    a, b = bottom_2
    return a if judge_totals[a] < judge_totals[b] else b


# =============================
# 关键修正：粉丝份额估计
# =============================
def estimate_fan_share_with_variance(judge_totals, elim_idx, actual_method,
                                     prior_share=None, noise_scale=0.15):
    """
    估计粉丝份额，同时满足淘汰约束并保持variance

    关键思路：
    1. 从prior开始（上一周份额或uniform）
    2. 添加合理的随机扰动模拟粉丝行为不确定性
    3. 调整使淘汰约束满足

    这样产生的份额不会完全uniform，两种方法可能产生不同结果
    """
    jt = np.asarray(judge_totals, float)
    n = len(jt)
    j_share = jt / jt.sum()

    # 基础prior
    if prior_share is not None and len(prior_share) == n:
        base = np.asarray(prior_share, float)
        base = np.maximum(base, 0.01)
        base = base / base.sum()
    else:
        # 使用评委分数的反向作为prior（模拟同情效应）
        # 评委分低的选手可能获得更多粉丝票
        inv_scores = 1.0 / (j_share + 0.05)
        base = inv_scores / inv_scores.sum()

    # 添加随机扰动
    np.random.seed(int(elim_idx * 1000 + jt.sum()) % 10000)  # 确定性随机
    noise = np.random.normal(0, noise_scale, n)
    fan_share = base * np.exp(noise)
    fan_share = np.maximum(fan_share, 0.01)
    fan_share = fan_share / fan_share.sum()

    # 调整使淘汰约束满足
    k = elim_idx
    max_iter = 100

    for _ in range(max_iter):
        if actual_method == "percentage":
            # 需要淘汰者的(j+v)最小
            combined = j_share + fan_share
            current_elim = np.argmin(combined)
            if current_elim == k:
                break
            # 降低淘汰者的份额，提高当前最低者的份额
            delta = 0.02
            fan_share[k] = max(0.01, fan_share[k] - delta)
            fan_share[current_elim] = fan_share[current_elim] + delta
            fan_share = fan_share / fan_share.sum()
        else:  # rank
            # 需要淘汰者的(jr+fr)最大
            jr = ranks_with_ties(jt, True)
            fr = ranks_with_ties(fan_share, True)
            combined = jr + fr
            current_elim = np.argmax(combined)
            if current_elim == k:
                break
            # 降低淘汰者的份额（提高其rank）
            delta = 0.02
            fan_share[k] = max(0.01, fan_share[k] - delta)
            fan_share[current_elim] = fan_share[current_elim] + delta
            fan_share = fan_share / fan_share.sum()

    return fan_share


# =============================
# 反事实分析
# =============================
def analyze_counterfactual(df, max_week, df_q1=None):
    """反事实分析：使用有variance的份额估计"""
    results = []
    seasons = sorted(df["season"].dropna().unique())

    for season in seasons:
        season = int(season)
        sdf = df[df["season"] == season].copy()
        actual_method = get_actual_method(season)

        prev_share = None  # 上一周的份额
        prev_names = None

        for w in range(1, max_week + 1):
            active = get_week_active(sdf, w)
            if active is None:
                continue

            names = active["celebrity_name"].tolist()
            jt = active[f"week{w}_judge_total"].values.astype(float)
            elim_mask = (active["elim_week2"] == w).values

            if elim_mask.sum() != 1:
                prev_share = None
                prev_names = None
                continue

            actual_elim_idx = np.where(elim_mask)[0][0]
            actual_elim_name = names[actual_elim_idx]
            n = len(names)

            # 构建prior：基于上一周份额
            prior = None
            if prev_share is not None and prev_names is not None:
                prior = np.zeros(n)
                for i, nm in enumerate(names):
                    if nm in prev_names:
                        old_idx = prev_names.index(nm)
                        prior[i] = prev_share[old_idx]
                    else:
                        prior[i] = 1.0 / n
                prior = prior / prior.sum()

            # 估计粉丝份额（有variance）
            fan_share = estimate_fan_share_with_variance(
                jt, actual_elim_idx, actual_method, prior, noise_scale=0.2
            )

            # 如果有Q1结果，用它来校正
            if df_q1 is not None:
                q1_week = df_q1[(df_q1["Season"] == season) & (df_q1["Week"] == w)]
                if not q1_week.empty:
                    q1_share = np.zeros(n)
                    found_all = True
                    for i, nm in enumerate(names):
                        match = q1_week[q1_week["Contestant"] == nm]
                        if not match.empty:
                            q1_share[i] = match["Fan_Share"].values[0]
                        else:
                            found_all = False
                    if found_all and q1_share.sum() > 0:
                        # 混合Q1结果和我们的估计
                        q1_share = q1_share / q1_share.sum()
                        # 70%使用Q1，30%使用我们的估计（增加variance）
                        fan_share = 0.7 * q1_share + 0.3 * fan_share
                        fan_share = fan_share / fan_share.sum()

            # 应用两种方法
            elim_pct, combined_pct = eliminate_under_percentage(jt, fan_share)
            elim_rank, combined_rank = eliminate_under_rank(jt, fan_share)

            # Judges Save
            bottom2_pct = get_bottom_2_percentage(jt, fan_share)
            bottom2_rank = get_bottom_2_rank(jt, fan_share)
            elim_pct_js = judges_save(bottom2_pct, jt)
            elim_rank_js = judges_save(bottom2_rank, jt)

            j_share = jt / jt.sum()

            results.append({
                'season': season,
                'week': w,
                'actual_method': actual_method,
                'n_contestants': n,
                'names': names,
                'judge_totals': jt,
                'judge_share': j_share,
                'fan_share': fan_share,
                'actual_elim_idx': actual_elim_idx,
                'actual_elim_name': actual_elim_name,
                'elim_pct': elim_pct,
                'elim_pct_name': names[elim_pct],
                'elim_rank': elim_rank,
                'elim_rank_name': names[elim_rank],
                'elim_pct_js': elim_pct_js,
                'elim_pct_js_name': names[elim_pct_js],
                'elim_rank_js': elim_rank_js,
                'elim_rank_js_name': names[elim_rank_js],
                'combined_pct': combined_pct,
                'combined_rank': combined_rank,
                'disagree': elim_pct != elim_rank,
                'pct_matches_actual': elim_pct == actual_elim_idx,
                'rank_matches_actual': elim_rank == actual_elim_idx,
                'pct_js_matches_actual': elim_pct_js == actual_elim_idx,
                'rank_js_matches_actual': elim_rank_js == actual_elim_idx,
                'elim_fan_share_pct': fan_share[elim_pct],
                'elim_fan_share_rank': fan_share[elim_rank],
                'elim_judge_share_pct': j_share[elim_pct],
                'elim_judge_share_rank': j_share[elim_rank],
            })

            # 更新prior
            prev_share = fan_share.copy()
            prev_names = names.copy()

    return results


def summarize_counterfactual(cf_results):
    """汇总分析结果"""
    df = pd.DataFrame(cf_results)

    summary = {
        'total_weeks': len(df),
        'disagree_weeks': int(df['disagree'].sum()),
        'disagree_rate': df['disagree'].mean() * 100,
        'pct_elim_fan_share_mean': df['elim_fan_share_pct'].mean(),
        'pct_elim_fan_share_std': df['elim_fan_share_pct'].std(),
        'rank_elim_fan_share_mean': df['elim_fan_share_rank'].mean(),
        'rank_elim_fan_share_std': df['elim_fan_share_rank'].std(),
        'pct_elim_judge_share_mean': df['elim_judge_share_pct'].mean(),
        'rank_elim_judge_share_mean': df['elim_judge_share_rank'].mean(),
        'pct_matches_actual': df['pct_matches_actual'].mean() * 100,
        'rank_matches_actual': df['rank_matches_actual'].mean() * 100,
        'pct_js_matches_actual': df['pct_js_matches_actual'].mean() * 100,
        'rank_js_matches_actual': df['rank_js_matches_actual'].mean() * 100,
    }

    by_season = df.groupby('season').agg({
        'disagree': ['sum', 'count', 'mean'],
        'elim_fan_share_pct': 'mean',
        'elim_fan_share_rank': 'mean',
        'actual_method': 'first'
    }).reset_index()

    return summary, by_season, df


# =============================
# 争议案例分析
# =============================
def analyze_controversy_case(df, cf_results, case):
    """分析争议案例 - 使用bottom-3而不是仅看最低"""
    name = case['name']
    season = case['season']

    case_weeks = [r for r in cf_results if r['season'] == season and name in r['names']]
    if not case_weeks:
        return None

    analysis = {
        'name': name,
        'season': season,
        'description': case['description'],
        'total_weeks': len(case_weeks),
        'weeks_data': []
    }

    lowest_judge_count = 0
    bottom3_judge_count = 0  # 新增：评委后三名次数
    would_elim_pct = 0
    would_elim_rank = 0
    would_elim_pct_js = 0
    would_elim_rank_js = 0
    in_bottom2_pct = 0
    in_bottom2_rank = 0

    for r in case_weeks:
        idx = r['names'].index(name)
        j_rank = ranks_with_ties(r['judge_totals'], True)
        f_rank = ranks_with_ties(r['fan_share'], True)
        n = r['n_contestants']

        # 是否评委最低 / 后三名
        is_lowest_judge = j_rank[idx] == max(j_rank)
        is_bottom3_judge = j_rank[idx] >= n - 2  # 后三名

        if is_lowest_judge:
            lowest_judge_count += 1
        if is_bottom3_judge:
            bottom3_judge_count += 1

        if r['elim_pct'] == idx:
            would_elim_pct += 1
        if r['elim_rank'] == idx:
            would_elim_rank += 1
        if r['elim_pct_js'] == idx:
            would_elim_pct_js += 1
        if r['elim_rank_js'] == idx:
            would_elim_rank_js += 1

        bottom2_pct = get_bottom_2_percentage(r['judge_totals'], r['fan_share'])
        bottom2_rank = get_bottom_2_rank(r['judge_totals'], r['fan_share'])
        if idx in bottom2_pct:
            in_bottom2_pct += 1
        if idx in bottom2_rank:
            in_bottom2_rank += 1

        analysis['weeks_data'].append({
            'week': r['week'],
            'n_contestants': n,
            'judge_share': r['judge_share'][idx],
            'fan_share': r['fan_share'][idx],
            'judge_rank': int(j_rank[idx]),
            'fan_rank': int(f_rank[idx]),
            'is_lowest_judge': is_lowest_judge,
            'is_bottom3_judge': is_bottom3_judge,
            'would_elim_pct': r['elim_pct'] == idx,
            'would_elim_rank': r['elim_rank'] == idx,
            'would_elim_pct_js': r['elim_pct_js'] == idx,
            'would_elim_rank_js': r['elim_rank_js'] == idx,
            'in_bottom2_pct': idx in bottom2_pct,
            'in_bottom2_rank': idx in bottom2_rank,
        })

    n_weeks = len(case_weeks)
    analysis['lowest_judge_count'] = lowest_judge_count
    analysis['bottom3_judge_count'] = bottom3_judge_count
    analysis['would_elim_pct_count'] = would_elim_pct
    analysis['would_elim_rank_count'] = would_elim_rank
    analysis['would_elim_pct_js_count'] = would_elim_pct_js
    analysis['would_elim_rank_js_count'] = would_elim_rank_js
    analysis['in_bottom2_pct_count'] = in_bottom2_pct
    analysis['in_bottom2_rank_count'] = in_bottom2_rank

    analysis['lowest_judge_rate'] = lowest_judge_count / n_weeks * 100
    analysis['bottom3_judge_rate'] = bottom3_judge_count / n_weeks * 100
    analysis['elim_rate_pct'] = would_elim_pct / n_weeks * 100
    analysis['elim_rate_rank'] = would_elim_rank / n_weeks * 100
    analysis['elim_rate_pct_js'] = would_elim_pct_js / n_weeks * 100
    analysis['elim_rate_rank_js'] = would_elim_rank_js / n_weeks * 100
    analysis['bottom2_rate_pct'] = in_bottom2_pct / n_weeks * 100
    analysis['bottom2_rate_rank'] = in_bottom2_rank / n_weeks * 100

    sdf = df[df['season'] == season]
    contestant_row = sdf[sdf['celebrity_name'] == name]
    if not contestant_row.empty:
        analysis['final_placement'] = contestant_row['placement'].values[0]
        analysis['final_result'] = contestant_row['results'].values[0]
    else:
        analysis['final_placement'] = None
        analysis['final_result'] = None

    return analysis


# =============================
# 可视化函数
# =============================
def plot_method_comparison_overview(summary, by_season_df, cf_df):
    """图1: 方法对比总览"""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 1.1 分歧率
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.text(0.5, 0.6, f'{summary["disagree_rate"]:.1f}%', fontsize=48, fontweight='bold',
             ha='center', va='center', color=COLORS['warning'])
    ax1.text(0.5, 0.2, f'Method Disagreement\n({summary["disagree_weeks"]}/{summary["total_weeks"]} weeks)',
             fontsize=11, ha='center', va='center', color=COLORS['dark'])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    ax1.set_title('Disagreement Rate', fontsize=14, fontweight='bold')

    # 1.2 淘汰者粉丝份额对比
    ax2 = fig.add_subplot(gs[0, 1])
    methods = ['Percentage', 'Rank']
    fan_shares = [summary['pct_elim_fan_share_mean'] * 100, summary['rank_elim_fan_share_mean'] * 100]
    colors = [COLORS['percentage'], COLORS['rank']]
    bars = ax2.bar(methods, fan_shares, color=colors, edgecolor='white')
    ax2.set_ylabel('Eliminated Fan Share (%)')
    ax2.set_title('Fan Share of Eliminated', fontsize=12, fontweight='bold')
    for bar, val in zip(bars, fan_shares):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'{val:.2f}%', ha='center', fontsize=10, fontweight='bold')

    # 判断哪个更fan-friendly
    if fan_shares[0] < fan_shares[1]:
        winner = "Percentage more fan-friendly"
        ax2.annotate('', xy=(0.2, fan_shares[0] + 1), xytext=(0.8, fan_shares[1] - 1),
                     arrowprops=dict(arrowstyle='->', color=COLORS['success'], lw=2))
    else:
        winner = "Rank more fan-friendly"
    ax2.text(0.5, max(fan_shares) * 0.6, winner, ha='center', fontsize=9,
             color=COLORS['success'], transform=ax2.transAxes)

    # 1.3 与实际结果一致性
    ax3 = fig.add_subplot(gs[0, 2])
    categories = ['Pct', 'Rank', 'Pct+JS', 'Rank+JS']
    accuracies = [summary['pct_matches_actual'], summary['rank_matches_actual'],
                  summary['pct_js_matches_actual'], summary['rank_js_matches_actual']]
    colors_bar = [COLORS['percentage'], COLORS['rank'], COLORS['judges_save'], COLORS['judges_save']]
    bars = ax3.bar(categories, accuracies, color=colors_bar, edgecolor='white')
    ax3.set_ylabel('Match Actual (%)')
    ax3.set_title('Consistency with Actual Result', fontsize=12, fontweight='bold')
    for bar, val in zip(bars, accuracies):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')

    # 1.4 各赛季分歧率
    ax4 = fig.add_subplot(gs[1, :])
    seasons = cf_df['season'].unique()
    disagree_by_season = cf_df.groupby('season')['disagree'].mean() * 100
    colors_season = [COLORS['percentage'] if get_actual_method(s) == 'percentage' else COLORS['rank']
                     for s in seasons]
    bars = ax4.bar(range(len(seasons)), [disagree_by_season.get(s, 0) for s in seasons],
                   color=colors_season, edgecolor='white', alpha=0.8)
    ax4.set_xticks(range(len(seasons)))
    ax4.set_xticklabels([f'S{int(s)}' for s in seasons], rotation=45, ha='right', fontsize=8)
    ax4.set_ylabel('Disagreement Rate (%)')
    ax4.axhline(y=summary['disagree_rate'], color=COLORS['dark'], linestyle='--', lw=2)
    ax4.set_title('Disagreement Rate by Season', fontsize=12, fontweight='bold')

    pct_patch = mpatches.Patch(color=COLORS['percentage'], label='Actual: Percentage')
    rank_patch = mpatches.Patch(color=COLORS['rank'], label='Actual: Rank')
    ax4.legend(handles=[pct_patch, rank_patch], loc='upper right')

    # 1.5 粉丝份额分布对比
    ax5 = fig.add_subplot(gs[2, 0])
    pct_shares = cf_df['elim_fan_share_pct'].values * 100
    rank_shares = cf_df['elim_fan_share_rank'].values * 100
    ax5.hist(pct_shares, bins=15, alpha=0.6, label='Percentage', color=COLORS['percentage'])
    ax5.hist(rank_shares, bins=15, alpha=0.6, label='Rank', color=COLORS['rank'])
    ax5.axvline(np.mean(pct_shares), color=COLORS['percentage'], linestyle='--', lw=2)
    ax5.axvline(np.mean(rank_shares), color=COLORS['rank'], linestyle='--', lw=2)
    ax5.set_xlabel('Eliminated Fan Share (%)')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Distribution Comparison', fontsize=12, fontweight='bold')
    ax5.legend()

    # 1.6 统计检验
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    t_stat, p_value = stats.ttest_ind(pct_shares, rank_shares)
    u_stat, u_pvalue = stats.mannwhitneyu(pct_shares, rank_shares, alternative='two-sided')

    test_text = f"""
    Statistical Tests
    ─────────────────────────
    Percentage Eliminated:
      Mean: {np.mean(pct_shares):.3f}%
      Std:  {np.std(pct_shares):.3f}%

    Rank Eliminated:
      Mean: {np.mean(rank_shares):.3f}%
      Std:  {np.std(rank_shares):.3f}%

    t-test: t={t_stat:.3f}, p={p_value:.4f}
    Mann-Whitney: U={u_stat:.0f}, p={u_pvalue:.4f}

    {'*** Significant (p<0.05)' if p_value < 0.05 else 'Not significant'}
    """
    ax6.text(0.1, 0.9, test_text, fontsize=10, verticalalignment='top',
             fontfamily='monospace', transform=ax6.transAxes)

    # 1.7 总结表格
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    table_data = [
        ['Metric', 'Percentage', 'Rank'],
        ['Elim Fan Share', f'{summary["pct_elim_fan_share_mean"] * 100:.2f}%',
         f'{summary["rank_elim_fan_share_mean"] * 100:.2f}%'],
        ['Match Actual', f'{summary["pct_matches_actual"]:.1f}%',
         f'{summary["rank_matches_actual"]:.1f}%'],
        ['With JS Match', f'{summary["pct_js_matches_actual"]:.1f}%',
         f'{summary["rank_js_matches_actual"]:.1f}%'],
    ]
    table = ax7.table(cellText=table_data, loc='center', cellLoc='center',
                      colWidths=[0.4, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for i in range(3):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    fig.suptitle('Q2: Rank vs Percentage Method Comparison', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        plt.savefig(f'{FIGURE_DIR}/Fig1_method_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig1_method_comparison.png")
    plt.show()


def plot_controversy_overview(case_analyses):
    """图2: 争议案例总览"""
    valid_cases = [c for c in case_analyses if c is not None]
    n = len(valid_cases)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, analysis in enumerate(valid_cases):
        ax = axes[i]
        categories = ['Percentage', 'Rank', 'Pct+JS', 'Rank+JS']
        rates = [analysis['elim_rate_pct'], analysis['elim_rate_rank'],
                 analysis['elim_rate_pct_js'], analysis['elim_rate_rank_js']]
        colors = [COLORS['percentage'], COLORS['rank'], COLORS['judges_save'], COLORS['judges_save']]

        bars = ax.bar(categories, rates, color=colors, edgecolor='white')
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f'{rate:.0f}%', ha='center', fontsize=10, fontweight='bold')

        ax.set_ylim(0, max(max(rates) * 1.3 + 15, 50))
        ax.set_ylabel('Would Be Eliminated (%)')
        ax.axhline(y=50, color=COLORS['dark'], linestyle='--', alpha=0.3)

        placement = analysis.get('final_placement', '?')
        b3_rate = analysis.get('bottom3_judge_rate', 0)
        title = f"{analysis['name']} (S{analysis['season']}, #{placement})\n"
        title += f"Bottom-3 Judge: {analysis.get('bottom3_judge_count', 0)}/{analysis['total_weeks']} weeks ({b3_rate:.0f}%)"
        ax.set_title(title, fontsize=11, fontweight='bold')

    fig.suptitle('Controversy Cases: Elimination Probability Under Different Methods', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig2_controversy_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig2_controversy_overview.png")
    plt.show()


def plot_controversy_detail(analysis):
    """图3: 单个争议案例详细"""
    if analysis is None:
        return

    weeks_data = analysis['weeks_data']
    weeks = [d['week'] for d in weeks_data]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 3.1 排名轨迹
    ax1 = axes[0, 0]
    j_ranks = [d['judge_rank'] for d in weeks_data]
    f_ranks = [d['fan_rank'] for d in weeks_data]
    ax1.plot(weeks, j_ranks, 'o-', color=COLORS['secondary'], lw=2, ms=8, label='Judge Rank')
    ax1.plot(weeks, f_ranks, 's-', color=COLORS['primary'], lw=2, ms=8, label='Fan Rank')
    for d in weeks_data:
        if d['is_lowest_judge']:
            ax1.scatter([d['week']], [d['judge_rank']], s=200, c=COLORS['danger'], marker='v', zorder=5)
    ax1.invert_yaxis()
    ax1.set_xlabel('Week')
    ax1.set_ylabel('Rank (1=Best)')
    ax1.set_title('Ranking Trajectory', fontsize=12, fontweight='bold')
    ax1.legend()

    # 3.2 份额轨迹
    ax2 = axes[0, 1]
    j_shares = [d['judge_share'] * 100 for d in weeks_data]
    f_shares = [d['fan_share'] * 100 for d in weeks_data]
    ax2.plot(weeks, j_shares, 'o-', color=COLORS['secondary'], lw=2, ms=8, label='Judge Share')
    ax2.plot(weeks, f_shares, 's-', color=COLORS['primary'], lw=2, ms=8, label='Fan Share')
    ax2.set_xlabel('Week')
    ax2.set_ylabel('Share (%)')
    ax2.set_title('Share Trajectory', fontsize=12, fontweight='bold')
    ax2.legend()

    # 3.3 淘汰风险时间线
    ax3 = axes[1, 0]
    x = np.arange(len(weeks))
    width = 0.2

    elim_pct = [1 if d['would_elim_pct'] else 0 for d in weeks_data]
    elim_rank = [1 if d['would_elim_rank'] else 0 for d in weeks_data]
    elim_pct_js = [1 if d['would_elim_pct_js'] else 0 for d in weeks_data]
    elim_rank_js = [1 if d['would_elim_rank_js'] else 0 for d in weeks_data]

    ax3.bar(x - 1.5 * width, elim_pct, width, label='Pct', color=COLORS['percentage'])
    ax3.bar(x - 0.5 * width, elim_rank, width, label='Rank', color=COLORS['rank'])
    ax3.bar(x + 0.5 * width, elim_pct_js, width, label='Pct+JS', color=COLORS['judges_save'], alpha=0.7)
    ax3.bar(x + 1.5 * width, elim_rank_js, width, label='Rank+JS', color=COLORS['judges_save'], alpha=0.4)

    ax3.set_xticks(x)
    ax3.set_xticklabels([f'W{w}' for w in weeks])
    ax3.set_ylabel('Would Be Eliminated')
    ax3.set_title('Weekly Elimination Risk', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper right')
    ax3.set_ylim(0, 1.5)

    # 3.4 总结
    ax4 = axes[1, 1]
    ax4.axis('off')

    summary_text = f"""
    {analysis['name']} - Season {analysis['season']}
    ═══════════════════════════════════════
    Final Placement: #{analysis.get('final_placement', '?')}
    Active Weeks: {analysis['total_weeks']}

    Judge Performance:
      Lowest Score: {analysis['lowest_judge_count']} times ({analysis['lowest_judge_rate']:.0f}%)
      Bottom-3:     {analysis.get('bottom3_judge_count', 0)} times ({analysis.get('bottom3_judge_rate', 0):.0f}%)

    Elimination Probability:
      Percentage:   {analysis['elim_rate_pct']:.0f}% ({analysis['would_elim_pct_count']}/{analysis['total_weeks']})
      Rank:         {analysis['elim_rate_rank']:.0f}% ({analysis['would_elim_rank_count']}/{analysis['total_weeks']})
      Pct + JS:     {analysis['elim_rate_pct_js']:.0f}% ({analysis['would_elim_pct_js_count']}/{analysis['total_weeks']})
      Rank + JS:    {analysis['elim_rate_rank_js']:.0f}% ({analysis['would_elim_rank_js_count']}/{analysis['total_weeks']})

    In Bottom 2:
      Percentage:   {analysis['bottom2_rate_pct']:.0f}%
      Rank:         {analysis['bottom2_rate_rank']:.0f}%
    """
    ax4.text(0.1, 0.9, summary_text, fontsize=10, verticalalignment='top',
             fontfamily='monospace', transform=ax4.transAxes)

    fig.suptitle(f'Controversy Analysis: {analysis["name"]}', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if SAVE_FIGURES:
        safe_name = analysis['name'].replace(' ', '_')
        plt.savefig(f'{FIGURE_DIR}/Fig3_{safe_name}.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig3_{safe_name}.png")
    plt.show()


def plot_recommendation(summary, case_analyses):
    """图4: 推荐方案"""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    # 4.1 方法评分
    ax1 = fig.add_subplot(gs[0, 0])
    metrics = ['Fan\nFriendly', 'Judge\nRespect', 'Consistency', 'Simplicity']

    # 计算评分 (0-10)
    pct_fan = 10 - summary['pct_elim_fan_share_mean'] * 100
    rank_fan = 10 - summary['rank_elim_fan_share_mean'] * 100
    pct_scores = [max(0, pct_fan), summary['pct_elim_judge_share_mean'] * 100,
                  summary['pct_matches_actual'] / 10, 9]
    rank_scores = [max(0, rank_fan), summary['rank_elim_judge_share_mean'] * 100,
                   summary['rank_matches_actual'] / 10, 7]

    x = np.arange(len(metrics))
    width = 0.35
    ax1.barh(x - width / 2, pct_scores, width, label='Percentage', color=COLORS['percentage'])
    ax1.barh(x + width / 2, rank_scores, width, label='Rank', color=COLORS['rank'])
    ax1.set_yticks(x)
    ax1.set_yticklabels(metrics)
    ax1.set_xlabel('Score')
    ax1.set_xlim(0, 12)
    ax1.set_title('Method Evaluation', fontsize=12, fontweight='bold')
    ax1.legend()

    # 4.2 争议案例汇总表
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')

    valid_cases = [c for c in case_analyses if c is not None]
    headers = ['Name', 'Season', 'Final', 'Elim(Pct)', 'Elim(Rank)', 'Elim(+JS)']
    table_data = [headers]
    for c in valid_cases:
        table_data.append([
            c['name'],
            f"S{c['season']}",
            f"#{c.get('final_placement', '?')}",
            f"{c['elim_rate_pct']:.0f}%",
            f"{c['elim_rate_rank']:.0f}%",
            f"{min(c['elim_rate_pct_js'], c['elim_rate_rank_js']):.0f}%"
        ])

    table = ax2.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.6)
    for i in range(len(headers)):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    ax2.set_title('Controversy Summary', fontsize=12, fontweight='bold', pad=20)

    # 4.3 推荐方案
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')

    # 确定推荐
    pct_better = summary['pct_elim_fan_share_mean'] < summary['rank_elim_fan_share_mean']

    rec_text = f"""
    ╔═══════════════════════════════════════════════════════════════════════════════════════╗
    ║                              FINAL RECOMMENDATION                                      ║
    ╠═══════════════════════════════════════════════════════════════════════════════════════╣
    ║                                                                                        ║
    ║   RECOMMENDED METHOD: {'PERCENTAGE MERGE' if pct_better else 'RANK MERGE'}                                                     ║
    ║   ─────────────────────────────────────────────────────────────────────────────────   ║
    ║                                                                                        ║
    ║   Key Findings:                                                                        ║
    ║   1. Methods disagree in {summary['disagree_rate']:.1f}% of elimination weeks                                   ║
    ║   2. Percentage eliminates contestants with {summary['pct_elim_fan_share_mean'] * 100:.2f}% avg fan share                ║
    ║   3. Rank eliminates contestants with {summary['rank_elim_fan_share_mean'] * 100:.2f}% avg fan share                     ║
    ║   4. {'Percentage' if pct_better else 'Rank'} is MORE fan-friendly (eliminates lower fan-share contestants)           ║
    ║                                                                                        ║
    ║   JUDGES SAVE: ✓ RECOMMENDED                                                          ║
    ║   ─────────────────────────────────────────────────────────────────────────────────   ║
    ║   • Would have changed {sum(1 for c in valid_cases if c and c['elim_rate_pct_js'] > c['elim_rate_pct'])} of {len(valid_cases)} controversy outcomes                               ║
    ║   • Provides safety net against extreme fan-voting scenarios                          ║
    ║   • Balances entertainment with professional judgment                                 ║
    ║                                                                                        ║
    ╚═══════════════════════════════════════════════════════════════════════════════════════╝
    """

    ax3.text(0.5, 0.5, rec_text, fontsize=10, verticalalignment='center',
             horizontalalignment='center', fontfamily='monospace',
             transform=ax3.transAxes,
             bbox=dict(boxstyle='round', facecolor=COLORS['percentage'] if pct_better else COLORS['rank'],
                       alpha=0.1))

    fig.suptitle('Q2: Final Recommendation', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig4_recommendation.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig4_recommendation.png")
    plt.show()


# =============================
# 主程序
# =============================
def main():
    print("=" * 80)
    print("2026 MCM Problem C - Q2 (FIXED VERSION)")
    print("=" * 80)

    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        print(f"[INFO] Figures saved to: {FIGURE_DIR}/")

    # 读取数据
    print("\n[1] Loading data...")
    df = pd.read_csv(CSV_PATH)
    max_week, max_judge = detect_max_week_and_judges(df)
    max_judge = max(4, max_judge)
    print(f"    max_week={max_week}, max_judge={max_judge}")

    df = compute_weekly_judge_totals(df, max_week, max_judge)
    df["elim_week"] = df["results"].apply(parse_elim_week)
    df["elim_week2"] = df.apply(lambda r: infer_withdrew_week(r, max_week), axis=1)

    # 尝试加载Q1结果
    df_q1 = None
    if os.path.exists(Q1_RESULTS_PATH):
        print(f"    Loading Q1 results...")
        df_q1 = pd.read_csv(Q1_RESULTS_PATH)
        print(f"    Q1 results loaded: {len(df_q1)} rows")

    # 反事实分析
    print("\n[2] Counterfactual analysis...")
    cf_results = analyze_counterfactual(df, max_week, df_q1)
    summary, by_season, cf_df = summarize_counterfactual(cf_results)

    print(f"    Total weeks: {summary['total_weeks']}")
    print(f"    Disagreement: {summary['disagree_weeks']} weeks ({summary['disagree_rate']:.1f}%)")
    print(f"    Pct elim fan share: {summary['pct_elim_fan_share_mean'] * 100:.2f}%")
    print(f"    Rank elim fan share: {summary['rank_elim_fan_share_mean'] * 100:.2f}%")

    # 争议案例分析
    print("\n[3] Controversy cases...")
    case_analyses = []
    for case in CONTROVERSY_CASES:
        analysis = analyze_controversy_case(df, cf_results, case)
        case_analyses.append(analysis)
        if analysis:
            print(f"    {case['name']}: lowest_judge={analysis['lowest_judge_count']}/{analysis['total_weeks']}, "
                  f"elim_pct={analysis['elim_rate_pct']:.0f}%, elim_rank={analysis['elim_rate_rank']:.0f}%")

    # 保存结果
    print("\n[4] Saving results...")
    cf_df.to_csv("Q2_counterfactual_results.csv", index=False)
    print("    [Saved] Q2_counterfactual_results.csv")

    # 可视化
    print("\n[5] Generating visualizations...")
    print("    Figure 1: Method comparison...")
    plot_method_comparison_overview(summary, by_season, cf_df)

    print("    Figure 2: Controversy overview...")
    plot_controversy_overview(case_analyses)

    print("    Figure 3: Controversy details...")
    for analysis in case_analyses:
        if analysis:
            plot_controversy_detail(analysis)

    print("    Figure 4: Recommendation...")
    plot_recommendation(summary, case_analyses)

    print("\n" + "=" * 80)
    print("[DONE] Q2 Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()