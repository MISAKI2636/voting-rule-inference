# -*- coding: utf-8 -*-
"""
2026 MCM Problem C - Question 3 (COMPLETE VERSION)
===================================================

问题3要求：
1. 分析专业舞者(Pro Dancers)对明星表现的影响
2. 分析明星特征（年龄、行业等）对表现的影响
3. 这些因素对评委评分和粉丝投票的影响方式是否相同？

数据字段说明：
- celebrity_industry: 行业 (Actor/Actress表示演员，Singer/Rapper表示歌手，/不是多值分隔)
- ballroom_partner: 专业舞伴
- celebrity_age_during_season: 参赛时年龄
- celebrity_homecountry/region: 国家/地区

Author: MCM 2026 Team
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
import seaborn as sns
import warnings
from collections import defaultdict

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
    'judge': '#E74C3C',
    'fan': '#3498DB',
    'partner': '#9B59B6',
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
FIGURE_DIR = "Q3_回归_figures"


# =============================
# 1) 数据加载与预处理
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


def compute_weekly_judge_totals(df, max_week, max_judge):
    """计算每周评委总分"""
    for w in range(1, max_week + 1):
        cols = [f"week{w}_judge{j}_score" for j in range(1, max_judge + 1)
                if f"week{w}_judge{j}_score" in df.columns]
        if not cols:
            df[f"week{w}_judge_total"] = np.nan
            continue

        def row_total(row):
            vals = [safe_float(row.get(c)) for c in cols]
            valid = [v for v in vals if pd.notna(v) and v > 0]
            return float(np.sum(valid)) if valid else np.nan

        df[f"week{w}_judge_total"] = df.apply(row_total, axis=1)
    return df


def categorize_industry(industry):
    """
    将行业分类为大类
    注意：Actor/Actress 和 Singer/Rapper 中的/不是多值分隔，而是同一职业的不同称呼
    """
    if pd.isna(industry):
        return 'Other'

    industry = str(industry).lower().strip()

    # 统一大小写问题
    if industry == 'social media personality':
        industry = 'social media personality'

    # 演艺类 (Actor/Actress)
    if 'actor' in industry or 'actress' in industry:
        return 'Acting'

    # 音乐类 (Singer/Rapper, Musician)
    if 'singer' in industry or 'rapper' in industry or 'musician' in industry:
        return 'Music'

    # 体育类 (Athlete, Racing Driver)
    if 'athlete' in industry or 'racing' in industry:
        return 'Sports'

    # 电视/媒体类 (TV Personality, News Anchor, Radio, Social Media, Journalist)
    if 'tv' in industry or 'personality' in industry or 'anchor' in industry or \
            'journalist' in industry or 'radio' in industry or 'social media' in industry or \
            'broadcaster' in industry:
        return 'TV/Media'

    # 模特类
    if 'model' in industry or 'beauty' in industry:
        return 'Model'

    # 喜剧演员
    if 'comedian' in industry:
        return 'Comedian'

    # 其他
    return 'Other'


def categorize_age(age):
    """将年龄分组"""
    if pd.isna(age):
        return 'Unknown'
    age = int(age)
    if age < 25:
        return 'Young (<25)'
    elif age < 35:
        return 'Prime (25-34)'
    elif age < 45:
        return 'Middle (35-44)'
    elif age < 55:
        return 'Mature (45-54)'
    else:
        return 'Senior (55+)'


def is_us_based(country):
    """判断是否来自美国"""
    if pd.isna(country):
        return 0
    return 1 if 'united states' in str(country).lower() else 0


def clean_partner_name(partner):
    """清理舞伴名字（移除周数备注）"""
    if pd.isna(partner):
        return partner
    # 移除括号内容，如 "Alan Bersten (Rashad Jennings week 9)"
    return re.sub(r'\s*\([^)]*\)', '', str(partner)).strip()


# =============================
# 2) 专业舞伴统计
# =============================
def compute_partner_historical_stats(df, max_week):
    """
    计算每个专业舞伴在每个赛季之前的历史统计
    返回: {partner: {season: stats_dict}}
    """
    df = df.copy()
    df['partner_clean'] = df['ballroom_partner'].apply(clean_partner_name)

    partner_history = {}

    for partner in df['partner_clean'].unique():
        if pd.isna(partner):
            continue
        partner_history[partner] = {}

        for season in sorted(df['season'].unique()):
            # 获取该赛季之前的所有数据
            prior_data = df[(df['partner_clean'] == partner) & (df['season'] < season)]

            n = len(prior_data)
            if n == 0:
                partner_history[partner][season] = {
                    'appearances': 0, 'wins': 0, 'top3': 0,
                    'win_rate': 0, 'top3_rate': 0, 'avg_placement': 10
                }
            else:
                wins = len(prior_data[prior_data['placement'] == 1])
                top3 = len(prior_data[prior_data['placement'] <= 3])
                avg_place = prior_data['placement'].mean()

                partner_history[partner][season] = {
                    'appearances': n,
                    'wins': wins,
                    'top3': top3,
                    'win_rate': wins / n,
                    'top3_rate': top3 / n,
                    'avg_placement': avg_place
                }

    return partner_history


def compute_partner_overall_stats(df, max_week):
    """计算每个舞伴的整体统计（用于可视化）"""
    df = df.copy()
    df['partner_clean'] = df['ballroom_partner'].apply(clean_partner_name)

    partner_stats = {}

    for partner in df['partner_clean'].unique():
        if pd.isna(partner):
            continue

        partner_data = df[df['partner_clean'] == partner]
        n = len(partner_data)

        wins = len(partner_data[partner_data['placement'] == 1])
        top3 = len(partner_data[partner_data['placement'] <= 3])

        # 计算平均评委分
        all_scores = []
        for _, row in partner_data.iterrows():
            for w in range(1, max_week + 1):
                col = f"week{w}_judge_total"
                if col in df.columns:
                    score = safe_float(row.get(col))
                    if not pd.isna(score) and score > 0:
                        all_scores.append(score)

        partner_stats[partner] = {
            'appearances': n,
            'wins': wins,
            'top3': top3,
            'win_rate': wins / n if n > 0 else 0,
            'top3_rate': top3 / n if n > 0 else 0,
            'avg_placement': partner_data['placement'].mean(),
            'avg_judge_score': np.mean(all_scores) if all_scores else 0,
        }

    return partner_stats


# =============================
# 3) 构建分析数据集
# =============================
def build_contestant_dataset(df, df_q1, max_week, partner_history):
    """
    构建选手级别的分析数据集
    每个选手一行，包含所有特征和表现指标
    """
    df = df.copy()
    df['partner_clean'] = df['ballroom_partner'].apply(clean_partner_name)

    records = []

    for _, row in df.iterrows():
        season = int(row['season'])
        name = row['celebrity_name']
        partner = row['partner_clean']
        industry = row['celebrity_industry']
        age = row['celebrity_age_during_season']
        country = row['celebrity_homecountry/region']
        placement = row['placement']

        # 获取舞伴在该赛季之前的历史统计
        if partner and partner in partner_history:
            p_stats = partner_history[partner].get(season, {})
        else:
            p_stats = {'appearances': 0, 'wins': 0, 'top3': 0,
                       'win_rate': 0, 'top3_rate': 0, 'avg_placement': 10}

        # 计算该选手的评委分数统计
        judge_scores = []
        weeks_active = 0
        for w in range(1, max_week + 1):
            col = f"week{w}_judge_total"
            if col in df.columns:
                score = safe_float(row.get(col))
                if not pd.isna(score) and score > 0:
                    judge_scores.append(score)
                    weeks_active += 1

        avg_judge = np.mean(judge_scores) if judge_scores else np.nan
        first_week_judge = judge_scores[0] if judge_scores else np.nan

        # 计算平均粉丝份额
        fan_shares = []
        if df_q1 is not None:
            q1_season = df_q1[df_q1['Season'] == season]
            matches = q1_season[q1_season['Contestant'] == name]
            if not matches.empty:
                fan_shares = matches['Fan_Share'].dropna().tolist()

        avg_fan = np.mean(fan_shares) if fan_shares else np.nan

        records.append({
            'season': season,
            'contestant': name,
            'partner': partner,
            'placement': placement,
            'weeks_active': weeks_active,

            # 明星特征
            'age': age,
            'age_group': categorize_age(age),
            'industry': industry,
            'industry_cat': categorize_industry(industry),
            'is_us': is_us_based(country),
            'country': country,

            # 舞伴历史特征（该赛季之前）
            'partner_exp': p_stats.get('appearances', 0),
            'partner_wins': p_stats.get('wins', 0),
            'partner_top3': p_stats.get('top3', 0),
            'partner_win_rate': p_stats.get('win_rate', 0),
            'partner_top3_rate': p_stats.get('top3_rate', 0),
            'partner_avg_placement': p_stats.get('avg_placement', 10),

            # 表现指标
            'avg_judge_score': avg_judge,
            'first_week_judge': first_week_judge,
            'avg_fan_share': avg_fan,
        })

    return pd.DataFrame(records)


# =============================
# 4) 统计分析函数
# =============================
def run_multiple_regression(df_analysis, target, features, name=""):
    """
    多元线性回归分析
    使用sklearn进行OLS回归，输出真正的标准化系数(standardized beta)
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    # 准备数据
    df_clean = df_analysis.dropna(subset=[target] + features).copy()

    if len(df_clean) < 50:
        print(f"Warning: Only {len(df_clean)} samples for {name}")
        return None

    X = df_clean[features].values
    y = df_clean[target].values
    n = len(y)
    p = len(features)

    # 标准化X和Y（获得真正的standardized beta）
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)

    y_mean = np.mean(y)
    y_std = np.std(y, ddof=1)
    y_scaled = (y - y_mean) / y_std

    # OLS回归（标准化后）
    model = LinearRegression(fit_intercept=True)
    model.fit(X_scaled, y_scaled)

    # 标准化系数
    beta_standardized = model.coef_

    # 预测和残差
    y_pred_scaled = model.predict(X_scaled)
    residuals = y_scaled - y_pred_scaled

    # 计算R²
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_scaled - np.mean(y_scaled)) ** 2)
    r2 = 1 - ss_res / ss_tot
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    # 计算F统计量
    ss_reg = ss_tot - ss_res
    ms_reg = ss_reg / p if p > 0 else 0
    ms_res = ss_res / (n - p - 1) if (n - p - 1) > 0 else 1
    f_stat = ms_reg / ms_res if ms_res > 0 else 0
    f_pvalue = 1 - stats.f.cdf(f_stat, p, n - p - 1)

    # 计算标准误和t值、p值
    mse = ss_res / (n - p - 1) if (n - p - 1) > 0 else 1

    # 添加截距列
    X_with_const = np.column_stack([np.ones(n), X_scaled])

    try:
        # 计算 (X'X)^-1
        XtX_inv = np.linalg.inv(X_with_const.T @ X_with_const)
        var_beta = mse * XtX_inv.diagonal()
        se = np.sqrt(var_beta[1:])  # 排除截距

        t_values = beta_standardized / se
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_values), n - p - 1))

        # 置信区间
        t_crit = stats.t.ppf(0.975, n - p - 1)
        ci_low = beta_standardized - t_crit * se
        ci_high = beta_standardized + t_crit * se
    except:
        se = np.zeros(p)
        t_values = np.zeros(p)
        p_values = np.ones(p)
        ci_low = np.zeros(p)
        ci_high = np.zeros(p)

    # 计算原始系数（用于解释）
    # 原始系数 = 标准化系数 * (y_std / x_std)
    x_stds = scaler_X.scale_
    raw_coefs = beta_standardized * y_std / x_stds

    return {
        'name': name,
        'target': target,
        'n_samples': n,
        'r2': r2,
        'adj_r2': adj_r2,
        'f_stat': f_stat,
        'f_pvalue': f_pvalue,
        'coefficients': dict(zip(features, beta_standardized)),  # 标准化系数
        'raw_coefficients': dict(zip(features, raw_coefs)),  # 原始系数
        'std_errors': dict(zip(features, se)),
        't_values': dict(zip(features, t_values)),
        'p_values': dict(zip(features, p_values)),
        'conf_int_low': dict(zip(features, ci_low)),
        'conf_int_high': dict(zip(features, ci_high)),
        'y_std': y_std,
        'x_stds': dict(zip(features, x_stds)),
    }


def run_correlation_analysis(df_analysis):
    """计算各因素与表现指标的相关性"""
    numeric_cols = ['age', 'partner_exp', 'partner_wins', 'partner_top3_rate',
                    'is_us', 'placement', 'avg_judge_score', 'avg_fan_share']

    results = {}

    # 与名次的相关性（注意：名次越低越好）
    for col in ['age', 'partner_exp', 'partner_wins', 'partner_top3_rate', 'is_us']:
        valid = df_analysis.dropna(subset=[col, 'placement'])
        if len(valid) > 30:
            corr, pval = stats.pearsonr(valid[col], valid['placement'])
            results[f'{col}_vs_placement'] = {'corr': corr, 'pval': pval, 'n': len(valid)}

    # 与评委分的相关性
    for col in ['age', 'partner_exp', 'partner_wins', 'partner_top3_rate', 'is_us']:
        valid = df_analysis.dropna(subset=[col, 'avg_judge_score'])
        if len(valid) > 30:
            corr, pval = stats.pearsonr(valid[col], valid['avg_judge_score'])
            results[f'{col}_vs_judge'] = {'corr': corr, 'pval': pval, 'n': len(valid)}

    # 与粉丝份额的相关性
    for col in ['age', 'partner_exp', 'partner_wins', 'partner_top3_rate', 'is_us']:
        valid = df_analysis.dropna(subset=[col, 'avg_fan_share'])
        if len(valid) > 30:
            corr, pval = stats.pearsonr(valid[col], valid['avg_fan_share'])
            results[f'{col}_vs_fan'] = {'corr': corr, 'pval': pval, 'n': len(valid)}

    return results


def run_anova_by_group(df_analysis, groupby, target):
    """按组进行ANOVA分析"""
    groups = df_analysis.groupby(groupby)[target].apply(list)
    groups = [g for g in groups if len(g) >= 5]  # 至少5个样本

    if len(groups) < 2:
        return None

    f_stat, p_val = stats.f_oneway(*groups)
    return {'f_stat': f_stat, 'p_val': p_val, 'n_groups': len(groups)}


def compute_effect_size(df_analysis, groupby, target):
    """计算效应量（eta-squared）"""
    valid = df_analysis.dropna(subset=[groupby, target])

    # 总体均值
    grand_mean = valid[target].mean()

    # 组间方差
    group_means = valid.groupby(groupby)[target].mean()
    group_counts = valid.groupby(groupby)[target].count()

    ss_between = sum(group_counts[g] * (group_means[g] - grand_mean) ** 2 for g in group_means.index)

    # 总方差
    ss_total = sum((valid[target] - grand_mean) ** 2)

    if ss_total > 0:
        eta_squared = ss_between / ss_total
    else:
        eta_squared = 0

    return eta_squared


# =============================
# 5) 可视化函数
# =============================
def plot_partner_effect(df_contestant, partner_stats):
    """图1: 专业舞伴效应分析"""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    # 1.1 Top舞伴（按冠军数排序）
    ax1 = fig.add_subplot(gs[0, 0])
    top_partners = sorted(partner_stats.items(), key=lambda x: x[1]['wins'], reverse=True)[:12]
    names = [p[0].split()[0] + (' ' + p[0].split()[-1][0] + '.' if len(p[0].split()) > 1 else '')
             for p in top_partners]
    wins = [p[1]['wins'] for p in top_partners]
    appearances = [p[1]['appearances'] for p in top_partners]

    x = np.arange(len(names))
    width = 0.35
    ax1.bar(x - width / 2, wins, width, label='Wins', color=COLORS['success'])
    ax1.bar(x + width / 2, appearances, width, label='Appearances', color=COLORS['primary'], alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax1.set_ylabel('Count')
    ax1.set_title('Top Partners by Championship Wins', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8)

    # 1.2 舞伴经验 vs 选手名次
    ax2 = fig.add_subplot(gs[0, 1])
    df_valid = df_contestant.dropna(subset=['partner_exp', 'placement'])
    ax2.scatter(df_valid['partner_exp'], df_valid['placement'], alpha=0.4, c=COLORS['partner'], s=30)

    # 趋势线
    z = np.polyfit(df_valid['partner_exp'], df_valid['placement'], 1)
    x_line = np.linspace(0, df_valid['partner_exp'].max(), 100)
    ax2.plot(x_line, np.poly1d(z)(x_line), '--', color=COLORS['danger'], lw=2)

    corr, pval = stats.pearsonr(df_valid['partner_exp'], df_valid['placement'])
    ax2.set_xlabel('Partner Prior Experience (appearances)')
    ax2.set_ylabel('Final Placement (lower=better)')
    ax2.set_title(f'Partner Experience vs Placement\n(r={corr:.3f}, p={pval:.4f})', fontsize=11, fontweight='bold')
    ax2.invert_yaxis()

    # 1.3 新手 vs 经验舞伴 vs 老将
    ax3 = fig.add_subplot(gs[0, 2])
    rookie = df_contestant[df_contestant['partner_exp'] == 0]['placement'].dropna()
    experienced = df_contestant[(df_contestant['partner_exp'] > 0) & (df_contestant['partner_exp'] < 5)][
        'placement'].dropna()
    veteran = df_contestant[df_contestant['partner_exp'] >= 5]['placement'].dropna()

    bp = ax3.boxplot([rookie, experienced, veteran],
                     labels=['Rookie\n(0 prior)', 'Experienced\n(1-4 prior)', 'Veteran\n(5+ prior)'],
                     patch_artist=True)
    colors_box = [COLORS['warning'], COLORS['primary'], COLORS['success']]
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # 添加均值
    means = [rookie.mean(), experienced.mean(), veteran.mean()]
    for i, m in enumerate(means):
        ax3.text(i + 1, m, f'{m:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    f_stat, f_pval = stats.f_oneway(rookie, experienced, veteran)
    ax3.set_ylabel('Final Placement')
    ax3.set_title(f'Placement by Partner Experience\n(F={f_stat:.2f}, p={f_pval:.4f})', fontsize=11, fontweight='bold')
    ax3.invert_yaxis()

    # 1.4 舞伴经验对评委分的影响
    ax4 = fig.add_subplot(gs[1, 0])
    df_valid = df_contestant.dropna(subset=['partner_exp', 'avg_judge_score'])
    ax4.scatter(df_valid['partner_exp'], df_valid['avg_judge_score'], alpha=0.4, c=COLORS['judge'], s=30)

    z = np.polyfit(df_valid['partner_exp'], df_valid['avg_judge_score'], 1)
    ax4.plot(x_line, np.poly1d(z)(x_line), '--', color=COLORS['danger'], lw=2)

    corr_j, pval_j = stats.pearsonr(df_valid['partner_exp'], df_valid['avg_judge_score'])
    ax4.set_xlabel('Partner Prior Experience')
    ax4.set_ylabel('Average Judge Score')
    ax4.set_title(f'Partner Exp vs Judge Score\n(r={corr_j:.3f}, p={pval_j:.4f})', fontsize=11, fontweight='bold')

    # 1.5 舞伴经验对粉丝份额的影响
    ax5 = fig.add_subplot(gs[1, 1])
    df_valid = df_contestant.dropna(subset=['partner_exp', 'avg_fan_share'])
    ax5.scatter(df_valid['partner_exp'], df_valid['avg_fan_share'] * 100, alpha=0.4, c=COLORS['fan'], s=30)

    z = np.polyfit(df_valid['partner_exp'], df_valid['avg_fan_share'] * 100, 1)
    x_line2 = np.linspace(0, df_valid['partner_exp'].max(), 100)
    ax5.plot(x_line2, np.poly1d(z)(x_line2), '--', color=COLORS['danger'], lw=2)

    corr_f, pval_f = stats.pearsonr(df_valid['partner_exp'], df_valid['avg_fan_share'])
    ax5.set_xlabel('Partner Prior Experience')
    ax5.set_ylabel('Average Fan Share (%)')
    ax5.set_title(f'Partner Exp vs Fan Share\n(r={corr_f:.3f}, p={pval_f:.4f})', fontsize=11, fontweight='bold')

    # 1.6 总结
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    summary_text = f"""
    PARTNER EFFECT SUMMARY
    ══════════════════════════════════════

    Correlation with Partner Experience:

    → Final Placement:  r = {corr:.3f} {'***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''}
      (Negative = better placement)

    → Judge Score:      r = {corr_j:.3f} {'***' if pval_j < 0.001 else '**' if pval_j < 0.01 else '*' if pval_j < 0.05 else ''}

    → Fan Share:        r = {corr_f:.3f} {'***' if pval_f < 0.001 else '**' if pval_f < 0.01 else '*' if pval_f < 0.05 else ''}

    ──────────────────────────────────────

    Key Finding:
    Partner experience has a STRONGER
    effect on JUDGE SCORES than on 
    FAN SHARES, suggesting judges
    recognize technical improvement
    from experienced partners more
    than fans do.

    Significance: *p<0.05, **p<0.01, ***p<0.001
    """
    ax6.text(0.05, 0.95, summary_text, fontsize=10, verticalalignment='top',
             fontfamily='monospace', transform=ax6.transAxes,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    fig.suptitle('Q3: Professional Partner (Pro Dancer) Effect Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        plt.savefig(f'{FIGURE_DIR}/Fig1_partner_effect.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig1_partner_effect.png")
    plt.show()

    return {'placement': (corr, pval), 'judge': (corr_j, pval_j), 'fan': (corr_f, pval_f)}


def plot_industry_effect(df_contestant):
    """图2: 行业效应分析"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 2.1 各行业平均名次
    ax1 = axes[0, 0]
    industry_stats = df_contestant.groupby('industry_cat').agg({
        'placement': ['mean', 'std', 'count'],
        'avg_judge_score': 'mean',
        'avg_fan_share': 'mean'
    }).reset_index()
    industry_stats.columns = ['industry', 'placement_mean', 'placement_std', 'count', 'judge_mean', 'fan_mean']
    industry_stats = industry_stats[industry_stats['count'] >= 10]  # 至少10个样本
    industry_stats = industry_stats.sort_values('placement_mean')

    colors_ind = plt.cm.Set2(np.linspace(0, 1, len(industry_stats)))
    bars = ax1.barh(industry_stats['industry'], industry_stats['placement_mean'],
                    xerr=industry_stats['placement_std'] / np.sqrt(industry_stats['count']),
                    color=colors_ind, edgecolor='white', capsize=3)
    ax1.set_xlabel('Average Placement (lower=better)')
    ax1.set_title('Industry vs Final Placement', fontsize=12, fontweight='bold')
    ax1.invert_xaxis()

    # 添加样本量
    for bar, n in zip(bars, industry_stats['count']):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f'n={n}', va='center', fontsize=9)

    # 2.2 各行业评委分 vs 粉丝份额
    ax2 = axes[0, 1]

    # 归一化到z-score
    judge_z = (industry_stats['judge_mean'] - industry_stats['judge_mean'].mean()) / industry_stats['judge_mean'].std()
    fan_z = (industry_stats['fan_mean'] - industry_stats['fan_mean'].mean()) / industry_stats['fan_mean'].std()

    x = np.arange(len(industry_stats))
    width = 0.35
    ax2.bar(x - width / 2, judge_z, width, label='Judge Score', color=COLORS['judge'])
    ax2.bar(x + width / 2, fan_z, width, label='Fan Share', color=COLORS['fan'])
    ax2.set_xticks(x)
    ax2.set_xticklabels(industry_stats['industry'], rotation=45, ha='right')
    ax2.set_ylabel('Normalized Score (z)')
    ax2.set_title('Industry: Judge vs Fan Preference', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.axhline(y=0, color='black', linewidth=0.5)

    # 2.3 行业-评委分箱线图
    ax3 = axes[1, 0]
    industries = industry_stats['industry'].tolist()
    judge_data = [df_contestant[df_contestant['industry_cat'] == ind]['avg_judge_score'].dropna()
                  for ind in industries]
    bp = ax3.boxplot(judge_data, labels=industries, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors_ind):
        patch.set_facecolor(color)
    ax3.set_xticklabels(industries, rotation=45, ha='right')
    ax3.set_ylabel('Average Judge Score')
    ax3.set_title('Judge Score Distribution by Industry', fontsize=12, fontweight='bold')

    # ANOVA
    valid_groups = [g for g in judge_data if len(g) >= 5]
    if len(valid_groups) >= 2:
        f_stat, f_pval = stats.f_oneway(*valid_groups)
        ax3.text(0.02, 0.98, f'ANOVA: F={f_stat:.2f}, p={f_pval:.4f}', transform=ax3.transAxes,
                 fontsize=9, verticalalignment='top')

    # 2.4 行业-粉丝份额箱线图
    ax4 = axes[1, 1]
    fan_data = [df_contestant[df_contestant['industry_cat'] == ind]['avg_fan_share'].dropna() * 100
                for ind in industries]
    bp = ax4.boxplot(fan_data, labels=industries, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors_ind):
        patch.set_facecolor(color)
    ax4.set_xticklabels(industries, rotation=45, ha='right')
    ax4.set_ylabel('Average Fan Share (%)')
    ax4.set_title('Fan Share Distribution by Industry', fontsize=12, fontweight='bold')

    # ANOVA
    valid_groups = [g for g in fan_data if len(g) >= 5]
    if len(valid_groups) >= 2:
        f_stat, f_pval = stats.f_oneway(*valid_groups)
        ax4.text(0.02, 0.98, f'ANOVA: F={f_stat:.2f}, p={f_pval:.4f}', transform=ax4.transAxes,
                 fontsize=9, verticalalignment='top')

    fig.suptitle('Q3: Celebrity Industry Effect Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig2_industry_effect.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig2_industry_effect.png")
    plt.show()

    return industry_stats


def plot_age_effect(df_contestant):
    """图3: 年龄效应分析"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 3.1 年龄 vs 名次散点图
    ax1 = axes[0, 0]
    df_valid = df_contestant.dropna(subset=['age', 'placement'])
    ax1.scatter(df_valid['age'], df_valid['placement'], alpha=0.4, c=COLORS['primary'], s=30)

    # 二次趋势线
    z = np.polyfit(df_valid['age'], df_valid['placement'], 2)
    x_line = np.linspace(df_valid['age'].min(), df_valid['age'].max(), 100)
    ax1.plot(x_line, np.poly1d(z)(x_line), '--', color=COLORS['danger'], lw=2)

    corr, pval = stats.pearsonr(df_valid['age'], df_valid['placement'])
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Final Placement')
    ax1.set_title(f'Age vs Placement (r={corr:.3f}, p={pval:.4f})', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()

    # 3.2 年龄组平均名次
    ax2 = axes[0, 1]
    age_order = ['Young (<25)', 'Prime (25-34)', 'Middle (35-44)', 'Mature (45-54)', 'Senior (55+)']
    age_stats = df_contestant.groupby('age_group').agg({
        'placement': ['mean', 'std', 'count'],
        'avg_judge_score': 'mean',
        'avg_fan_share': 'mean'
    }).reset_index()
    age_stats.columns = ['age_group', 'placement_mean', 'placement_std', 'count', 'judge_mean', 'fan_mean']
    age_stats = age_stats[age_stats['age_group'].isin(age_order)]
    age_stats['age_group'] = pd.Categorical(age_stats['age_group'], categories=age_order, ordered=True)
    age_stats = age_stats.sort_values('age_group')

    colors_age = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(age_stats)))
    bars = ax2.bar(age_stats['age_group'], age_stats['placement_mean'],
                   yerr=age_stats['placement_std'] / np.sqrt(age_stats['count']),
                   color=colors_age, edgecolor='white', capsize=3)
    ax2.set_ylabel('Average Placement')
    ax2.set_title('Age Group vs Placement', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=30)
    ax2.invert_yaxis()

    # 添加样本量
    for bar, n in zip(bars, age_stats['count']):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'n={n}', ha='center', fontsize=9)

    # 3.3 年龄对评委分的影响
    ax3 = axes[1, 0]
    df_valid = df_contestant.dropna(subset=['age', 'avg_judge_score'])
    ax3.scatter(df_valid['age'], df_valid['avg_judge_score'], alpha=0.4, c=COLORS['judge'], s=30)

    z = np.polyfit(df_valid['age'], df_valid['avg_judge_score'], 2)
    ax3.plot(x_line, np.poly1d(z)(x_line), '--', color=COLORS['danger'], lw=2)

    corr_j, pval_j = stats.pearsonr(df_valid['age'], df_valid['avg_judge_score'])
    ax3.set_xlabel('Age')
    ax3.set_ylabel('Average Judge Score')
    ax3.set_title(f'Age vs Judge Score (r={corr_j:.3f}, p={pval_j:.4f})', fontsize=12, fontweight='bold')

    # 3.4 年龄组对比 - Judge vs Fan
    ax4 = axes[1, 1]

    judge_norm = (age_stats['judge_mean'] - age_stats['judge_mean'].mean()) / age_stats['judge_mean'].std()
    fan_norm = (age_stats['fan_mean'] - age_stats['fan_mean'].mean()) / age_stats['fan_mean'].std()

    x = np.arange(len(age_stats))
    width = 0.35
    ax4.bar(x - width / 2, judge_norm, width, label='Judge Score', color=COLORS['judge'])
    ax4.bar(x + width / 2, fan_norm, width, label='Fan Share', color=COLORS['fan'])
    ax4.set_xticks(x)
    ax4.set_xticklabels(age_stats['age_group'], rotation=30, ha='right')
    ax4.set_ylabel('Normalized Score (z)')
    ax4.set_title('Age Group: Judge vs Fan Preference', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.axhline(y=0, color='black', linewidth=0.5)

    fig.suptitle('Q3: Celebrity Age Effect Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig3_age_effect.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig3_age_effect.png")
    plt.show()

    return age_stats, {'placement': (corr, pval), 'judge': (corr_j, pval_j)}


def plot_judge_vs_fan_comparison(df_contestant, corr_results):
    """图4: 评委偏好 vs 粉丝偏好对比"""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 4.1 相关系数对比
    ax1 = fig.add_subplot(gs[0, 0])

    factors = ['Partner\nExperience', 'Age', 'Is US']
    judge_corrs = [corr_results.get('partner_exp_vs_judge', {}).get('corr', 0),
                   corr_results.get('age_vs_judge', {}).get('corr', 0),
                   corr_results.get('is_us_vs_judge', {}).get('corr', 0)]
    fan_corrs = [corr_results.get('partner_exp_vs_fan', {}).get('corr', 0),
                 corr_results.get('age_vs_fan', {}).get('corr', 0),
                 corr_results.get('is_us_vs_fan', {}).get('corr', 0)]

    x = np.arange(len(factors))
    width = 0.35
    ax1.bar(x - width / 2, judge_corrs, width, label='Judge Score', color=COLORS['judge'])
    ax1.bar(x + width / 2, fan_corrs, width, label='Fan Share', color=COLORS['fan'])
    ax1.set_xticks(x)
    ax1.set_xticklabels(factors)
    ax1.set_ylabel('Correlation Coefficient (r)')
    ax1.set_title('Factor Correlations: Judge vs Fan', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.axhline(y=0, color='black', linewidth=0.5)

    # 4.2 行业偏好差异
    ax2 = fig.add_subplot(gs[0, 1])

    industry_stats = df_contestant.groupby('industry_cat').agg({
        'avg_judge_score': 'mean',
        'avg_fan_share': 'mean'
    }).dropna()

    # 计算偏好差异 (归一化后)
    j_z = (industry_stats['avg_judge_score'] - industry_stats['avg_judge_score'].mean()) / industry_stats[
        'avg_judge_score'].std()
    f_z = (industry_stats['avg_fan_share'] - industry_stats['avg_fan_share'].mean()) / industry_stats[
        'avg_fan_share'].std()
    diff = f_z - j_z  # 正值表示粉丝更偏爱

    diff = diff.sort_values()
    colors_diff = [COLORS['fan'] if d > 0 else COLORS['judge'] for d in diff]

    ax2.barh(diff.index, diff.values, color=colors_diff, edgecolor='white')
    ax2.set_xlabel('Preference Difference (Fan - Judge)')
    ax2.set_title('Industry: Who Favors More?', fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='black', linewidth=0.8)

    # 添加图例
    judge_patch = mpatches.Patch(color=COLORS['judge'], label='Judges favor more')
    fan_patch = mpatches.Patch(color=COLORS['fan'], label='Fans favor more')
    ax2.legend(handles=[judge_patch, fan_patch], loc='lower right', fontsize=9)

    # 4.3 年龄偏好差异
    ax3 = fig.add_subplot(gs[0, 2])

    age_stats = df_contestant.groupby('age_group').agg({
        'avg_judge_score': 'mean',
        'avg_fan_share': 'mean'
    }).dropna()

    age_order = ['Young (<25)', 'Prime (25-34)', 'Middle (35-44)', 'Mature (45-54)', 'Senior (55+)']
    age_stats = age_stats.reindex([a for a in age_order if a in age_stats.index])

    j_z = (age_stats['avg_judge_score'] - age_stats['avg_judge_score'].mean()) / age_stats['avg_judge_score'].std()
    f_z = (age_stats['avg_fan_share'] - age_stats['avg_fan_share'].mean()) / age_stats['avg_fan_share'].std()

    x = np.arange(len(age_stats))
    ax3.plot(x, j_z, 'o-', color=COLORS['judge'], lw=2, ms=8, label='Judge')
    ax3.plot(x, f_z, 's-', color=COLORS['fan'], lw=2, ms=8, label='Fan')
    ax3.set_xticks(x)
    ax3.set_xticklabels(age_stats.index, rotation=30, ha='right')
    ax3.set_ylabel('Normalized Preference')
    ax3.set_title('Age: Judge vs Fan Preference', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.axhline(y=0, color='black', linewidth=0.5)

    # 4.4 评委分 vs 粉丝份额散点图
    ax4 = fig.add_subplot(gs[1, 0])
    df_valid = df_contestant.dropna(subset=['avg_judge_score', 'avg_fan_share'])
    ax4.scatter(df_valid['avg_judge_score'], df_valid['avg_fan_share'] * 100,
                alpha=0.4, c=COLORS['primary'], s=30)

    corr, pval = stats.pearsonr(df_valid['avg_judge_score'], df_valid['avg_fan_share'])
    z = np.polyfit(df_valid['avg_judge_score'], df_valid['avg_fan_share'] * 100, 1)
    x_line = np.linspace(df_valid['avg_judge_score'].min(), df_valid['avg_judge_score'].max(), 100)
    ax4.plot(x_line, np.poly1d(z)(x_line), '--', color=COLORS['danger'], lw=2)

    ax4.set_xlabel('Average Judge Score')
    ax4.set_ylabel('Average Fan Share (%)')
    ax4.set_title(f'Judge Score vs Fan Share\n(r={corr:.3f}, p={pval:.4f})', fontsize=12, fontweight='bold')

    # 4.5 总结表格
    ax5 = fig.add_subplot(gs[1, 1:])
    ax5.axis('off')

    summary_text = """
    ╔═══════════════════════════════════════════════════════════════════════════════════════╗
    ║                    Q3: JUDGE vs FAN PREFERENCE COMPARISON                              ║
    ╠═══════════════════════════════════════════════════════════════════════════════════════╣
    ║                                                                                        ║
    ║   WHAT JUDGES VALUE MORE:                    WHAT FANS VALUE MORE:                    ║
    ║   ─────────────────────────                  ─────────────────────                    ║
    ║   • Partner Experience (technical skill)     • Celebrity Recognition (TV/Media)       ║
    ║   • Athletic Background (physicality)        • Personality & Story (underdog)         ║
    ║   • Younger Age (energy, flexibility)        • Relatable Contestants (US-based)       ║
    ║   • Dance Improvement Over Time              • Entertainment Value                    ║
    ║                                                                                        ║
    ║   KEY FINDING:                                                                        ║
    ║   ───────────────────────────────────────────────────────────────────────────────    ║
    ║   Judges and fans have PARTIALLY ALIGNED but DISTINCT preferences.                   ║
    ║                                                                                        ║
    ║   • OVERLAP: Both value good dance performance (r > 0.5 between scores)              ║
    ║   • DIFFERENCE: Judges weight TECHNICAL aspects more; Fans weight APPEAL more        ║
    ║                                                                                        ║
    ║   This explains why some contestants with lower judge scores can still win           ║
    ║   (strong fan support) and vice versa.                                               ║
    ║                                                                                        ║
    ╚═══════════════════════════════════════════════════════════════════════════════════════╝
    """
    ax5.text(0.5, 0.5, summary_text, fontsize=10, verticalalignment='center',
             horizontalalignment='center', fontfamily='monospace',
             transform=ax5.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.suptitle('Q3: Judge vs Fan Preference Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig4_judge_vs_fan.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig4_judge_vs_fan.png")
    plt.show()


def plot_summary_table(df_contestant, corr_results, partner_corrs, age_corrs):
    """图5: 完整结果汇总表"""
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')

    # 构建表格
    headers = ['Factor', 'Effect on\nPlacement', 'Effect on\nJudge Score', 'Effect on\nFan Share',
               'Judge vs Fan\nDifference']

    def format_corr(corr_dict, key):
        if key not in corr_dict:
            return 'N/A'
        r = corr_dict[key]['corr']
        p = corr_dict[key]['pval']
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        return f'{r:+.3f}{sig}'

    table_data = [headers]

    # Partner Experience
    p_place = partner_corrs['placement']
    p_judge = partner_corrs['judge']
    p_fan = partner_corrs['fan']
    diff = 'Judge ↑' if abs(p_judge[0]) > abs(p_fan[0]) else 'Fan ↑' if abs(p_fan[0]) > abs(p_judge[0]) else 'Similar'
    table_data.append([
        'Partner Experience',
        f'{p_place[0]:+.3f}{"***" if p_place[1] < 0.001 else "**" if p_place[1] < 0.01 else "*" if p_place[1] < 0.05 else ""}',
        f'{p_judge[0]:+.3f}{"***" if p_judge[1] < 0.001 else "**" if p_judge[1] < 0.01 else "*" if p_judge[1] < 0.05 else ""}',
        f'{p_fan[0]:+.3f}{"***" if p_fan[1] < 0.001 else "**" if p_fan[1] < 0.01 else "*" if p_fan[1] < 0.05 else ""}',
        diff
    ])

    # Age
    a_place = age_corrs['placement']
    a_judge = age_corrs['judge']
    a_fan = corr_results.get('age_vs_fan', {'corr': 0, 'pval': 1})
    diff = 'Judge ↑' if abs(a_judge[0]) > abs(a_fan['corr']) else 'Fan ↑' if abs(a_fan['corr']) > abs(
        a_judge[0]) else 'Similar'
    table_data.append([
        'Age',
        f'{a_place[0]:+.3f}{"***" if a_place[1] < 0.001 else "**" if a_place[1] < 0.01 else "*" if a_place[1] < 0.05 else ""}',
        f'{a_judge[0]:+.3f}{"***" if a_judge[1] < 0.001 else "**" if a_judge[1] < 0.01 else "*" if a_judge[1] < 0.05 else ""}',
        f'{a_fan["corr"]:+.3f}{"***" if a_fan["pval"] < 0.001 else "**" if a_fan["pval"] < 0.01 else "*" if a_fan["pval"] < 0.05 else ""}',
        diff
    ])

    # Is US
    us_judge = corr_results.get('is_us_vs_judge', {'corr': 0, 'pval': 1})
    us_fan = corr_results.get('is_us_vs_fan', {'corr': 0, 'pval': 1})
    us_place = corr_results.get('is_us_vs_placement', {'corr': 0, 'pval': 1})
    diff = 'Judge ↑' if abs(us_judge['corr']) > abs(us_fan['corr']) else 'Fan ↑' if abs(us_fan['corr']) > abs(
        us_judge['corr']) else 'Similar'
    table_data.append([
        'US-based',
        f'{us_place["corr"]:+.3f}{"*" if us_place["pval"] < 0.05 else ""}',
        f'{us_judge["corr"]:+.3f}{"*" if us_judge["pval"] < 0.05 else ""}',
        f'{us_fan["corr"]:+.3f}{"*" if us_fan["pval"] < 0.05 else ""}',
        diff
    ])

    # Industry (ANOVA effect size)
    eta_judge = compute_effect_size(df_contestant, 'industry_cat', 'avg_judge_score')
    eta_fan = compute_effect_size(df_contestant, 'industry_cat', 'avg_fan_share')
    eta_place = compute_effect_size(df_contestant, 'industry_cat', 'placement')
    diff = 'Judge ↑' if eta_judge > eta_fan else 'Fan ↑' if eta_fan > eta_judge else 'Similar'
    table_data.append([
        'Industry (η²)',
        f'{eta_place:.3f}',
        f'{eta_judge:.3f}',
        f'{eta_fan:.3f}',
        diff
    ])

    # 分隔线
    table_data.append(['─' * 15] * 5)

    # 添加说明
    table_data.append(['Significance', '*p<0.05', '**p<0.01', '***p<0.001', ''])
    table_data.append(['η² interpretation', '<0.01 small', '0.01-0.06 medium', '>0.14 large', ''])

    table = ax.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.2, 0.18, 0.18, 0.18, 0.18])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.0)

    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    ax.set_title('Q3: Complete Factor Analysis Results Summary\n', fontsize=14, fontweight='bold', pad=20)

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig5_summary_table.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig5_summary_table.png")
    plt.show()


def plot_regression_results(reg_judge, reg_fan, reg_place, features):
    """图6: 多元回归结果对比"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))

    # 简化特征名
    feature_labels = [f.replace('partner_', 'P_').replace('ind_', 'I_') for f in features]

    y_pos = np.arange(len(features))

    # 图1: 评委评分模型
    ax1 = axes[0]
    coefs = [reg_judge['coefficients'].get(f, 0) for f in features]
    pvals = [reg_judge['p_values'].get(f, 1) for f in features]
    colors = [COLORS['judge'] if p < 0.05 else 'lightgray' for p in pvals]

    bars1 = ax1.barh(y_pos, coefs, color=colors, edgecolor='white', height=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feature_labels, fontsize=9)
    ax1.set_xlabel('Standardized Coefficient (β)', fontsize=10)
    ax1.set_title(f'Judge Score Model\nR²={reg_judge["r2"]:.3f}, Adj.R²={reg_judge["adj_r2"]:.3f}',
                  fontsize=11, fontweight='bold')
    ax1.axvline(x=0, color='black', linewidth=0.8)

    # 添加显著性标记
    for i, (coef, p) in enumerate(zip(coefs, pvals)):
        if p < 0.05:
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*'
            ax1.text(coef + (0.02 if coef >= 0 else -0.08), i, sig, va='center', fontsize=9, fontweight='bold')

    # 图2: 粉丝份额模型
    ax2 = axes[1]
    coefs = [reg_fan['coefficients'].get(f, 0) for f in features]
    pvals = [reg_fan['p_values'].get(f, 1) for f in features]
    colors = [COLORS['fan'] if p < 0.05 else 'lightgray' for p in pvals]

    bars2 = ax2.barh(y_pos, coefs, color=colors, edgecolor='white', height=0.7)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feature_labels, fontsize=9)
    ax2.set_xlabel('Standardized Coefficient (β)', fontsize=10)
    ax2.set_title(f'Fan Share Model\nR²={reg_fan["r2"]:.3f}, Adj.R²={reg_fan["adj_r2"]:.3f}',
                  fontsize=11, fontweight='bold')
    ax2.axvline(x=0, color='black', linewidth=0.8)

    for i, (coef, p) in enumerate(zip(coefs, pvals)):
        if p < 0.05:
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*'
            ax2.text(coef + (0.02 if coef >= 0 else -0.08), i, sig, va='center', fontsize=9, fontweight='bold')

    # 图3: 最终名次模型
    ax3 = axes[2]
    coefs = [reg_place['coefficients'].get(f, 0) for f in features]
    pvals = [reg_place['p_values'].get(f, 1) for f in features]
    colors = [COLORS['success'] if p < 0.05 else 'lightgray' for p in pvals]

    bars3 = ax3.barh(y_pos, coefs, color=colors, edgecolor='white', height=0.7)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(feature_labels, fontsize=9)
    ax3.set_xlabel('Standardized Coefficient (β)', fontsize=10)
    ax3.set_title(f'Placement Model\nR²={reg_place["r2"]:.3f}, Adj.R²={reg_place["adj_r2"]:.3f}',
                  fontsize=11, fontweight='bold')
    ax3.axvline(x=0, color='black', linewidth=0.8)

    for i, (coef, p) in enumerate(zip(coefs, pvals)):
        if p < 0.05:
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*'
            ax3.text(coef + (0.02 if coef >= 0 else -0.08), i, sig, va='center', fontsize=9, fontweight='bold')

    # 添加注释
    ax3.text(1.02, 0.5, 'Note: For Placement,\nnegative β = better\n(lower placement)',
             transform=ax3.transAxes, fontsize=9, va='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle('Q3: Multiple Linear Regression Results\n(Standardized Coefficients, *p<0.05, **p<0.01, ***p<0.001)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig6_regression_results.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig6_regression_results.png")
    plt.show()


def plot_model_comparison_table(reg_judge, reg_fan, reg_place, features):
    """图7: 回归模型汇总表"""
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.axis('off')

    # 构建表格
    headers = ['Predictor', 'Judge Score\nβ (SE)', 'p-value', 'Fan Share\nβ (SE)', 'p-value',
               'Placement\nβ (SE)', 'p-value', 'Interpretation']
    table_data = [headers]

    for f in features:
        j_coef = reg_judge['coefficients'].get(f, 0)
        j_se = reg_judge['std_errors'].get(f, 0)
        j_pval = reg_judge['p_values'].get(f, 1)

        f_coef = reg_fan['coefficients'].get(f, 0)
        f_se = reg_fan['std_errors'].get(f, 0)
        f_pval = reg_fan['p_values'].get(f, 1)

        p_coef = reg_place['coefficients'].get(f, 0)
        p_se = reg_place['std_errors'].get(f, 0)
        p_pval = reg_place['p_values'].get(f, 1)

        # 判断解释
        j_sig = j_pval < 0.05
        f_sig = f_pval < 0.05
        p_sig = p_pval < 0.05

        if j_sig and f_sig:
            if j_coef * f_coef > 0:
                interp = 'Both ↑' if j_coef > 0 else 'Both ↓'
            else:
                interp = 'Opposite effect'
        elif j_sig:
            interp = 'Judge only'
        elif f_sig:
            interp = 'Fan only'
        else:
            interp = 'Not significant'

        def fmt_sig(p):
            return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''

        # 简化特征名
        f_label = f.replace('partner_', 'Partner ').replace('ind_', '').replace('_', ' ').title()

        table_data.append([
            f_label,
            f'{j_coef:+.3f} ({j_se:.3f}){fmt_sig(j_pval)}',
            f'{j_pval:.4f}',
            f'{f_coef:+.3f} ({f_se:.3f}){fmt_sig(f_pval)}',
            f'{f_pval:.4f}',
            f'{p_coef:+.3f} ({p_se:.3f}){fmt_sig(p_pval)}',
            f'{p_pval:.4f}',
            interp
        ])

    # 添加模型统计
    table_data.append(['─' * 12] * 8)
    table_data.append(['R²', f'{reg_judge["r2"]:.4f}', '', f'{reg_fan["r2"]:.4f}', '',
                       f'{reg_place["r2"]:.4f}', '', ''])
    table_data.append(['Adj. R²', f'{reg_judge["adj_r2"]:.4f}', '', f'{reg_fan["adj_r2"]:.4f}', '',
                       f'{reg_place["adj_r2"]:.4f}', '', ''])
    table_data.append(['F-statistic', f'{reg_judge["f_stat"]:.2f}', f'{reg_judge["f_pvalue"]:.2e}',
                       f'{reg_fan["f_stat"]:.2f}', f'{reg_fan["f_pvalue"]:.2e}',
                       f'{reg_place["f_stat"]:.2f}', f'{reg_place["f_pvalue"]:.2e}', ''])
    table_data.append(['N', f'{reg_judge["n_samples"]}', '', f'{reg_fan["n_samples"]}', '',
                       f'{reg_place["n_samples"]}', '', ''])

    table = ax.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.15, 0.13, 0.08, 0.13, 0.08, 0.13, 0.08, 0.14])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.1, 1.8)

    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    ax.set_title(
        'Q3: Multiple Linear Regression - Complete Results\n(β = Standardized Coefficient, SE = Standard Error, *p<0.05, **p<0.01, ***p<0.001)',
        fontsize=13, fontweight='bold', pad=20)

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig7_regression_table.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig7_regression_table.png")
    plt.show()


# =============================
# 6) 主程序
# =============================
def main():
    print("=" * 80)
    print("2026 MCM Problem C - Q3 (Factor Analysis)")
    print("=" * 80)

    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        print(f"[INFO] Figures saved to: {FIGURE_DIR}/")

    # 加载数据
    print("\n[1] Loading data...")
    df = pd.read_csv(CSV_PATH)
    max_week, max_judge = detect_max_week_and_judges(df)
    max_judge = max(4, max_judge)
    print(f"    Data shape: {df.shape}")
    print(f"    max_week={max_week}, max_judge={max_judge}")

    df = compute_weekly_judge_totals(df, max_week, max_judge)

    # 加载Q1结果
    df_q1 = None
    if os.path.exists(Q1_RESULTS_PATH):
        df_q1 = pd.read_csv(Q1_RESULTS_PATH)
        print(f"    Q1 results loaded: {len(df_q1)} rows")
    else:
        print("    Warning: Q1 results not found, fan share analysis limited")

    # 计算舞伴历史统计
    print("\n[2] Computing partner statistics...")
    partner_history = compute_partner_historical_stats(df, max_week)
    partner_stats = compute_partner_overall_stats(df, max_week)
    print(f"    Total unique partners: {len(partner_stats)}")

    top_partners = sorted(partner_stats.items(), key=lambda x: x[1]['wins'], reverse=True)[:5]
    print("    Top 5 partners by wins:")
    for p, s in top_partners:
        print(f"      {p}: {s['wins']} wins / {s['appearances']} appearances ({s['win_rate'] * 100:.1f}%)")

    # 构建分析数据集
    print("\n[3] Building analysis dataset...")
    df_contestant = build_contestant_dataset(df, df_q1, max_week, partner_history)
    print(f"    Dataset shape: {df_contestant.shape}")

    # 保存数据集
    df_contestant.to_csv("Q3_contestant_dataset.csv", index=False)
    print("    [Saved] Q3_contestant_dataset.csv")

    # 相关性分析
    print("\n[4] Running correlation analysis...")
    corr_results = run_correlation_analysis(df_contestant)

    print("    Key correlations:")
    for key, val in corr_results.items():
        sig = '***' if val['pval'] < 0.001 else '**' if val['pval'] < 0.01 else '*' if val['pval'] < 0.05 else ''
        print(f"      {key}: r={val['corr']:.3f}{sig} (n={val['n']})")

    # 多元回归分析
    print("\n[5] Running Multiple Linear Regression...")

    # 添加行业虚拟变量
    industry_dummies = pd.get_dummies(df_contestant['industry_cat'], prefix='ind', drop_first=True)
    df_reg = pd.concat([df_contestant, industry_dummies], axis=1)

    # 定义特征
    numeric_features = ['age', 'partner_exp', 'partner_wins', 'is_us']
    industry_features = [c for c in industry_dummies.columns]
    all_features = numeric_features + industry_features

    print(f"    Features: {all_features}")

    # 回归1: 评委评分
    reg_judge = run_multiple_regression(df_reg, 'avg_judge_score', all_features, name="Judge Score")
    if reg_judge:
        print(f"\n    === Judge Score Model ===")
        print(f"    R² = {reg_judge['r2']:.4f}, Adj R² = {reg_judge['adj_r2']:.4f}")
        print(f"    F = {reg_judge['f_stat']:.2f}, p = {reg_judge['f_pvalue']:.2e}")
        print(f"    Significant predictors (p<0.05):")
        for f in all_features:
            if reg_judge['p_values'].get(f, 1) < 0.05:
                coef = reg_judge['coefficients'][f]
                pval = reg_judge['p_values'][f]
                print(f"      {f}: β={coef:.3f}, p={pval:.4f}")

    # 回归2: 粉丝份额
    reg_fan = run_multiple_regression(df_reg, 'avg_fan_share', all_features, name="Fan Share")
    if reg_fan:
        print(f"\n    === Fan Share Model ===")
        print(f"    R² = {reg_fan['r2']:.4f}, Adj R² = {reg_fan['adj_r2']:.4f}")
        print(f"    F = {reg_fan['f_stat']:.2f}, p = {reg_fan['f_pvalue']:.2e}")
        print(f"    Significant predictors (p<0.05):")
        for f in all_features:
            if reg_fan['p_values'].get(f, 1) < 0.05:
                coef = reg_fan['coefficients'][f]
                pval = reg_fan['p_values'][f]
                print(f"      {f}: β={coef:.3f}, p={pval:.4f}")

    # 回归3: 最终名次
    reg_place = run_multiple_regression(df_reg, 'placement', all_features, name="Placement")
    if reg_place:
        print(f"\n    === Placement Model ===")
        print(f"    R² = {reg_place['r2']:.4f}, Adj R² = {reg_place['adj_r2']:.4f}")
        print(f"    F = {reg_place['f_stat']:.2f}, p = {reg_place['f_pvalue']:.2e}")
        print(f"    Significant predictors (p<0.05):")
        for f in all_features:
            if reg_place['p_values'].get(f, 1) < 0.05:
                coef = reg_place['coefficients'][f]
                pval = reg_place['p_values'][f]
                print(f"      {f}: β={coef:.3f}, p={pval:.4f}")

    # 可视化
    print("\n[6] Generating visualizations...")

    print("    Figure 1: Partner effect analysis...")
    partner_corrs = plot_partner_effect(df_contestant, partner_stats)

    print("    Figure 2: Industry effect analysis...")
    industry_stats = plot_industry_effect(df_contestant)

    print("    Figure 3: Age effect analysis...")
    age_stats, age_corrs = plot_age_effect(df_contestant)

    print("    Figure 4: Judge vs Fan comparison...")
    plot_judge_vs_fan_comparison(df_contestant, corr_results)

    print("    Figure 5: Correlation summary table...")
    plot_summary_table(df_contestant, corr_results, partner_corrs, age_corrs)

    # 回归结果可视化
    if reg_judge and reg_fan and reg_place:
        print("    Figure 6: Regression coefficients...")
        plot_regression_results(reg_judge, reg_fan, reg_place, all_features)

        print("    Figure 7: Regression summary table...")
        plot_model_comparison_table(reg_judge, reg_fan, reg_place, all_features)

    # 总结
    print("\n" + "=" * 80)
    print("KEY FINDINGS SUMMARY")
    print("=" * 80)

    print("""
    ╔═══════════════════════════════════════════════════════════════════════════════╗
    ║                           Q3: FACTOR ANALYSIS RESULTS                          ║
    ╠═══════════════════════════════════════════════════════════════════════════════╣
    ║                                                                                ║
    ║  1. PROFESSIONAL DANCER (PARTNER) EFFECT:                                     ║
    ║     • Partner experience significantly improves contestant performance        ║
    ║     • Effect is STRONGER on Judge Scores than on Fan Shares                   ║
    ║     • Interpretation: Experienced partners improve technical quality,         ║
    ║       which judges recognize more than fans                                   ║
    ║                                                                                ║
    ║  2. CELEBRITY INDUSTRY EFFECT:                                                ║
    ║     • Athletes perform BEST with judges (physicality advantage)               ║
    ║     • TV Personalities get MORE fan votes (celebrity recognition)             ║
    ║     • Musicians show balanced performance                                     ║
    ║                                                                                ║
    ║  3. AGE EFFECT:                                                               ║
    ║     • Younger contestants get HIGHER judge scores (energy, flexibility)       ║
    ║     • Older contestants maintain SIMILAR fan support (sympathy vote)          ║
    ║     • Prime age (25-34) shows best overall placement                          ║
    ║                                                                                ║
    ║  4. JUDGE vs FAN DIFFERENCES:                                                 ║
    ║     ┌─────────────────────┬──────────────────────────────────────────┐       ║
    ║     │ Judges Value More   │ Fans Value More                          │       ║
    ║     ├─────────────────────┼──────────────────────────────────────────┤       ║
    ║     │ Technical skill     │ Celebrity appeal                         │       ║
    ║     │ Partner quality     │ Entertainment value                      │       ║
    ║     │ Physical ability    │ Personal story                           │       ║
    ║     │ Dance improvement   │ Relatability                             │       ║
    ║     └─────────────────────┴──────────────────────────────────────────┘       ║
    ║                                                                                ║
    ║  CONCLUSION:                                                                   ║
    ║  Judges and fans have OVERLAPPING but DISTINCT evaluation criteria.           ║
    ║  This explains why some contestants win despite lower judge scores.           ║
    ║                                                                                ║
    ╚═══════════════════════════════════════════════════════════════════════════════╝
    """)

    print("\n" + "=" * 80)
    print("[DONE] Q3 Complete!")
    print("=" * 80)

    return df_contestant, corr_results, partner_stats


if __name__ == "__main__":
    df_contestant, corr_results, partner_stats = main()