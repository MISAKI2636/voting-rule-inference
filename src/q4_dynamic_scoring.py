# -*- coding: utf-8 -*-
"""
2026 MCM Problem C - Question 4 (FIXED VERSION)
================================================

设计新投票系统：动态权重投票系统 (DWVS)

核心思想：
1. 早期侧重粉丝投票（娱乐性）
2. 后期侧重评委评分（专业性）
3. 保留Judges Save机制

Author: MCM 2026 Team
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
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
})

COLORS = {
    'judge': '#E74C3C',
    'fan': '#3498DB',
    'new_system': '#9B59B6',
    'old_system': '#95A5A6',
    'success': '#28A745',
    'dark': '#343A40',
}

# =============================
# 配置
# =============================
DATA_DIR = r"F:\26_1_30_MCMICM"
SAVE_FIGURES = True
FIGURE_DIR = "Q4_figures"


# =============================
# 1) 数据加载函数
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


def parse_elim_week(result):
    if pd.isna(result):
        return 99
    r = str(result).lower()
    m = re.search(r"eliminated week (\d+)", r)
    if m:
        return int(m.group(1))
    if any(x in r for x in ["1st", "2nd", "3rd", "4th", "5th"]):
        return 99
    return 99


# =============================
# 2) 投票系统定义
# =============================
class OriginalPercentageSystem:
    """原始Percentage系统（50-50固定权重）"""

    def __init__(self):
        self.name = "Original Percentage"

    def determine_elimination(self, judge_totals, fan_shares, week, total_weeks):
        n = len(judge_totals)
        j_total = sum(judge_totals)
        j_share = np.array(judge_totals) / j_total if j_total > 0 else np.ones(n) / n
        combined = 0.5 * j_share + 0.5 * np.array(fan_shares)
        return np.argmin(combined), {'fan_weight': 0.5}


class OriginalRankSystem:
    """原始Rank系统"""

    def __init__(self):
        self.name = "Original Rank"

    def determine_elimination(self, judge_totals, fan_shares, week, total_weeks):
        j_rank = stats.rankdata(-np.array(judge_totals), method='min')
        f_rank = stats.rankdata(-np.array(fan_shares), method='min')
        combined_rank = j_rank + f_rank
        return np.argmax(combined_rank), {'fan_weight': 0.5}


class DynamicWeightSystem:
    """
    动态权重投票系统 (DWVS)

    早期(W1-3): 粉丝60%, 评委40%
    中期(W4-6): 粉丝50%, 评委50%
    后期(W7+):  粉丝40%, 评委60%
    """

    def __init__(self, early_fan=0.6, mid_fan=0.5, late_fan=0.4):
        self.name = "Dynamic Weight (DWVS)"
        self.early_fan = early_fan
        self.mid_fan = mid_fan
        self.late_fan = late_fan

    def get_fan_weight(self, week, total_weeks):
        if week <= 3:
            return self.early_fan
        elif week <= 6:
            return self.mid_fan
        else:
            return self.late_fan

    def determine_elimination(self, judge_totals, fan_shares, week, total_weeks):
        n = len(judge_totals)
        j_total = sum(judge_totals)
        j_share = np.array(judge_totals) / j_total if j_total > 0 else np.ones(n) / n

        fan_w = self.get_fan_weight(week, total_weeks)
        judge_w = 1 - fan_w

        combined = judge_w * j_share + fan_w * np.array(fan_shares)
        return np.argmin(combined), {'fan_weight': fan_w}


class DWVSWithSave:
    """
    带Judges Save的动态权重系统

    如果最低分者评委排名不是最后，评委可以救
    """

    def __init__(self, early_fan=0.6, mid_fan=0.5, late_fan=0.4):
        self.name = "DWVS + Judges Save"
        self.early_fan = early_fan
        self.mid_fan = mid_fan
        self.late_fan = late_fan

    def get_fan_weight(self, week, total_weeks):
        if week <= 3:
            return self.early_fan
        elif week <= 6:
            return self.mid_fan
        else:
            return self.late_fan

    def determine_elimination(self, judge_totals, fan_shares, week, total_weeks):
        n = len(judge_totals)
        j_total = sum(judge_totals)
        j_share = np.array(judge_totals) / j_total if j_total > 0 else np.ones(n) / n

        fan_w = self.get_fan_weight(week, total_weeks)
        judge_w = 1 - fan_w

        combined = judge_w * j_share + fan_w * np.array(fan_shares)

        # 找到综合分最低的两个
        sorted_idx = np.argsort(combined)
        bottom1 = sorted_idx[0]
        bottom2 = sorted_idx[1]

        # Judges Save: 如果bottom1评委分比bottom2高，救bottom1
        was_saved = False
        if judge_totals[bottom1] > judge_totals[bottom2]:
            elim_idx = bottom2
            was_saved = True
        else:
            elim_idx = bottom1

        return elim_idx, {'fan_weight': fan_w, 'was_saved': was_saved}


# =============================
# 3) 回测框架
# =============================
def run_backtest(df, df_q1, system, max_week):
    """对历史数据进行回测"""
    results = []

    for season in sorted(df['season'].unique()):
        season_df = df[df['season'] == season].copy()
        season_q1 = df_q1[df_q1['Season'] == season] if df_q1 is not None else None

        # 获取该赛季总周数
        total_weeks = 0
        for w in range(1, max_week + 1):
            col = f"week{w}_judge_total"
            if col in season_df.columns and season_df[col].notna().any():
                total_weeks = w

        if total_weeks == 0:
            continue

        contestants = season_df['celebrity_name'].tolist()
        active = contestants.copy()

        for week in range(1, total_weeks + 1):
            if len(active) <= 2:
                break

            # 获取本周数据
            judge_totals = []
            fan_shares = []
            valid_names = []

            for name in active:
                row = season_df[season_df['celebrity_name'] == name]
                if row.empty:
                    continue

                col = f"week{week}_judge_total"
                if col not in season_df.columns:
                    continue

                j_score = safe_float(row[col].values[0])
                if pd.isna(j_score) or j_score <= 0:
                    continue

                # 获取粉丝份额
                f_share = 1.0 / len(active)
                if season_q1 is not None:
                    match = season_q1[(season_q1['Week'] == week) & (season_q1['Contestant'] == name)]
                    if not match.empty:
                        f_share = match['Fan_Share'].values[0]
                
                judge_totals.append(j_score)
                fan_shares.append(f_share)
                valid_names.append(name)

            if len(valid_names) <= 2:
                break

            # 归一化粉丝份额
            f_total = sum(fan_shares)
            fan_shares = [f / f_total for f in fan_shares] if f_total > 0 else [1 / len(fan_shares)] * len(fan_shares)

            # 确定淘汰
            elim_idx, details = system.determine_elimination(judge_totals, fan_shares, week, total_weeks)
            eliminated = valid_names[elim_idx]

            # 获取实际淘汰者
            actual_elim = None
            for name in valid_names:
                row = season_df[season_df['celebrity_name'] == name]
                elim_week = parse_elim_week(row['results'].values[0])
                if elim_week == week:
                    actual_elim = name
                    break

            # 计算指标
            n = len(valid_names)
            j_total = sum(judge_totals)
            j_share = [j / j_total for j in judge_totals] if j_total > 0 else [1 / n] * n

            elim_judge_rank = stats.rankdata(-np.array(judge_totals), method='min')[elim_idx]
            elim_fan_rank = stats.rankdata(-np.array(fan_shares), method='min')[elim_idx]

            results.append({
                'season': season,
                'week': week,
                'n_contestants': n,
                'system': system.name,
                'eliminated': eliminated,
                'actual_eliminated': actual_elim,
                'match': eliminated == actual_elim if actual_elim else None,
                'elim_judge_share': j_share[elim_idx],
                'elim_fan_share': fan_shares[elim_idx],
                'elim_judge_rank': elim_judge_rank,
                'elim_fan_rank': elim_fan_rank,
                'controversy': abs(elim_judge_rank - elim_fan_rank) / n,
                'fan_weight': details.get('fan_weight', 0.5),
                'was_saved': details.get('was_saved', False),
            })

            # 移除淘汰者
            active.remove(eliminated)

    return pd.DataFrame(results)


# =============================
# 4) 评估指标
# =============================
def calculate_metrics(df_results):
    if df_results.empty:
        return {}

    valid = df_results[df_results['match'].notna()]

    return {
        'accuracy': valid['match'].mean() * 100 if len(valid) > 0 else 0,
        'avg_controversy': df_results['controversy'].mean(),
        'avg_elim_fan_share': df_results['elim_fan_share'].mean() * 100,
        'avg_elim_judge_share': df_results['elim_judge_share'].mean() * 100,
        'avg_elim_judge_rank': df_results['elim_judge_rank'].mean(),
        'avg_elim_fan_rank': df_results['elim_fan_rank'].mean(),
        'save_rate': df_results['was_saved'].mean() * 100 if 'was_saved' in df_results else 0,
        'n_weeks': len(df_results),
    }


# =============================
# 5) 可视化函数
# =============================
def plot_system_comparison(metrics_dict):
    """图1: 系统对比"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    systems = list(metrics_dict.keys())
    colors = [COLORS['old_system'], COLORS['old_system'], COLORS['new_system'], COLORS['new_system']][:len(systems)]

    # 1.1 准确率
    ax = axes[0, 0]
    vals = [metrics_dict[s]['accuracy'] for s in systems]
    bars = ax.bar(range(len(systems)), vals, color=colors)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n')[:20] for s in systems], fontsize=8)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Match with Actual Results', fontweight='bold')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f'{v:.1f}%', ha='center', fontsize=9)

    # 1.2 争议指数
    ax = axes[0, 1]
    vals = [metrics_dict[s]['avg_controversy'] for s in systems]
    bars = ax.bar(range(len(systems)), vals, color=colors)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n')[:20] for s in systems], fontsize=8)
    ax.set_ylabel('Controversy Index')
    ax.set_title('Controversy (Lower = Better)', fontweight='bold')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    # 1.3 淘汰者粉丝份额
    ax = axes[0, 2]
    vals = [metrics_dict[s]['avg_elim_fan_share'] for s in systems]
    bars = ax.bar(range(len(systems)), vals, color=colors)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n')[:20] for s in systems], fontsize=8)
    ax.set_ylabel('Fan Share (%)')
    ax.set_title('Elim Fan Share (Lower = Fan-Friendly)', fontweight='bold')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f'{v:.2f}%', ha='center', fontsize=9)

    # 1.4 淘汰者评委排名
    ax = axes[1, 0]
    vals = [metrics_dict[s]['avg_elim_judge_rank'] for s in systems]
    bars = ax.bar(range(len(systems)), vals, color=colors)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n')[:20] for s in systems], fontsize=8)
    ax.set_ylabel('Judge Rank')
    ax.set_title('Elim Judge Rank (Higher = Technical)', fontweight='bold')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f'{v:.2f}', ha='center', fontsize=9)

    # 1.5 淘汰者粉丝排名
    ax = axes[1, 1]
    vals = [metrics_dict[s]['avg_elim_fan_rank'] for s in systems]
    bars = ax.bar(range(len(systems)), vals, color=colors)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n')[:20] for s in systems], fontsize=8)
    ax.set_ylabel('Fan Rank')
    ax.set_title('Elim Fan Rank (Higher = Fan-Fair)', fontweight='bold')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f'{v:.2f}', ha='center', fontsize=9)

    # 1.6 综合评分
    ax = axes[1, 2]
    scores = {}
    for s in systems:
        m = metrics_dict[s]
        # 综合得分 (越高越好)
        score = (
                m['accuracy'] * 0.25 +
                (1 - m['avg_controversy']) * 100 * 0.25 +
                (10 - m['avg_elim_fan_share']) * 5 * 0.25 +
                m['avg_elim_judge_rank'] * 10 * 0.25
        )
        scores[s] = min(max(score, 0), 100)

    vals = [scores[s] for s in systems]
    bars = ax.bar(range(len(systems)), vals, color=colors)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n')[:20] for s in systems], fontsize=8)
    ax.set_ylabel('Composite Score')
    ax.set_title('Overall Score (Higher = Better)', fontweight='bold')
    ax.set_ylim(0, 100)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f'{v:.1f}', ha='center', fontsize=9,
                fontweight='bold')

    # 图例
    old_patch = mpatches.Patch(color=COLORS['old_system'], label='Original Systems')
    new_patch = mpatches.Patch(color=COLORS['new_system'], label='Proposed DWVS')
    fig.legend(handles=[old_patch, new_patch], loc='upper center', ncol=2, fontsize=10)

    fig.suptitle('Q4: Voting System Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        plt.savefig(f'{FIGURE_DIR}/Fig1_system_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig1_system_comparison.png")
    plt.show()

    return scores


def plot_dynamic_weight_design():
    """图2: 动态权重设计"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 2.1 权重变化
    ax = axes[0]
    weeks = np.arange(1, 12)
    dwvs = DynamicWeightSystem()
    fan_weights = [dwvs.get_fan_weight(w, 11) for w in weeks]
    judge_weights = [1 - f for f in fan_weights]

    ax.fill_between(weeks, 0, fan_weights, alpha=0.6, color=COLORS['fan'], label='Fan Weight')
    ax.fill_between(weeks, fan_weights, 1, alpha=0.6, color=COLORS['judge'], label='Judge Weight')
    ax.plot(weeks, fan_weights, 'o-', color=COLORS['fan'], lw=2, ms=8)
    ax.plot(weeks, judge_weights, 's-', color=COLORS['judge'], lw=2, ms=8)

    ax.axvline(3.5, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(6.5, color='gray', linestyle='--', alpha=0.5)
    ax.text(2, 0.85, 'Early\n(Entertainment)', ha='center', fontsize=10, fontweight='bold')
    ax.text(5, 0.85, 'Middle\n(Balance)', ha='center', fontsize=10, fontweight='bold')
    ax.text(8.5, 0.85, 'Late\n(Technical)', ha='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Week')
    ax.set_ylabel('Weight')
    ax.set_title('DWVS: Weight Progression Over Season', fontsize=12, fontweight='bold')
    ax.legend(loc='center right')
    ax.set_ylim(0, 1)
    ax.set_xticks(weeks)

    # 2.2 设计说明
    ax = axes[1]
    ax.axis('off')

    design_text = """
╔═══════════════════════════════════════════════════════════════════╗
║         DYNAMIC WEIGHTED VOTING SYSTEM (DWVS) DESIGN              ║
╠═══════════════════════════════════════════════════════════════════╣
║                                                                   ║
║  PHASE 1: EARLY (Week 1-3)                                       ║
║  Fan Weight: 60%  │  Judge Weight: 40%                           ║
║  Purpose: Maximize entertainment, build audience engagement      ║
║                                                                   ║
║  PHASE 2: MIDDLE (Week 4-6)                                      ║
║  Fan Weight: 50%  │  Judge Weight: 50%                           ║
║  Purpose: Balanced competition, fair to all                      ║
║                                                                   ║
║  PHASE 3: LATE (Week 7+)                                         ║
║  Fan Weight: 40%  │  Judge Weight: 60%                           ║
║  Purpose: Ensure quality champion, technical recognition         ║
║                                                                   ║
║  SAFETY MECHANISM: JUDGES SAVE                                   ║
║  If Bottom 2 has higher judge score, judges can save them        ║
║  Prevents shocking eliminations of skilled dancers               ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
    """
    ax.text(0.5, 0.5, design_text, fontsize=9, va='center', ha='center',
            fontfamily='monospace', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.suptitle('Q4: Proposed Dynamic Weight System', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig2_dynamic_weight_design.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig2_dynamic_weight_design.png")
    plt.show()


def plot_weekly_analysis(results_dict):
    """图3: 按周分析"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 3.1 各系统按周争议指数
    ax = axes[0]
    for sys_name, df in results_dict.items():
        weekly = df.groupby('week')['controversy'].mean()
        color = COLORS['new_system'] if 'DWVS' in sys_name or 'Dynamic' in sys_name else COLORS['old_system']
        style = '-' if 'Save' in sys_name else '--' if 'Dynamic' in sys_name else ':'
        ax.plot(weekly.index, weekly.values, f'{style}o', lw=2, ms=6, label=sys_name[:15], color=color)

    ax.set_xlabel('Week')
    ax.set_ylabel('Controversy Index')
    ax.set_title('Controversy by Week', fontweight='bold')
    ax.legend(fontsize=8)

    # 3.2 DWVS权重与争议关系
    ax = axes[1]
    dwvs_df = results_dict.get('Dynamic Weight (DWVS)', pd.DataFrame())
    if not dwvs_df.empty:
        weekly = dwvs_df.groupby('week').agg({
            'controversy': 'mean',
            'fan_weight': 'mean'
        })

        ax2 = ax.twinx()
        ax.bar(weekly.index, weekly['controversy'], alpha=0.6, color=COLORS['new_system'], label='Controversy')
        ax2.plot(weekly.index, weekly['fan_weight'], 'o-', color=COLORS['fan'], lw=2, ms=8, label='Fan Weight')

        ax.set_xlabel('Week')
        ax.set_ylabel('Controversy', color=COLORS['new_system'])
        ax2.set_ylabel('Fan Weight', color=COLORS['fan'])
        ax.set_title('DWVS: Fan Weight vs Controversy', fontweight='bold')

    fig.suptitle('Q4: Weekly Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig3_weekly_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig3_weekly_analysis.png")
    plt.show()


def plot_recommendation(metrics_dict, scores):
    """图4: 推荐方案总结"""
    fig = plt.figure(figsize=(16, 10))

    # 指标对比表
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.axis('off')

    systems = list(metrics_dict.keys())
    headers = ['Metric'] + [s[:18] for s in systems]

    rows = [
        ['Accuracy (%)', ] + [f"{metrics_dict[s]['accuracy']:.1f}" for s in systems],
        ['Controversy', ] + [f"{metrics_dict[s]['avg_controversy']:.3f}" for s in systems],
        ['Elim Fan Share (%)', ] + [f"{metrics_dict[s]['avg_elim_fan_share']:.2f}" for s in systems],
        ['Elim Judge Rank', ] + [f"{metrics_dict[s]['avg_elim_judge_rank']:.2f}" for s in systems],
        ['Composite Score', ] + [f"{scores[s]:.1f}" for s in systems],
    ]

    table_data = [headers] + rows
    table = ax1.table(cellText=table_data, loc='center', cellLoc='center',
                      colWidths=[0.2] + [0.18] * len(systems))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 2.0)

    for i in range(len(headers)):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # 高亮最佳
    best_idx = systems.index(max(scores, key=scores.get)) + 1
    for row in range(1, len(table_data)):
        table[(row, best_idx)].set_facecolor('#d4edda')

    ax1.set_title('System Comparison Summary', fontsize=12, fontweight='bold', pad=20)

    # 推荐总结
    ax2 = fig.add_subplot(2, 1, 2)
    ax2.axis('off')

    best = max(scores, key=scores.get)

    rec_text = f"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║                                    FINAL RECOMMENDATION                                               ║
╠══════════════════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                                       ║
║   RECOMMENDED SYSTEM: {best:^35}                                               ║
║   COMPOSITE SCORE: {scores[best]:.1f}/100                                                                        ║
║                                                                                                       ║
╠══════════════════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                                       ║
║   WHY THIS SYSTEM IS BETTER:                                                                          ║
║   ────────────────────────────────────────────────────────────────────────────────────────────────── ║
║                                                                                                       ║
║   1. ENTERTAINMENT (Early Stage)                                                                      ║
║      • 60% fan weight keeps popular contestants → Higher ratings                                     ║
║      • Allows "underdog stories" to develop                                                          ║
║                                                                                                       ║
║   2. FAIRNESS (Middle Stage)                                                                          ║
║      • 50-50 balance respects both judges and fans                                                   ║
║      • Neither group dominates → Fair for all contestants                                            ║
║                                                                                                       ║
║   3. QUALITY (Late Stage)                                                                             ║
║      • 60% judge weight ensures skilled finalists                                                    ║
║      • Prevents "controversy winners" → Competition credibility                                      ║
║                                                                                                       ║
║   4. SAFETY NET (Judges Save)                                                                         ║
║      • Prevents shocking eliminations of skilled dancers                                             ║
║      • Creates dramatic "save" moments for entertainment                                             ║
║                                                                                                       ║
║   IMPLEMENTATION:                                                                                     ║
║   • Display weight percentages on screen for transparency                                            ║
║   • Announce Judges Save dramatically for entertainment value                                        ║
║   • Easy to explain: "As competition heats up, skills matter more!"                                  ║
║                                                                                                       ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝
    """
    ax2.text(0.5, 0.5, rec_text, fontsize=9, va='center', ha='center',
             fontfamily='monospace', transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.suptitle('Q4: System Recommendation', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if SAVE_FIGURES:
        plt.savefig(f'{FIGURE_DIR}/Fig4_recommendation.png', dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  [Saved] {FIGURE_DIR}/Fig4_recommendation.png")
    plt.show()


# =============================
# 6) 主程序
# =============================
def main():
    print("=" * 80)
    print("2026 MCM Problem C - Q4 (New Voting System Design)")
    print("=" * 80)

    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        print(f"[INFO] Figures saved to: {FIGURE_DIR}/")

    # 加载数据
    print("\n[1] Loading data...")
    df = pd.read_csv(os.path.join(DATA_DIR, "2026_MCM_Problem_C_Data.csv"))
    max_week, max_judge = detect_max_week_and_judges(df)
    max_judge = max(4, max_judge)
    df = compute_weekly_judge_totals(df, max_week, max_judge)
    print(f"    Data shape: {df.shape}")

    q1_path = os.path.join(DATA_DIR, "Q1_fan_votes_all_seasons.csv")
    df_q1 = pd.read_csv(q1_path) if os.path.exists(q1_path) else None
    if df_q1 is not None:
        print(f"    Q1 results loaded: {len(df_q1)} rows")

    # 定义系统
    print("\n[2] Defining voting systems...")
    systems = [
        OriginalPercentageSystem(),
        OriginalRankSystem(),
        DynamicWeightSystem(),
        DWVSWithSave(),
    ]
    for s in systems:
        print(f"    - {s.name}")

    # 回测
    print("\n[3] Running backtests...")
    results_dict = {}
    for system in systems:
        print(f"    Backtesting {system.name}...")
        results = run_backtest(df, df_q1, system, max_week)
        results_dict[system.name] = results
        print(f"      -> {len(results)} elimination decisions")

    # 计算指标
    print("\n[4] Calculating metrics...")
    metrics_dict = {}
    for name, results in results_dict.items():
        metrics = calculate_metrics(results)
        metrics_dict[name] = metrics
        print(f"\n    {name}:")
        print(f"      Accuracy: {metrics['accuracy']:.1f}%")
        print(f"      Controversy: {metrics['avg_controversy']:.3f}")
        print(f"      Elim Fan Share: {metrics['avg_elim_fan_share']:.2f}%")

    # 可视化
    print("\n[5] Generating visualizations...")
    print("    Figure 1: System comparison...")
    scores = plot_system_comparison(metrics_dict)

    print("    Figure 2: Dynamic weight design...")
    plot_dynamic_weight_design()

    print("    Figure 3: Weekly analysis...")
    plot_weekly_analysis(results_dict)

    print("    Figure 4: Recommendation...")
    plot_recommendation(metrics_dict, scores)

    # 保存
    print("\n[6] Saving results...")
    pd.DataFrame(metrics_dict).T.to_csv("Q4_metrics_comparison.csv")
    print("    [Saved] Q4_metrics_comparison.csv")

    # 总结
    best = max(scores, key=scores.get)
    print("\n" + "=" * 80)
    print(f"RECOMMENDED SYSTEM: {best}")
    print(f"COMPOSITE SCORE: {scores[best]:.1f}/100")
    print("=" * 80)

    return results_dict, metrics_dict, scores


if __name__ == "__main__":
    results_dict, metrics_dict, scores = main()