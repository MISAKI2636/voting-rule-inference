"""Team model functions extracted from the competition workbook."""
import pandas as pd
import numpy as np
from scipy.stats import rankdata
import matplotlib.pyplot as plt

def load_and_clean_data(filepath):
    """
    读取 CSV 文件并规范化列名。
    """
    df = pd.read_csv(filepath)
    # 将列名统一转为小写并去除空格，防止 key error
    df.columns = [c.lower().strip() for c in df.columns]
    return df

def get_season_data(df, season_num):
    """
    提取特定赛季的数据，构建评委得分矩阵和淘汰信息表。
    这是将原始数据转换为模型输入 (Input Matrix) 的关键步骤。
    
    Returns:
        judge_scores (DataFrame): Rows=Weeks, Cols=Contestants, Value=Total Judge Score
        elimination_schedule (Dict): {Week: [Eliminated_Names]}
    """
    season_df = df[df['season'] == season_num].copy()
    season_df.set_index('celebrity_name', inplace=True)
    
    contestants = season_df.index.tolist()
    
    # 自动探测该赛季的最大周数
    max_weeks = 0
    for col in season_df.columns:
        if 'week' in col and 'judge1' in col:
            # 解析列名获取周数，如 "week1_judge1_score"
            try:
                week_num = int(col.split('week')[1].split('_')[0])
                max_weeks = max(max_weeks, week_num)
            except:
                pass
            
    # 初始化评委得分矩阵 (用 NaN 填充，表示未参赛或已淘汰)
    judge_scores_matrix = pd.DataFrame(index=range(1, max_weeks + 1), columns=contestants)
    
    for week in range(1, max_weeks + 1):
        for contestant in contestants:
            score_sum = 0
            is_active = False
            
            # 累加该周所有评委的分数 (通常 3-4 位评委)
            for j in range(1, 5): # 假设最多4位评委
                col_name = f'week{week}_judge{j}_score'
                if col_name in season_df.columns:
                    val = season_df.loc[contestant, col_name]
                    # 只有数值型且 >0 的分数才有效
                    if pd.notna(val):
                        try:
                            val_float = float(val)
                            if val_float > 0: 
                                score_sum += val_float
                                is_active = True
                        except:
                            pass
            
            if is_active:
                judge_scores_matrix.loc[week, contestant] = score_sum
            else:
                judge_scores_matrix.loc[week, contestant] = np.nan # 设置为 NaN 方便后续 dropna

    # 解析淘汰结果
    elimination_schedule = {}
    for contestant, row in season_df.iterrows():
        res = str(row['results'])
        if 'Eliminated Week' in res:
            try:
                # 提取数字，如 "Eliminated Week 4" -> 4
                week_str = res.split('Week')[1].strip()
                week_num = int(week_str.split()[0])
                if week_num not in elimination_schedule:
                    elimination_schedule[week_num] = []
                elimination_schedule[week_num].append(contestant)
            except:
                pass
                
    return judge_scores_matrix, elimination_schedule

class DWTS_Bayesian_Sampler:
    def __init__(self, judge_scores, elimination_schedule, method='rank'):
        """
        Bayesian Sampler for reconstructing hidden fan votes.
        
        Args:
            method (str): 'rank' for Rank Method (S1-2, S28+), 'percentage' for S3-27.
        """
        self.judge_scores = judge_scores
        self.elimination_schedule = elimination_schedule
        self.method = method
        self.contestants = judge_scores.columns.tolist()
        self.weeks = judge_scores.index.tolist()
        
    def _is_valid_elimination(self, week, current_votes):
        """
        【关键逻辑】约束检查函数。
        判断给定的一组粉丝投票 (current_votes) 是否会导致历史真实的淘汰结果。
        这是似然函数 P(Data | Votes) 的核心：即指示函数 I(Result match)。
        """
        # 1. 筛选当周活跃选手
        active_contestants = self.judge_scores.loc[week].dropna().index.tolist()
        if len(active_contestants) <= 1: return True # 决赛或只剩1人，无约束
            
        # 2. 获取当周实际被淘汰者
        eliminated_actual = self.elimination_schedule.get(week, [])
        # 仅考虑在活跃名单中的实际淘汰者（防止数据录入错误干扰）
        real_targets = [c for c in eliminated_actual if c in active_contestants]
        if not real_targets: return True 
            
        # 3. 计算综合得分
        j_scores = self.judge_scores.loc[week, active_contestants].values
        f_votes = current_votes[active_contestants].values
        # 避免除以零或负数
        f_votes = np.maximum(f_votes, 1e-6)
        
        if self.method == 'rank':
            # 排名制逻辑：
            # Judge Rank: 分数越高 -> 排名越好 (数值1, 2...) -> 数值越小
            # Fan Rank:   票数越高 -> 排名越好 (数值1, 2...) -> 数值越小
            # scipy.rankdata 默认从小到大排 (小值->Rank1), 所以对分数取负号
            r_judge = rankdata(-j_scores, method='min') 
            r_fan = rankdata(-f_votes, method='min')
            
            total_metrics = r_judge + r_fan
            # 规则：Rank Sum 最大者 (表现最差) 被淘汰
            worst_score = np.max(total_metrics)
            # 找出所有并列最差者
            predicted_eliminated = [active_contestants[i] for i, s in enumerate(total_metrics) if s == worst_score]
            
        else: # percentage
            # 百分比制逻辑：
            # (JudgeScore / TotalJudge) + (FanVote / TotalFan)
            p_judge = j_scores / np.sum(j_scores)
            p_fan = f_votes / np.sum(f_votes)
            
            total_metrics = p_judge + p_fan
            # 规则：综合百分比最小者 (表现最差) 被淘汰
            worst_score = np.min(total_metrics)
            predicted_eliminated = [active_contestants[i] for i, s in enumerate(total_metrics) if s == worst_score]
            
        # 4. 判定
        # 只要实际淘汰者在我们的预测淘汰名单中（包括并列情况），即视为有效样本
        for actual in real_targets:
            if actual not in predicted_eliminated:
                return False
        return True

    def run(self, n_iterations=5000, burn_in=1000, step_size=0.1):
        """
        运行 MCMC 采样。
        返回: Shape (n_samples, n_contestants, n_weeks) 的三维数组，包含粉丝投票份额。
        """
        n_c = len(self.contestants)
        n_w = len(self.weeks)
        
        # 初始化状态 (在 Log 域操作以保证非负)
        # 初始假设：所有选手人气均等，加一点微小随机扰动
        current_log_votes = np.zeros((n_c, n_w)) 
        
        samples = []
        accepted_count = 0
        
        for i in range(n_iterations):
            # --- 步骤 1: 提议 (Propose) ---
            # 随机游走：在当前状态基础上加高斯噪声
            proposal = current_log_votes + np.random.normal(0, step_size, (n_c, n_w))
            
            # --- 步骤 2: 验证 (Check) ---
            all_weeks_valid = True
            proposal_real_votes = np.exp(proposal) # 转换回真实票数
            
            for w_idx, week in enumerate(self.weeks):
                weekly_votes = pd.Series(proposal_real_votes[:, w_idx], index=self.contestants)
                if not self._is_valid_elimination(week, weekly_votes):
                    all_weeks_valid = False
                    break
            
            # --- 步骤 3: 接受/拒绝 (Accept/Reject) ---
            # 由于是硬约束 (Hard Constraint)，满足即接受(prob=1)，不满足即拒绝(prob=0)
            if all_weeks_valid:
                current_log_votes = proposal
                accepted_count += 1
                if i >= burn_in:
                    # 归一化为百分比 (Share of Votes)，方便跨周比较
                    normalized_votes = proposal_real_votes / proposal_real_votes.sum(axis=0)
                    samples.append(normalized_votes)
            else:
                # 拒绝时，如果不保存旧状态，分布会偏。但在硬约束搜索初期，
                # 为了快速获得可行解，可以只保存 Accept 的。
                # 标准做法：应重复 append 旧状态 samples.append(samples[-1])
                # 这里采用简化策略：只收集有效样本
                if i >= burn_in and len(samples) > 0:
                     samples.append(samples[-1])

        print(f"Sampling Finished. Acceptance Rate: {accepted_count/n_iterations:.2%}")
        return np.array(samples)

def validate_model_predictions(mean_vote_share, judge_scores, elimination_schedule, method='rank'):
    """
    后验预测检验 (PPC): 检查模型估算的‘平均粉丝票数’是否能准确复现历史淘汰结果。
    """
    print(f"--- 开始模型有效性检验 ({method}制) ---")
    correct_count = 0
    total_checks = 0
    
    # 用于存储详细的验证日志
    validation_log = []

    for week in judge_scores.index:
        # 1. 谁实际上被淘汰了？
        actual_eliminated = elimination_schedule.get(week, [])
        
        # 获取当周活跃选手
        active_contestants = judge_scores.loc[week].dropna().index.tolist()
        
        # 如果当周无人淘汰或只剩1人，跳过
        if not actual_eliminated or len(active_contestants) <= 1:
            continue
            
        # 过滤掉不在活跃列表中的名字（数据清洗防御）
        actual_targets = [c for c in actual_eliminated if c in active_contestants]
        if not actual_targets:
            continue
            
        total_checks += 1
        
        # 2. 使用模型的估算均值重建排名
        j_score_week = judge_scores.loc[week, active_contestants].values
        # 获取估算的粉丝份额均值
        f_share_week = mean_vote_share.loc[active_contestants, week].values
        
        # 3. 计算综合得分 (复用之前的逻辑)
        if method == 'rank':
            # 排名制：Rank Sum 最大者淘汰
            r_judge = rankdata(-j_score_week, method='min') 
            r_fan = rankdata(-f_share_week, method='min')
            total_metrics = r_judge + r_fan
            
            # 预测谁被淘汰 (分数最高者)
            worst_score = np.max(total_metrics)
            predicted_eliminated = [active_contestants[i] for i, s in enumerate(total_metrics) if s == worst_score]
            
        else: # percentage
            # 百分比制：综合百分比最小者淘汰
            p_judge = j_score_week / np.sum(j_score_week)
            # f_share_week 已经是百分比了
            total_metrics = p_judge + f_share_week
            
            worst_score = np.min(total_metrics)
            predicted_eliminated = [active_contestants[i] for i, s in enumerate(total_metrics) if s == worst_score]

        # 4. 判定是否命中
        # 只要预测集合与实际集合有交集，或者完全覆盖，通常视为正确
        # 这里使用严格标准：实际淘汰者必须在预测名单中
        is_correct = any(target in predicted_eliminated for target in actual_targets)
        
        if is_correct:
            correct_count += 1
            status = "✅ PASS"
        else:
            status = "❌ FAIL"
            
        validation_log.append({
            'Week': week,
            'Actual': actual_targets,
            'Predicted': predicted_eliminated,
            'Status': status
        })
        print(f"Week {week}: Actual={actual_targets} | Predicted={predicted_eliminated} -> {status}")

    accuracy = correct_count / total_checks if total_checks > 0 else 0
    print(f"\n整体复现准确率 (Accuracy): {accuracy:.2%}")
    return accuracy, pd.DataFrame(validation_log)

def robustness_test(original_j_scores, elim_sched, target_contestant, target_week, 
                   n_trials=5, noise_level=1.0, method='rank'):
    """
    对评委分数添加噪声，观察关键选手(如 Jerry Rice)的得票率估算是否稳定。
    
    参数:
        noise_level: 噪声标准差 (例如 1.0 分)
        target_contestant: 关注的选手 (如 'Jerry Rice')
        target_week: 关注的周次 (如 3)
    """
    print(f"\n--- 开始鲁棒性测试 (Target: {target_contestant}, Week {target_week}) ---")
    print(f"噪声水平: N(0, {noise_level}^2), 试验次数: {n_trials}")
    
    results = []
    
    for i in range(n_trials):
        # 1. 注入噪声
        noise = np.random.normal(0, noise_level, original_j_scores.shape)
        noisy_scores = original_j_scores + noise
        # 确保分数合理 (不低于1分)
        noisy_scores = noisy_scores.clip(lower=1.0)
        
        # 2. 快速运行模型 (为了速度，减少迭代次数)
        # 注意：这里我们实例化一个新的 Sampler
        temp_sampler = DWTS_Bayesian_Sampler(noisy_scores, elim_sched, method=method)
        # 减少 burn_in 和 iter 以快速获得分布概览
        samples = temp_sampler.run(n_iterations=2000, burn_in=500, step_size=0.1)
        
        # 3. 提取关键参数
        # 计算该次试验中，目标选手在目标周的平均得票率
        # 找到选手和周的索引
        try:
            c_idx = temp_sampler.contestants.index(target_contestant)
            w_idx = temp_sampler.weeks.index(target_week)
            
            mean_val = np.mean(samples[:, c_idx, w_idx])
            results.append(mean_val)
            print(f"Trial {i+1}: Mean Vote Share = {mean_val:.2%}")
        except ValueError:
            print(f"Trial {i+1}: Contestant/Week not found in active list.")
            
    # 可视化鲁棒性结果
    plt.figure(figsize=(8, 5))
    sns.boxplot(y=results, color='skyblue')
    plt.axhline(y=np.mean(results), color='r', linestyle='--', label='Mean across trials')
    plt.title(f'Robustness Check: {target_contestant} (Week {target_week})\nNoise Level $\\sigma={noise_level}$')
    plt.ylabel('Estimated Fan Vote Share')
    plt.legend()
    plt.show()
    
    cv = np.std(results) / np.mean(results)
    print(f"变异系数 (CV): {cv:.4f} (值越小越稳健)")
    return results

def advanced_visualization(vote_samples, judge_scores, contestants, weeks, focus_person='Jerry Rice'):
    """
    生成三张图：
    1. 输入数据热力图 (Context)
    2. MCMC 轨迹图 (Diagnostic)
    3. 后验分布核密度图 (Uncertainty)
    """
    
    # --- 数据清洗：确保数据是数值类型，防止 TypeError ---
    # 将 judge_scores 转换为 DataFrame 并强制转为 float，非数字转为 NaN 并填充为 0
    df_scores = pd.DataFrame(judge_scores, index=contestants, columns=weeks)
    df_scores = df_scores.apply(pd.to_numeric, errors='coerce').fillna(0)

    # --- 图 1: 评委打分热力图 (输入分析) ---
    plt.figure(figsize=(12, 6))
    # 使用清洗后的 df_scores.T (转置后行为周，列为选手；或根据需求调整)
    sns.heatmap(df_scores.T, cmap='RdYlGn', annot=True, fmt='.0f', cbar_kws={'label': 'Judge Score'})
    
    # 这里的 target_season 建议从外部传入或设为固定值，防止报错
    plt.title('Input Data: Judge Scores Heatmap', fontsize=14)
    plt.xlabel('Contestant')
    plt.ylabel('Week')
    plt.show()
    print("【图1解读】: 红色区域代表低分危险区。观察 Focus Person 是否处于红色区域，这决定了粉丝票的需求量。")

    # 检查 focus_person 是否存在
    if focus_person not in list(contestants):
        print(f"警告: {focus_person} 不在选手名单中。")
        return

    c_idx = list(contestants).index(focus_person)
    # 确保样本数据也是 float 类型
    vote_samples_clean = np.asarray(vote_samples, dtype=float)
    
    # --- 图 2: MCMC Trace Plot (收敛性诊断) ---
    # 选取有代表性的周
    selected_weeks_indices = [0, 2, min(6, len(weeks)-1)] 
    valid_indices = sorted(list(set([i for i in selected_weeks_indices if i < len(weeks)])))
    
    fig, axes = plt.subplots(len(valid_indices), 1, figsize=(10, 8), sharex=True)
    if len(valid_indices) == 1: axes = [axes]
    
    for i, w_idx in enumerate(valid_indices):
        week_label = weeks[w_idx]
        trace_data = vote_samples_clean[:, c_idx, w_idx]
        
        axes[i].plot(trace_data, color='purple', alpha=0.6, linewidth=0.5)
        axes[i].set_ylabel(f'Vote Share\n(Week {week_label})')
        axes[i].set_title(f'Trace Plot: {focus_person} - Week {week_label}')
        
    plt.xlabel('Iteration')
    plt.tight_layout()
    plt.show()
    print("【图2解读】: 如果曲线像‘毛毛虫’一样围绕均值上下随机波动，说明模型已收敛。")

    # --- 图 3: 后验分布 KDE (确定性分析) ---
    plt.figure(figsize=(10, 6))
    
    for w_idx in valid_indices:
        week_num = weeks[w_idx]
        data = vote_samples_clean[:, c_idx, w_idx]
        # 增加 label 确保图例显示
        sns.kdeplot(data, label=f'Week {week_num}', fill=True, alpha=0.3)
        
    plt.title(f'Posterior Distribution of Fan Votes: {focus_person}', fontsize=14)
    plt.xlabel('Estimated Vote Share')
    plt.ylabel('Density (Probability)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    print("【图3解读】: 峰越高越窄，说明结果越‘确定’。峰越矮越胖，说明不确定性极大。")

def plot_uncertainty_bands(vote_samples, contestants, weeks, judge_scores, highlight_name='Jerry Rice'):
    """
    可视化贝叶斯推断的不确定性。
    包含两种视图：
    1. 综合对比图：显示前几名选手的均值和标准差阴影带。
    2. 选手分面图：为每位选手单独绘制 95% 置信区间 (Credible Interval)。
    """
    
    # --- 数据准备 ---
    # 计算均值、标准差以及 95% 置信区间 (2.5% 和 97.5% 分位数)
    mean_votes = np.mean(vote_samples, axis=0)
    std_votes = np.std(vote_samples, axis=0)
    ci_lower = np.percentile(vote_samples, 2.5, axis=0)
    ci_upper = np.percentile(vote_samples, 97.5, axis=0)
    
    df_mean = pd.DataFrame(mean_votes, index=contestants, columns=weeks)
    df_std = pd.DataFrame(std_votes, index=contestants, columns=weeks)
    df_lower = pd.DataFrame(ci_lower, index=contestants, columns=weeks)
    df_upper = pd.DataFrame(ci_upper, index=contestants, columns=weeks)

    # 确定要展示的选手（按平均得票率排序，取前5名 + 重点关注对象）
    top_n = 5
    avg_scores = df_mean.mean(axis=1).sort_values(ascending=False)
    selected_contestants = avg_scores.head(top_n).index.tolist()
    
    # 确保重点关注对象在列表中
    if highlight_name in contestants and highlight_name not in selected_contestants:
        selected_contestants.append(highlight_name)

    # ========================================================
    # 视图 1: 综合对比趋势图 (Mean ± Std)
    # ========================================================
    plt.figure(figsize=(14, 7))
    colors = sns.color_palette("tab10", len(selected_contestants))
    
    for idx, name in enumerate(selected_contestants):
        # 获取该选手活跃的周次 (评委分不为 NaN)
        # 注意：需要对应到 judge_scores 的列索引
        active_weeks = judge_scores.loc[:, name].dropna().index
        
        # 提取数据
        y_mean = df_mean.loc[name, active_weeks]
        y_std = df_std.loc[name, active_weeks]
        
        # 绘图
        plt.plot(active_weeks, y_mean, label=name, color=colors[idx], linewidth=2.5, marker='o', markersize=6)
        
        # 绘制阴影带 (Mean ± 1 Std)
        # clip(0, 1) 确保不超出 0%-100% 范围
        lower_bound = (y_mean - y_std).clip(lower=0)
        upper_bound = (y_mean + y_std).clip(upper=1)
        
        plt.fill_between(active_weeks, lower_bound, upper_bound, color=colors[idx], alpha=0.2)
        
        # 标注重点选手的最高点
        if name == highlight_name:
            max_idx = y_mean.idxmax()
            max_val = y_mean.max()
            plt.annotate(f'Peak: {max_val:.1%}', xy=(max_idx, max_val), xytext=(max_idx, max_val+0.05),
                         arrowprops=dict(facecolor='black', shrink=0.05), fontsize=10, fontweight='bold')

    plt.title(f'Estimated Fan Vote Share with Uncertainty (Mean ± 1 Std)\nHighlight: {highlight_name}', fontsize=16)
    plt.xlabel('Week', fontsize=12)
    plt.ylabel('Estimated Vote Share', fontsize=12)
    plt.ylim(0, 1.0) # 限制 y 轴在 0-100%
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0.)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
    
    # ========================================================
    # 视图 2: 选手分面详情图 (95% Credible Interval)
    # ========================================================
    # 为选中的选手每人画一张小图
    n_cols = 3
    n_rows = (len(selected_contestants) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i, name in enumerate(selected_contestants):
        ax = axes[i]
        active_weeks = judge_scores.loc[:, name].dropna().index
        
        # 提取数据
        y_mean = df_mean.loc[name, active_weeks]
        y_low = df_lower.loc[name, active_weeks] # 2.5% quantile
        y_high = df_upper.loc[name, active_weeks] # 97.5% quantile
        
        # 绘制均值线
        ax.plot(active_weeks, y_mean, color='teal', linewidth=2)
        
        # 绘制 95% 置信区间 (Credible Interval)
        ax.fill_between(active_weeks, y_low, y_high, color='teal', alpha=0.3, label='95% CI')
        
        # 绘制 50% 置信区间 (更深色，可选)
        y_low_50 = np.percentile(vote_samples[:, list(contestants).index(name), :], 25, axis=0)
        y_high_50 = np.percentile(vote_samples[:, list(contestants).index(name), :], 75, axis=0)
        # 注意：这里为了简化直接用了全局索引，实际需匹配 active_weeks
        # 重新提取对应周的 25/75 分位数
        c_idx = list(contestants).index(name)
        w_indices = [list(weeks).index(w) for w in active_weeks]
        y_low_50 = np.percentile(vote_samples[:, c_idx, w_indices], 25, axis=0)
        y_high_50 = np.percentile(vote_samples[:, c_idx, w_indices], 75, axis=0)
        
        ax.fill_between(active_weeks, y_low_50, y_high_50, color='teal', alpha=0.5, label='50% CI')

        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_ylim(0, 0.8) # 统一 Y 轴方便比较
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc='upper right')

    # 隐藏多余的子图
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
        
    fig.suptitle("Detailed Uncertainty Analysis: 95% & 50% Credible Intervals", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

class CounterfactualSimulator:
    """
    Q2 核心类：接收 Q1 的 MCMC 样本，模拟不同规则下的比赛结果。
    """
    def __init__(self, judge_scores, fan_vote_samples, contestants):
        # 强制转换评委分为浮点数，防止 TypeError
        # 使用 apply(pd.to_numeric) 比 astype(float) 更稳健，能处理非数字字符
        self.judge_scores = judge_scores.apply(pd.to_numeric, errors='coerce')
        self.fan_vote_samples = fan_vote_samples
        self.contestants = contestants
        self.weeks = judge_scores.index.tolist()
        self.n_samples = fan_vote_samples.shape[0]

    def simulate_season(self, rule_type='rank', judge_save=False):
        """
        模拟赛季进程：计算每个选手在每一种规则下被淘汰的概率
        """
        # 初始化淘汰计数器
        elimination_counts = {w: {c: 0 for c in self.contestants} for w in self.weeks}
        
        # 遍历每一个“平行宇宙”样本
        for i in range(self.n_samples):
            fan_votes_scenario = self.fan_vote_samples[i] 
            
            for w_idx, week in enumerate(self.weeks):
                # 1. 确定本周活跃选手
                active_c = self.judge_scores.loc[week].dropna().index.tolist()
                if len(active_c) <= 1: continue 
                
                # 2. 提取数据
                j_scores = self.judge_scores.loc[week, active_c].values
                c_indices = [self.contestants.index(c) for c in active_c]
                f_votes = fan_votes_scenario[c_indices, w_idx]
                
                # 3. 核心规则引擎
                if rule_type == 'rank':
                    # 排名法：(评委排名 + 粉丝排名)
                    r_judge = rankdata(-j_scores, method='min')
                    r_fan = rankdata(-f_votes, method='min')
                    total_score = r_judge + r_fan
                    
                    # 排序：总分越高(Rank值越大)越差
                    sorted_indices = np.argsort(total_score) 
                    bottom_1_idx = sorted_indices[-1] # 倒数第一
                    bottom_2_idx = sorted_indices[-2] # 倒数第二
                    
                else: # percentage
                    # 百分比法：(评委占比 + 粉丝占比)
                    j_sum = np.sum(j_scores)
                    f_sum = np.sum(f_votes)
                    p_judge = j_scores / j_sum if j_sum > 0 else np.zeros_like(j_scores)
                    p_fan = f_votes / f_sum if f_sum > 0 else np.zeros_like(f_votes)
                    
                    total_score = p_judge + p_fan
                    
                    # 排序：总百分比越小越差
                    sorted_indices = np.argsort(total_score)
                    bottom_1_idx = sorted_indices[0] # 分数最小的
                    bottom_2_idx = sorted_indices[1] # 分数第二小的

                # 4. 淘汰裁决
                eliminated_idx = -1
                
                if judge_save:
                    # 评委救济：倒数两名中，评委分低的走人
                    c1_name = active_c[bottom_1_idx]
                    c2_name = active_c[bottom_2_idx]
                    s1 = self.judge_scores.loc[week, c1_name]
                    s2 = self.judge_scores.loc[week, c2_name]
                    
                    if s1 < s2: eliminated_idx = bottom_1_idx
                    elif s2 < s1: eliminated_idx = bottom_2_idx
                    else: eliminated_idx = bottom_1_idx
                else:
                    eliminated_idx = bottom_1_idx
                
                eliminated_name = active_c[eliminated_idx]
                elimination_counts[week][eliminated_name] += 1

        # 转换为概率
        probs_df = pd.DataFrame(elimination_counts).T 
        probs_df = probs_df / self.n_samples
        return probs_df

class SensitivityAnalyzer:
    def __init__(self, simulator):
        self.sim = simulator
        
    def calculate_safety_margin(self, target_contestant, week, rule_type):
        """
        计算安全边际：正值代表安全（离淘汰线有多远），负值代表危险。
        """
        if week not in self.sim.judge_scores.index: return None, None
        active_c = self.sim.judge_scores.loc[week].dropna().index.tolist()
        if target_contestant not in active_c: return None, None
        
        j_scores = self.sim.judge_scores.loc[week, active_c].values
        w_idx = self.sim.weeks.index(week)
        c_indices = [self.sim.contestants.index(c) for c in active_c]
        
        # 使用 Q1 样本均值作为“基准情景”
        fan_votes_matrix = self.sim.fan_vote_samples[:, c_indices, w_idx]
        fan_mean = np.mean(fan_votes_matrix, axis=0)
        
        target_idx = active_c.index(target_contestant)
        
        if rule_type == 'rank':
            r_judge = rankdata(-j_scores, method='min')
            r_fan = rankdata(-fan_mean, method='min')
            total = r_judge + r_fan
            
            my_score = total[target_idx]
            worst_score = np.max(total) 
            # Margin = (最差分 - 我的分)。如果我分低(排名靠前)，Margin > 0，安全。
            margin = worst_score - my_score 
            return margin, "Rank Points"
            
        else: # percentage
            j_sum = np.sum(j_scores)
            f_sum = np.sum(fan_mean)
            p_judge = j_scores / j_sum if j_sum > 0 else np.zeros_like(j_scores)
            p_fan = fan_mean / f_sum if f_sum > 0 else np.zeros_like(fan_mean)
            total = p_judge + p_fan
            
            my_score = total[target_idx]
            worst_score = np.min(total)
            # Margin = (我的分 - 最差分)。如果我分高，Margin > 0，安全。
            margin = my_score - worst_score
            return margin, "Percentage Points"

def run_q2_analysis(judge_scores, vote_samples, contestants, target_star='Jerry Rice'):
    print(f"--- 启动 Q2 反事实模拟分析: {target_star} ---")
    
    # 【修复关键点 1】: 在入口处强制将 judge_scores 转换为数值类型
    # 这样后续的所有操作（包括 Sensitivity Analyzer 和 Class 内部）都安全了
    judge_scores_numeric = judge_scores.apply(pd.to_numeric, errors='coerce')
    
    # 1. 实例化模拟器 (传入清洗后的数据)
    sim = CounterfactualSimulator(judge_scores_numeric, vote_samples, contestants)
    
    # 2. 运行三种策略
    print("正在计算 [排名法] 结果...")
    res_rank = sim.simulate_season(rule_type='rank')
    
    print("正在计算 [百分比法] 结果...")
    res_percent = sim.simulate_season(rule_type='percentage')
    
    print("正在计算 [评委救济] 结果...")
    res_save = sim.simulate_season(rule_type='rank', judge_save=True)
    
    # 3. 可视化
    if target_star in contestants:
        weeks = res_rank.index
        # 提取该选手的当周被淘汰概率
        risk_rank = res_rank[target_star]
        risk_percent = res_percent[target_star]
        risk_save = res_save[target_star]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(weeks))
        width = 0.25
        
        # 绘制柱状图
        ax.bar(x - width, risk_rank, width, label='现有规则: 排名法', color='#3498db', alpha=0.9)
        ax.bar(x, risk_percent, width, label='反事实: 百分比法', color='#e74c3c', alpha=0.9)
        ax.bar(x + width, risk_save, width, label='改良: 评委救济', color='#2ecc71', alpha=0.9)
        
        ax.set_ylabel('当周被淘汰概率 (Prob. of Elimination)')
        ax.set_title(f'规则改变对 {target_star} 命运的影响', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Week {w}" for w in weeks])
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # 4. 数值结论
        print(f"\n【结论分析】{target_star}:")
        print(f"  - 排名法平均风险: {risk_rank.mean():.2%}")
        print(f"  - 百分比法平均风险: {risk_percent.mean():.2%}")
        
        # 5. 敏感性分析 (选取评委分最低的一周进行压力测试)
        analyzer = SensitivityAnalyzer(sim)
        
        # 【修复关键点 2】: 使用清洗后的 judge_scores_numeric 提取列
        valid_scores = judge_scores_numeric[target_star].dropna()
        
        if not valid_scores.empty:
            # 现在 valid_scores 全是 float，idxmin() 可以正常工作了
            min_score_week = valid_scores.idxmin() 
            
            mr, ur = analyzer.calculate_safety_margin(target_star, min_score_week, 'rank')
            mp, up = analyzer.calculate_safety_margin(target_star, min_score_week, 'percentage')
            
            print(f"\n【敏感性边界】在评委打分最低的 Week {min_score_week}:")
            print(f"  - 排名法安全边际: {mr:.2f} {ur} (正值表示安全)")
            print(f"  - 百分比法安全边际: {mp:.4f} {up} (正值表示安全)")
            
            if mp is not None and mp > 0 and mr > 0:
                print("  => 结论：依靠极高的粉丝得票，该选手在两种规则下均处于安全区。")
                if mp > 0.05: # 5% 的绝对优势
                    print("  => 发现：在百分比法下，巨额的粉丝票优势被进一步放大，使其更难被淘汰。")
        else:
            print(f"警告：无法找到 {target_star} 的有效评委评分记录。")
