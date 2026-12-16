# -*- coding: utf-8 -*-
"""
绘图模块
========
将训练过程中的奖励、损失、成功率、遗忘完整度、步数
绘制成过程曲线并保存为图片，便于论文配图与结果分析。

支持中英文切换：英文使用 Times New Roman（默认，适配英文论文与
无中文字体的 Linux 服务器），中文使用微软雅黑。
服务器无显示环境时使用 Agg 后端，仅保存文件不弹窗。
"""
import os
import matplotlib
# 无显示环境自动使用非交互后端
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .utils import setup_figure_font

# ----------------------------------------------------------------------
# 绘图语言状态与文本字典
# ----------------------------------------------------------------------
# 当前绘图语言（模块级全局，与 matplotlib 全局 rcParams 保持一致）
_LANG = "en"

# 全部图面文本的中英对照；带变量的用 {占位符} 配合 format
_TEXT = {
    # 公共轴标签
    "episode": {"zh": "训练轮次", "en": "Episode"},
    "reward": {"zh": "奖励值", "en": "Reward"},
    "loss": {"zh": "损失值", "en": "Loss"},
    "success": {"zh": "成功率", "en": "Success Rate"},
    "steps": {"zh": "步数", "en": "Steps"},
    # 奖励图
    "agent_reward": {"zh": "Agent {i} 奖励值", "en": "Agent {i} Reward"},
    "team_reward": {"zh": "团队总奖励", "en": "Team Reward"},
    "title_reward": {
        "zh": "多智能体奖励对比 (N={n}, 遗忘地图: {maps})",
        "en": "Multi-Agent Reward Comparison (N={n}, Forgotten Maps: {maps})"},
    # 损失图
    "agent_loss": {"zh": "Agent {i} 损失值", "en": "Agent {i} Loss"},
    "title_loss": {
        "zh": "多智能体损失对比 (N={n}, 遗忘地图: {maps})",
        "en": "Multi-Agent Loss Comparison (N={n}, Forgotten Maps: {maps})"},
    # 成功率图
    "title_success": {
        "zh": "任务成功率变化 (N={n}, 遗忘地图: {maps})",
        "en": "Task Success Rate (N={n}, Forgotten Maps: {maps})"},
    # 遗忘完整度图
    "forget_map_index": {"zh": "遗忘地图序号",
                         "en": "Forgotten Map Index"},
    "completeness": {"zh": "遗忘完整度", "en": "Forgetting Completeness"},
    "title_completeness": {
        "zh": "遗忘完整度对比 (N={n})",
        "en": "Forgetting Completeness Comparison (N={n})"},
    # 步数图
    "agent_steps": {"zh": "Agent {i} 步数", "en": "Agent {i} Steps"},
    "title_steps": {
        "zh": "每轮训练步数变化 (N={n}, 遗忘地图: {maps})",
        "en": "Training Steps per Episode (N={n}, Forgotten Maps: {maps})"},
    # 消融图
    "overall_success": {"zh": "总体成功率", "en": "Overall Success Rate"},
    "forget_success": {"zh": "遗忘地图成功率",
                       "en": "Forgotten Map Success Rate"},
    "success_rate_pct": {"zh": "成功率 (%)", "en": "Success Rate (%)"},
    "title_ablation": {"zh": "消融实验成功率对比",
                       "en": "Ablation Success Rate Comparison"},
    # 多种子汇总
    "title_multi_seed": {"zh": "多种子实验汇总（均值±标准差）",
                         "en": "Multi-Seed Summary (Mean ± Std)"},
    # 指标内部键到图面名的映射（供多种子/跨拓扑图）
    "overall_success_rate": {"zh": "总体成功率 (%)",
                             "en": "Overall Success Rate (%)"},
    "forget_success_rate": {"zh": "遗忘地图成功率 (%)",
                            "en": "Forgotten Map Success Rate (%)"},
    "retained_success_rate": {"zh": "保留地图成功率 (%)",
                              "en": "Retained Success Rate (%)"},
    "avg_forgetting_completeness": {"zh": "平均遗忘完整度",
                                    "en": "Avg. Forgetting Completeness"},
}


def set_plot_language(language: str = "en") -> None:
    """设置当前绘图语言。"""
    global _LANG
    _LANG = "en" if language == "en" else "zh"


def configure_figures(language: str = "en") -> None:
    """统一配置绘图字体与文本语言，入口脚本只需调用一次。"""
    setup_figure_font(language)
    set_plot_language(language)


def _t(key: str, **kwargs) -> str:
    """按当前语言取文本，必要时填入变量。"""
    text = _TEXT[key][_LANG]
    return text.format(**kwargs) if kwargs else text


def metric_label(metric_key: str) -> str:
    """把指标内部键翻译为当前语言的图面标签。"""
    return _t(metric_key)


def plot_training_results(agent_stats: dict, team_stats: dict,
                          forget_map_ids, n_agents: int,
                          save_dir: str) -> None:
    """绘制并保存五张训练过程图。"""
    os.makedirs(save_dir, exist_ok=True)
    # 回合序号以团队奖励长度为准
    episodes = list(range(1, len(team_stats["team_rewards"]) + 1))

    # 1) 奖励对比图
    plt.figure(figsize=(14, 7))
    for i in range(n_agents):
        rewards = agent_stats[i]["episode_rewards"]
        if rewards:
            plt.plot(range(1, len(rewards) + 1), rewards,
                     label=_t("agent_reward", i=i), alpha=0.7)
    plt.plot(episodes, team_stats["team_rewards"],
             label=_t("team_reward"), alpha=0.9, linewidth=2)
    plt.xlabel(_t("episode"))
    plt.ylabel(_t("reward"))
    plt.title(_t("title_reward", n=n_agents, maps=forget_map_ids))
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "rewards_comparison_N.png"),
                bbox_inches="tight")
    plt.close()

    # 2) 损失对比图
    plt.figure(figsize=(14, 7))
    for i in range(n_agents):
        losses = agent_stats[i]["losses"]
        if losses:
            plt.plot(range(1, len(losses) + 1), losses,
                     label=_t("agent_loss", i=i), alpha=0.7)
    plt.xlabel(_t("episode"))
    plt.ylabel(_t("loss"))
    plt.title(_t("title_loss", n=n_agents, maps=forget_map_ids))
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "losses_comparison_N.png"),
                bbox_inches="tight")
    plt.close()

    # 3) 成功率变化图
    success = team_stats["success_rate"]
    min_len = min(len(success), len(episodes))
    plt.figure(figsize=(12, 6))
    plt.plot(episodes[:min_len], success[:min_len], label=_t("success"))
    plt.xlabel(_t("episode"))
    plt.ylabel(_t("success"))
    plt.title(_t("title_success", n=n_agents, maps=forget_map_ids))
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "success_rate_N.png"),
                bbox_inches="tight")
    plt.close()

    # 4) 遗忘完整度图
    comp_data = team_stats["forgetting_completeness"]
    if comp_data:
        plt.figure(figsize=(12, 6))
        for i in range(n_agents):
            agent_comp = []
            for entry in comp_data:
                for _, agents_comp in entry.items():
                    if i in agents_comp:
                        agent_comp.append(agents_comp[i])
            if agent_comp:
                plt.plot(range(1, len(agent_comp) + 1), agent_comp,
                         label=f"Agent {i}", marker="o", alpha=0.7)
        plt.xlabel(_t("forget_map_index"))
        plt.ylabel(_t("completeness"))
        plt.title(_t("title_completeness", n=n_agents))
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, "forgetting_completeness_N.png"),
                    bbox_inches="tight")
        plt.close()

    # 5) 每回合步数图
    plt.figure(figsize=(14, 7))
    for i in range(n_agents):
        step_data = agent_stats[i]["episode_steps"]
        if step_data:
            plt.plot(range(1, len(step_data) + 1), step_data,
                     label=_t("agent_steps", i=i), alpha=0.7)
    plt.xlabel(_t("episode"))
    plt.ylabel(_t("steps"))
    plt.title(_t("title_steps", n=n_agents, maps=forget_map_ids))
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "steps_plot_N.png"),
                bbox_inches="tight")
    plt.close()


def plot_ablation_summary(results: dict, save_dir: str) -> None:
    """
    绘制消融实验对比柱状图：总体成功率、遗忘地图成功率。
    results: {实验名称: 统计字典}
    """
    import numpy as np
    os.makedirs(save_dir, exist_ok=True)
    names = list(results.keys())
    overall = [results[n].get("eval_overall_success", 0) for n in names]
    forget = [results[n].get("eval_forget_success", 0) for n in names]

    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, overall, width, label=_t("overall_success"))
    plt.bar(x + width / 2, forget, width, label=_t("forget_success"))
    plt.xticks(x, names, rotation=20, ha="right")
    plt.ylabel(_t("success_rate_pct"))
    plt.title(_t("title_ablation"))
    plt.legend()
    plt.grid(True, axis="y")
    plt.savefig(os.path.join(save_dir, "ablation_success_comparison.png"),
                bbox_inches="tight")
    plt.close()


def plot_multi_seed_summary(metrics: dict, labels, save_dir: str,
                            file_name: str = "multi_seed_summary.png",
                            title_key: str = "title_multi_seed") -> None:
    """
    绘制跨配置（如四种拓扑）多指标的带误差棒柱状图。

    metrics: {指标内部键: {"means": [各配置均值], "stds": [各配置标准差]}}
    labels : x 轴分类名列表（如拓扑名）
    """
    import numpy as np
    os.makedirs(save_dir, exist_ok=True)

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5.2 * n_metrics, 5),
                             squeeze=False)
    x = np.arange(len(labels))
    # 协调配色
    colors = ["#4C72B0", "#DD8452", "#55A467", "#C44E52"]

    for ax, (metric_key, data), color in zip(
            axes[0], metrics.items(), colors):
        ax.bar(x, data["means"], yerr=data["stds"], capsize=5,
               color=color, alpha=0.85, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(metric_label(metric_key))
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(_t(title_key))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(save_dir, file_name), bbox_inches="tight")
    plt.close()
