# -*- coding: utf-8 -*-
"""
CSV 导出模块
============
把训练过程数据与终值结果导出为通用 CSV 文件，便于在不依赖
PyTorch / maru 包的情况下，使用 Excel、Origin、pandas、R 等工具
重新绘图或做统计分析。

设计要点：
- 仅使用 Python 标准库 csv，零额外依赖；
- 自动处理 numpy 标量（np.float32/np.float64）与原生 int/float；
- 各序列长度不一致时按最大长度对齐，缺失位置留空；
- 文件以 utf-8-sig 编码写出，Excel 直接打开不乱码。

每个实验目录生成四个 CSV：
- curves.csv                  逐回合过程曲线（奖励/损失/步数/成功率/遗忘损失）
- forgetting_completeness.csv 每次遗忘的完整度（逐智能体）
- recovery_metrics.csv        每次恢复评估的奖励与成功率
- final_summary.csv           终值汇总（知识保持率、资源峰值，可选终值评估）
"""
import os
import csv

from .utils import ensure_dirs


def _num(value):
    """把 numpy / Python 数值安全转为 float；缺失或失败返回空字符串。"""
    if value is None:
        return ""
    try:
        return float(value)
    except (TypeError, ValueError):
        return ""


def _at(sequence, index):
    """按下标取数，越界或缺失返回空字符串。"""
    if index < len(sequence):
        return _num(sequence[index])
    return ""


def _agent_value(mapping, index):
    """
    从以智能体编号为键的字典取值。
    兼容整数键（pkl 保留 Python 类型）与字符串键（JSON 对象键恒为字符串）。
    """
    if not mapping:
        return ""
    if index in mapping:
        return _num(mapping[index])
    str_key = str(index)
    if str_key in mapping:
        return _num(mapping[str_key])
    return ""


def _open_csv(path):
    """打开一个用于写入的 CSV 文件，utf-8-sig 便于 Excel 识别。"""
    return open(path, "w", newline="", encoding="utf-8-sig")


def export_curves_csv(agent_stats: dict, team_stats: dict,
                      n_agents: int, save_dir: str) -> str:
    """
    导出逐回合过程曲线宽表。

    每行对应一个训练/恢复回合，列覆盖各智能体奖励、团队奖励、
    各智能体损失、遗忘损失、步数以及团队成功率。
    """
    path = os.path.join(save_dir, "curves.csv")
    # 各序列长度可能不同，取最大长度作为行数，缺失留空
    max_len = max(
        [len(team_stats["team_rewards"]), len(team_stats["success_rate"])]
        + [len(agent_stats[i]["episode_rewards"]) for i in range(n_agents)])

    header = ["episode"]
    header += [f"reward_agent_{i}" for i in range(n_agents)]
    header += ["reward_team"]
    header += [f"loss_agent_{i}" for i in range(n_agents)]
    header += [f"unlearn_loss_agent_{i}" for i in range(n_agents)]
    header += [f"steps_agent_{i}" for i in range(n_agents)]
    header += ["success_rate_team"]

    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx in range(max_len):
            row = [idx + 1]
            # 各智能体回合奖励
            row += [_at(agent_stats[i]["episode_rewards"], idx)
                    for i in range(n_agents)]
            # 团队奖励
            row += [_at(team_stats["team_rewards"], idx)]
            # 各智能体平均损失
            row += [_at(agent_stats[i]["losses"], idx)
                    for i in range(n_agents)]
            # 各智能体遗忘损失（通常仅执行遗忘的智能体有值）
            row += [_at(agent_stats[i]["unlearn_losses"], idx)
                    for i in range(n_agents)]
            # 各智能体回合步数
            row += [_at(agent_stats[i]["episode_steps"], idx)
                    for i in range(n_agents)]
            # 团队成功率（长度可能略短）
            row += [_at(team_stats["success_rate"], idx)]
            writer.writerow(row)
    return path


def export_completeness_csv(team_stats: dict, n_agents: int,
                            save_dir: str) -> str:
    """
    导出每次遗忘的完整度。

    forgetting_completeness 为列表，每个元素是
    {地图编号(0-based): {智能体编号: 完整度}} 结构，展开为逐行记录。
    """
    path = os.path.join(save_dir, "forgetting_completeness.csv")
    header = ["forget_event", "map"]
    header += [f"completeness_agent_{i}" for i in range(n_agents)]

    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for event, entry in enumerate(team_stats["forgetting_completeness"],
                                      start=1):
            # 一次评估可能包含多张地图，逐地图写一行
            for map_id, agent_values in entry.items():
                row = [event, map_id + 1]
                row += [_num(agent_values.get(i))
                        for i in range(n_agents)]
                writer.writerow(row)
    return path


def export_recovery_csv(team_stats: dict, n_agents: int,
                        save_dir: str) -> str:
    """
    导出每次恢复评估结果。

    recovery_metrics 为列表，每个元素含 avg_success_rate 与
    avg_rewards（逐智能体平均奖励）。
    """
    path = os.path.join(save_dir, "recovery_metrics.csv")
    header = ["recovery_event", "avg_success_rate"]
    header += [f"avg_reward_agent_{i}" for i in range(n_agents)]

    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for event, item in enumerate(team_stats["recovery_metrics"],
                                     start=1):
            row = [event, _num(item.get("avg_success_rate"))]
            avg_rewards = item.get("avg_rewards", {})
            row += [_num(avg_rewards.get(i)) for i in range(n_agents)]
            writer.writerow(row)
    return path


def export_final_csv(team_stats: dict, n_agents: int, save_dir: str,
                     resource: dict = None, details: dict = None) -> str:
    """
    导出终值汇总（单行宽表）。

    必含知识保持率（来自 team_stats["knowledge_retention"]）与资源峰值；
    若提供终值评估 details，则额外写入总体/遗忘/保留成功率与平均奖励。
    """
    path = os.path.join(save_dir, "final_summary.csv")
    retention = team_stats.get("knowledge_retention", {}) or {}
    resource = resource or {}

    header, values = [], []

    # 终值评估（运行时可提供）
    if details is not None:
        header += ["overall_success_rate", "forget_success_rate",
                   "retained_success_rate"]
        values += [_num(details.get("overall_success_rate")),
                   _num(details.get("forget_success_rate")),
                   _num(details.get("retained", {}).get("success_rate"))]
        header += [f"overall_avg_reward_agent_{i}" for i in range(n_agents)]
        values += [_agent_value(details.get("avg_rewards"), i)
                   for i in range(n_agents)]

    # 知识保持率（离线仅靠 pkl 也能得到）
    header += ["retention_success_rate", "retention_episodes"]
    values += [_num(retention.get("success_rate")),
               retention.get("episodes", "")]
    header += [f"retention_avg_reward_agent_{i}" for i in range(n_agents)]
    values += [_agent_value(retention.get("avg_rewards"), i)
               for i in range(n_agents)]

    # 资源峰值
    header += ["peak_gpu_mb", "peak_ram_mb"]
    values += [_num(resource.get("peak_gpu_mb")),
               _num(resource.get("peak_ram_mb"))]

    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(values)
    return path


def export_all_csv(agent_stats: dict, team_stats: dict, n_agents: int,
                   save_dir: str, resource: dict = None,
                   details: dict = None):
    """
    一次性导出全部四个 CSV，返回生成的文件路径列表。

    运行时可传入 resource 与 details；离线重画时仅传前两项也能
    导出过程曲线、完整度、恢复与知识保持相关数据。
    """
    ensure_dirs(save_dir)
    paths = [
        export_curves_csv(agent_stats, team_stats, n_agents, save_dir),
        export_completeness_csv(team_stats, n_agents, save_dir),
        export_recovery_csv(team_stats, n_agents, save_dir),
        export_final_csv(team_stats, n_agents, save_dir,
                         resource=resource, details=details),
    ]
    return paths
