# -*- coding: utf-8 -*-
"""
主实验入口脚本
================
运行多智能体强化遗忘（MARU）主实验：训练—遗忘—恢复闭环，
训练结束后在独立评估环境上做综合性能评估并绘制过程图。

支持：
  · 单拓扑 / all（一次跑完四种拓扑）；
  · 单种子 / 多种子（--seeds，自动跨 seed 计算均值±标准差并画误差棒图）；
  · 终值评估、配置快照、遗忘地图与知识保持率全部落盘。

用法示例（在项目根目录下执行）：
    # 单个拓扑、单种子
    python run_experiment.py --dataset grid_world --topology star --forget-agent 1
    # 一次跑完四种拓扑
    python run_experiment.py --topology all --forget-agent 1
    # 多种子（单拓扑）
    python run_experiment.py --topology star --seeds 42 43 44
    # 多种子 + 全部拓扑
    python run_experiment.py --topology all --seeds 42 43 44 --forget-agent 1

目录命名：
    单拓扑：results/数据集-拓扑-批次标签-编号，如 grid_world-star-1234-2
    all  ：results/数据集-批次标签-编号（总目录），其下按 4 种拓扑分子目录
    多种子时，每个拓扑目录下再按 seed_xxx 分子目录，并生成 aggregate_summary。
    编号为遗忘智能体的对外编号（代码索引 0-3 对应编号 1-4）。
"""
import os
import sys
import gc
import argparse
import datetime
import random

import numpy as np

# 脚本位于项目根目录，把当前目录加入模块搜索路径，保证能导入 maru 包
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import torch  # noqa: E402

from maru import (MARUConfig, MARUTrainer, set_seed,  # noqa: E402
                  configure_figures, MultiAgentEnvironment,
                  ImprovedReplayBuffer, EnhancedDQNAgent,
                  evaluate_agents, plot_training_results,
                  plot_multi_seed_summary, export_all_csv,
                  save_json, save_pickle, mean_std)
from maru.config import FORGET_STRATEGIES  # noqa: E402

# all 模式下需要依次运行的四种拓扑
ALL_TOPOLOGIES = ["fully_connected", "ring", "star", "grid"]

# 跨 seed / 跨拓扑汇总的统一标量指标键
METRIC_KEYS = [
    "overall_success_rate", "forget_success_rate",
    "retained_success_rate", "team_avg_reward",
    "avg_forgetting_completeness", "peak_gpu_mb", "peak_ram_mb",
]

# 画图用到的指标内部键（图面标签由 plotting 按当前语言翻译）
PLOT_METRIC_KEYS = [
    "overall_success_rate", "forget_success_rate",
    "retained_success_rate", "avg_forgetting_completeness",
]


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="MARU 主实验")
    parser.add_argument("--dataset", default="grid_world",
                        choices=["grid_world", "aircraft_landing", "multi_agent_N"],
                        help="数据集名称")
    parser.add_argument("--topology", default="fully_connected",
                        choices=["fully_connected", "ring", "star", "grid", "all"],
                        help="通信拓扑类型；all 表示一次跑完四种拓扑")
    parser.add_argument("--forget-mode", default="cascading",
                        choices=["single", "cascading", "consensus", "subset"],
                        help="多智能体遗忘模式")
    parser.add_argument("--n-agents", type=int, default=4,
                        help="智能体数量")
    parser.add_argument("--buffer", type=int, default=1000,
                        help="每个智能体回放缓冲区容量（限制内存）")
    parser.add_argument("--forget-agent", type=int, default=0,
                        help="执行遗忘的智能体索引（0-3）")
    parser.add_argument("--forget-strategy", default="all",
                        choices=["all", "complete", "partial", "gradual"],
                        help="源智能体遗忘方法：all=三种各跑一次对比（默认），或指定单种方法")
    parser.add_argument("--device", default=None,
                        help="强制指定运行设备，如 cpu 或 cuda")
    parser.add_argument("--seed", type=int, default=42,
                        help="单种子模式使用的随机种子")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="多种子列表，如 --seeds 42 43 44；给出后进入多种子模式")
    parser.add_argument("--figure-language", default="en",
                        choices=["en", "zh"],
                        help="绘图语言：en=英文 Times New Roman（默认），zh=中文")
    return parser.parse_args()


def flatten_metrics(details: dict, team_stats: dict,
                    resource: dict) -> dict:
    """
    把终值评估细节、团队统计与资源峰值整理成统一的扁平标量记录，
    便于跨 seed / 跨拓扑直接做均值方差。
    """
    # 团队平均奖励：对各智能体平均奖励再取均值
    team_avg_reward = float(np.mean(list(details["avg_rewards"].values())))

    # 平均遗忘完整度：展开所有遗忘地图、所有智能体的完整度
    comp_values = []
    for entry in team_stats.get("forgetting_completeness", []):
        for _, agent_dict in entry.items():
            comp_values.extend(agent_dict.values())
    avg_comp = float(np.mean(comp_values)) if comp_values else 0.0

    return {
        "overall_success_rate": float(details["overall_success_rate"]),
        "forget_success_rate": float(details["forget_success_rate"]),
        "retained_success_rate": float(details["retained"]["success_rate"]),
        "team_avg_reward": team_avg_reward,
        "avg_forgetting_completeness": avg_comp,
        "peak_gpu_mb": float(resource["peak_gpu_mb"]),
        "peak_ram_mb": float(resource["peak_ram_mb"]),
    }


def run_one(config: MARUConfig, topology: str, seed: int,
            result_dir: str, use_fixed_forget: bool):
    """
    运行单个拓扑、单个种子的完整流程：训练、独立评估、绘图与落盘。
    返回 (扁平标量记录, 完整评估细节)。
    """
    print(f"\n{'#' * 60}\n拓扑：{topology} | 种子：{seed}\n输出：{result_dir}\n{'#' * 60}")
    set_seed(seed)
    config.topology_type = topology

    # 训练—遗忘—恢复闭环
    trainer = MARUTrainer(config, use_fixed_forget=use_fixed_forget,
                          result_dir=result_dir)
    agent_stats, team_stats, forget_maps = trainer.train()

    # ---------------- 独立评估环境 ----------------
    eval_env = MultiAgentEnvironment(
        size=config.grid_size, n_ob=config.n_obstacles,
        n_agents=config.n_agents)
    if config.load_existing_maps and os.path.exists(config.map_json):
        eval_env.load_maps(config.map_json)

    # 从本次实验目录加载模型
    state_dim = eval_env.observation_space.shape[0]
    action_dim = eval_env.action_space.n
    eval_agents = []
    for i in range(config.n_agents):
        agent = EnhancedDQNAgent(
            state_dim, action_dim, ImprovedReplayBuffer(100),
            agent_id=i, config=config)
        model_path = os.path.join(result_dir, f"agent_{i}_final_N.pth")
        if os.path.exists(model_path):
            agent.model.load_state_dict(torch.load(model_path))
        eval_agents.append(agent)

    # 综合性能评估（含保留/遗忘分组细节）
    details = evaluate_agents(
        eval_env, eval_agents, total_maps=len(eval_env.maps),
        eval_episodes=config.eval_episodes,
        max_steps=config.eval_max_steps,
        forget_maps=forget_maps, epsilon=config.eval_epsilon,
        return_details=True)

    # 资源峰值
    resource = {"peak_gpu_mb": trainer.monitor.peak_gpu_mb,
                "peak_ram_mb": trainer.monitor.peak_ram_mb}

    # 知识保持率真正写入团队统计，并重新落盘
    team_stats["knowledge_retention"] = details["retained"]
    save_pickle(team_stats,
                os.path.join(result_dir, "team_stats_N.pkl"))

    # 过程图
    plot_training_results(agent_stats, team_stats, forget_maps,
                          config.n_agents, save_dir=result_dir)

    # 扁平标量记录
    flat = flatten_metrics(details, team_stats, resource)

    # ---------------- 终值评估落盘 ----------------
    save_json({
        "topology": topology,
        "seed": seed,
        "forget_maps": list(forget_maps),
        "evaluation": details,
        "resource": resource,
        "metrics": flat,
    }, os.path.join(result_dir, "final_evaluation.json"))

    # ---------------- 配置快照落盘 ----------------
    snapshot = config.to_dict()
    snapshot["runtime_seed"] = seed
    snapshot["runtime_topology"] = topology
    save_json(snapshot, os.path.join(result_dir, "config_snapshot.json"))

    # ---------------- CSV 导出（便于 Excel/Origin/pandas 离线绘图） ----------------
    csv_paths = export_all_csv(
        agent_stats, team_stats, config.n_agents, result_dir,
        resource=resource, details=details)
    print("CSV 已导出：", ", ".join(os.path.basename(p) for p in csv_paths))

    return flat, details


def build_aggregate(records: list, out_dir: str, label: str):
    """
    对同一拓扑的多个 seed 记录计算均值±标准差，
    保存 aggregate_summary.json，并绘制单拓扑误差棒图。
    返回 (聚合字典, 均值扁平记录)。
    """
    aggregate = {}
    mean_flat = {}
    for key in METRIC_KEYS:
        mean, std = mean_std([r[key] for r in records])
        aggregate[key] = {"mean": mean, "std": std}
        mean_flat[key] = mean

    save_json({"seeds": records, "metrics": aggregate},
              os.path.join(out_dir, "aggregate_summary.json"))

    # 单拓扑图：每个指标一个柱子，误差棒为跨 seed 标准差
    plot_metrics = {}
    for key in PLOT_METRIC_KEYS:
        plot_metrics[key] = {
            "means": [aggregate[key]["mean"]],
            "stds": [aggregate[key]["std"]]}
    plot_multi_seed_summary(
        plot_metrics, [label], out_dir,
        file_name=f"aggregate_{label}.png",
        title_key="title_multi_seed")

    return aggregate, mean_flat


def pick_shared_maps(config: MARUConfig) -> list:
    """随机选取一组遗忘地图（数量在 forget_min/max 之间），供 all 模式共享。"""
    n_forget = random.randint(config.forget_min, config.forget_max)
    return sorted(random.sample(range(1, 20), n_forget))


def _run_strategy(config, topology, seeds, strat_dir, is_all, strategy):
    """
    在指定拓扑、指定源遗忘策略下，处理单/多种子并落盘到 strat_dir。
    返回供汇总使用的字典（含均值与标准差）。
    """
    os.makedirs(strat_dir, exist_ok=True)
    # 指定源智能体本次使用的遗忘方法
    config.source_forget_strategy = strategy
    use_fixed = is_all  # all 拓扑模式四拓扑共享遗忘地图；单拓扑保持随机

    if len(seeds) == 1:
        # all 单种子：先随机一组共享地图
        if is_all:
            config.fixed_forget_map_ids = pick_shared_maps(config)
        flat, _ = run_one(config, topology, seeds[0], strat_dir, use_fixed)
        stds = {key: 0.0 for key in METRIC_KEYS}
    else:
        # 多种子
        records = []
        for seed in seeds:
            if is_all:
                # 每个 seed 独立随机一组共享地图（该 seed 内四拓扑共享）
                config.fixed_forget_map_ids = pick_shared_maps(config)
            seed_dir = os.path.join(strat_dir, f"seed_{seed}")
            flat, _ = run_one(config, topology, seed, seed_dir, use_fixed)
            records.append(flat)

        aggregate, mean_flat = build_aggregate(records, strat_dir, topology)
        flat = mean_flat
        stds = {key: aggregate[key]["std"] for key in METRIC_KEYS}

    # 显式释放本单元的环境、智能体、缓冲区等大对象，并清空 CUDA 缓存，
    # 防止同进程连跑时内存只增不减导致 OOM（退出码 137）
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"flat": flat, "stds": stds}


def run_unit(config, topology, seeds, unit_dir, is_all, strategies):
    """
    运行一个拓扑单元：
      · 单策略：结果直接写 unit_dir（兼容旧目录结构）；
      · 多策略（all）：在 unit_dir 下按策略分子目录，并做策略级汇总。
    返回供跨拓扑汇总使用的字典（默认取 complete 策略代表该拓扑）。
    """
    os.makedirs(unit_dir, exist_ok=True)

    if len(strategies) == 1:
        return _run_strategy(config, topology, seeds, unit_dir,
                             is_all, strategies[0])

    # 三种方法各跑一次，分别落到策略子目录
    strategy_outputs = {}
    for strategy in strategies:
        print(f"\n{'=' * 60}\n源遗忘方法：{strategy}\n{'=' * 60}")
        strat_dir = os.path.join(unit_dir, strategy)
        strategy_outputs[strategy] = _run_strategy(
            config, topology, seeds, strat_dir, is_all, strategy)

    # 拓扑内三种方法对比汇总
    summarize_strategies(strategy_outputs, unit_dir)

    # 跨拓扑汇总以 complete 作为该拓扑代表（缺失则取第一个策略）
    primary = "complete" if "complete" in strategy_outputs else strategies[0]
    return strategy_outputs[primary]


def summarize_strategies(strategy_outputs: dict, out_dir: str):
    """
    拓扑内三种遗忘方法汇总：保存 strategy_summary.json，
    并绘制带误差棒的方法对比图。
    strategy_outputs: {方法: {"flat": 均值记录, "stds": 各指标标准差}}
    """
    labels = list(strategy_outputs.keys())
    summary = {}
    plot_metrics = {}

    for key in METRIC_KEYS:
        means = [strategy_outputs[s]["flat"][key] for s in labels]
        stds = [strategy_outputs[s]["stds"][key] for s in labels]
        summary[key] = {"means": means, "stds": stds}

    for key in PLOT_METRIC_KEYS:
        plot_metrics[key] = summary[key]

    save_json({"strategies": labels, "metrics": summary},
              os.path.join(out_dir, "strategy_summary.json"))
    plot_multi_seed_summary(
        plot_metrics, labels, out_dir,
        file_name="strategy_comparison.png",
        title_key="title_multi_seed")


def summarize_topologies(unit_outputs: dict, out_dir: str):
    """
    跨拓扑汇总：保存 cross_topology_summary.json，并绘制带误差棒的拓扑对比图。
    unit_outputs: {拓扑: {"flat": 均值记录, "stds": 各指标标准差}}
    """
    labels = list(unit_outputs.keys())
    summary = {}
    plot_metrics = {}

    for key in METRIC_KEYS:
        means = [unit_outputs[t]["flat"][key] for t in labels]
        stds = [unit_outputs[t]["stds"][key] for t in labels]
        summary[key] = {"means": means, "stds": stds}

    for key in PLOT_METRIC_KEYS:
        plot_metrics[key] = summary[key]

    save_json({"topologies": labels, "metrics": summary},
              os.path.join(out_dir, "cross_topology_summary.json"))
    plot_multi_seed_summary(
        plot_metrics, labels, out_dir,
        file_name="cross_topology_comparison.png",
        title_key="title_multi_seed")


def main():
    args = parse_args()
    print(f"开始时间: {datetime.datetime.now()}")

    seeds = args.seeds if args.seeds else [args.seed]

    # 构建主实验配置
    config = MARUConfig(
        dataset=args.dataset,
        topology_type=args.topology if args.topology != "all"
        else "fully_connected",
        forget_mode=args.forget_mode,
        n_agents=args.n_agents,
        buffer_capacity=args.buffer,
        agent_to_forget_ids=[args.forget_agent],
        device=args.device,
        figure_language=args.figure_language,
    )
    # 配置绘图字体与文本语言（英文 Times New Roman / 中文微软雅黑）
    configure_figures(args.figure_language)

    # 源遗忘方法列表：all 表示三种方法各跑一次，否则只跑指定方法
    strategies = (FORGET_STRATEGIES if args.forget_strategy == "all"
                  else [args.forget_strategy])

    if args.topology == "all":
        base_dir = config.all_experiment_dir()
        os.makedirs(base_dir, exist_ok=True)
        unit_outputs = {}
        for topology in ALL_TOPOLOGIES:
            unit_outputs[topology] = run_unit(
                config, topology, seeds,
                os.path.join(base_dir, topology), is_all=True,
                strategies=strategies)
        # 顶层跨拓扑汇总
        summarize_topologies(unit_outputs, base_dir)
    else:
        unit_dir = config.experiment_dir()
        run_unit(config, args.topology, seeds, unit_dir, is_all=False,
                 strategies=strategies)

    print(f"\n结束时间: {datetime.datetime.now()}")


if __name__ == "__main__":
    main()
