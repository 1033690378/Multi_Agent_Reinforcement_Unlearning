# -*- coding: utf-8 -*-
"""
消融实验入口脚本（升级版）
==========================
1. 多数据集：--dataset 可指定单个数据集，或取 all 一次顺序跑完
   grid_world 与 aircraft_landing，两个数据集自动分目录、互不覆盖。
2. 三方法 × 六变体：在 complete / partial / gradual 每一种源遗忘方法下，
   各运行「完整系统 + 五个去模块变体」，即每个数据集共 3×6=18 次训练。

目录结构：
    results/ablation_results_N_<数据集>/<方法>/<变体>/
    每个方法目录下有该方法 6 变体对比图；数据集根目录有 18 条目的总览图、
    pkl 与汇总 CSV。

用法示例（项目根目录下执行）：
    python run_ablation.py                      # 默认 all，跑完两个数据集
    python run_ablation.py --dataset grid_world
    python run_ablation.py --dataset aircraft_landing --figure-language en
"""
import os
import sys
import csv
import argparse
import datetime

# 脚本位于项目根目录，把当前目录加入模块搜索路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np  # noqa: E402

from maru import (build_ablation_matrix, safe_dir_name, MARUTrainer, set_seed,  # noqa: E402
                  configure_figures, MultiAgentEnvironment,
                  evaluate_agents, evaluate_forgetting_completeness,
                  plot_ablation_summary, export_all_csv, save_pickle)
from maru.config import FORGET_STRATEGIES  # noqa: E402

# all 模式下默认顺序跑完的数据集
ALL_DATASETS = ["grid_world", "aircraft_landing"]


def parse_args():
    """解析消融实验命令行参数。"""
    parser = argparse.ArgumentParser(
        description="MARU 消融实验（三方法 × 六变体）")
    parser.add_argument("--dataset", default="all",
                        choices=["grid_world", "aircraft_landing",
                                 "multi_agent_N", "all"],
                        help="数据集名称；all=顺序跑完两个数据集并自动分目录")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--figure-language", default="en",
                        choices=["en", "zh"],
                        help="绘图语言：en=英文 Times New Roman（默认），zh=中文")
    return parser.parse_args()


def run_one_dataset(dataset, args):
    """对单个数据集执行三方法 × 六变体的完整消融流程。"""
    # 该数据集专属根目录，避免不同数据集结果互相覆盖
    base_result_dir = os.path.join(
        "results", f"ablation_results_N_{dataset}")
    os.makedirs(base_result_dir, exist_ok=True)

    all_results = {}        # 18 个条目总结果（用于顶层总览）
    for strategy in FORGET_STRATEGIES:
        # 每个方法独立构建一份 6 变体配置，避免配置相互污染
        matrix = build_ablation_matrix()
        for cfg in matrix.values():
            cfg.dataset = dataset
            cfg.figure_language = args.figure_language
            # 关键：设置本次源智能体使用的遗忘方法
            cfg.source_forget_strategy = strategy

        strategy_dir = os.path.join(base_result_dir, strategy)
        os.makedirs(strategy_dir, exist_ok=True)
        strategy_results = {}   # 该方法下 6 变体结果

        for exp_name, cfg in matrix.items():
            print(f"\n{'=' * 60}")
            print(f"数据集 {dataset} | 方法 {strategy} | 变体 {exp_name}")
            print('=' * 60)
            # 目录名净化：变体显示名 W/O_Distillation 含斜杠，直接拼接会被
            # 当成路径分隔符，这里转为 W-O_Distillation 再作为单个目录
            exp_dir = os.path.join(strategy_dir, safe_dir_name(exp_name))

            # 训练—遗忘—恢复
            trainer = MARUTrainer(cfg, use_fixed_forget=True,
                                  result_dir=exp_dir)
            trainer.train()

            # 独立评估环境，加载同一批地图
            eval_env = MultiAgentEnvironment(
                size=cfg.grid_size, n_ob=cfg.n_obstacles,
                n_agents=cfg.n_agents)
            if os.path.exists(cfg.map_json):
                eval_env.load_maps(cfg.map_json)

            # 综合成功率（固定遗忘地图为 1-based）
            _, overall, forget_success = evaluate_agents(
                eval_env, trainer.agents, total_maps=len(eval_env.maps),
                eval_episodes=cfg.eval_episodes,
                max_steps=cfg.eval_max_steps,
                forget_maps=cfg.fixed_forget_map_ids,
                epsilon=cfg.eval_epsilon)

            # 遗忘完整度（地图转 0-based）
            zero_based = [m - 1 for m in cfg.fixed_forget_map_ids]
            completeness = evaluate_forgetting_completeness(
                trainer.agents, eval_env, zero_based,
                episodes=cfg.completeness_episodes,
                max_steps=cfg.max_steps_per_episode)
            avg_completeness = np.mean(
                [v for one in completeness.values() for v in one.values()])

            record = {
                "strategy": strategy,
                "variant": exp_name,
                "ablation_config": cfg.to_dict(),
                "eval_overall_success": overall,
                "eval_forget_success": forget_success,
                "avg_forgetting_completeness": avg_completeness,
                "peak_gpu_mb": trainer.monitor.peak_gpu_mb,
                "peak_ram_mb": trainer.monitor.peak_ram_mb,
            }
            all_results[f"{strategy}__{exp_name}"] = record
            strategy_results[exp_name] = record

            # 该变体目录导出过程 CSV（资源峰值取自该变体监控器）
            export_all_csv(
                trainer.agent_stats, trainer.team_stats, cfg.n_agents,
                exp_dir,
                resource={"peak_gpu_mb": trainer.monitor.peak_gpu_mb,
                          "peak_ram_mb": trainer.monitor.peak_ram_mb})

        # 该方法的 6 变体对比图（放在方法目录）
        plot_ablation_summary(strategy_results, strategy_dir)

    # 顶层总览：18 条目 pkl 与对比图
    save_pickle(all_results,
                os.path.join(base_result_dir, "ablation_summary.pkl"))
    plot_ablation_summary(all_results, base_result_dir)

    # 跨方法×变体汇总 CSV：每个变体一行，含方法与变体两列
    summary_csv = os.path.join(base_result_dir, "ablation_summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "variant", "eval_overall_success",
                         "eval_forget_success",
                         "avg_forgetting_completeness",
                         "peak_gpu_mb", "peak_ram_mb"])
        for rec in all_results.values():
            writer.writerow([
                rec["strategy"], rec["variant"],
                float(rec["eval_overall_success"]),
                float(rec["eval_forget_success"]),
                float(rec["avg_forgetting_completeness"]),
                float(rec["peak_gpu_mb"]),
                float(rec["peak_ram_mb"])])
    print("\n消融汇总 CSV 已导出：", summary_csv)

    # 打印核心指标汇总表
    print("\n" + "=" * 95)
    print(f"{'方法':<12}{'变体':<28}{'总体(%)':<10}{'遗忘(%)':<10}"
          f"{'完整度':<10}{'内存(MB)':<10}")
    print("-" * 95)
    for rec in all_results.values():
        print(f"{rec['strategy']:<12}{rec['variant']:<28}"
              f"{rec['eval_overall_success']:<10.2f}"
              f"{rec['eval_forget_success']:<10.2f}"
              f"{rec['avg_forgetting_completeness']:<10.4f}"
              f"{rec['peak_ram_mb']:<10.1f}")
    print("=" * 95)


def main():
    """消融实验总入口。"""
    args = parse_args()
    print(f"开始时间: {datetime.datetime.now()}")
    set_seed(args.seed)
    configure_figures(args.figure_language)

    # all 时顺序跑完两个数据集，否则只跑指定数据集
    datasets = ALL_DATASETS if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        run_one_dataset(dataset, args)

    print(f"\n全部结束时间: {datetime.datetime.now()}")


if __name__ == "__main__":
    main()
