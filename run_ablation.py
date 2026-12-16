# -*- coding: utf-8 -*-
"""
消融实验入口脚本
================
运行六组消融实验（完整系统 + 五个去模块变体），
统一使用固定遗忘地图与较短训练预算，汇总成功率、遗忘完整度与内存占用，
并保存结果与对比图。

用法示例（在项目根目录下执行）：
    python run_ablation.py
    python run_ablation.py --dataset grid_world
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

from maru import (build_ablation_matrix, MARUTrainer, set_seed,  # noqa: E402
                  configure_figures, MultiAgentEnvironment,
                  evaluate_agents, evaluate_forgetting_completeness,
                  plot_ablation_summary, export_all_csv, save_pickle)


def parse_args():
    parser = argparse.ArgumentParser(description="MARU 消融实验")
    parser.add_argument("--dataset", default="grid_world",
                        choices=["grid_world", "aircraft_landing", "multi_agent_N"],
                        help="数据集名称")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--figure-language", default="en",
                        choices=["en", "zh"],
                        help="绘图语言：en=英文 Times New Roman（默认），zh=中文")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"开始时间: {datetime.datetime.now()}")
    set_seed(args.seed)
    configure_figures(args.figure_language)

    # 构建六组消融配置，并统一数据集与绘图语言
    matrix = build_ablation_matrix()
    for cfg in matrix.values():
        cfg.dataset = args.dataset
        cfg.figure_language = args.figure_language

    base_result_dir = matrix["Full_System"].paths.ablation_result_dir()
    os.makedirs(base_result_dir, exist_ok=True)

    results = {}
    for exp_name, cfg in matrix.items():
        print(f"\n{'=' * 60}\n运行消融实验: {exp_name}\n{'=' * 60}")
        exp_dir = os.path.join(base_result_dir, exp_name)

        trainer = MARUTrainer(cfg, use_fixed_forget=True,
                              result_dir=exp_dir)
        agent_stats, team_stats, _ = trainer.train()

        # 独立评估环境，加载同一批地图
        eval_env = MultiAgentEnvironment(
            size=cfg.grid_size, n_ob=cfg.n_obstacles,
            n_agents=cfg.n_agents)
        if os.path.exists(cfg.map_json):
            eval_env.load_maps(cfg.map_json)

        # 综合成功率（遗忘地图为 1-based 固定列表）
        _, overall, forget_success = evaluate_agents(
            eval_env, trainer.agents, total_maps=len(eval_env.maps),
            eval_episodes=cfg.eval_episodes,
            max_steps=cfg.eval_max_steps,
            forget_maps=cfg.fixed_forget_map_ids,
            epsilon=cfg.eval_epsilon)

        # 遗忘完整度（地图为 0-based）
        zero_based = [m - 1 for m in cfg.fixed_forget_map_ids]
        completeness = evaluate_forgetting_completeness(
            trainer.agents, eval_env, zero_based,
            episodes=cfg.completeness_episodes,
            max_steps=cfg.max_steps_per_episode)
        avg_completeness = np.mean(
            [v for m in completeness.values() for v in m.values()])

        # 汇总为与原消融一致的结果结构
        results[exp_name] = {
            "ablation_config": cfg.to_dict(),
            "eval_overall_success": overall,
            "eval_forget_success": forget_success,
            "avg_forgetting_completeness": avg_completeness,
            "peak_gpu_mb": trainer.monitor.peak_gpu_mb,
            "peak_ram_mb": trainer.monitor.peak_ram_mb,
        }

        # 每个变体目录导出过程 CSV（资源峰值取自该变体监控器）
        export_all_csv(
            trainer.agent_stats, trainer.team_stats, cfg.n_agents,
            exp_dir,
            resource={"peak_gpu_mb": trainer.monitor.peak_gpu_mb,
                      "peak_ram_mb": trainer.monitor.peak_ram_mb})

    # 保存汇总结果与对比图
    save_pickle(results, os.path.join(base_result_dir,
                                      "ablation_summary.pkl"))
    plot_ablation_summary(results, base_result_dir)

    # 跨变体汇总 CSV：每个变体一行，便于直接画柱状对比
    summary_csv = os.path.join(base_result_dir, "ablation_summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "eval_overall_success",
                         "eval_forget_success",
                         "avg_forgetting_completeness",
                         "peak_gpu_mb", "peak_ram_mb"])
        for name, s in results.items():
            writer.writerow([
                name, float(s["eval_overall_success"]),
                float(s["eval_forget_success"]),
                float(s["avg_forgetting_completeness"]),
                float(s["peak_gpu_mb"]), float(s["peak_ram_mb"])])
    print("消融汇总 CSV 已导出：", summary_csv)

    # 打印核心指标汇总表
    print("\n" + "=" * 80)
    print(f"{'实验':<25}{'总体(%)':<12}{'遗忘(%)':<12}{'完整度':<12}{'内存(MB)':<12}")
    print("-" * 80)
    for name, s in results.items():
        print(f"{name:<25}{s['eval_overall_success']:<12.2f}"
              f"{s['eval_forget_success']:<12.2f}"
              f"{s['avg_forgetting_completeness']:<12.4f}"
              f"{s['peak_ram_mb']:<12.1f}")
    print("=" * 80)
    print(f"\n结束时间: {datetime.datetime.now()}")


if __name__ == "__main__":
    main()
