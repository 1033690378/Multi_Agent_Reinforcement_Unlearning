# -*- coding: utf-8 -*-
"""
离线重画 / 补 CSV 脚本
======================
在不重新训练的前提下，依据 results 目录中已保存的
agent_stats_N.pkl、team_stats_N.pkl 重新绘制全部过程图，
并可顺带为历史结果补出 CSV 文件。

典型用途：
  · 历史结果想换语言/字体重新出图（如统一为英文 Times New Roman）；
  · 早期运行没有导出 CSV，事后补齐方便用 Excel/Origin 绘图；
  · 只针对某一个实验目录重画。

用法示例（在项目根目录下执行）：
    # 遍历 results 全部实验，用英文 Times New Roman 重新出图
    python replot_results.py
    # 重新出图并补 CSV
    python replot_results.py --with-csv
    # 只处理指定实验目录
    python replot_results.py --target "results/grid_world-1231-1/fully_connected"
    # 用中文重新出图
    python replot_results.py --figure-language zh
"""
import os
import sys
import argparse

# 脚本位于项目根目录，把当前目录加入模块搜索路径，保证能导入 maru 包
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from maru import (load_pickle, configure_figures,  # noqa: E402
                   plot_training_results, export_all_csv)


def find_experiment_dirs(results_root: str):
    """遍历结果根目录，返回所有含 agent_stats_N.pkl 的实验目录。"""
    dirs = []
    for current, _sub, files in os.walk(results_root):
        if "agent_stats_N.pkl" in files and "team_stats_N.pkl" in files:
            dirs.append(current)
    return sorted(dirs)


def replot_one(exp_dir: str, with_csv: bool) -> None:
    """对单个实验目录重新出图，并按需补 CSV。"""
    agent_stats = load_pickle(os.path.join(exp_dir, "agent_stats_N.pkl"))
    team_stats = load_pickle(os.path.join(exp_dir, "team_stats_N.pkl"))
    n_agents = len(agent_stats)

    # 遗忘地图列表仅用于图标题，优先从终值 JSON 读取
    forget_maps = []
    eval_json = os.path.join(exp_dir, "final_evaluation.json")
    details = None
    if os.path.exists(eval_json):
        import json
        with open(eval_json, "r", encoding="utf-8") as f:
            record = json.load(f)
        forget_maps = record.get("forget_maps", [])
        details = record.get("evaluation", None)

    # 重新绘制五张过程图（覆盖同名 PNG）
    plot_training_results(agent_stats, team_stats, forget_maps,
                          n_agents, save_dir=exp_dir)
    print(f"[重画] {exp_dir}")

    if with_csv:
        # 资源峰值若有 pkl 则一并写入 CSV
        resource = None
        resource_pkl = os.path.join(exp_dir, "resource_usage.pkl")
        if os.path.exists(resource_pkl):
            resource = load_pickle(resource_pkl)
        csv_paths = export_all_csv(
            agent_stats, team_stats, n_agents, exp_dir,
            resource=resource, details=details)
        print("        补 CSV：",
              ", ".join(os.path.basename(p) for p in csv_paths))


def main():
    parser = argparse.ArgumentParser(description="MARU 离线重画 / 补 CSV")
    parser.add_argument("--results", default=os.path.join(
        PROJECT_ROOT, "results"), help="结果根目录，默认 results")
    parser.add_argument("--target", default=None,
                        help="只处理指定的单个实验目录")
    parser.add_argument("--figure-language", default="en",
                        choices=["en", "zh"],
                        help="绘图语言：en=英文 Times New Roman（默认），zh=中文")
    parser.add_argument("--with-csv", action="store_true",
                        help="重新出图的同时补出 CSV 文件")
    args = parser.parse_args()

    # 统一配置字体与文本语言
    configure_figures(args.figure_language)

    # 确定待处理的实验目录集合
    if args.target:
        exp_dirs = [args.target]
    else:
        exp_dirs = find_experiment_dirs(args.results)

    if not exp_dirs:
        print("未找到含 agent_stats_N.pkl / team_stats_N.pkl 的实验目录。")
        return

    print(f"共发现 {len(exp_dirs)} 个实验目录，开始处理...\n")
    for exp_dir in exp_dirs:
        if not os.path.exists(os.path.join(exp_dir, "agent_stats_N.pkl")):
            print(f"[跳过] 目录缺少 pkl：{exp_dir}")
            continue
        replot_one(exp_dir, args.with_csv)

    print("\n全部处理完成。")


if __name__ == "__main__":
    main()
