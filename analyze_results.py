# -*- coding: utf-8 -*-
"""
实验结果批量分析脚本
====================
递归遍历 results/ 下所有实验单元的 final_evaluation.json，
提取「数据集 / 遗忘智能体 / 拓扑 / 遗忘方法」对应的关键指标，
汇总导出为一张总 CSV，并在控制台输出多组对比分析。

关键指标（取自每个 final_evaluation.json 的 metrics 字段）：
    overall_success_rate        总体成功率（%）
    forget_success_rate         被遗忘地图成功率（%）
    retained_success_rate       保留地图成功率（%）
    team_avg_reward             团队平均奖励
    avg_forgetting_completeness 平均遗忘完整度（取值 0~1，越接近 1 表示遗忘后策略越接近随机策略，遗忘越彻底）
    peak_gpu_mb / peak_ram_mb   显存 / 内存峰值

用法（项目根目录下执行）：
    python analyze_results.py
"""
import os
import csv
import json
import glob
import pickle

import numpy as np

# 结果根目录
RESULT_ROOT = "results"
# 汇总总表输出路径
SUMMARY_CSV = os.path.join(RESULT_ROOT, "all_results_summary.csv")


def parse_unit_path(path):
    """
    根据 final_evaluation.json 的相对路径解析实验维度。
    相对路径形如：grid_world-1234-1/fully_connected/complete/final_evaluation.json
    返回 (数据集, 遗忘智能体对外编号, 拓扑, 方法)。
    """
    rel = os.path.relpath(path, RESULT_ROOT)
    parts = rel.split(os.sep)
    exp_dir, topology, strategy = parts[0], parts[1], parts[2]

    # 总目录名按 '-' 分割：最后一段是编号，倒数第二段是批次标签，其余拼回数据集名
    tokens = exp_dir.split("-")
    forget_agent = tokens[-1]          # 1-based 对外编号
    dataset = "-".join(tokens[:-2])   # 去掉批次标签与编号
    return dataset, forget_agent, topology, strategy


def read_loss_stats(unit_dir):
    """
    读取单元内 agent_stats_N.pkl，统计损失曲线的最大值、
    末尾 10% 均值与非有限值数量，用于判断训练是否收敛平稳。
    """
    pkl_path = os.path.join(unit_dir, "agent_stats_N.pkl")
    if not os.path.exists(pkl_path):
        return None, None, None
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    all_loss = []
    agents = data.values() if isinstance(data, dict) else data
    for one in agents:
        if isinstance(one, dict):
            all_loss.extend(one.get("losses", []))
    if not all_loss:
        return None, None, None

    arr = np.array(all_loss, dtype=float)
    finite = np.isfinite(arr)
    tail = arr[-max(1, len(arr) // 10):]
    loss_max = float(arr[finite].max()) if finite.any() else None
    tail_finite = tail[np.isfinite(tail)]
    tail_mean = float(tail_finite.mean()) if tail_finite.size else None
    return loss_max, tail_mean, int((~finite).sum())


def collect_all():
    """遍历所有实验单元，读取指标并返回记录列表。"""
    records = []
    pattern = os.path.join(RESULT_ROOT, "*", "*", "*",
                           "final_evaluation.json")
    for path in sorted(glob.glob(pattern)):
        dataset, forget_agent, topology, strategy = parse_unit_path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        metrics = data.get("metrics", {})
        loss_max, loss_tail_mean, loss_nonfinite = read_loss_stats(
            os.path.dirname(path))
        records.append({
            "dataset": dataset,
            "forget_agent": forget_agent,
            "topology": topology,
            "strategy": strategy,
            "forget_maps": ";".join(str(m) for m in data.get("forget_maps", [])),
            "overall_success_rate": metrics.get("overall_success_rate"),
            "forget_success_rate": metrics.get("forget_success_rate"),
            "retained_success_rate": metrics.get("retained_success_rate"),
            "team_avg_reward": metrics.get("team_avg_reward"),
            "avg_forgetting_completeness": metrics.get("avg_forgetting_completeness"),
            "loss_max": loss_max,
            "loss_tail_mean": loss_tail_mean,
            "loss_nonfinite": loss_nonfinite,
            "peak_gpu_mb": metrics.get("peak_gpu_mb"),
            "peak_ram_mb": metrics.get("peak_ram_mb"),
        })
    return records


def export_csv(records):
    """把全部记录导出为 utf-8-sig 总 CSV，Excel 可直接打开。"""
    fields = ["dataset", "forget_agent", "topology", "strategy", "forget_maps",
              "overall_success_rate", "forget_success_rate",
              "retained_success_rate", "team_avg_reward",
              "avg_forgetting_completeness",
              "loss_max", "loss_tail_mean", "loss_nonfinite",
              "peak_gpu_mb", "peak_ram_mb"]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"汇总总表已导出：{SUMMARY_CSV}（共 {len(records)} 个实验单元）\n")


def _fmt(v, digits=2):
    """安全格式化数值，缺失值显示为 NA。"""
    return "NA" if v is None else f"{v:.{digits}f}"


def print_full_table(records):
    """打印全部单元的完整指标表。"""
    print("=" * 125)
    print(f"{'数据集':<16}{'遗忘者':<6}{'拓扑':<16}{'方法':<10}"
          f"{'总体%':<8}{'遗忘%':<8}{'保留%':<8}{'团队奖励':<10}"
          f"{'完整度':<8}{'显存MB':<9}{'内存MB':<9}")
    print("-" * 125)
    for r in records:
        print(f"{r['dataset']:<16}{r['forget_agent']:<6}{r['topology']:<16}"
              f"{r['strategy']:<10}{_fmt(r['overall_success_rate']):<8}"
              f"{_fmt(r['forget_success_rate']):<8}"
              f"{_fmt(r['retained_success_rate']):<8}"
              f"{_fmt(r['team_avg_reward'], 1):<10}"
              f"{_fmt(r['avg_forgetting_completeness'], 3):<8}"
              f"{_fmt(r['peak_gpu_mb'], 1):<9}{_fmt(r['peak_ram_mb'], 1):<9}")
    print("=" * 125 + "\n")


def print_loss_table(records):
    """打印各单元损失统计，判断收敛性与尖峰情况。"""
    print("=" * 95)
    print(f"{'实验单元':<55}{'损失最大值':>15}{'末尾均值':>12}{'非有限值':>9}")
    print("-" * 95)
    for r in records:
        unit = f"{r['dataset']}/{r['topology']}/{r['strategy']}"
        print(f"{unit:<55}{_fmt(r['loss_max']):>15}"
              f"{_fmt(r['loss_tail_mean']):>12}"
              f"{('NA' if r['loss_nonfinite'] is None else r['loss_nonfinite']):>9}")
    print("=" * 95 + "\n")


def group_compare(records, key_fields, title, value_field, digits=2):
    """按指定维度分组打印某指标的对比，便于快速看趋势。"""
    groups = {}
    for r in records:
        key = tuple(r[k] for k in key_fields)
        groups.setdefault(key, []).append(r[value_field])
    print(f"【{title}】（指标：{value_field}）")
    for key in sorted(groups):
        vals = [v for v in groups[key] if v is not None]
        mean = sum(vals) / len(vals) if vals else None
        print(f"  {' / '.join(key):<45} 均值={_fmt(mean, digits)}  n={len(vals)}")
    print()


def main():
    records = collect_all()
    if not records:
        print("未在 results 下找到任何实验单元，请先运行实验。")
        return

    export_csv(records)
    print_full_table(records)
    print_loss_table(records)

    # 维度对比 1：同一数据集+拓扑下，三种遗忘方法的完整度差异
    group_compare(records, ["dataset", "topology", "strategy"],
                  "三方法遗忘完整度对比", "avg_forgetting_completeness", 3)

    # 维度对比 2：同一数据集+方法下，四种拓扑的总体成功率
    group_compare(records, ["dataset", "strategy", "topology"],
                  "四拓扑总体成功率对比", "overall_success_rate", 2)

    # 维度对比 3：保留地图成功率（衡量遗忘对其余任务的副作用）
    group_compare(records, ["dataset", "topology", "strategy"],
                  "三方法保留地图成功率对比", "retained_success_rate", 2)


if __name__ == "__main__":
    main()
