# -*- coding: utf-8 -*-
"""
实验结果综合展示图脚本
======================
直接读取 results/ 下所有实验单元的 final_evaluation.json，
参考 images/ 中的图表风格，生成多种类型的结果展示图。

三种输出风格（--style）：
    zh_color  中文彩色版（自己看用）
    en_color  英文彩色版（论文用，Times New Roman）
    en_bw     英文黑白版（论文用，灰度 + 填充纹理/线型/标记区分，适配黑白印刷）

生成的图表类型（每个数据集一组）：
    1  总体成功率分组柱状图      2  遗忘地图成功率柱状图
    3  保留地图成功率柱状图      4  团队平均奖励柱状图
    5  遗忘完整度热力图          6  遗忘完整度箱线图
    7  综合性能雷达图            8  遗忘效果-性能权衡散点图
    9  资源占用对比图           10  拓扑分组成功率折线图
    11 遗忘位置影响图（仅多位置数据集）

用法（项目根目录）：
    python make_report_figures.py --style en_color
    python make_report_figures.py --style zh_color
    python make_report_figures.py --style en_bw
    python make_report_figures.py --style all          # 一次生成三种
    python make_report_figures.py --dataset grid_world --style en_bw
"""
import os
import sys
import json
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 固定拓扑与方法的标准顺序
TOPO_ORDER = ["fully_connected", "ring", "star", "grid"]
STRATEGY_ORDER = ["complete", "partial", "gradual"]

# ----------------------------------------------------------------------
# 中英文字典：所有图面文字统一维护，key 为内部标识
# ----------------------------------------------------------------------
TEXT = {
    "en": {
        "overall_success": "Overall Success Rate",
        "forget_success": "Forgotten-Map Success Rate",
        "retained_success": "Retained-Map Success Rate",
        "team_reward": "Team Avg Reward",
        "completeness": "Forgetting Completeness",
        "ram_mb": "Memory (MB)",
        "gpu_mb": "GPU Memory (MB)",
        "topology": "Topology",
        "strategy": "Strategy",
        "pct": "Success Rate (%)",
        "completeness_label": "Completeness",
        "position": "Forgotten Agent",
        "t_overall_bar": "Overall Success Rate (Grouped by Topology)",
        "t_forget_bar": "Forgotten-Map Success Rate",
        "t_retained_bar": "Retained-Map Success Rate",
        "t_reward_bar": "Team Average Reward",
        "t_heatmap": "Forgetting Completeness Heatmap",
        "t_box": "Forgetting Completeness Distribution",
        "t_radar": "Overall Performance Radar (Normalized)",
        "t_scatter": "Forgetting Effect–Performance Trade-off",
        "t_resource": "Resource Usage Comparison",
        "t_line": "Topology-Grouped Success Rate",
        "t_position": "Impact of Forgotten Agent Position",
        "radar_overall": "Overall",
        "radar_forget": "Forgotten",
        "radar_retained": "Retained",
        "radar_completeness": "Completeness",
        "radar_reward": "Reward",
    },
    "zh": {
        "overall_success": "总体成功率",
        "forget_success": "遗忘地图成功率",
        "retained_success": "保留地图成功率",
        "team_reward": "团队平均奖励",
        "completeness": "遗忘完整度",
        "ram_mb": "内存 (MB)",
        "gpu_mb": "显存 (MB)",
        "topology": "拓扑",
        "strategy": "方法",
        "pct": "成功率 (%)",
        "completeness_label": "完整度",
        "position": "遗忘智能体",
        "t_overall_bar": "总体成功率分组柱状图（按拓扑分组）",
        "t_forget_bar": "遗忘地图成功率",
        "t_retained_bar": "保留地图成功率",
        "t_reward_bar": "团队平均奖励",
        "t_heatmap": "遗忘完整度热力图",
        "t_box": "遗忘完整度分布箱线图",
        "t_radar": "综合性能雷达图（归一化）",
        "t_scatter": "遗忘效果-性能权衡散点图",
        "t_resource": "资源占用对比图",
        "t_line": "拓扑分组成功率折线图",
        "t_position": "遗忘智能体位置影响",
        "radar_overall": "总体",
        "radar_forget": "遗忘",
        "radar_retained": "保留",
        "radar_completeness": "完整度",
        "radar_reward": "奖励",
    },
}

# 拓扑 / 方法的显示名
TOPO_NAME = {
    "en": {"fully_connected": "Fully Connected", "ring": "Ring",
           "star": "Star", "grid": "Grid"},
    "zh": {"fully_connected": "全连接", "ring": "环形",
           "star": "星形", "grid": "网格"},
}
STRATEGY_NAME = {
    "en": {"complete": "Complete", "partial": "Partial", "gradual": "Gradual"},
    "zh": {"complete": "完全", "partial": "部分", "gradual": "渐进"},
}

# ----------------------------------------------------------------------
# 风格配置：彩色 / 黑白
# ----------------------------------------------------------------------
COLOR_PALETTE = ["#4C72B0", "#DD8452", "#55A467", "#C44E52", "#8172B3"]
GRAY_PALETTE = ["#2b2b2b", "#707070", "#a8a8a8", "#d2d2d2", "#e8e8e8"]
HATCHES = ["", "///", "xxx", "...", "\\\\"]
LINE_STYLES = ["-", "--", ":", "-.", "--"]
MARKERS = ["o", "s", "^", "D", "v"]


def setup_font(lang):
    """根据语言设置字体：英文用 Times New Roman 衬线，中文用雅黑并回退。"""
    if lang == "en":
        candidates = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
        available = {f.name for f in font_manager.fontManager.ttflist}
        for name in candidates:
            if name in available:
                plt.rcParams["font.family"] = name
                break
        plt.rcParams["mathtext.fontset"] = "stix"
    else:
        candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                      "WenQuanYi Micro Hei", "DejaVu Sans"]
        available = {f.name for f in font_manager.fontManager.ttflist}
        for name in candidates:
            if name in available:
                plt.rcParams["font.family"] = name
                break
    plt.rcParams["axes.unicode_minus"] = False


def t(style, key):
    """取当前语言的文本。"""
    lang = "zh" if style == "zh_color" else "en"
    return TEXT[lang][key]


def topo_display(style, key):
    """拓扑显示名。"""
    lang = "zh" if style == "zh_color" else "en"
    return TOPO_NAME[lang][key]


def strategy_display(style, key):
    """方法显示名。"""
    lang = "zh" if style == "zh_color" else "en"
    return STRATEGY_NAME[lang][key]


# ----------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------
# 需要参与跨种子聚合的指标字段
METRIC_FIELDS = ["overall", "forget", "retained", "reward",
                 "completeness", "gpu_mb", "ram_mb"]


def load_raw_records():
    """递归读取所有 final_evaluation.json，返回含 seed 信息的原始记录。

    同时兼容两种目录结构：
      单种子：results/<实验目录>/<拓扑>/<方法>/final_evaluation.json
      多种子：results/<实验目录>/<拓扑>/<方法>/seed_<种子>/final_evaluation.json
    消融目录（ablation_*）结构不同，这里跳过，由其自身流程出图。
    """
    records = []
    pattern = os.path.join("results", "**", "final_evaluation.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        rel = os.path.relpath(path, "results").split(os.sep)
        exp_dir, topology, strategy = rel[0], rel[1], rel[2]
        if exp_dir.startswith("ablation"):
            continue  # 消融结果不在此处理

        # 解析实验目录名，兼容两种命名（数据集名只含下划线、不含连字符，
        # 因此按 "-" 切分是安全的）：
        #   默认种子：grid_world-1234-1
        #   其他种子：grid_world-1234-1-seed43
        tokens = exp_dir.split("-")
        if tokens[-1].startswith("seed"):
            seed = int(tokens[-1].replace("seed", ""))
            forget_agent = tokens[-2]
            dataset = "-".join(tokens[:-3])
        else:
            # 不带 -seed 后缀的目录即默认种子（42）
            seed = 42
            forget_agent = tokens[-1]
            dataset = "-".join(tokens[:-2])

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        m = data.get("metrics", {})
        records.append({
            "dataset": dataset, "forget_agent": forget_agent,
            "topology": topology, "strategy": strategy, "seed": seed,
            "overall": m.get("overall_success_rate"),
            "forget": m.get("forget_success_rate"),
            "retained": m.get("retained_success_rate"),
            "reward": m.get("team_avg_reward"),
            "completeness": m.get("avg_forgetting_completeness"),
            "gpu_mb": m.get("peak_gpu_mb"),
            "ram_mb": m.get("peak_ram_mb"),
        })
    return records


def aggregate_seeds(raw_records):
    """按 (数据集, 遗忘位置, 拓扑, 方法) 分组，把多个种子聚合为均值。

    单种子分组只有一个值，n_seeds=1；多种子分组对各指标取均值，
    并记录种子数 n_seeds，便于在图题或后续误差棒中体现。
    """
    groups = {}
    for r in raw_records:
        key = (r["dataset"], r["forget_agent"], r["topology"], r["strategy"])
        groups.setdefault(key, []).append(r)

    merged = []
    for key, items in groups.items():
        base = dict(items[0])
        for field in METRIC_FIELDS:
            vals = [it[field] for it in items if it[field] is not None]
            base[field] = float(np.mean(vals)) if vals else None
        base["n_seeds"] = len(items)
        merged.append(base)
    return merged


def load_records():
    """加载并聚合，返回可直接用于绘图的记录列表。"""
    return aggregate_seeds(load_raw_records())


def lookup(records, dataset, topology, strategy, field):
    """按维度取某指标，缺失返回 NaN。"""
    for r in records:
        if (r["dataset"] == dataset and r["topology"] == topology
                and r["strategy"] == strategy):
            v = r[field]
            return v if v is not None else np.nan
    return np.nan


def present_topologies(records, dataset):
    """该数据集实际存在的拓扑（按标准顺序）。"""
    have = {r["topology"] for r in records if r["dataset"] == dataset}
    return [x for x in TOPO_ORDER if x in have]


def present_strategies(records, dataset):
    """该数据集实际存在的方法（按标准顺序）。"""
    have = {r["strategy"] for r in records if r["dataset"] == dataset}
    return [x for x in STRATEGY_ORDER if x in have]


def present_positions(records, dataset):
    """该数据集实际存在的遗忘位置（排序）。"""
    return sorted({r["forget_agent"] for r in records
                   if r["dataset"] == dataset}, key=int)


# ----------------------------------------------------------------------
# 通用：分组柱状图
# ----------------------------------------------------------------------
def grouped_bar(style, out_dir, file_name, title, ylabel,
                group_labels, series_labels, matrix):
    """
    分组柱状图：group_labels 为 x 轴分组，series_labels 为系列，
    matrix 为 shape=(组数, 系列数) 的数值矩阵。
    """
    is_bw = style == "en_bw"
    palette = GRAY_PALETTE if is_bw else COLOR_PALETTE
    n_series = len(series_labels)
    x = np.arange(len(group_labels))
    width = 0.8 / max(1, n_series)

    fig, ax = plt.subplots(figsize=(11, 6))
    for s in range(n_series):
        offset = -0.4 + width * (s + 0.5)
        bars = ax.bar(x + offset, matrix[:, s], width,
                      color=palette[s], edgecolor="black", linewidth=0.6,
                      label=series_labels[s])
        if is_bw:
            for b in bars:
                b.set_hatch(HATCHES[s])
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, file_name), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# 各图表
# ----------------------------------------------------------------------
def fig_success_bars(style, records, dataset, out_dir):
    """1-3：总体/遗忘/保留成功率分组柱状图。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    group_labels = [topo_display(style, x) for x in topos]
    series_labels = [strategy_display(style, x) for x in strategies]

    specs = [
        ("01_overall_success.png", "t_overall_bar", "overall", "pct"),
        ("02_forget_success.png", "t_forget_bar", "forget", "pct"),
        ("03_retained_success.png", "t_retained_bar", "retained", "pct"),
    ]
    for fname, title_key, field, ylabel_key in specs:
        mat = np.array([[lookup(records, dataset, tp, st, field)
                         for st in strategies] for tp in topos])
        grouped_bar(style, out_dir, fname, t(style, title_key),
                    t(style, ylabel_key), group_labels, series_labels, mat)


def fig_reward_bar(style, records, dataset, out_dir):
    """4：团队平均奖励分组柱状图。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    group_labels = [topo_display(style, x) for x in topos]
    series_labels = [strategy_display(style, x) for x in strategies]
    mat = np.array([[lookup(records, dataset, tp, st, "reward")
                     for st in strategies] for tp in topos])
    grouped_bar(style, out_dir, "04_team_reward.png",
                t(style, "t_reward_bar"), t(style, "team_reward"),
                group_labels, series_labels, mat)


def fig_heatmap(style, records, dataset, out_dir):
    """5：完整度热力图（行=拓扑，列=方法）。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    mat = np.array([[lookup(records, dataset, tp, st, "completeness")
                     for st in strategies] for tp in topos])
    cmap = "Greys" if style == "en_bw" else "YlOrRd"

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(strategies)))
    ax.set_xticklabels([strategy_display(style, x) for x in strategies])
    ax.set_yticks(np.arange(len(topos)))
    ax.set_yticklabels([topo_display(style, x) for x in topos])
    # 单元格标注，黑白模式下根据底色自动选文字颜色
    for i in range(len(topos)):
        for j in range(len(strategies)):
            val = mat[i, j]
            txt_color = "white" if (not np.isnan(val) and val > 0.6
                                    and style != "en_bw") else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color=txt_color, fontsize=10)
    ax.set_title(t(style, "t_heatmap"))
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(t(style, "completeness_label"))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "05_completeness_heatmap.png"), dpi=300)
    plt.close(fig)


def fig_box(style, records, dataset, out_dir):
    """6：完整度箱线图（按拓扑，数据来自各方法）。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    data = []
    for tp in topos:
        vals = [lookup(records, dataset, tp, st, "completeness")
                for st in strategies]
        data.append([v for v in vals if not np.isnan(v)])

    is_bw = style == "en_bw"
    fig, ax = plt.subplots(figsize=(9, 6))
    box_kw = dict(patch_artist=True,
                  medianprops=dict(color="black", linewidth=1.5))
    # matplotlib 3.9 起 labels 更名为 tick_labels，按版本选择参数名
    from matplotlib import __version__ as mpl_ver
    label_key = "tick_labels" if tuple(
        int(x) for x in mpl_ver.split(".")[:2]) >= (3, 9) else "labels"
    box_kw[label_key] = [topo_display(style, x) for x in topos]
    bp = ax.boxplot(data, **box_kw)
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(GRAY_PALETTE[min(i, len(GRAY_PALETTE) - 1)]
                          if is_bw else COLOR_PALETTE[i])
        box.set_edgecolor("black")
        if is_bw:
            box.set_hatch(HATCHES[i])
        box.set_alpha(0.85)
    ax.set_ylabel(t(style, "completeness_label"))
    ax.set_title(t(style, "t_box"))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "06_completeness_box.png"), dpi=300)
    plt.close(fig)


def fig_radar(style, records, dataset, out_dir):
    """7：综合性能雷达图（每个拓扑一条，多指标归一化）。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    is_bw = style == "en_bw"

    # 先按拓扑在方法上取均值
    agg = {}
    for tp in topos:
        agg[tp] = {
            "overall": np.nanmean([lookup(records, dataset, tp, st, "overall")
                                   for st in strategies]),
            "forget": np.nanmean([lookup(records, dataset, tp, st, "forget")
                                  for st in strategies]),
            "retained": np.nanmean([lookup(records, dataset, tp, st, "retained")
                                    for st in strategies]),
            "completeness": np.nanmean([lookup(records, dataset, tp, st,
                                                "completeness")
                                        for st in strategies]),
            "reward": np.nanmean([lookup(records, dataset, tp, st, "reward")
                                  for st in strategies]),
        }
    # 团队奖励 min-max 归一化（可能为负）
    rewards = [agg[tp]["reward"] for tp in topos]
    rmin, rmax = np.nanmin(rewards), np.nanmax(rewards)

    def norm_reward(v):
        if np.isnan(v) or rmax - rmin < 1e-9:
            return 0.5
        return (v - rmin) / (rmax - rmin)

    dims = ["radar_overall", "radar_forget", "radar_retained",
            "radar_completeness", "radar_reward"]
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, polar=True)
    palette = GRAY_PALETTE if is_bw else COLOR_PALETTE
    for i, tp in enumerate(topos):
        vals = [agg[tp]["overall"] / 100, agg[tp]["forget"] / 100,
                agg[tp]["retained"] / 100, agg[tp]["completeness"],
                norm_reward(agg[tp]["reward"])]
        vals += vals[:1]
        ax.plot(angles, vals, color=palette[i],
                linestyle=LINE_STYLES[i], marker=MARKERS[i],
                linewidth=1.8, label=topo_display(style, tp))
        if not is_bw:
            ax.fill(angles, vals, color=palette[i], alpha=0.12)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([t(style, d) for d in dims])
    ax.set_ylim(0, 1)
    ax.set_title(t(style, "t_radar"), pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "07_performance_radar.png"), dpi=300)
    plt.close(fig)


def fig_scatter(style, records, dataset, out_dir):
    """8：完整度(x) vs 总体成功率(y) 权衡散点，点大小映射团队奖励。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    is_bw = style == "en_bw"
    palette = GRAY_PALETTE if is_bw else COLOR_PALETTE

    rewards = [r["reward"] for r in records if r["dataset"] == dataset
               and r["reward"] is not None]
    rmin, rmax = np.min(rewards), np.max(rewards)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for i, tp in enumerate(topos):
        for st in strategies:
            x = lookup(records, dataset, tp, st, "completeness")
            y = lookup(records, dataset, tp, st, "overall")
            rw = lookup(records, dataset, tp, st, "reward")
            if np.isnan(x) or np.isnan(y):
                continue
            size = 120 if rmax - rmin < 1e-9 else \
                80 + 320 * (rw - rmin) / (rmax - rmin)
            ax.scatter(x, y, s=size, color=palette[i],
                       marker=MARKERS[i], edgecolors="black", linewidths=0.6,
                       alpha=0.85, label=topo_display(style, tp))
    # 去重图例
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), title=t(style, "topology"))
    ax.set_xlabel(t(style, "completeness_label"))
    ax.set_ylabel(t(style, "pct"))
    ax.set_title(t(style, "t_scatter"))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "08_tradeoff_scatter.png"), dpi=300)
    plt.close(fig)


def fig_resource(style, records, dataset, out_dir):
    """9：内存/显存峰值对比（分组柱状）。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    group_labels = [topo_display(style, x) for x in topos]
    series_labels = [strategy_display(style, x) for x in strategies]
    mat = np.array([[lookup(records, dataset, tp, st, "ram_mb")
                     for st in strategies] for tp in topos])
    grouped_bar(style, out_dir, "09_resource_ram.png",
                t(style, "t_resource"), t(style, "ram_mb"),
                group_labels, series_labels, mat)


def fig_line(style, records, dataset, out_dir):
    """10：拓扑分组成功率折线（x=方法，每条线一个拓扑）。"""
    topos = present_topologies(records, dataset)
    strategies = present_strategies(records, dataset)
    is_bw = style == "en_bw"
    palette = GRAY_PALETTE if is_bw else COLOR_PALETTE
    x = np.arange(len(strategies))

    fig, ax = plt.subplots(figsize=(9, 6))
    for i, tp in enumerate(topos):
        vals = [lookup(records, dataset, tp, st, "overall")
                for st in strategies]
        ax.plot(x, vals, color=palette[i], linestyle=LINE_STYLES[i],
                marker=MARKERS[i], linewidth=1.8,
                label=topo_display(style, tp))
    ax.set_xticks(x)
    ax.set_xticklabels([strategy_display(style, st) for st in strategies])
    ax.set_ylabel(t(style, "pct"))
    ax.set_xlabel(t(style, "strategy"))
    ax.set_title(t(style, "t_line"))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "10_topology_line.png"), dpi=300)
    plt.close(fig)


def fig_position(style, records, dataset, out_dir):
    """11：遗忘位置影响（仅多位置数据集，按位置在拓扑/方法上取均值）。"""
    positions = present_positions(records, dataset)
    if len(positions) < 2:
        return
    is_bw = style == "en_bw"
    palette = GRAY_PALETTE if is_bw else COLOR_PALETTE

    means = []
    for p in positions:
        vals = [r["overall"] for r in records
                if r["dataset"] == dataset and r["forget_agent"] == p
                and r["overall"] is not None]
        means.append(np.mean(vals) if vals else np.nan)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(positions))
    bars = ax.bar(x, means, color=palette[:len(positions)],
                  edgecolor="black", linewidth=0.7)
    if is_bw:
        for i, b in enumerate(bars):
            b.set_hatch(HATCHES[i])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}" for p in positions])
    ax.set_xlabel(t(style, "position"))
    ax.set_ylabel(t(style, "pct"))
    ax.set_title(t(style, "t_position"))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "11_position_impact.png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def render_one_style(style, records, out_root, dataset_filter):
    """渲染某一种风格下全部数据集的图表。"""
    setup_font("zh" if style == "zh_color" else "en")
    datasets = sorted({r["dataset"] for r in records})
    if dataset_filter:
        datasets = [d for d in datasets if d == dataset_filter]

    for dataset in datasets:
        out_dir = os.path.join(out_root, style, dataset)
        os.makedirs(out_dir, exist_ok=True)
        fig_success_bars(style, records, dataset, out_dir)
        fig_reward_bar(style, records, dataset, out_dir)
        fig_heatmap(style, records, dataset, out_dir)
        fig_box(style, records, dataset, out_dir)
        fig_radar(style, records, dataset, out_dir)
        fig_scatter(style, records, dataset, out_dir)
        fig_resource(style, records, dataset, out_dir)
        fig_line(style, records, dataset, out_dir)
        fig_position(style, records, dataset, out_dir)
        print(f"[{style}] {dataset} 完成，输出目录：{out_dir}")


def main():
    parser = argparse.ArgumentParser(description="生成多风格实验结果展示图")
    parser.add_argument("--style", default="en_color",
                        choices=["zh_color", "en_color", "en_bw", "all"],
                        help="输出风格；all=一次生成三种")
    parser.add_argument("--dataset", default=None,
                        help="只处理指定数据集，默认全部")
    parser.add_argument("--out", default="report_figures",
                        help="输出根目录")
    args = parser.parse_args()

    records = load_records()
    if not records:
        print("未在 results 下找到实验结果，请先运行实验。")
        sys.exit(1)

    styles = ["zh_color", "en_color", "en_bw"] if args.style == "all" \
        else [args.style]
    for style in styles:
        render_one_style(style, records, args.out, args.dataset)
    print("\n全部图表生成完毕。")


if __name__ == "__main__":
    main()
