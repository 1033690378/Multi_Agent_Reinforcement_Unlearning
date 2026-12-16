# -*- coding: utf-8 -*-
# @Author: 宁静致远
# @File: make_figure_multi_agent_unlearning_N.py
# @Software: PyCharm
# @Datetime: 2026/08/25
# @Description: multi_agent_unlearning_N 实验数据结果可视化（中文版）
#               解析 models/ 下 12 个实验文件夹的 txt 结果，生成 12 张多维度对比图
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import re
from matplotlib.font_manager import fontManager

# -------------------------- 1. 全局配置 --------------------------
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams['figure.dpi'] = 300
# 当前文件夹下有自定义 .ttc 字体文件
font_path = os.path.join(os.getcwd(), "msyh.ttc")
fontManager.addfont(font_path)
font_name = "Microsoft YaHei"
plt.rcParams["font.family"] = font_name
plt.rcParams['axes.unicode_minus'] = False

# 保存路径
save_dir = 'images'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 实验根目录
models_dir = os.path.join(os.getcwd(), "models")

# 全局配色和标记
COLORS = ["#FF6B6B", "#4ECDC4", "#96CEB4", "#FECA57", "#FF9FF3", "#54A0FF", "#5F27CD", "#FFA502"]
MARKERS = ['o', 's', '^', 'd', '*', 'p', 'h', 'v']

# 拓扑中文名映射
TOPOLOGY_CN = {
    "fully_connected": "全连接",
    "ring": "环形",
    "grid": "网格",
    "star": "星形"
}
TOPOLOGY_ORDER = ["fully_connected", "ring", "grid", "star"]

# 遗忘方式编码映射（文件夹名前4位，每位对应一个智能体的遗忘策略）
# 1=complete(完全遗忘), 2=partial(部分遗忘), 3=gradual(渐进遗忘)
FORGET_METHOD_CN = {1: "完全遗忘", 2: "部分遗忘", 3: "渐进遗忘"}


# -------------------------- 2. 数据解析函数 --------------------------
def parse_experiment_txt(folder_path):
    """
    解析单个实验文件夹中的 txt 结果文件，提取关键指标。
    返回字典，包含配置信息、评估结果、遗忘完整度等。
    """
    # 查找 txt 文件
    txt_files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
    if not txt_files:
        return None
    txt_path = os.path.join(folder_path, txt_files[0])

    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    result = {}

    # ---- 从文件夹名解析配置 ----
    folder_name = os.path.basename(folder_path)
    parts = folder_name.split('-')
    # 例如 1231-fully_connected-1
    forget_code = parts[0]  # "1231"
    topology = parts[1]     # "fully_connected"
    forget_agent = int(parts[2])  # 1/2/3 (1-indexed)

    result['folder_name'] = folder_name
    result['forget_code'] = forget_code
    result['topology'] = topology
    result['topology_cn'] = TOPOLOGY_CN.get(topology, topology)
    result['forget_agent'] = forget_agent  # 执行遗忘的智能体编号(1-indexed)
    result['forget_agent_idx'] = forget_agent - 1  # 0-indexed

    # 每个智能体的遗忘策略
    result['agent_methods'] = [int(c) for c in forget_code]
    result['agent_method_names'] = [FORGET_METHOD_CN.get(int(c), str(c)) for c in forget_code]

    # ---- 从 txt 内容解析配置 ----
    # 智能体数量
    m = re.search(r'智能体数量:\s*(\d+)', content)
    result['num_agents'] = int(m.group(1)) if m else 4

    # 遗忘模式
    m = re.search(r'遗忘模式:\s*(\w+)', content)
    result['forget_mode'] = m.group(1) if m else 'unknown'

    # 遗忘地图列表
    m = re.search(r'将按顺序遗忘\s*\d+\s*张地图:\s*\[([\d,\s]+)\]', content)
    if m:
        result['forget_maps'] = [int(x.strip()) for x in m.group(1).split(',')]
    else:
        result['forget_maps'] = []

    # ---- 解析遗忘完整度 ----
    # 格式: 地图 X, 智能体 Y: 遗忘完整度 Z.ZZZZ (训练奖励: ..., 随机奖励: ...)
    completeness_pattern = re.compile(
        r'地图\s*(\d+),\s*智能体\s*(\d+):\s*遗忘完整度\s*([\d.]+)'
    )
    completeness_data = []
    for match in completeness_pattern.finditer(content):
        map_id = int(match.group(1))
        agent_id = int(match.group(2))
        comp = float(match.group(3))
        completeness_data.append({'map_id': map_id, 'agent_id': agent_id, 'completeness': comp})

    result['completeness_data'] = completeness_data

    # 计算每个智能体的平均遗忘完整度
    if completeness_data:
        comp_df = pd.DataFrame(completeness_data)
        for agent_id in range(4):
            agent_comp = comp_df[comp_df['agent_id'] == agent_id]['completeness']
            result[f'agent_{agent_id}_avg_completeness'] = agent_comp.mean() if len(agent_comp) > 0 else 0.0
        result['overall_avg_completeness'] = comp_df['completeness'].mean()
    else:
        for agent_id in range(4):
            result[f'agent_{agent_id}_avg_completeness'] = 0.0
        result['overall_avg_completeness'] = 0.0

    # ---- 解析最终评估结果 ----
    # 总体评估: 智能体 X 平均奖励: Y
    for agent_id in range(4):
        m = re.search(rf'智能体\s*{agent_id}\s*平均奖励:\s*([-\d.]+)', content)
        result[f'agent_{agent_id}_reward'] = float(m.group(1)) if m else 0.0

    # 总体成功率
    m = re.search(r'总体成功率:\s*([\d.]+)%', content)
    result['overall_success_rate'] = float(m.group(1)) if m else 0.0

    # 遗忘地图评估: 智能体 X 平均奖励: Y（在"遗忘地图评估结果"段落后）
    forget_section = content.split('遗忘地图评估结果:')
    if len(forget_section) > 1:
        forget_content = forget_section[1]
        for agent_id in range(4):
            m = re.search(rf'智能体\s*{agent_id}\s*平均奖励:\s*([-\d.]+)', forget_content)
            result[f'agent_{agent_id}_forget_reward'] = float(m.group(1)) if m else 0.0
    else:
        for agent_id in range(4):
            result[f'agent_{agent_id}_forget_reward'] = 0.0

    # 遗忘地图成功率
    m = re.search(r'遗忘地图成功率:\s*([\d.]+)%', content)
    result['forget_map_success_rate'] = float(m.group(1)) if m else 0.0

    # 内存消耗
    m = re.search(r'消耗内存[：:]\s*([\d.]+)\s*g', content)
    result['memory_gb'] = float(m.group(1)) if m else 0.0

    # 团队总奖励（4个智能体奖励之和）
    result['team_reward'] = sum(result[f'agent_{i}_reward'] for i in range(4))
    result['team_forget_reward'] = sum(result[f'agent_{i}_forget_reward'] for i in range(4))

    return result


def load_all_experiments():
    """加载 models/ 下所有 12 个 multi_agent_unlearning_N 实验结果"""
    all_results = []
    for folder_name in sorted(os.listdir(models_dir)):
        folder_path = os.path.join(models_dir, folder_name)
        # 只处理符合命名规则的文件夹: 数字-拓扑-数字
        if os.path.isdir(folder_path) and re.match(r'^\d{4}-[a-z_]+-\d$', folder_name):
            data = parse_experiment_txt(folder_path)
            if data:
                all_results.append(data)
    return all_results


# -------------------------- 3. 加载数据 --------------------------
print("正在解析实验数据...")
all_exp = load_all_experiments()
print(f"共解析 {len(all_exp)} 个实验结果")

# 转换为 DataFrame（主要指标）
df_main = pd.DataFrame([{
    'folder_name': e['folder_name'],
    'topology': e['topology'],
    'topology_cn': e['topology_cn'],
    'forget_agent': e['forget_agent'],
    'forget_agent_label': f"智能体{e['forget_agent']}遗忘",
    'overall_success_rate': e['overall_success_rate'],
    'forget_map_success_rate': e['forget_map_success_rate'],
    'team_reward': e['team_reward'],
    'team_forget_reward': e['team_forget_reward'],
    'agent_0_reward': e['agent_0_reward'],
    'agent_1_reward': e['agent_1_reward'],
    'agent_2_reward': e['agent_2_reward'],
    'agent_3_reward': e['agent_3_reward'],
    'agent_0_forget_reward': e['agent_0_forget_reward'],
    'agent_1_forget_reward': e['agent_1_forget_reward'],
    'agent_2_forget_reward': e['agent_2_forget_reward'],
    'agent_3_forget_reward': e['agent_3_forget_reward'],
    'agent_0_completeness': e['agent_0_avg_completeness'],
    'agent_1_completeness': e['agent_1_avg_completeness'],
    'agent_2_completeness': e['agent_2_avg_completeness'],
    'agent_3_completeness': e['agent_3_avg_completeness'],
    'overall_completeness': e['overall_avg_completeness'],
    'memory_gb': e['memory_gb'],
    'forget_maps': str(e['forget_maps']),
} for e in all_exp])

# 按拓扑和遗忘智能体排序
df_main['topo_order'] = df_main['topology'].map({t: i for i, t in enumerate(TOPOLOGY_ORDER)})
df_main = df_main.sort_values(['topo_order', 'forget_agent']).reset_index(drop=True)


# -------------------------- 4. 12 张图表生成函数 --------------------------

def plot_1_overall_success_all():
    """图1：12个实验总体成功率对比（按拓扑分组柱状图）"""
    fig, ax = plt.subplots(figsize=(14, 6))
    topologies = TOPOLOGY_ORDER
    forget_agents = [1, 2, 3]
    x = np.arange(len(topologies))
    width = 0.25

    for i, fa in enumerate(forget_agents):
        rates = []
        for topo in topologies:
            val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)]['overall_success_rate']
            rates.append(val.values[0] if len(val) > 0 else 0.0)
        # 成功率为0时用极小值显示柱子
        plot_rates = [h if h > 0 else 0.3 for h in rates]
        bars = ax.bar(x + (i - 1) * width, plot_rates, width,
                      label=f"智能体{fa}遗忘", color=COLORS[i], alpha=0.85)
        # 标注真实值
        for bar, real_h in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.5,
                    f"{real_h:.1f}%", ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("通信拓扑")
    ax.set_ylabel("总体成功率 (%)")
    ax.set_title("12个实验总体成功率对比（按通信拓扑分组）")
    ax.set_xticks(x)
    ax.set_xticklabels([TOPOLOGY_CN[t] for t in topologies])
    ax.legend(title="遗忘智能体")
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N1_总体成功率对比.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_2_forget_map_success_all():
    """图2：12个实验遗忘地图成功率对比（按拓扑分组柱状图）"""
    fig, ax = plt.subplots(figsize=(14, 6))
    topologies = TOPOLOGY_ORDER
    forget_agents = [1, 2, 3]
    x = np.arange(len(topologies))
    width = 0.25

    for i, fa in enumerate(forget_agents):
        rates = []
        for topo in topologies:
            val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)]['forget_map_success_rate']
            rates.append(val.values[0] if len(val) > 0 else 0.0)
        plot_rates = [h if h > 0 else 0.3 for h in rates]
        bars = ax.bar(x + (i - 1) * width, plot_rates, width,
                      label=f"智能体{fa}遗忘", color=COLORS[i + 3], alpha=0.85)
        for bar, real_h in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.5,
                    f"{real_h:.1f}%", ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("通信拓扑")
    ax.set_ylabel("遗忘地图成功率 (%)")
    ax.set_title("12个实验遗忘地图成功率对比（按通信拓扑分组）")
    ax.set_xticks(x)
    ax.set_xticklabels([TOPOLOGY_CN[t] for t in topologies])
    ax.legend(title="遗忘智能体")
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N2_遗忘地图成功率对比.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_3_topo_grouped_success():
    """图3：各拓扑下不同遗忘智能体的成功率对比（双图：总体+遗忘地图）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    topologies = TOPOLOGY_ORDER
    forget_agents = [1, 2, 3]

    # 左图：总体成功率
    for i, fa in enumerate(forget_agents):
        rates = []
        for topo in topologies:
            val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)]['overall_success_rate']
            rates.append(val.values[0] if len(val) > 0 else 0.0)
        ax1.plot([TOPOLOGY_CN[t] for t in topologies], rates, marker=MARKERS[i], linewidth=2,
                 label=f"智能体{fa}遗忘", color=COLORS[i], markersize=8)
    ax1.set_xlabel("通信拓扑")
    ax1.set_ylabel("总体成功率 (%)")
    ax1.set_title("各拓扑下总体成功率（按遗忘智能体）")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 右图：遗忘地图成功率
    for i, fa in enumerate(forget_agents):
        rates = []
        for topo in topologies:
            val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)]['forget_map_success_rate']
            rates.append(val.values[0] if len(val) > 0 else 0.0)
        ax2.plot([TOPOLOGY_CN[t] for t in topologies], rates, marker=MARKERS[i], linewidth=2,
                 label=f"智能体{fa}遗忘", color=COLORS[i + 3], markersize=8)
    ax2.set_xlabel("通信拓扑")
    ax2.set_ylabel("遗忘地图成功率 (%)")
    ax2.set_title("各拓扑下遗忘地图成功率（按遗忘智能体）")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N3_拓扑分组成功率折线图.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_4_agent_reward_comparison():
    """图4：各智能体平均奖励对比（按拓扑分组，4个智能体）"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    topologies = TOPOLOGY_ORDER

    for idx, topo in enumerate(topologies):
        ax = axes[idx]
        sub = df_main[df_main['topology'] == topo]
        forget_agents = sub['forget_agent'].values
        x = np.arange(len(forget_agents))
        width = 0.2

        for agent_id in range(4):
            rewards = sub[f'agent_{agent_id}_reward'].values
            # 标记执行遗忘的智能体
            label = f"智能体{agent_id + 1}"
            ax.bar(x + (agent_id - 1.5) * width, rewards, width, label=label,
                   color=COLORS[agent_id], alpha=0.85)

        ax.set_xlabel("执行遗忘的智能体")
        ax.set_ylabel("平均奖励")
        ax.set_title(f"{TOPOLOGY_CN[topo]}拓扑 - 各智能体平均奖励")
        ax.set_xticks(x)
        ax.set_xticklabels([f"智能体{fa}" for fa in forget_agents])
        ax.legend(fontsize=8, ncol=2)
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N4_各智能体平均奖励对比.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_5_forget_vs_normal_reward():
    """图5：遗忘地图vs非遗忘地图团队奖励对比"""
    fig, ax = plt.subplots(figsize=(14, 6))
    labels = []
    forget_rewards = []
    normal_rewards = []

    for _, row in df_main.iterrows():
        labels.append(f"{row['topology_cn']}\n智能体{row['forget_agent']}")
        forget_rewards.append(row['team_forget_reward'])
        # 非遗忘地图奖励 = 总体团队奖励（近似，因为总体评估包含所有地图）
        normal_rewards.append(row['team_reward'])

    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, normal_rewards, width, label="总体团队奖励（全地图）", color="#4ECDC4", alpha=0.85)
    bars2 = ax.bar(x + width / 2, forget_rewards, width, label="遗忘地图团队奖励", color="#FF6B6B", alpha=0.85)

    ax.set_xlabel("实验配置（拓扑 / 遗忘智能体）")
    ax.set_ylabel("团队总奖励")
    ax.set_title("遗忘地图vs总体团队奖励对比（12个实验）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N5_遗忘vs非遗忘地图奖励.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_6_completeness_heatmap():
    """图6：遗忘完整度热力图（12实验 × 4智能体）"""
    fig, ax = plt.subplots(figsize=(12, 8))

    # 构建热力图数据
    row_labels = []
    heat_data = []
    for _, row in df_main.iterrows():
        row_labels.append(f"{row['topology_cn']}-智能体{row['forget_agent']}")
        heat_data.append([
            row['agent_0_completeness'],
            row['agent_1_completeness'],
            row['agent_2_completeness'],
            row['agent_3_completeness'],
        ])

    heat_data = np.array(heat_data)
    im = ax.imshow(heat_data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

    ax.set_xlabel("智能体编号")
    ax.set_ylabel("实验配置")
    ax.set_title("各实验遗忘完整度热力图（4个智能体）")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([f"智能体{i + 1}" for i in range(4)])
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    # 在每个格子标注数值
    for i in range(len(row_labels)):
        for j in range(4):
            text_color = 'white' if heat_data[i, j] > 0.6 else 'black'
            ax.text(j, i, f"{heat_data[i, j]:.3f}", ha='center', va='center',
                    color=text_color, fontsize=9)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('遗忘完整度')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N6_遗忘完整度热力图.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_7_memory_comparison():
    """图7：内存消耗对比（按拓扑分组）"""
    fig, ax = plt.subplots(figsize=(14, 6))
    topologies = TOPOLOGY_ORDER
    forget_agents = [1, 2, 3]
    x = np.arange(len(topologies))
    width = 0.25

    for i, fa in enumerate(forget_agents):
        mems = []
        for topo in topologies:
            val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)]['memory_gb']
            mems.append(val.values[0] if len(val) > 0 else 0.0)
        bars = ax.bar(x + (i - 1) * width, mems, width,
                      label=f"智能体{fa}遗忘", color=COLORS[i + 1], alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.5,
                    f"{bar.get_height():.1f}G", ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("通信拓扑")
    ax.set_ylabel("内存消耗 (GB)")
    ax.set_title("各实验内存消耗对比（按通信拓扑分组）")
    ax.set_xticks(x)
    ax.set_xticklabels([TOPOLOGY_CN[t] for t in topologies])
    ax.legend(title="遗忘智能体")
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N7_内存消耗对比.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_8_team_reward_grouped():
    """图8：团队总奖励对比（按拓扑和遗忘智能体分组）"""
    fig, ax = plt.subplots(figsize=(14, 6))
    topologies = TOPOLOGY_ORDER
    forget_agents = [1, 2, 3]
    x = np.arange(len(topologies))
    width = 0.25

    for i, fa in enumerate(forget_agents):
        rewards = []
        for topo in topologies:
            val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)]['team_reward']
            rewards.append(val.values[0] if len(val) > 0 else 0.0)
        bars = ax.bar(x + (i - 1) * width, rewards, width,
                      label=f"智能体{fa}遗忘", color=COLORS[i], alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.,
                    h - 500 if h < 0 else h + 200,
                    f"{h:.0f}", ha='center', va='top' if h < 0 else 'bottom', fontsize=8)

    ax.set_xlabel("通信拓扑")
    ax.set_ylabel("团队总奖励")
    ax.set_title("各实验团队总奖励对比（按通信拓扑分组）")
    ax.set_xticks(x)
    ax.set_xticklabels([TOPOLOGY_CN[t] for t in topologies])
    ax.legend(title="遗忘智能体")
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N8_团队总奖励对比.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_9_forget_agent_impact():
    """图9：遗忘智能体位置对性能影响（按拓扑分组的多指标折线图）"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    topologies = TOPOLOGY_ORDER
    forget_agents = [1, 2, 3]
    metrics = [
        ('overall_success_rate', '总体成功率 (%)', '总体成功率'),
        ('team_reward', '团队总奖励', '团队总奖励'),
        ('overall_completeness', '平均遗忘完整度', '平均遗忘完整度'),
    ]

    for ax_idx, (metric, ylabel, title) in enumerate(metrics):
        ax = axes[ax_idx]
        for topo_idx, topo in enumerate(topologies):
            vals = []
            for fa in forget_agents:
                val = df_main[(df_main['topology'] == topo) & (df_main['forget_agent'] == fa)][metric]
                vals.append(val.values[0] if len(val) > 0 else 0.0)
            ax.plot([f"智能体{fa}" for fa in forget_agents], vals, marker=MARKERS[topo_idx],
                    linewidth=2, label=TOPOLOGY_CN[topo], color=COLORS[topo_idx], markersize=8)
        ax.set_xlabel("执行遗忘的智能体")
        ax.set_ylabel(ylabel)
        ax.set_title(f"遗忘智能体对{title}的影响")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N9_遗忘智能体位置影响.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_10_completeness_boxplot():
    """图10：遗忘完整度分布箱线图（按拓扑分组，4个智能体合并）"""
    fig, ax = plt.subplots(figsize=(12, 6))
    topologies = TOPOLOGY_ORDER
    data_by_topo = []

    for topo in topologies:
        sub = df_main[df_main['topology'] == topo]
        all_comp = []
        for agent_id in range(4):
            all_comp.extend(sub[f'agent_{agent_id}_completeness'].tolist())
        data_by_topo.append(all_comp)

    bp = ax.boxplot(data_by_topo, labels=[TOPOLOGY_CN[t] for t in topologies],
                    patch_artist=True, widths=0.5)
    for patch, color in zip(bp['boxes'], COLORS[:len(topologies)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # 叠加散点
    for i, (topo, data) in enumerate(zip(topologies, data_by_topo)):
        x_jitter = np.random.normal(i + 1, 0.05, size=len(data))
        ax.scatter(x_jitter, data, alpha=0.5, color=COLORS[i], s=30, zorder=3)

    ax.set_xlabel("通信拓扑")
    ax.set_ylabel("遗忘完整度")
    ax.set_title("各拓扑遗忘完整度分布箱线图（4智能体×3遗忘位置=12个数据点/拓扑）")
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N10_遗忘完整度箱线图.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_11_radar_chart():
    """图11：综合性能雷达图（各拓扑平均表现，5个维度）"""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, polar=True)

    topologies = TOPOLOGY_ORDER
    # 5个维度（归一化到0-1）
    categories = ['总体成功率', '遗忘地图成功率', '团队奖励(正向化)', '遗忘完整度', '内存效率(逆向)']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    for topo_idx, topo in enumerate(topologies):
        sub = df_main[df_main['topology'] == topo]
        # 各维度取平均值
        avg_success = sub['overall_success_rate'].mean() / 100.0
        avg_forget_success = sub['forget_map_success_rate'].mean() / 100.0
        # 团队奖励正向化（取所有实验中最小值作为基准，映射到0-1）
        all_team_rewards = df_main['team_reward'].values
        min_r, max_r = all_team_rewards.min(), all_team_rewards.max()
        avg_team = (sub['team_reward'].mean() - min_r) / (max_r - min_r) if max_r != min_r else 0.5
        avg_comp = sub['overall_completeness'].mean()
        # 内存效率：内存越小效率越高，逆向归一化
        all_mem = df_main['memory_gb'].values
        min_m, max_m = all_mem.min(), all_mem.max()
        avg_mem_eff = 1 - (sub['memory_gb'].mean() - min_m) / (max_m - min_m) if max_m != min_m else 0.5

        values = [avg_success, avg_forget_success, avg_team, avg_comp, avg_mem_eff]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=TOPOLOGY_CN[topo],
                color=COLORS[topo_idx], markersize=6)
        ax.fill(angles, values, alpha=0.15, color=COLORS[topo_idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("各通信拓扑综合性能雷达图（归一化，越大越好）", pad=20, fontsize=13)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N11_综合性能雷达图.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_12_tradeoff_scatter():
    """图12：遗忘效果-性能权衡散点图（平均遗忘完整度 vs 总体成功率，点大小=团队奖励）"""
    fig, ax = plt.subplots(figsize=(12, 8))
    topologies = TOPOLOGY_ORDER

    for topo_idx, topo in enumerate(topologies):
        sub = df_main[df_main['topology'] == topo]
        # 点大小基于团队奖励（归一化后放大）
        rewards = sub['team_reward'].values
        all_rewards = df_main['team_reward'].values
        min_r, max_r = all_rewards.min(), all_rewards.max()
        sizes = 100 + (rewards - min_r) / (max_r - min_r) * 400 if max_r != min_r else [200] * len(rewards)

        scatter = ax.scatter(sub['overall_completeness'], sub['overall_success_rate'],
                             s=sizes, c=COLORS[topo_idx], alpha=0.7,
                             label=TOPOLOGY_CN[topo], edgecolors='black', linewidths=0.5, zorder=3)

        # 标注每个点的遗忘智能体
        for _, row in sub.iterrows():
            ax.annotate(f"智{row['forget_agent']}",
                        (row['overall_completeness'], row['overall_success_rate']),
                        textcoords="offset points", xytext=(8, 5), fontsize=8)

    ax.set_xlabel("平均遗忘完整度", fontsize=11)
    ax.set_ylabel("总体成功率 (%)", fontsize=11)
    ax.set_title("遗忘效果-性能权衡散点图\n（点大小代表团队奖励，越大奖励越高；标注为执行遗忘的智能体编号）", fontsize=12)
    ax.legend(title="通信拓扑")
    ax.grid(alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "N12_遗忘效果性能权衡散点图.png"), dpi=300, bbox_inches='tight')
    plt.close()


# -------------------------- 5. 执行生成 --------------------------
if __name__ == "__main__":
    print("开始生成 12 张可视化图表...")
    plot_1_overall_success_all()
    print("  [1/12] 总体成功率对比")
    plot_2_forget_map_success_all()
    print("  [2/12] 遗忘地图成功率对比")
    plot_3_topo_grouped_success()
    print("  [3/12] 拓扑分组成功率折线图")
    plot_4_agent_reward_comparison()
    print("  [4/12] 各智能体平均奖励对比")
    plot_5_forget_vs_normal_reward()
    print("  [5/12] 遗忘vs非遗忘地图奖励")
    plot_6_completeness_heatmap()
    print("  [6/12] 遗忘完整度热力图")
    plot_7_memory_comparison()
    print("  [7/12] 内存消耗对比")
    plot_8_team_reward_grouped()
    print("  [8/12] 团队总奖励对比")
    plot_9_forget_agent_impact()
    print("  [9/12] 遗忘智能体位置影响")
    plot_10_completeness_boxplot()
    print("  [10/12] 遗忘完整度箱线图")
    plot_11_radar_chart()
    print("  [11/12] 综合性能雷达图")
    plot_12_tradeoff_scatter()
    print("  [12/12] 遗忘效果性能权衡散点图")

    print(f"\n全部 12 张图表已生成，保存至文件夹：{save_dir}")
