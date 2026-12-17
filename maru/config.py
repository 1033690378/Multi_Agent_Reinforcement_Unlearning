# -*- coding: utf-8 -*-
"""
配置模块
================
集中管理多智能体强化遗忘（MARU）实验的全部参数与路径，
避免在训练逻辑中硬编码，修改实验只需调整本文件或传入覆盖参数。
"""
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

# 源智能体可使用的三种缓冲区遗忘策略（complete 完全 / partial 部分 / gradual 渐进）
FORGET_STRATEGIES = ["complete", "partial", "gradual"]


# ----------------------------------------------------------------------
# 路径配置（相对项目根目录，运行入口脚本时自动解析为绝对路径）
# ----------------------------------------------------------------------
@dataclass
class PathConfig:
    """所有输入输出路径集中定义。"""
    # 数据集根目录（地图 JSON 与可视化 TXT 存放处）
    map_data_root: str = "map_data"
    # 模型权重保存目录
    model_dir: str = "models"
    # 训练统计与结果保存根目录
    result_root: str = "results"
    # 多智能体主实验结果子目录
    main_result_subdir: str = "multi_agent_N"
    # 消融实验结果子目录
    ablation_result_subdir: str = "ablation_results_N"
    # 实验批次标签（可按需修改，修改后新实验目录命名随之变化）
    batch_label: str = "1234"

    def map_json_path(self, dataset: str) -> str:
        """根据数据集名称返回地图 JSON 文件路径。"""
        return os.path.join(self.map_data_root, dataset, "maps.json")

    def main_result_dir(self) -> str:
        """主实验结果目录。"""
        return os.path.join(self.result_root, self.main_result_subdir)

    def ablation_result_dir(self) -> str:
        """消融实验结果目录。"""
        return os.path.join(self.result_root, self.ablation_result_subdir)


# ----------------------------------------------------------------------
# 主实验配置
# ----------------------------------------------------------------------
@dataclass
class MARUConfig:
    """多智能体强化遗忘主实验的完整配置。"""

    # ---------------- 环境与数据集 ----------------
    grid_size: int = 10                 # 网格世界边长（10×10）
    n_obstacles: int = 10               # 每张地图的障碍物数量
    n_agents: int = 4                   # 协作智能体数量（主实验为 4）
    topology_type: str = "fully_connected"  # 通信拓扑：fully_connected/ring/star/grid
    dataset: str = "grid_world"         # 数据集名称：grid_world 或 aircraft_landing
    total_maps: int = 20                # 地图总数（动态生成时生效，加载模式以实际数量为准）
    map_strategy: str = "mixed"         # 程序化地图生成策略
    load_existing_maps: bool = True     # True=加载本地地图 JSON；False=动态生成新地图
    # 默认随机种子：使用该种子的实验目录不带 -seed 后缀，沿用最简洁的标准目录名
    default_seed: int = 42

    # ---------------- 训练参数 ----------------
    max_episodes_per_map: int = 100     # 每张地图的最大训练回合数
    max_steps_per_episode: int = 500    # 每个回合的最大环境步数
    batch_size: int = 64                # 每次网络更新的采样批大小
    # 每多少个环境步执行一次网络更新（DQN 经典值 4，避免每步更新导致过慢）
    update_interval: int = 4
    buffer_capacity: int = 1000         # 每个智能体回放缓冲区容量（同时用于限制内存）
    learning_rate: float = 1e-3         # Adam 优化器基础学习率
    gamma: float = 0.99                 # 奖励折扣因子
    target_update_tau: float = 1.0      # 目标网络更新系数（保留兼容，实际使用 target_soft_tau）
    # 目标网络 Polyak 软更新系数：每次更新后 target = tau*online + (1-tau)*target
    target_soft_tau: float = 0.005
    # Q 值 / TD 目标裁剪幅度：环境单步奖励约 -31~+110，正常 Q 在 ±100 内，200 可阻断发散
    q_clip_value: float = 200.0
    # 逐元素梯度裁剪兜底（与梯度范数裁剪配合，防止个别参数梯度过大）
    grad_value_clip: float = 10.0
    # 出现 NaN/Inf 等非有限损失时是否跳过该步更新，避免坏数据污染参数
    skip_nonfinite_loss: bool = True

    # 进度打印：每多少个回合打印一行进度（不依赖 tqdm）
    progress_print_episodes: int = 10
    # 是否在每张地图训练结束后保存中间检查点（便于观察进度、中断恢复）
    save_interim_checkpoint: bool = True

    # 探索率（ε-贪心）
    epsilon_start: float = 1.0          # 初始探索率
    epsilon_min: float = 0.01           # 探索率下限
    epsilon_num_episodes: int = 2000    # 探索率衰减所参考的总回合数

    # ---------------- 遗忘参数 ----------------
    # 各智能体循环分配的遗忘策略：complete=完全，partial=部分，gradual=渐进
    agent_strategies: List[str] = field(
        default_factory=lambda: ["complete", "partial", "gradual"])
    # 源智能体（--forget-agent 选中者）当前这一次运行使用的遗忘策略；
    # 由入口在三种策略间循环赋值，用于三种方法的对比实验
    source_forget_strategy: str = "complete"
    # 多智能体遗忘组织模式：single / cascading / consensus / subset
    forget_mode: str = "cascading"
    # 执行遗忘操作的智能体索引列表（从 0 开始）
    agent_to_forget_ids: List[int] = field(default_factory=lambda: [0])
    # 随机遗忘地图数量的上下限（主训练函数随机选取时使用）
    forget_min: int = 3
    forget_max: int = 5
    # 固定遗忘地图（1-based，消融实验使用，与论文保持一致）
    fixed_forget_map_ids: List[int] = field(
        default_factory=lambda: [1, 4, 8, 9, 19])

    # 三种遗忘策略的具体系数
    partial_importance_factor: float = 0.1   # 部分遗忘：重要性权重乘以此系数（降权不删除）
    gradual_forget_ratio: float = 0.7        # 渐进遗忘：删除该比例的低优先级经验
    cascade_ratio: float = 0.3               # 级联遗忘：邻居经验权重乘以此系数

    # ---------------- 梯度上升定向遗忘 ----------------
    gradient_unlearn_steps: int = 10     # 梯度上升迭代步数
    gradient_clip: float = 1.0           # 梯度裁剪上限
    distillation_weight: float = 0.5     # 知识蒸馏在总损失中的权重
    coop_reg_weight: float = 0.1         # 协同特征正则权重（lambda）

    # ---------------- 协同通道触发频率 ----------------
    share_interval_steps: int = 10       # 每多少环境步触发一次经验共享
    share_ratio: float = 0.2             # 共享有效经验的比例
    sync_interval_episodes: int = 5      # 每多少回合触发一次参数软同步
    sync_ratio: float = 0.05             # 参数软同步（Polyak）比例
    critical_layer_sync_factor: float = 0.3  # 关键层（输出层）同步比例再乘此因子

    # ---------------- 恢复阶段 ----------------
    # 每个遗忘地图对应的恢复回合数（运行时再按遗忘地图数量动态调整）
    recovery_episodes_base: int = 50
    # 三阶段（调整/巩固/优化）学习率系数与关键层保护系数
    recovery_lr_factors: List[float] = field(
        default_factory=lambda: [0.5, 0.8, 1.0])
    critical_protection: List[float] = field(
        default_factory=lambda: [0.8, 0.56, 0.32])   # 关键层（lin3）保护权重
    hidden_protection: List[float] = field(
        default_factory=lambda: [0.3, 0.2, 0.1])     # 隐藏层保护权重
    recovery_dynamic_weight: float = 0.1 # 恢复损失动态权重基数

    # ---------------- 评估参数 ----------------
    eval_episodes: int = 5               # 每张地图评估回合数
    eval_max_steps: int = 1000           # 评估时单回合最大步数
    eval_epsilon: float = 0.05           # 评估时探索率
    completeness_episodes: int = 20      # 遗忘完整度评估回合数

    # 绘图语言：en=英文（Times New Roman，默认，适配英文论文与无中文字体的服务器）；
    # zh=中文（微软雅黑，需项目根目录存在 msyh.ttc）
    figure_language: str = "en"

    # ---------------- 模块开关（消融时逐项关闭，主实验全部开启） ----------------
    enable_distillation: bool = True         # 知识蒸馏
    enable_gradient_unlearning: bool = True   # 梯度上升定向遗忘
    enable_experience_sharing: bool = True    # 经验共享
    enable_parameter_sync: bool = True        # 参数软同步
    enable_buffer_optimization: bool = True   # 缓冲区优先级采样
    enable_coop_regularization: bool = True   # 协同特征正则

    # ---------------- 路径与运行设备 ----------------
    paths: PathConfig = field(default_factory=PathConfig)
    device: Optional[str] = None          # None=自动选择；可强制指定 "cpu" 或 "cuda"

    @property
    def map_json(self) -> str:
        """当前数据集对应的地图 JSON 路径。"""
        return self.paths.map_json_path(self.dataset)

    @property
    def forget_agent_position(self) -> int:
        """
        遗忘智能体的对外编号（1-based）：
        代码索引 0-3 对应实际编号 1-4，取第一个执行遗忘的智能体。
        """
        first = self.agent_to_forget_ids[0] if self.agent_to_forget_ids else 0
        return first + 1

    def experiment_dir_name(self, seed: Optional[int] = None) -> str:
        """
        生成单次实验目录名：数据集-拓扑-批次标签-遗忘智能体编号。
        例如 grid_world-fully_connected-1234-1。
        当 seed 不是默认种子（default_seed，默认 42）时，再追加 -seedxxx，
        例如 grid_world-fully_connected-1234-1-seed43。
        """
        name = (f"{self.dataset}-{self.topology_type}-"
                f"{self.paths.batch_label}-{self.forget_agent_position}")
        if seed is not None and seed != self.default_seed:
            name += f"-seed{seed}"
        return name

    def experiment_dir(self, seed: Optional[int] = None) -> str:
        """生成位于 results 下的单次实验完整目录路径。"""
        return os.path.join(self.paths.result_root,
                            self.experiment_dir_name(seed))

    def all_experiment_dir_name(self, seed: Optional[int] = None) -> str:
        """
        all 模式（一次跑全部拓扑）的总目录名：数据集-批次标签-遗忘智能体编号。
        不含拓扑段，例如 grid_world-1234-1；各拓扑在其下再分子目录。
        当 seed 不是默认种子时，再追加 -seedxxx，例如 grid_world-1234-1-seed43。
        """
        name = (f"{self.dataset}-{self.paths.batch_label}-"
                f"{self.forget_agent_position}")
        if seed is not None and seed != self.default_seed:
            name += f"-seed{seed}"
        return name

    def all_experiment_dir(self, seed: Optional[int] = None) -> str:
        """all 模式总目录的完整路径。"""
        return os.path.join(self.paths.result_root,
                            self.all_experiment_dir_name(seed))

    def to_dict(self) -> dict:
        """转为普通字典，便于序列化保存。"""
        return asdict(self)


# ----------------------------------------------------------------------
# 消融实验矩阵
# ----------------------------------------------------------------------
def safe_dir_name(name: str) -> str:
    """把变体名中不能作为单个目录名的字符替换为安全字符。

    变体显示名形如 "W/O_Distillation"，其中的 "/" 在 os.path.join 时会被
    当成路径分隔符，错误地拆成 W/ 与 O_Distillation 两层目录。这里统一把
    斜杠（含 Windows 反斜杠）替换为连字符 "-"，得到 "W-O_Distillation"，
    既保证目录安全，又尽量贴近原写法、可读性好。
    """
    return str(name).replace("/", "-").replace("\\", "-")


def build_ablation_matrix() -> dict:
    """
    构建论文中的六组消融实验配置：
    一个完整系统 + 五个分别关闭单一模块的变体。
    返回 {实验名称: MARUConfig} 字典。
    """
    # 完整系统基线配置
    base = MARUConfig()
    # 消融实验统一使用固定遗忘地图、较短预算，与原实验保持一致
    base.max_episodes_per_map = 50
    base.max_steps_per_episode = 200
    base.forget_mode = "cascading"
    base.agent_strategies = ["complete", "partial", "gradual", "gradual"]

    # 各消融变体的开关名称与需要关闭的字段
    variants = {
        "Full_System": None,
        "W/O_Distillation": "enable_distillation",
        "W/O_Gradient_Unlearning": "enable_gradient_unlearning",
        "W/O_Experience_Sharing": "enable_experience_sharing",
        "W/O_Parameter_Sync": "enable_parameter_sync",
        "W/O_Buffer_Optimization": "enable_buffer_optimization",
    }

    matrix = {}
    for name, switch in variants.items():
        cfg = MARUConfig(**{k: v for k, v in base.to_dict().items()
                            if k != "paths"})
        cfg.paths = base.paths
        if switch is not None:
            setattr(cfg, switch, False)
        matrix[name] = cfg
    return matrix
