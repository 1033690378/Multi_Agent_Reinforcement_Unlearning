# -*- coding: utf-8 -*-
"""
MARU —— 多智能体强化遗忘（Multi-Agent Reinforcement Unlearning）
=================================================================
一个面向通信拓扑约束的多智能体协同遗忘框架。

核心能力：
- 四种通信拓扑：全连接、环形、星形、二维网格；
- 四种遗忘模式：单智能体、级联、共识、子集；
- 差异化经验回放、蒸馏 Q 网络、梯度上升定向遗忘、
  协同特征正则、经验共享与参数软同步；
- 遗忘后分阶段恢复机制与遗忘完整度评估。

快速使用：
    from maru import MARUConfig, MARUTrainer
    config = MARUConfig()
    trainer = MARUTrainer(config, result_dir=config.paths.main_result_dir())
    agent_stats, team_stats, forget_maps = trainer.train()
"""

# 配置
from .config import (MARUConfig, PathConfig, build_ablation_matrix,
                     safe_dir_name)
# 工具
from .utils import (set_seed, get_device, ensure_dirs,
                    ResourceMonitor, setup_chinese_font,
                    save_json, load_json, save_pickle, load_pickle,
                    mean_std)
# 环境与地图
from .environment import MultiAgentEnvironment
from .map_generator import MapGenerator
# 网络、拓扑、回放
from .networks import DistilledDQN
from .topology import CommunicationTopology
from .replay_buffer import ImprovedReplayBuffer
# 智能体与遗忘
from .agent import EnhancedDQNAgent
from .forgetting import MultiAgentForgetting
from .cooperation import (multi_agent_share_experiences,
                          multi_agent_sync_params)
# 训练、评估、绘图
from .trainer import MARUTrainer
from .evaluation import (evaluate_recovery, evaluate_agents,
                         evaluate_forgetting_completeness)
from .plotting import (plot_training_results, plot_ablation_summary,
                       plot_multi_seed_summary, configure_figures,
                       set_plot_language, metric_label)
# CSV 导出
from .csv_export import (export_all_csv, export_curves_csv,
                         export_completeness_csv, export_recovery_csv,
                         export_final_csv)

__all__ = [
    # 配置
    "MARUConfig", "PathConfig", "build_ablation_matrix", "safe_dir_name",
    # 工具
    "set_seed", "get_device", "ensure_dirs", "ResourceMonitor",
    "setup_chinese_font", "save_json", "load_json",
    "save_pickle", "load_pickle", "mean_std",
    # 环境与地图
    "MultiAgentEnvironment", "MapGenerator",
    # 网络、拓扑、回放
    "DistilledDQN", "CommunicationTopology", "ImprovedReplayBuffer",
    # 智能体与遗忘
    "EnhancedDQNAgent", "MultiAgentForgetting",
    "multi_agent_share_experiences", "multi_agent_sync_params",
    # 训练、评估、绘图
    "MARUTrainer", "evaluate_recovery", "evaluate_agents",
    "evaluate_forgetting_completeness", "plot_training_results",
    "plot_ablation_summary", "plot_multi_seed_summary",
    "configure_figures", "set_plot_language", "metric_label",
    # CSV 导出
    "export_all_csv", "export_curves_csv", "export_completeness_csv",
    "export_recovery_csv", "export_final_csv",
]

__version__ = "1.0.0"
