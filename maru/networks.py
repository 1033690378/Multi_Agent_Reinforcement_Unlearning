# -*- coding: utf-8 -*-
"""
神经网络模块
============
定义带蒸馏旁路的 DQN 网络 DistilledDQN：
主干网络负责动作价值估计，蒸馏辅助网络承接教师知识，
独立特征提取器用于协同特征对齐。
"""
import torch
import torch.nn as nn


class DistilledDQN(nn.Module):
    """带知识蒸馏旁路与特征提取器的三层全连接 Q 网络。"""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        # ---------------- 主干 Q 网络 ----------------
        self.lin1 = nn.Linear(input_dim, 128)
        self.lin2 = nn.Linear(128, 64)
        self.lin3 = nn.Linear(64, output_dim)

        # ---------------- 蒸馏辅助网络（结构与主干相同） ----------------
        self.distill_lin1 = nn.Linear(input_dim, 128)
        self.distill_lin2 = nn.Linear(128, 64)
        self.distill_lin3 = nn.Linear(64, output_dim)

        # ---------------- 独立特征提取器（供蒸馏与协同正则使用） ----------------
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """主干网络前向传播，输出各动作的 Q 值。"""
        x = torch.relu(self.lin1(x))
        x = torch.relu(self.lin2(x))
        return self.lin3(x)

    def distill_forward(self, x: torch.Tensor) -> torch.Tensor:
        """蒸馏辅助网络前向传播，输出蒸馏分支的 Q 值。"""
        x = torch.relu(self.distill_lin1(x))
        x = torch.relu(self.distill_lin2(x))
        return self.distill_lin3(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取中间特征向量，用于智能体间的协同特征对齐。"""
        return self.feature_extractor(x)
