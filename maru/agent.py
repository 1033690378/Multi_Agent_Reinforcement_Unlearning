# -*- coding: utf-8 -*-
"""
增强型 DQN 智能体模块
======================
MARU 框架的核心执行单元，集成四类能力：
1. 基于 Q 学习的策略更新（含优先级与重要性权重）；
2. 知识蒸馏（学生旁路对齐教师 Q 分布）；
3. 梯度上升定向遗忘（在目标地图上反向修正 Q 值）；
4. 遗忘后分阶段恢复（调整/巩固/优化三阶段，保护关键层）。
各能力均可通过配置开关关闭，以支持消融实验。
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import DistilledDQN
from .utils import get_device


class EnhancedDQNAgent:
    """带蒸馏、定向遗忘与分阶段恢复能力的 DQN 智能体。"""

    def __init__(self, state_dim: int, action_dim: int, replay_buffer,
                 agent_id: int, config):
        # 运行设备（可由配置强制指定）
        self.device = get_device(config.device)
        self.agent_id = agent_id
        self.action_dim = action_dim
        self.gamma = config.gamma
        self.config = config

        # 主网络与优化器
        self.model = DistilledDQN(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate)
        self.base_lr = config.learning_rate
        self.loss_fn = nn.MSELoss(reduction="mean")
        self.replay_buffer = replay_buffer

        # 目标网络：结构与主网络一致，仅用于稳定 TD 目标，不参与梯度优化
        self.target_model = DistilledDQN(state_dim, action_dim).to(self.device)
        # 初始令目标网络与主网络完全相同
        self.sync_target_network()

        # ---------------- 知识蒸馏 ----------------
        # 关闭蒸馏时权重置 0，等价于不使用该分支
        self.distillation_weight = (config.distillation_weight
                                    if config.enable_distillation else 0.0)
        self.teacher_model = None

        # ---------------- 遗忘策略参数 ----------------
        self.forget_strategy = "gradual"
        self.forget_ratio = config.gradual_forget_ratio
        self.importance_factor = config.partial_importance_factor
        self.current_map_id = 0
        self.forgotten_map_ids = set()

        # ---------------- 遗忘后恢复状态 ----------------
        self.restore_factor = 0.3
        self.is_recovering = False
        self.recovery_progress = 0.0
        self.recovery_phase = 0          # 0 调整、1 巩固、2 优化
        self.recovery_episodes = 0
        self.total_recovery_steps = 0
        self.pretrained_params = None
        self.critical_layers = ["lin3"]  # 输出层为重点保护的关键层
        self.recovery_checkpoints = []

    # ------------------------------------------------------------------
    # 教师模型与遗忘前参数
    # ------------------------------------------------------------------
    def set_teacher_model(self, teacher_model) -> None:
        """注入教师网络，用于蒸馏与梯度上升目标构造。"""
        self.teacher_model = teacher_model

    def save_pretrained_params(self) -> None:
        """保存遗忘前的模型参数，作为恢复阶段的对齐参考。"""
        self.pretrained_params = {
            k: v.clone() for k, v in self.model.state_dict().items()}

    # ------------------------------------------------------------------
    # 目标网络同步
    # ------------------------------------------------------------------
    def sync_target_network(self) -> None:
        """硬同步：把主网络参数完整复制到目标网络。"""
        self.target_model.load_state_dict(self.model.state_dict())

    def soft_update_target(self) -> None:
        """Polyak 软更新：目标网络缓慢追踪主网络，降低自举目标的波动。"""
        tau = self.config.target_soft_tau
        with torch.no_grad():
            for target_param, online_param in zip(
                    self.target_model.parameters(),
                    self.model.parameters()):
                target_param.data.mul_(1.0 - tau).add_(
                    tau * online_param.data)

    # ------------------------------------------------------------------
    # 恢复检查点
    # ------------------------------------------------------------------
    def save_recovery_checkpoint(self, step):
        """保存恢复检查点，仅保留最近三个。"""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "recovery_progress": self.recovery_progress,
            "recovery_phase": self.recovery_phase,
            "step": step,
        }
        self.recovery_checkpoints.append(checkpoint)
        if len(self.recovery_checkpoints) > 3:
            self.recovery_checkpoints.pop(0)
        return checkpoint

    def load_best_checkpoint(self) -> bool:
        """加载最近一个检查点（默认策略）。"""
        if not self.recovery_checkpoints:
            return False
        checkpoint = self.recovery_checkpoints[-1]
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.recovery_progress = checkpoint["recovery_progress"]
        self.recovery_phase = checkpoint["recovery_phase"]
        return True

    # ------------------------------------------------------------------
    # 梯度上升定向遗忘
    # ------------------------------------------------------------------
    def gradient_unlearning(self, map_id: int, steps: int = None,
                            batch_size: int = 32) -> float:
        """
        在目标地图上对教师引导的 TD 目标取负损失，
        通过梯度上升让当前 Q 值远离原目标，实现参数级知识移除。
        """
        # 消融开关：关闭梯度上升时直接返回
        if not self.config.enable_gradient_unlearning:
            return 0.0
        if map_id not in self.replay_buffer.map_experiences:
            return 0.0

        steps = steps or self.config.gradient_unlearn_steps
        total_loss = 0.0
        effective_steps = 0
        self.model.train()

        for _ in range(steps):
            batch = self.replay_buffer.sample(batch_size, map_id=map_id)
            state, action, reward, next_state, done, _, _ = batch
            if state is None:
                break

            state = torch.FloatTensor(state).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            action = torch.LongTensor(action).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            done = torch.FloatTensor(done).to(self.device)

            # 当前策略在所选动作上的 Q 值
            q_value = self.model(state).gather(
                1, action.unsqueeze(1)).squeeze(1)

            # 教师引导的 TD 目标；教师缺失时以零目标兜底
            q_clip = self.config.q_clip_value
            with torch.no_grad():
                if self.teacher_model is not None:
                    target_q = self.teacher_model(next_state).max(1)[0]
                else:
                    target_q = torch.zeros_like(q_value)
                # 裁剪教师 Q 与 TD 目标，避免大目标放大梯度上升扰动
                target_q = torch.clamp(target_q, -q_clip, q_clip)
                expected_q = reward + self.gamma * target_q * (1 - done)
                expected_q = torch.clamp(expected_q, -q_clip, q_clip)

            # 负 MSE：梯度上升，拉大与原目标的差异
            unlearn_loss = -self.loss_fn(q_value, expected_q)
            # 非有限损失跳过本次更新
            if (self.config.skip_nonfinite_loss
                    and not torch.isfinite(unlearn_loss)):
                continue
            self.optimizer.zero_grad()
            unlearn_loss.backward()
            # 范数裁剪 + 逐元素裁剪双重保护
            nn.utils.clip_grad_norm_(self.model.parameters(),
                                     self.config.gradient_clip)
            nn.utils.clip_grad_value_(self.model.parameters(),
                                      self.config.grad_value_clip)
            self.optimizer.step()

            total_loss += unlearn_loss.item()
            effective_steps += 1

        return total_loss / effective_steps if effective_steps else 0.0

    # ------------------------------------------------------------------
    # 常规网络更新
    # ------------------------------------------------------------------
    def update(self, batch_size: int, neighbor_agents=None,
               use_importance: bool = True) -> float:
        """采样经验并综合 TD、蒸馏、协同正则与恢复损失完成一次更新。"""
        if len(self.replay_buffer) < batch_size:
            return 0.0

        batch = self.replay_buffer.sample(
            batch_size, forgotten_maps=self.forgotten_map_ids)
        state, action, reward, next_state, done, indices, weights = batch
        if state is None:
            return 0.0

        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)

        assert len(indices) == len(weights), \
            f"索引数量 {len(indices)} 与权重数量 {len(weights)} 不匹配"

        # 应用部分遗忘下调后的重要性权重
        if use_importance:
            min_len = min(len(indices), len(weights))
            idx_slice = indices[:min_len]
            imp = torch.FloatTensor(
                [self.replay_buffer.importance_weights[i]
                 for i in idx_slice]).to(self.device)
            weights = weights[:min_len] * imp

        assert state.shape[1] == self.model.lin1.in_features, \
            f"输入状态维度不匹配: {state.shape[1]} != {self.model.lin1.in_features}"

        # -------------- 基础 Q 学习损失 --------------
        q_value = self.model(state).gather(
            1, action.unsqueeze(1)).squeeze(1)
        # 用缓慢更新的目标网络（而非在线网络自身）计算下一状态 Q，
        # 避免自举高估与目标随每次更新立即变化造成的正反馈发散
        q_clip = self.config.q_clip_value
        with torch.no_grad():
            next_q_value = self.target_model(next_state).max(1)[0]
            # 裁剪下一状态 Q 与 TD 目标，把回报限制在合理量级
            next_q_value = torch.clamp(next_q_value, -q_clip, q_clip)
            expected_q = reward + self.gamma * next_q_value * (1 - done)
            expected_q = torch.clamp(expected_q, -q_clip, q_clip)

        # TD 误差反馈到缓冲区优先级
        td_errors = q_value - expected_q.detach()
        self.replay_buffer.update_priorities(
            indices, td_errors.cpu().detach().numpy())

        loss = (weights * self.loss_fn(q_value, expected_q.detach())).mean()

        # -------------- 知识蒸馏损失 --------------
        if self.distillation_weight > 0 and self.teacher_model is not None:
            with torch.no_grad():
                teacher_q = self.teacher_model(state)
            student_q = self.model.distill_forward(state)
            distill_loss = F.kl_div(
                F.log_softmax(student_q, dim=1),
                F.softmax(teacher_q, dim=1),
                reduction="batchmean")
            loss = ((1 - self.distillation_weight) * loss
                    + self.distillation_weight * distill_loss)

        # -------------- 协同特征正则 --------------
        if (self.config.enable_coop_regularization
                and neighbor_agents and len(neighbor_agents) > 0):
            self_features = self.model.get_features(state)
            coop_loss = 0.0
            for neighbor in neighbor_agents:
                with torch.no_grad():
                    other_features = neighbor.model.get_features(state)
                coop_loss += F.mse_loss(self_features, other_features)
            coop_loss = coop_loss / len(neighbor_agents) \
                * self.config.coop_reg_weight
            loss += coop_loss

        # -------------- 遗忘后分阶段恢复损失 --------------
        if self.is_recovering and self.pretrained_params is not None:
            loss += self._compute_recovery_loss()

        # 恢复阶段动态调整学习率
        if self.is_recovering:
            lr_factor = (self.restore_factor
                         * self.config.recovery_lr_factors[self.recovery_phase])
            for group in self.optimizer.param_groups:
                group["lr"] = self.base_lr * lr_factor

        # 非有限损失（NaN/Inf）直接跳过本步，避免一次坏数据污染参数
        if self.config.skip_nonfinite_loss and not torch.isfinite(loss):
            return 0.0

        # 反向更新：先做梯度范数裁剪，再做逐元素裁剪兜底
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(),
                                 self.config.gradient_clip)
        nn.utils.clip_grad_value_(self.model.parameters(),
                                  self.config.grad_value_clip)
        self.optimizer.step()
        # 本次更新后令目标网络缓慢追踪主网络
        self.soft_update_target()

        # 更新恢复进度并判断阶段切换
        if self.is_recovering:
            self._advance_recovery()

        return loss.item()

    def _compute_recovery_loss(self) -> torch.Tensor:
        """按当前恢复阶段计算向遗忘前参数对齐的恢复损失。"""
        recovery_loss = 0.0
        current_params = self.model.state_dict()
        # 关键层与隐藏层在本阶段的保护权重
        critical_w = self.config.critical_protection[self.recovery_phase]
        hidden_w = self.config.hidden_protection[self.recovery_phase]

        for name in current_params:
            if name not in self.pretrained_params:
                continue
            is_critical = any(layer in name for layer in self.critical_layers)
            weight = critical_w if is_critical else hidden_w
            recovery_loss += F.mse_loss(
                current_params[name], self.pretrained_params[name]) * weight

        # 恢复损失权重随进度衰减，避免后期过度约束
        dynamic_weight = max(
            0.01, self.config.recovery_dynamic_weight
            * (1 - self.recovery_progress))
        return recovery_loss * dynamic_weight

    def _advance_recovery(self) -> None:
        """更新恢复进度，并在达到阈值时切换阶段或结束恢复。"""
        self.recovery_episodes += 1
        self.recovery_progress = min(
            1.0, self.recovery_episodes / max(1, self.total_recovery_steps))

        if self.recovery_progress >= 0.33 and self.recovery_phase == 0:
            self.recovery_phase = 1
            self.save_recovery_checkpoint(self.recovery_episodes)
            print(f"智能体 {self.agent_id} 恢复进入巩固阶段 "
                  f"(进度 {self.recovery_progress:.2f})")
        elif self.recovery_progress >= 0.66 and self.recovery_phase == 1:
            self.recovery_phase = 2
            self.save_recovery_checkpoint(self.recovery_episodes)
            print(f"智能体 {self.agent_id} 恢复进入优化阶段 "
                  f"(进度 {self.recovery_progress:.2f})")
        elif self.recovery_progress >= 1.0:
            self.end_recovery_phase()
            print(f"智能体 {self.agent_id} 恢复完成")

    # ------------------------------------------------------------------
    # 动作选择
    # ------------------------------------------------------------------
    def get_action(self, state, epsilon: float = 0.1):
        """ε-贪心选择动作。"""
        if random.random() < epsilon:
            return random.randrange(self.action_dim), epsilon
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.model(state_t).max(1)[1].data[0].item()
        return action, epsilon

    # ------------------------------------------------------------------
    # 恢复阶段控制
    # ------------------------------------------------------------------
    def start_recovery_phase(self, total_steps: int) -> None:
        """进入遗忘后恢复阶段。"""
        self.is_recovering = True
        self.recovery_progress = 0.0
        self.recovery_phase = 0
        self.recovery_episodes = 0
        self.total_recovery_steps = total_steps
        self.recovery_checkpoints = []
        print(f"智能体 {self.agent_id} 开始恢复，目标步数 {total_steps}")

    def end_recovery_phase(self) -> None:
        """结束恢复阶段并还原基础学习率。"""
        self.is_recovering = False
        self.recovery_progress = 0.0
        self.recovery_phase = 0
        self.recovery_episodes = 0
        self.total_recovery_steps = 0
        for group in self.optimizer.param_groups:
            group["lr"] = self.base_lr

    # ------------------------------------------------------------------
    # 地图遗忘入口
    # ------------------------------------------------------------------
    def forget_map(self, map_id: int):
        """先在缓冲区层面遗忘，再用梯度上升做参数级修正。"""
        if map_id in self.forgotten_map_ids:
            print(f"智能体 {self.agent_id} 已遗忘地图 {map_id}，跳过")
            return 0, 0.0

        # 缓冲区层面：按所选策略删除或降权
        if self.forget_strategy == "complete":
            forgotten = self.replay_buffer.complete_forget_map(map_id)
        elif self.forget_strategy == "partial":
            forgotten = self.replay_buffer.partial_forget_map(
                map_id, self.importance_factor)
        else:  # gradual
            forgotten = self.replay_buffer.gradual_forget_map(
                map_id, self.forget_ratio)

        # 参数层面：梯度上升定向修正
        unlearn_loss = self.gradient_unlearning(map_id)
        self.forgotten_map_ids.add(map_id)
        return forgotten, unlearn_loss
