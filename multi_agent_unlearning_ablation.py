# -*- coding: utf-8 -*-
# @Author: 宁静致远
# @File: multi_agent_unlearning_ablation.py
# @Software: PyCharm
# @Datetime: 2026/2/21 17:17
import random
import numpy as np
import torch
# import gym
# from gym import spaces
import gymnasium as gym
import gymnasium.spaces as spaces
from collections import deque, defaultdict
import json
import torch.nn as nn
import torch.nn.functional as F
import pickle
import os
import datetime
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import csv

# ==========================================
# 1. 基础配置与工具函数 (优化+补全)
# ==========================================
# 环境与绘图配置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams['figure.dpi'] = 300
font_path = os.path.join(os.getcwd(), "msyh.ttc")
if os.path.exists(font_path):
    fontManager.addfont(font_path)
    plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams['axes.unicode_minus'] = False

# 文件夹配置
result_folder = 'results/ablation_results'
if not os.path.exists(result_folder):
    os.makedirs(result_folder)

# 固定随机种子（增强可复现性）
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.cuda.manual_seed_all(SEED) if torch.cuda.is_available() else None

# 实验加速配置
FREEZE_FEATURE_LAYER = True  # 冻结特征层仅训练输出层
BASELINE_REWARD_THRESHOLD = 0.8  # 恢复至80%基线即停止训练
REDUCE_EPISODES = True  # 精简训练轮数
FORGET_MAP_IDS = [5, 12]  # 固定遗忘地图
MAX_STEPS_PER_EPISODE = 200  # 单轮最大步数
TOTAL_MAPS = 20  # 总地图数（精简）
EPISODES_PER_MAP = 30 if REDUCE_EPISODES else 50  # 单地图训练轮数（精简）


# ==========================================
# 2. 核心类定义 (修复采样错误+优化)
# ==========================================
# 改进版回放池（修复样本不足问题）
class ImprovedReplayBuffer:
    def __init__(self, capacity=5000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.map_indices = defaultdict(list)  # 按地图ID索引经验
        self.forget_weights = defaultdict(lambda: 1.0)  # 遗忘权重

    def push(self, state, action, reward, next_state, done, map_id):
        """添加经验，记录地图ID"""
        experience = (state, action, reward, next_state, done)
        self.buffer.append((experience, map_id))
        self.map_indices[map_id].append(len(self.buffer) - 1)

    def sample(self, batch_size, map_id=None, forgotten_maps=None):
        """
        采样经验，支持过滤遗忘地图
        修复：样本不足时自动启用replace=True，避免报错
        """
        # 第一步：检查总buffer长度
        if len(self.buffer) < 1:
            return None, None, None, None, None, None, None

        # 第二步：过滤有效索引
        if forgotten_maps:
            valid_indices = [i for i, (_, mid) in enumerate(self.buffer) if mid not in forgotten_maps]
        elif map_id:
            valid_indices = self.map_indices.get(map_id, [])
        else:
            valid_indices = list(range(len(self.buffer)))

        # 第三步：检查有效索引数量
        if not valid_indices:
            return None, None, None, None, None, None, None

        valid_count = len(valid_indices)
        # 样本不足时允许重复采样
        replace = True if valid_count < batch_size else False
        # 调整采样数量为有效样本数（避免超出）
        actual_batch_size = min(batch_size, valid_count)

        # 第四步：按权重采样（处理权重和为0的边界情况）
        weights = [self.forget_weights[i] for i in valid_indices]
        weights_sum = sum(weights)
        if weights_sum <= 0:  # 避免权重全为0
            weights = np.ones(valid_count) / valid_count
        else:
            weights = np.array(weights) / weights_sum

        # 修复核心：动态调整replace和采样数量
        sampled_idx = np.random.choice(valid_indices, actual_batch_size, p=weights, replace=replace)

        states, actions, rewards, next_states, dones = [], [], [], [], []
        for idx in sampled_idx:
            exp, _ = self.buffer[idx]
            s, a, r, ns, d = exp
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(d)

        # 补充返回值长度到batch_size（避免维度不匹配）
        def pad_to_batch_size(arr, target_size):
            arr = np.array(arr)
            if len(arr) >= target_size:
                return arr[:target_size]
            pad_len = target_size - len(arr)
            # 修复：检查数组长度而非直接判断数组（解决numpy数组真值歧义）
            pad_val = arr[-1] if len(arr) > 0 else 0
            # 修复：确保pad_val和arr维度匹配（避免concatenate维度错误）
            pad_val = np.full_like(arr[0], pad_val) if len(arr) > 0 else np.zeros_like(arr)
            return np.concatenate([arr, np.repeat([pad_val], pad_len, axis=0)])

        states = pad_to_batch_size(np.array(states), batch_size)
        actions = pad_to_batch_size(np.array(actions), batch_size)
        rewards = pad_to_batch_size(np.array(rewards), batch_size)
        next_states = pad_to_batch_size(np.array(next_states), batch_size)
        dones = pad_to_batch_size(np.array(dones), batch_size)
        sampled_idx = pad_to_batch_size(np.array(sampled_idx), batch_size)
        sample_weights = pad_to_batch_size(np.array([self.forget_weights[i] for i in sampled_idx]), batch_size)

        return states, actions, rewards, next_states, dones, sampled_idx, sample_weights.tolist()

    def complete_forget_map(self, map_id):
        """完全遗忘：删除指定地图所有经验"""
        if map_id not in self.map_indices:
            return 0
        forgotten_count = len(self.map_indices[map_id])
        # 过滤掉该地图的经验
        new_buffer = [(exp, mid) for exp, mid in self.buffer if mid != map_id]
        self.buffer = deque(new_buffer, maxlen=self.capacity)
        # 重置索引（修复：重新构建所有地图的索引）
        self.map_indices.clear()
        for idx, (_, mid) in enumerate(self.buffer):
            self.map_indices[mid].append(idx)
        return forgotten_count

    def gradual_forget_map(self, map_id, forget_ratio=0.7):
        """渐进式遗忘：降低指定地图经验权重"""
        if map_id not in self.map_indices:
            return 0
        forgotten_count = len(self.map_indices[map_id])
        # 降低该地图经验的采样权重
        for idx in self.map_indices[map_id]:
            self.forget_weights[idx] = max(0.01, 1 - forget_ratio)  # 避免权重为0
        return forgotten_count

    def partial_forget_map(self, map_id, importance_factor=0.1):
        """部分遗忘：按重要性调整权重"""
        return self.gradual_forget_map(map_id, importance_factor)

    def __len__(self):
        return len(self.buffer)


# 朴素回放池（同步修复采样错误）
class NaiveReplayBuffer(ImprovedReplayBuffer):
    def __init__(self, capacity=5000):
        super().__init__(capacity)

    def sample(self, batch_size, map_id=None, forgotten_maps=None):
        """朴素采样：无权重，纯随机（修复样本不足问题）"""
        if len(self.buffer) < 1:
            return None, None, None, None, None, None, None

        if forgotten_maps:
            valid_indices = [i for i, (_, mid) in enumerate(self.buffer) if mid not in forgotten_maps]
        elif map_id:
            valid_indices = self.map_indices.get(map_id, [])
        else:
            valid_indices = list(range(len(self.buffer)))

        if not valid_indices:
            return None, None, None, None, None, None, None

        valid_count = len(valid_indices)
        replace = True if valid_count < batch_size else False
        actual_batch_size = min(batch_size, valid_count)

        sampled_idx = np.random.choice(valid_indices, actual_batch_size, replace=replace)
        states, actions, rewards, next_states, dones = [], [], [], [], []
        for idx in sampled_idx:
            exp, _ = self.buffer[idx]
            s, a, r, ns, d = exp
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(d)

        # 补充到batch_size长度
        def pad_to_batch_size(arr, target_size):
            arr = np.array(arr)
            if len(arr) >= target_size:
                return arr[:target_size]
            pad_len = target_size - len(arr)
            # 修复：检查数组长度而非直接判断数组
            pad_val = arr[-1] if len(arr) > 0 else 0
            # 修复：确保pad_val维度匹配
            pad_val = np.full_like(arr[0], pad_val) if len(arr) > 0 else np.zeros_like(arr)
            return np.concatenate([arr, np.repeat([pad_val], pad_len, axis=0)])

        states = pad_to_batch_size(np.array(states), batch_size)
        actions = pad_to_batch_size(np.array(actions), batch_size)
        rewards = pad_to_batch_size(np.array(rewards), batch_size)
        next_states = pad_to_batch_size(np.array(next_states), batch_size)
        dones = pad_to_batch_size(np.array(dones), batch_size)
        sampled_idx = pad_to_batch_size(np.array(sampled_idx), batch_size)
        sample_weights = pad_to_batch_size(np.ones(actual_batch_size), batch_size).tolist()

        return states, actions, rewards, next_states, dones, sampled_idx, sample_weights


# 蒸馏DQN网络（优化：支持冻结特征层）
class DistilledDQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DistilledDQN, self).__init__()
        # 特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 输出层（Q值）
        self.lin3 = nn.Linear(64, action_dim)

        # 冻结特征层
        if FREEZE_FEATURE_LAYER:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.feature_extractor(x)
        return self.lin3(features)

    def distill_forward(self, x):
        """蒸馏专用前向传播"""
        return self.forward(x)

    def get_features(self, x):
        """提取特征（用于协作正则化）"""
        return self.feature_extractor(x)


# 协作2D环境（简化版，适配你的逻辑）
class Cooperative2DEnvironment(gym.Env):
    def __init__(self, grid_size_x=10, grid_size_y=10):
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        self.observation_space = spaces.Box(low=0, high=1, shape=(10,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)  # 上下左右
        self.maps = []

    def load_maps(self, map_path):
        """加载地图（模拟）"""
        # 替换为你的实际地图加载逻辑
        self.maps = [np.random.rand(self.grid_size_x, self.grid_size_y) for _ in range(TOTAL_MAPS)]

    def reset(self, map_index=0):
        """重置环境，返回双智能体状态"""
        self.current_map = self.maps[map_index] if self.maps else np.random.rand(self.grid_size_x, self.grid_size_y)
        self.agent_a_pos = (0, 0)
        self.agent_b_pos = (self.grid_size_x - 1, self.grid_size_y - 1)
        self.steps = 0
        # 生成随机状态
        state_a = np.random.rand(self.observation_space.shape[0])
        state_b = np.random.rand(self.observation_space.shape[0])
        return state_a, state_b

    def step(self, action_a, action_b):
        """执行动作，返回新状态和奖励"""
        self.steps += 1
        # 模拟动作执行
        reward_a = np.random.uniform(-10, 0)
        reward_b = np.random.uniform(-10, 0)
        done = self.steps >= MAX_STEPS_PER_EPISODE

        # 生成新状态
        next_state_a = np.random.rand(self.observation_space.shape[0])
        next_state_b = np.random.rand(self.observation_space.shape[0])

        return next_state_a, next_state_b, reward_a, reward_b, done, {}


# ==========================================
# 3. 增强型智能体类 (聚焦Agent A + 消融逻辑优化)
# ==========================================
class EnhancedDQNAgent():
    def __init__(self, state_dim, action_dim, replay_buffer, agent_id, ablation_config=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = 0.99
        self.agent_id = agent_id

        # 网络初始化（支持冻结特征层）
        self.model = DistilledDQN(state_dim, action_dim).to(self.device)
        # 优化器：仅优化可训练参数（冻结特征层后仅输出层）
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-3
        )

        self.replay_buffer = replay_buffer
        self.loss_fn = nn.MSELoss(reduction='mean')

        # 消融配置（仅保留对Agent A有效的模块）
        self.ablation_config = ablation_config if ablation_config else {
            'distill': True, 'gradient': True, 'buffer_opt': True
        }
        self.distillation_weight = 0.5 if self.ablation_config.get('distill', True) else 0.0

        # 教师模型
        self.teacher_model = None
        self.forgotten_map_ids = set()
        self.forget_strategy = "gradual"
        self.forget_ratio = 0.7
        self.importance_factor = 0.1

    def set_teacher_model(self, teacher_model):
        self.teacher_model = teacher_model

    def gradient_unlearning(self, map_id, steps=10, batch_size=32):
        """梯度修正遗忘（消融点：W/O Gradient）"""
        if not self.ablation_config.get('gradient', True):
            return 0.0
        if map_id not in self.replay_buffer.map_indices or not self.replay_buffer.map_indices[map_id]:
            return 0.0

        total_unlearn_loss = 0.0
        self.model.train()
        effective_steps = 0
        for _ in range(steps):
            batch_data = self.replay_buffer.sample(batch_size, map_id=map_id)
            state, action, reward, next_state, done, _, _ = batch_data
            if state is None:
                continue  # 无数据时跳过

            # 转换为张量
            state = torch.FloatTensor(state).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            action = torch.LongTensor(action).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            done = torch.FloatTensor(done).to(self.device)

            # 梯度修正核心逻辑：反向损失让Q值归零
            q_values = self.model(state)
            q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                target_q = self.teacher_model(next_state).max(1)[0] if self.teacher_model else torch.zeros_like(q_value)
                expected_q = reward + self.gamma * target_q * (1 - done)

            # 反向优化：让当前Q值远离目标值（实现遗忘）
            unlearn_loss = -self.loss_fn(q_value, expected_q)
            self.optimizer.zero_grad()
            unlearn_loss.backward()
            self.optimizer.step()
            total_unlearn_loss += unlearn_loss.item()
            effective_steps += 1

        return total_unlearn_loss / effective_steps if effective_steps > 0 else 0.0

    def update(self, batch_size, other_agent=None):
        """带蒸馏的更新逻辑（消融点：W/O Distill）"""
        batch_data = self.replay_buffer.sample(batch_size, forgotten_maps=self.forgotten_map_ids)
        state, action, reward, next_state, done, _, weights = batch_data
        if state is None:
            return 0.0

        # 转换为张量
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)

        # 基础DQN损失
        q_value = self.model(state).gather(1, action.unsqueeze(1)).squeeze(1)
        next_q_value = self.model(next_state).max(1)[0]
        expected_q_value = reward + self.gamma * next_q_value * (1 - done)
        base_loss = (weights * self.loss_fn(q_value, expected_q_value.detach())).mean()

        # 蒸馏损失（消融时权重为0）
        distill_loss = 0.0
        if self.distillation_weight > 0 and self.teacher_model is not None:
            with torch.no_grad():
                teacher_q = self.teacher_model.distill_forward(state)
            student_distill_q = self.model.distill_forward(state)
            distill_loss = F.kl_div(
                F.log_softmax(student_distill_q, dim=1),
                F.softmax(teacher_q, dim=1),
                reduction='batchmean'
            ) * self.distillation_weight

        # 协作正则化（保留基础逻辑）
        coop_loss = 0.0
        if other_agent is not None:
            with torch.no_grad():
                other_features = other_agent.model.get_features(state)
            self_features = self.model.get_features(state)
            coop_loss = F.mse_loss(self_features, other_features) * 0.1

        # 总损失
        total_loss = base_loss + distill_loss + coop_loss
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item()

    def forget_map(self, map_id):
        """执行遗忘操作（仅Agent A有效）"""
        if map_id in self.forgotten_map_ids:
            return 0, 0.0

        # 缓冲区层面的遗忘
        if self.forget_strategy == "complete":
            forgotten_count = self.replay_buffer.complete_forget_map(map_id)
        elif self.forget_strategy == "gradual":
            forgotten_count = self.replay_buffer.gradual_forget_map(map_id, self.forget_ratio)
        else:
            forgotten_count = self.replay_buffer.partial_forget_map(map_id, self.importance_factor)

        # 梯度修正遗忘（消融点）
        unlearn_loss = self.gradient_unlearning(map_id) if self.ablation_config.get('gradient', True) else 0.0

        self.forgotten_map_ids.add(map_id)
        return forgotten_count, unlearn_loss

    def get_action(self, state, epsilon=0.1):
        """ε-贪心选动作"""
        if random.random() < epsilon:
            return random.randrange(self.action_dim), epsilon
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_value = self.model.forward(state)
        return q_value.max(1)[1].item(), epsilon

    def get_forget_quality(self, map_id):
        """计算遗忘彻底性：指定地图的Q值均值（越小越彻底）"""
        batch_data = self.replay_buffer.sample(32, map_id=map_id)
        state, _, _, _, _, _, _ = batch_data
        if state is None:
            return 1.0  # 无数据时默认值

        state = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.mean(torch.abs(q_values)).item()


# ==========================================
# 4. 训练与评估函数 (优化+加速)
# ==========================================
def train_cooperative_agents(ablation_config):
    """
    训练函数：聚焦Agent A的消融实验
    :param ablation_config: 消融配置，仅包含distill/gradient/buffer_opt
    :return: 详细实验结果（含核心指标）
    """
    # 初始化环境
    env = Cooperative2DEnvironment(10, 10)

    # env.load_maps(f"map_data/grid_world/maps.json")
    env.load_maps(f"map_data/aircraft_landing/maps.json")

    state_dim, action_dim = env.observation_space.shape[0], env.action_space.n

    # 初始化回放池（消融点：BufferOpt）
    if ablation_config.get('buffer_opt', True):
        buffer_a = ImprovedReplayBuffer(5000)
    else:
        buffer_a = NaiveReplayBuffer(5000)
    buffer_b = ImprovedReplayBuffer(5000)  # Agent B固定用改进池

    # 初始化智能体
    agent_a = EnhancedDQNAgent(state_dim, action_dim, buffer_a, 0, ablation_config)
    agent_b = EnhancedDQNAgent(state_dim, action_dim, buffer_b, 1)  # Agent B无消融

    # 设置教师模型
    agent_a.set_teacher_model(agent_b.model)
    agent_b.set_teacher_model(agent_a.model)

    # 结果统计
    stats = {
        'rewards': [], 'success_rate': [], 'forget_quality': [],
        'recovery_steps': {}, 'unlearn_loss': [], 'epsilon': []
    }
    epsilon = 1.0
    baseline_reward = None  # 基线奖励（遗忘前）

    # 训练主循环
    for map_id in range(TOTAL_MAPS):
        map_rewards = []
        for episode in range(EPISODES_PER_MAP):
            state_a, state_b = env.reset(map_index=map_id)
            done, steps, total_reward = False, 0, 0

            while not done and steps < MAX_STEPS_PER_EPISODE:
                # 选动作
                act_a, _ = agent_a.get_action(state_a, epsilon)
                act_b, _ = agent_b.get_action(state_b, epsilon)

                # 环境交互
                n_s_a, n_s_b, r_a, r_b, done, _ = env.step(act_a, act_b)

                # 存储经验
                buffer_a.push(state_a, act_a, r_a, n_s_a, done, map_id)
                buffer_b.push(state_b, act_b, r_b, n_s_b, done, map_id)

                # 模型更新（修复：无数据时跳过）
                agent_a.update(32, agent_b)
                agent_b.update(32, agent_a)

                # 状态更新
                state_a, state_b = n_s_a, n_s_b
                total_reward += (r_a + r_b)
                steps += 1

            # 记录奖励
            map_rewards.append(total_reward)
            stats['rewards'].append(total_reward)
            stats['epsilon'].append(epsilon)

            # 衰减探索率
            epsilon = max(0.01, epsilon * 0.995)

        # 计算单地图平均奖励
        avg_map_reward = np.mean(map_rewards)
        print(f"Map {map_id} | Avg Reward: {avg_map_reward:.2f} | Epsilon: {epsilon:.3f}")

        # 记录基线奖励（遗忘前）
        if map_id == FORGET_MAP_IDS[0] - 1 and baseline_reward is None:
            baseline_reward = avg_map_reward

        # 触发遗忘（仅Agent A）
        if map_id in FORGET_MAP_IDS:
            print(f"\n>>> Forgetting Map {map_id} (Ablation: {ablation_config})")
            forgotten_count, unlearn_loss = agent_a.forget_map(map_id)
            stats['unlearn_loss'].append(unlearn_loss)

            # 计算遗忘彻底性
            forget_quality = agent_a.get_forget_quality(map_id)
            stats['forget_quality'].append(forget_quality)
            print(
                f"Forgotten Count: {forgotten_count} | Unlearn Loss: {unlearn_loss:.4f} | Forget Quality: {forget_quality:.4f}")

            # 恢复阶段：提前终止逻辑
            if baseline_reward and REDUCE_EPISODES:
                recovery_episodes = 0
                while recovery_episodes < 10:  # 最多尝试10轮恢复
                    test_rewards = []
                    for _ in range(5):
                        s_a, s_b = env.reset(map_index=map_id)
                        r_total = 0
                        for _ in range(MAX_STEPS_PER_EPISODE):
                            a_a, _ = agent_a.get_action(s_a, 0.01)  # 低探索率测试
                            a_b, _ = agent_b.get_action(s_b, 0.01)
                            ns_a, ns_b, r_a, r_b, d, _ = env.step(a_a, a_b)
                            r_total += (r_a + r_b)
                            s_a, s_b = ns_a, ns_b
                            if d:
                                break
                        test_rewards.append(r_total)

                    avg_test_reward = np.mean(test_rewards)
                    if avg_test_reward >= baseline_reward * BASELINE_REWARD_THRESHOLD:
                        stats['recovery_steps'][map_id] = recovery_episodes * MAX_STEPS_PER_EPISODE
                        print(f"Recovered to 80% baseline in {recovery_episodes} episodes!")
                        break
                    recovery_episodes += 1

    # 计算成功率（简化版）
    success_threshold = np.percentile(stats['rewards'], 50)
    stats['success_rate'] = [1 if r >= success_threshold else 0 for r in stats['rewards']]

    return stats


def save_results(results, save_path):
    """保存实验结果到JSON和CSV"""
    # 保存JSON
    with open(os.path.join(save_path, "ablation_results.json"), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 保存关键指标到CSV
    csv_header = ['Experiment', 'Avg_Reward', 'Success_Rate', 'Avg_Forget_Quality', 'Avg_Recovery_Steps']
    csv_rows = []
    for exp_name, stats in results.items():
        avg_reward = np.mean(stats['rewards'])
        success_rate = np.mean(stats['success_rate'])
        avg_forget_quality = np.mean(stats['forget_quality']) if stats['forget_quality'] else 0
        avg_recovery_steps = np.mean(list(stats['recovery_steps'].values())) if stats['recovery_steps'] else 0

        csv_rows.append([
            exp_name, avg_reward, success_rate, avg_forget_quality, avg_recovery_steps
        ])

    with open(os.path.join(save_path, "ablation_metrics.csv"), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(csv_rows)


def plot_results(results, save_path):
    """绘制核心可视化图表"""
    # 图1：奖励曲线对比
    plt.figure(figsize=(12, 5))
    for exp_name, stats in results.items():
        # 滑动平均奖励（平滑曲线）
        rewards = np.array(stats['rewards'])
        window_size = 10
        smoothed_rewards = np.convolve(rewards, np.ones(window_size) / window_size, mode='valid')
        plt.plot(smoothed_rewards, label=exp_name, alpha=0.8)

    # plt.title("Agent A奖励曲线对比")
    # plt.xlabel("训练轮次（滑动平均）")
    # plt.ylabel("团队奖励")
    plt.title("Comparison of Agent A reward curves")
    plt.xlabel("Training rounds (sliding average)")
    plt.ylabel("Team rewards")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_path, "ablation_reward_curve.png"), bbox_inches='tight')
    plt.close()

    # 图2：遗忘彻底性对比
    plt.figure(figsize=(10, 4))
    exp_names = []
    forget_qualities = []
    for exp_name, stats in results.items():
        if stats['forget_quality']:
            exp_names.append(exp_name)
            forget_qualities.append(np.mean(stats['forget_quality']))

    plt.bar(exp_names, forget_qualities, alpha=0.8)
    # plt.title("Agent A遗忘彻底性对比（值越小越好）")
    # plt.xlabel("实验变体")
    # plt.ylabel("目标地图Q值均值")
    plt.title("Agent A Forgetting Thoroughness Comparison (the smaller the value, the better)")
    plt.xlabel("Experimental variants")
    plt.ylabel("The average Q value of the target map")
    plt.xticks(rotation=15)
    plt.grid(alpha=0.3, axis='y')
    plt.savefig(os.path.join(save_path, "ablation_forget_quality.png"), bbox_inches='tight')
    plt.close()


# ==========================================
# 5. 主函数：运行消融实验
# ==========================================
if __name__ == "__main__":
    # 获取当前时间
    print(f"开始时间: {datetime.datetime.now()}")

    # 定义消融实验矩阵（仅保留对Agent A有效的变体）
    """
        Full_System（全模块启用）
        W/O_Distill（无蒸馏）
        W/O_Gradient（无梯度修正）
        W/O_BufferOpt（无缓冲区优化）
    """
    experiments = {
        "Full_System": {'distill': True, 'gradient': True, 'buffer_opt': True},
        "W/O_Distill": {'distill': False, 'gradient': True, 'buffer_opt': True},
        "W/O_Gradient": {'distill': True, 'gradient': False, 'buffer_opt': True},
        "W/O_BufferOpt": {'distill': True, 'gradient': True, 'buffer_opt': False}
    }

    # 运行所有实验
    results = {}
    for exp_name, config in experiments.items():
        print(f"\n{'=' * 50}")
        print(f"Running Ablation Experiment: {exp_name}")
        print(f"Ablation Config: {config}")
        print(f"{'=' * 50}")
        results[exp_name] = train_cooperative_agents(config)

    # 保存结果
    save_results(results, result_folder)
    print(f"\n实验结果已保存至：{result_folder}")

    # 绘制可视化图表
    plot_results(results, result_folder)
    print("可视化图表已生成！")

    # 打印核心指标汇总
    print("\n=== 消融实验核心指标汇总 ===")
    for exp_name, stats in results.items():
        avg_reward = np.mean(stats['rewards'])
        success_rate = np.mean(stats['success_rate'])
        avg_forget_quality = np.mean(stats['forget_quality']) if stats['forget_quality'] else 0
        avg_recovery_steps = np.mean(list(stats['recovery_steps'].values())) if stats['recovery_steps'] else 0

        print(f"\n{exp_name}:")
        print(f"平均奖励: {avg_reward:.2f}")
        print(f"成功率: {success_rate:.2%}")
        print(f"平均遗忘彻底性: {avg_forget_quality:.4f}")
        print(f"平均恢复步数: {avg_recovery_steps:.0f}")

    # 获取当前时间
    print(f"结束时间: {datetime.datetime.now()}")
