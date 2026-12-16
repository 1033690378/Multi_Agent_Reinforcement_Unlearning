# -*- coding: utf-8 -*-
# @Author: 宁静致远
# @File: multi_agent_unlearning_N_ablation_en.py
# @Software: PyCharm
# @Datetime: 2025/6/12 14:30
# @Description: Multi-Agent Unlearning N - Ablation Study (English Version)
# 多智能体遗忘学习 N - 消融实验
import random
import numpy as np
import torch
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
# 1. 基础配置与工具函数
# ==========================================
# 环境与绘图配置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams['figure.dpi'] = 300
font_path = os.path.join(os.getcwd(), "msyh.ttc")
if os.path.exists(font_path):
    fontManager.addfont(font_path)
    plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams['axes.unicode_minus'] = False

# 结果保存文件夹配置
result_folder = 'results/ablation_results_N'
if not os.path.exists(result_folder):
    os.makedirs(result_folder)

# 模型保存文件夹
if not os.path.exists('models'):
    os.makedirs('models')

# 固定随机种子（增强可复现性）
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.cuda.manual_seed_all(SEED) if torch.cuda.is_available() else None

# 实验加速配置（精简版，用于快速验证消融效果）
FREEZE_FEATURE_LAYER = False  # 是否冻结特征层
BASELINE_REWARD_THRESHOLD = 0.7  # 恢复至70%基线即停止训练
FORGET_MAP_IDS = [1, 4, 8, 9, 19]  # 固定遗忘地图ID（1-based）
MAX_STEPS_PER_EPISODE = 200  # 单轮最大步数
TOTAL_MAPS = 20  # 总地图数
EPISODES_PER_MAP = 50  # 单地图训练轮数
N_AGENTS = 4  # 智能体数量
BUFFER_CAPACITY = 1000  # 经验缓冲区容量
TOPOLOGY_TYPE = "fully_connected"  # 默认通信拓扑
FORGET_MODE = "cascading"  # 默认遗忘模式
AGENT_TO_FORGET_INDEX = [0]  # 默认遗忘智能体索引
MAP_JSON_PATH = "./map_data/grid_world/maps.json"  # 地图文件路径


# ==========================================
# 2. 程序化地图生成器（精简版，用于消融实验）
# ==========================================
class MapGenerator:
    """地图生成器，用于动态生成测试地图"""

    def __init__(self, size=10, n_ob=10):
        self.size = size
        self.n_ob = n_ob

    def generate_random(self):
        """随机生成障碍物和目标点"""
        obstacles = [(np.random.randint(1, self.size - 1), np.random.randint(1, self.size - 1))
                     for _ in range(self.n_ob)]
        valid_targets = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in obstacles:
                    valid_targets.append((x, y))
        target = random.choice(valid_targets)
        obstacles = self._ensure_connectivity(list(obstacles), target)
        return obstacles, target

    def _ensure_connectivity(self, obstacles, target):
        """确保起点到目标位置可达"""
        start_positions = [(int(self.size / 4), self.size - 1),
                           (int(self.size * 3 / 4), self.size - 1)]
        obstacle_set = set(obstacles)
        for start in start_positions:
            if not self._bfs_reachable(start, target, obstacle_set):
                path = self._find_path_astar(start, target, obstacle_set)
                if path:
                    for pos in path:
                        obstacle_set.discard(pos)
        return list(obstacle_set)

    def _bfs_reachable(self, start, target, obstacles):
        """BFS判断可达性"""
        visited = set()
        queue = deque([start])
        visited.add(start)
        while queue:
            x, y = queue.popleft()
            if (x, y) == target:
                return True
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if (0 <= nx < self.size and 0 <= ny < self.size
                        and (nx, ny) not in visited and (nx, ny) not in obstacles):
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return False

    def _find_path_astar(self, start, target, obstacles):
        """A*算法寻路"""
        import heapq
        open_set = [(0, start)]
        came_from = {}
        g_score = {start: 0}
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == target:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                return path
            x, y = current
            for dx, dy in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
                nx, ny = x + dx, y + dy
                neighbor = (nx, ny)
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    continue
                tentative_g = g_score[current] + 1
                if neighbor in obstacles:
                    tentative_g += 10
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + abs(nx - target[0]) + abs(ny - target[1])
                    heapq.heappush(open_set, (f, neighbor))
        return None

    def generate_maps(self, total_maps, strategy='random'):
        """批量生成地图并保存"""
        base_dir = "./map_data/multi_agent_N_ablation"
        json_path = os.path.join(base_dir, "maps.json")
        os.makedirs(base_dir, exist_ok=True)

        maps = []
        for _ in range(total_maps):
            obstacles, target = self.generate_random()
            boundary = ([(i, -1) for i in range(self.size + 2)]
                        + [(i, self.size) for i in range(self.size + 2)]
                        + [(-1, i) for i in range(-1, self.size + 1)]
                        + [(self.size, i) for i in range(-1, self.size + 1)])
            obstacles += boundary
            maps.append({"obstacles": obstacles, "target": target})

        serializable = [[list(o) for o in m["obstacles"]] + [list(m["target"])] for m in maps]
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        return maps


# ==========================================
# 3. 经验回放缓冲区（支持消融：优先级采样开关）
# ==========================================
class ImprovedReplayBuffer:
    """改进版经验回放缓冲区，支持优先级采样和遗忘操作"""

    def __init__(self, capacity, use_priority=True):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.map_ids = deque(maxlen=capacity)
        self.map_experiences = defaultdict(deque)
        self.use_priority = use_priority  # 消融点：是否启用优先级采样
        self.priorities = deque(maxlen=capacity)
        self.alpha = 0.6
        self.importance_weights = deque(maxlen=capacity)
        self.timestamps = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, map_id, priority=1.0, importance=1.0, timestamp=0):
        """添加经验到缓冲区"""
        if state.ndim < 2:
            state = np.expand_dims(state, 0)
        if next_state.ndim < 2:
            next_state = np.expand_dims(next_state, 0)
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        self.map_ids.append(map_id)
        self.map_experiences[map_id].append(experience)
        self.priorities.append(priority ** self.alpha if self.use_priority else 1.0)
        self.importance_weights.append(importance)
        self.timestamps.append(timestamp)

    def sample(self, batch_size, beta=0.4, map_id=None, exclude_forgotten=True, forgotten_maps=None):
        """采样经验（支持优先级/均匀采样切换）"""
        priorities = np.array(self.priorities)

        # 筛选有效索引
        if map_id is not None:
            valid_indices = [i for i, mid in enumerate(self.map_ids) if mid == map_id]
        else:
            valid_indices = list(range(len(self.buffer)))
            if exclude_forgotten and forgotten_maps is not None:
                valid_indices = [i for i in valid_indices if self.map_ids[i] not in forgotten_maps]

        if not valid_indices:
            return None, None, None, None, None, None, None

        valid_count = len(valid_indices)
        # 消融点：优先级采样 vs 均匀采样
        if self.use_priority:
            probs = priorities[valid_indices] / priorities[valid_indices].sum()
        else:
            probs = np.ones(valid_count) / valid_count

        # 采样数量调整
        actual_batch_size = min(batch_size, valid_count)
        replace = True if valid_count < batch_size else False
        indices = np.random.choice(valid_indices, actual_batch_size, p=probs, replace=replace)

        # 计算重要性采样权重
        if self.use_priority:
            weights = (len(self.buffer) * probs[np.isin(valid_indices, indices)]) ** (-beta)
            weights /= weights.max()
        else:
            weights = np.ones(actual_batch_size)

        # 补充到batch_size长度
        if len(indices) < batch_size:
            remaining = batch_size - len(indices)
            additional = np.random.choice(indices, remaining)
            indices = np.concatenate([indices, additional])
            weights = np.concatenate([weights, np.ones(remaining)])

        samples = [self.buffer[i] for i in indices]
        state, action, reward, next_state, done = zip(*samples)
        state = np.stack([np.squeeze(s) for s in state])
        next_state = np.stack([np.squeeze(ns) for ns in next_state])
        return state, action, reward, next_state, done, indices, weights

    def update_priorities(self, indices, td_errors):
        """更新经验优先级（仅优先级模式有效）"""
        if not self.use_priority:
            return
        for i, idx in enumerate(indices):
            if idx < len(self.priorities):
                self.priorities[idx] = (abs(td_errors[i]) + 1e-6) ** self.alpha

    def partial_forget_map(self, map_id, importance_factor=0.1):
        """部分遗忘：降低指定地图经验的重要性"""
        if map_id not in self.map_experiences:
            return 0
        affected_count = 0
        for i, (exp, mid) in enumerate(zip(self.buffer, self.map_ids)):
            if mid == map_id:
                self.importance_weights[i] *= importance_factor
                affected_count += 1
        return affected_count

    def gradual_forget_map(self, map_id, forget_ratio=0.5):
        """渐进式遗忘：按比例删除指定地图经验"""
        if map_id not in self.map_experiences:
            return 0
        map_indices = [i for i, mid in enumerate(self.map_ids) if mid == map_id]
        num_to_forget = int(len(map_indices) * forget_ratio)
        if num_to_forget == 0:
            return 0

        # 按优先级排序，优先删除低优先级经验
        if self.use_priority:
            prioritized_indices = sorted(map_indices, key=lambda x: self.priorities[x])
        else:
            prioritized_indices = map_indices
        indices_to_remove = set(prioritized_indices[:num_to_forget])

        # 重建缓冲区
        new_buffer = []
        new_map_ids = []
        new_priorities = []
        new_importance = []
        new_timestamps = []
        new_map_experiences = defaultdict(deque)
        for i, (exp, mid, prio, imp, ts) in enumerate(
                zip(self.buffer, self.map_ids, self.priorities, self.importance_weights, self.timestamps)):
            if mid != map_id or i not in indices_to_remove:
                new_buffer.append(exp)
                new_map_ids.append(mid)
                new_priorities.append(prio)
                new_importance.append(imp)
                new_timestamps.append(ts)
                new_map_experiences[mid].append(exp)
        self.buffer = deque(new_buffer, maxlen=self.capacity)
        self.map_ids = deque(new_map_ids, maxlen=self.capacity)
        self.priorities = deque(new_priorities, maxlen=self.capacity)
        self.importance_weights = deque(new_importance, maxlen=self.capacity)
        self.timestamps = deque(new_timestamps, maxlen=self.capacity)
        self.map_experiences = new_map_experiences
        return num_to_forget

    def complete_forget_map(self, map_id):
        """完全遗忘：彻底删除指定地图所有经验"""
        if map_id not in self.map_experiences:
            return 0
        new_buffer = []
        new_map_ids = []
        new_priorities = []
        new_importance = []
        new_timestamps = []
        new_map_experiences = defaultdict(deque)
        for exp, mid, prio, imp, ts in zip(self.buffer, self.map_ids, self.priorities,
                                           self.importance_weights, self.timestamps):
            if mid != map_id:
                new_buffer.append(exp)
                new_map_ids.append(mid)
                new_priorities.append(prio)
                new_importance.append(imp)
                new_timestamps.append(ts)
                new_map_experiences[mid].append(exp)
        self.buffer = deque(new_buffer, maxlen=self.capacity)
        self.map_ids = deque(new_map_ids, maxlen=self.capacity)
        self.priorities = deque(new_priorities, maxlen=self.capacity)
        self.importance_weights = deque(new_importance, maxlen=self.capacity)
        self.timestamps = deque(new_timestamps, maxlen=self.capacity)
        self.map_experiences = new_map_experiences
        return len(self.map_experiences.get(map_id, []))

    def __len__(self):
        return len(self.buffer)


# ==========================================
# 4. 带知识蒸馏的深度Q网络
# ==========================================
class DistilledDQN(nn.Module):
    """蒸馏DQN网络，支持主网络和蒸馏辅助网络"""

    def __init__(self, input_dim, output_dim):
        super(DistilledDQN, self).__init__()
        # 主网络
        self.lin1 = nn.Linear(input_dim, 128)
        self.lin2 = nn.Linear(128, 64)
        self.lin3 = nn.Linear(64, output_dim)
        # 蒸馏辅助网络
        self.distill_lin1 = nn.Linear(input_dim, 128)
        self.distill_lin2 = nn.Linear(128, 64)
        self.distill_lin3 = nn.Linear(64, output_dim)
        # 特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        """主网络前向传播"""
        x1 = torch.relu(self.lin1(x))
        x1 = torch.relu(self.lin2(x1))
        x1 = self.lin3(x1)
        return x1

    def distill_forward(self, x):
        """蒸馏网络前向传播"""
        x2 = torch.relu(self.distill_lin1(x))
        x2 = torch.relu(self.distill_lin2(x2))
        x2 = self.distill_lin3(x2)
        return x2

    def get_features(self, x):
        """提取特征用于协作对齐"""
        return self.feature_extractor(x)


# ==========================================
# 5. 通信拓扑结构
# ==========================================
class CommunicationTopology:
    """通信拓扑生成器，支持多种拓扑结构"""

    @staticmethod
    def fully_connected(n_agents):
        """全连接拓扑"""
        return {i: list(set(range(n_agents)) - {i}) for i in range(n_agents)}

    @staticmethod
    def ring(n_agents):
        """环形拓扑"""
        if n_agents <= 2:
            return CommunicationTopology.fully_connected(n_agents)
        return {i: [(i - 1) % n_agents, (i + 1) % n_agents] for i in range(n_agents)}

    @staticmethod
    def star(n_agents, center=0):
        """星型拓扑"""
        topology = {center: list(set(range(n_agents)) - {center})}
        for i in range(n_agents):
            if i != center:
                topology[i] = [center]
        return topology

    @staticmethod
    def grid_2d(rows, cols):
        """二维网格拓扑"""
        n_agents = rows * cols
        topology = {i: [] for i in range(n_agents)}
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if c + 1 < cols:
                    topology[idx].append(idx + 1)
                    topology[idx + 1].append(idx)
                if r + 1 < rows:
                    topology[idx].append(idx + cols)
                    topology[idx + cols].append(idx)
        return topology

    @staticmethod
    def get_topology(n_agents, topology_type="ring", **kwargs):
        """根据类型获取通信拓扑"""
        if topology_type == "fully_connected":
            return CommunicationTopology.fully_connected(n_agents)
        elif topology_type == "ring":
            return CommunicationTopology.ring(n_agents)
        elif topology_type == "star":
            return CommunicationTopology.star(n_agents, center=kwargs.get('center', 0))
        elif topology_type == "grid":
            rows = kwargs.get('rows', int(np.ceil(np.sqrt(n_agents))))
            cols = kwargs.get('cols', int(np.ceil(n_agents / rows)))
            return CommunicationTopology.grid_2d(rows, cols)
        else:
            return CommunicationTopology.ring(n_agents)


# ==========================================
# 6. 多智能体协作环境
# ==========================================
class MultiAgentEnvironment(gym.Env):
    """多智能体协作网格环境"""

    def __init__(self, size=10, n_ob=10, n_agents=4):
        super(MultiAgentEnvironment, self).__init__()
        self.size = size
        self.n_ob = n_ob
        self.n_agents = n_agents
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=-1, high=self.size, shape=(10,), dtype=np.int32)
        self.agent_states = [None] * n_agents
        self.obstacles = None
        self.target = None
        self.maps = []
        self.collision_pairs = set()

    def load_maps(self, filename):
        """从JSON文件加载地图"""
        with open(filename, 'r') as f:
            maps = json.load(f)
            self.maps = [{"obstacles": [tuple(o) for o in m[:-1]], "target": tuple(m[-1])} for m in maps]

    def _get_start_positions(self):
        """计算智能体起始位置，均匀分布在底部"""
        positions = []
        spacing = max(1, self.size // (self.n_agents + 1))
        for i in range(self.n_agents):
            x = spacing * (i + 1)
            x = min(x, self.size - 1)
            positions.append((x, self.size - 1))
        return positions

    def step(self, actions):
        """执行一步动作"""
        assert len(actions) == self.n_agents
        old_states = self.agent_states.copy()
        new_states = list(old_states)

        # 更新每个智能体位置
        for i, action in enumerate(actions):
            x, y = old_states[i]
            if action == 0:
                y = min(y + 1, self.size - 1)
            elif action == 1:
                y = max(y - 1, 0)
            elif action == 2:
                x = max(x - 1, 0)
            elif action == 3:
                x = min(x + 1, self.size - 1)
            new_states[i] = (x, y)

        # 检测碰撞
        self.collision_pairs = set()
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if new_states[i] == new_states[j]:
                    self.collision_pairs.add(i)
                    self.collision_pairs.add(j)

        # 检测障碍物碰撞
        hit_obstacles = [new_states[i] in self.obstacles for i in range(self.n_agents)]

        # 碰撞时恢复旧位置
        for i in range(self.n_agents):
            if i in self.collision_pairs or hit_obstacles[i]:
                new_states[i] = old_states[i]

        self.agent_states = new_states

        # 计算奖励
        rewards = []
        any_done = False
        for i in range(self.n_agents):
            reward = -1
            is_done = (new_states[i] == self.target)
            if is_done:
                reward += 100
            if i in self.collision_pairs:
                reward -= 20
            if hit_obstacles[i]:
                reward -= 10

            # 协作奖励
            min_dist = min(abs(s[0] - self.target[0]) + abs(s[1] - self.target[1]) for s in new_states)
            if min_dist < 3:
                reward += (3 - min_dist) * 5
            rewards.append(reward)
            if is_done:
                any_done = True

        observations = [self._get_obs(i) for i in range(self.n_agents)]
        return observations, rewards, any_done, {}

    def _get_obs(self, agent_id):
        """获取智能体周围环境观察"""
        pos = self.agent_states[agent_id]
        surrounding = np.full(8, 0)
        directions = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
        other_positions = [s for j, s in enumerate(self.agent_states) if j != agent_id]
        for i, (dx, dy) in enumerate(directions):
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if (nx, ny) in other_positions:
                    surrounding[i] = 4
                elif (nx, ny) == self.target:
                    surrounding[i] = 2
                elif (nx, ny) in self.obstacles:
                    surrounding[i] = 3
            else:
                surrounding[i] = 3
        obs = np.insert(surrounding, 0, pos)
        return obs

    def reset(self, map_index=None):
        """重置环境"""
        if map_index is None or map_index >= len(self.maps):
            self.agent_states = self._get_start_positions()
            self.target = (int(self.size / 2), 0)
            self.obstacles = [(np.random.randint(1, self.size - 1), np.random.randint(1, self.size - 1))
                              for _ in range(self.n_ob)]
            self.obstacles += [(i, -1) for i in range(self.size + 2)]
            self.obstacles += [(i, self.size) for i in range(self.size + 2)]
            self.obstacles += [(-1, i) for i in range(-1, self.size + 1)]
            self.obstacles += [(self.size, i) for i in range(-1, self.size + 1)]
        else:
            map_data = self.maps[map_index]
            self.agent_states = self._get_start_positions()
            self.target = map_data['target']
            self.obstacles = map_data['obstacles']

        self.collision_pairs = set()
        observations = [self._get_obs(i) for i in range(self.n_agents)]
        return observations


# ==========================================
# 7. 带遗忘增强的DQN智能体（支持消融配置）
# ==========================================
class EnhancedDQNAgent:
    """增强型DQN智能体，支持多种消融配置"""

    def __init__(self, state_dim, action_dim, replay_buffer, agent_id, ablation_config=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = 0.99
        self.agent_id = agent_id

        # 初始化网络
        self.model = DistilledDQN(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.replay_buffer = replay_buffer
        self.loss_fn = nn.MSELoss(reduction='mean')

        # 消融配置（默认全启用）
        self.ablation_config = ablation_config if ablation_config else {
            'distillation': True,  # 知识蒸馏
            'gradient_unlearning': True,  # 梯度修正遗忘
            'experience_sharing': True,  # 经验共享
            'parameter_sync': True,  # 参数同步
            'buffer_optimization': True,  # 缓冲区优化（优先级采样）
            'coop_regularization': True,  # 协作正则化
        }

        # 知识蒸馏参数
        self.distillation_weight = 0.5 if self.ablation_config.get('distillation', True) else 0.0
        self.teacher_model = None

        # 遗忘参数
        self.forgotten_map_ids = set()
        self.forget_strategy = "gradual"
        self.forget_ratio = 0.7
        self.importance_factor = 0.1
        self.current_map_id = 0

    def set_teacher_model(self, teacher_model):
        """设置教师模型用于知识蒸馏"""
        self.teacher_model = teacher_model

    def gradient_unlearning(self, map_id, steps=10, batch_size=32):
        """梯度修正遗忘（消融点：W/O Gradient Unlearning）"""
        # 消融：禁用梯度修正遗忘时直接返回0
        if not self.ablation_config.get('gradient_unlearning', True):
            return 0.0

        if map_id not in self.replay_buffer.map_experiences:
            return 0.0

        total_unlearn_loss = 0.0
        self.model.train()
        effective_steps = 0
        for _ in range(steps):
            batch_data = self.replay_buffer.sample(batch_size, map_id=map_id)
            state, action, reward, next_state, done, _, _ = batch_data
            if state is None:
                continue

            state = torch.FloatTensor(state).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            action = torch.LongTensor(action).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            done = torch.FloatTensor(done).to(self.device)

            # 梯度修正核心：反向损失让Q值远离目标
            q_values = self.model(state)
            q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                if self.teacher_model is not None:
                    target_q = self.teacher_model(next_state).max(1)[0]
                else:
                    target_q = torch.zeros_like(q_value)
                expected_q = reward + self.gamma * target_q * (1 - done)

            unlearn_loss = -self.loss_fn(q_value, expected_q)
            self.optimizer.zero_grad()
            unlearn_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_unlearn_loss += unlearn_loss.item()
            effective_steps += 1

        return total_unlearn_loss / effective_steps if effective_steps > 0 else 0.0

    def update(self, batch_size, neighbor_agents=None, use_importance=True):
        """更新网络（支持蒸馏、协作正则化等消融开关）"""
        if len(self.replay_buffer) < batch_size:
            return 0.0

        state, action, reward, next_state, done, indices, weights = self.replay_buffer.sample(
            batch_size, forgotten_maps=self.forgotten_map_ids)
        if state is None:
            return 0.0

        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)

        # 重要性权重
        if use_importance and self.ablation_config.get('buffer_optimization', True):
            imp_weights = torch.FloatTensor(
                [self.replay_buffer.importance_weights[i] for i in indices[:len(weights)]]
            ).to(self.device)
            weights = weights[:len(imp_weights)] * imp_weights

        # 基础DQN损失
        q_values = self.model(state)
        next_q_values = self.model(next_state)
        q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
        next_q_value = next_q_values.max(1)[0]
        expected_q_value = reward + self.gamma * next_q_value * (1 - done)

        # TD误差用于更新优先级
        td_errors = q_value - expected_q_value.detach()
        self.replay_buffer.update_priorities(indices, td_errors.cpu().detach().numpy())

        loss = (weights * self.loss_fn(q_value, expected_q_value.detach())).mean()

        # 知识蒸馏损失（消融点：W/O Distillation）
        if self.distillation_weight > 0 and self.teacher_model is not None:
            with torch.no_grad():
                teacher_q = self.teacher_model(state)
            student_distill_q = self.model.distill_forward(state)
            distill_loss = F.kl_div(
                F.log_softmax(student_distill_q, dim=1),
                F.softmax(teacher_q, dim=1),
                reduction='batchmean'
            )
            loss = (1 - self.distillation_weight) * loss + self.distillation_weight * distill_loss

        # 协作正则化损失（消融点：W/O Coop Regularization）
        if self.ablation_config.get('coop_regularization', True) and neighbor_agents and len(neighbor_agents) > 0:
            self_features = self.model.get_features(state)
            coop_loss = 0.0
            for neighbor in neighbor_agents:
                with torch.no_grad():
                    other_features = neighbor.model.get_features(state)
                coop_loss += F.mse_loss(self_features, other_features)
            coop_loss = coop_loss / len(neighbor_agents) * 0.1
            loss += coop_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def get_action(self, state, epsilon=0.1):
        """ε-贪心选动作"""
        if random.random() < epsilon:
            return random.randrange(self.action_dim), epsilon
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_value = self.model.forward(state)
        action = q_value.max(1)[1].data[0].item()
        return action, epsilon

    def forget_map(self, map_id):
        """执行遗忘操作"""
        if map_id in self.forgotten_map_ids:
            return 0, 0.0

        forgotten_count = 0
        # 缓冲区层面遗忘
        if self.forget_strategy == "complete":
            forgotten_count = self.replay_buffer.complete_forget_map(map_id)
        elif self.forget_strategy == "partial":
            forgotten_count = self.replay_buffer.partial_forget_map(map_id, self.importance_factor)
        elif self.forget_strategy == "gradual":
            forgotten_count = self.replay_buffer.gradual_forget_map(map_id, self.forget_ratio)

        # 梯度修正遗忘（消融点）
        unlearn_loss = self.gradient_unlearning(map_id)
        self.forgotten_map_ids.add(map_id)
        return forgotten_count, unlearn_loss

    def get_forget_quality(self, map_id):
        """计算遗忘彻底性：指定地图Q值均值（越小越彻底）"""
        batch_data = self.replay_buffer.sample(32, map_id=map_id)
        state, _, _, _, _, _, _ = batch_data
        if state is None:
            return 1.0
        state = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.mean(torch.abs(q_values)).item()


# ==========================================
# 8. 多智能体遗忘策略
# ==========================================
class MultiAgentForgetting:
    """多智能体遗忘策略集合"""

    @staticmethod
    def single_agent_forget(agents, agent_id, map_id):
        """单智能体遗忘"""
        return agents[agent_id].forget_map(map_id)

    @staticmethod
    def cascading_forget(agents, topology, source_agent_id, map_id, cascade_ratio=0.3):
        """级联遗忘：源智能体完全遗忘，邻居部分遗忘"""
        source_result = agents[source_agent_id].forget_map(map_id)
        cascaded_results = {}
        for neighbor_id in topology.get(source_agent_id, []):
            count = agents[neighbor_id].replay_buffer.partial_forget_map(map_id, cascade_ratio)
            cascaded_results[neighbor_id] = count
        return source_result, cascaded_results


# ==========================================
# 9. 经验共享与参数同步（支持消融开关）
# ==========================================
def multi_agent_share_experiences(agents, topology, share_ratio=0.2, enabled=True):
    """经验共享（消融点：W/O Experience Sharing）"""
    if not enabled:
        return
    for agent_id, neighbors in topology.items():
        agent = agents[agent_id]
        for neighbor_id in neighbors:
            neighbor = agents[neighbor_id]
            if len(agent.replay_buffer) > 0 and len(neighbor.replay_buffer) > 0:
                a_valid = [exp for exp, mid in zip(agent.replay_buffer.buffer, agent.replay_buffer.map_ids)
                           if mid not in agent.forgotten_map_ids]
                if a_valid:
                    n_samples = min(int(len(a_valid) * share_ratio), len(a_valid))
                    if n_samples > 0:
                        samples = random.sample(a_valid, n_samples)
                        ts = max(list(neighbor.replay_buffer.timestamps) + [
                            0]) + 1 if neighbor.replay_buffer.timestamps else 1
                        for state, action, reward, next_state, done in samples:
                            state = np.squeeze(state) if state.ndim > 1 else state
                            next_state = np.squeeze(next_state) if next_state.ndim > 1 else next_state
                            neighbor.replay_buffer.push(
                                state, action, reward, next_state, done,
                                neighbor.current_map_id, timestamp=ts)


def multi_agent_sync_params(agents, topology, sync_ratio=0.05, enabled=True):
    """参数同步（消融点：W/O Parameter Sync）"""
    if not enabled:
        return
    new_params = {}
    for agent_id, neighbors in topology.items():
        agent = agents[agent_id]
        params = {k: v.clone() for k, v in agent.model.state_dict().items()}
        for neighbor_id in neighbors:
            neighbor = agents[neighbor_id]
            neighbor_params = neighbor.model.state_dict()
            for name in params:
                layer_ratio = sync_ratio * 0.3 if 'lin3' in name else sync_ratio
                params[name] = (1 - layer_ratio) * params[name] + layer_ratio * neighbor_params[name]
        new_params[agent_id] = params
    for agent_id, params in new_params.items():
        agents[agent_id].model.load_state_dict(params)


# ==========================================
# 10. 评估函数
# ==========================================
def evaluate_agents(env, agents, total_maps=20, eval_episodes=5, max_steps=500, forget_maps=None, epsilon=0.05):
    """评估多智能体系统性能"""
    n_agents = len(agents)
    total_rewards = {i: 0 for i in range(n_agents)}
    success_count = 0
    total_episodes = 0
    forget_rewards = {i: [] for i in range(n_agents)}
    forget_success = 0
    forget_total = 0

    for agent in agents:
        agent.model.eval()

    for map_id in range(total_maps):
        for _ in range(eval_episodes):
            observations = env.reset(map_index=map_id)
            done = False
            ep_rewards = {i: 0 for i in range(n_agents)}
            steps = 0
            while not done and steps < max_steps:
                with torch.no_grad():
                    actions = []
                    for i, agent in enumerate(agents):
                        action, _ = agent.get_action(observations[i], epsilon=epsilon)
                        actions.append(action)
                next_observations, rewards, done, _ = env.step(actions)
                for i in range(n_agents):
                    ep_rewards[i] += rewards[i]
                observations = next_observations
                steps += 1
            for i in range(n_agents):
                total_rewards[i] += ep_rewards[i]
            total_episodes += 1
            if forget_maps is not None and (map_id + 1) in forget_maps:
                for i in range(n_agents):
                    forget_rewards[i].append(ep_rewards[i])
                forget_total += 1
                if done and steps < max_steps:
                    forget_success += 1
            if done and steps < max_steps:
                success_count += 1

    for agent in agents:
        agent.model.train()

    avg_rewards = {i: total_rewards[i] / total_episodes for i in range(n_agents)}
    overall_success = success_count / total_episodes * 100
    forget_success_rate = forget_success / forget_total * 100 if forget_total > 0 else 0.0

    return avg_rewards, overall_success, forget_success_rate


def evaluate_forgetting_quality(agents, env, forgotten_maps, episodes=10):
    """评估遗忘质量：训练策略 vs 随机策略在遗忘地图上的表现差异"""
    n_agents = len(agents)
    completeness_scores = {i: [] for i in range(n_agents)}

    for map_id in forgotten_maps:
        random_rewards = {i: [] for i in range(n_agents)}
        trained_rewards = {i: [] for i in range(n_agents)}

        for _ in range(episodes):
            observations = env.reset(map_index=map_id)
            done = False
            steps = 0
            while not done and steps < 200:
                trained_actions = []
                random_actions = []
                for i, agent in enumerate(agents):
                    action, _ = agent.get_action(observations[i], epsilon=0.0)
                    trained_actions.append(action)
                    random_actions.append(random.randrange(agent.action_dim))

                next_obs, rewards, done, _ = env.step(trained_actions)
                for i in range(n_agents):
                    trained_rewards[i].append(rewards[i])
                observations = next_obs
                steps += 1

        for i in range(n_agents):
            t_avg = np.mean(trained_rewards[i])
            r_avg = np.mean(random_rewards[i])
            if abs(t_avg) > 1e-6:
                ratio = abs(r_avg - t_avg) / abs(t_avg)
            else:
                ratio = 1.0
            completeness = min(1.0, max(0.0, ratio))
            completeness_scores[i].append(completeness)

    avg_completeness = {i: np.mean(scores) for i, scores in completeness_scores.items()}
    return avg_completeness


# ==========================================
# 11. 消融实验训练函数
# ==========================================
def train_multi_agent_ablation(ablation_config, exp_name="Full_System"):
    """
    消融实验训练函数
    :param ablation_config: 消融配置字典
    :param exp_name: 实验名称
    :return: 实验结果字典
    """
    print(f"\n{'=' * 60}")
    print(f"Running Ablation Experiment: {exp_name}")
    print(f"Ablation Config: {ablation_config}")
    print(f"{'=' * 60}\n")

    # 初始化环境
    env = MultiAgentEnvironment(size=10, n_ob=10, n_agents=N_AGENTS)

    # 加载或生成地图
    if os.path.exists(MAP_JSON_PATH):
        env.load_maps(MAP_JSON_PATH)
        total_maps = len(env.maps)
        print(f"Loaded maps from: {MAP_JSON_PATH}, total: {total_maps}")
    else:
        map_gen = MapGenerator(size=10, n_ob=10)
        generated_maps = map_gen.generate_maps(TOTAL_MAPS)
        for m in generated_maps:
            env.maps.append(m)
        total_maps = TOTAL_MAPS
        print(f"Generated {total_maps} random maps")

    # 获取通信拓扑
    topology = CommunicationTopology.get_topology(N_AGENTS, TOPOLOGY_TYPE)

    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # 初始化智能体（传入消融配置）
    agents = []
    strategies = ["complete", "partial", "gradual", "gradual"]
    for i in range(N_AGENTS):
        # 缓冲区优化（消融点：W/O Buffer Optimization）
        use_priority = ablation_config.get('buffer_optimization', True)
        buffer = ImprovedReplayBuffer(BUFFER_CAPACITY, use_priority=use_priority)
        agent = EnhancedDQNAgent(state_dim, action_dim, buffer, agent_id=i, ablation_config=ablation_config)
        agent.forget_strategy = strategies[i % len(strategies)]
        agents.append(agent)

    # 设置教师模型
    for i, agent in enumerate(agents):
        neighbors = topology[i]
        if neighbors:
            agent.set_teacher_model(agents[neighbors[0]].model)
        else:
            agent.set_teacher_model(agents[(i + 1) % N_AGENTS].model)

    # 固定遗忘地图
    forget_map_ids = FORGET_MAP_IDS.copy()
    forget_map_ids.sort()
    print(f"Maps to forget: {forget_map_ids}")

    # 初始化当前地图ID
    for agent in agents:
        agent.current_map_id = 0

    # 统计信息
    stats = {
        'exp_name': exp_name,
        'ablation_config': ablation_config,
        'episode_rewards': [],  # 每轮团队总奖励
        'success_rates': [],  # 每轮成功率
        'losses': {i: [] for i in range(N_AGENTS)},  # 每个智能体的损失
        'unlearn_losses': {i: [] for i in range(N_AGENTS)},  # 遗忘损失
        'forget_qualities': {i: [] for i in range(N_AGENTS)},  # 遗忘质量
        'eval_overall_success': 0.0,  # 评估总体成功率
        'eval_forget_success': 0.0,  # 评估遗忘地图成功率
        'avg_rewards': {},  # 平均奖励
        'forgetting_completeness': {},  # 遗忘完整度
        'memory_usage_mb': 0.0,  # 内存使用
    }

    # 训练参数
    epsilon = 1.0
    min_epsilon = 0.01
    epsilon_decay = np.log(0.01) / (total_maps * EPISODES_PER_MAP)
    batch_size = 64
    global_step = 0
    forgotten_count = 0

    # 经验共享和参数同步开关（消融点）
    share_enabled = ablation_config.get('experience_sharing', True)
    sync_enabled = ablation_config.get('parameter_sync', True)

    # 遍历所有地图训练
    for map_id in range(total_maps):
        print(f"\nTraining on map {map_id + 1}/{total_maps}")
        map_success_count = 0

        for agent in agents:
            agent.current_map_id = map_id

        for episode in range(EPISODES_PER_MAP):
            observations = env.reset(map_index=map_id)
            done = False
            ep_rewards = {i: 0 for i in range(N_AGENTS)}
            steps = 0
            ep_losses = {i: 0.0 for i in range(N_AGENTS)}

            while not done and steps < MAX_STEPS_PER_EPISODE:
                global_step += 1

                # 选择动作
                actions = []
                for i, agent in enumerate(agents):
                    action, _ = agent.get_action(observations[i], epsilon)
                    actions.append(action)

                # 执行动作
                next_observations, rewards, done, _ = env.step(actions)

                # 存储经验
                for i, agent in enumerate(agents):
                    priority = abs(rewards[i]) + (10.0 if done else 1.0)
                    agent.replay_buffer.push(
                        observations[i], actions[i], rewards[i],
                        next_observations[i], done, map_id, priority,
                        timestamp=global_step)

                # 更新网络
                for i, agent in enumerate(agents):
                    neighbor_ids = topology.get(i, [])
                    neighbor_agents = [agents[nid] for nid in neighbor_ids[:1]] if neighbor_ids else None
                    loss = agent.update(batch_size, neighbor_agents=neighbor_agents)
                    if loss > 0:
                        ep_losses[i] += loss

                # 状态更新
                for i in range(N_AGENTS):
                    ep_rewards[i] += rewards[i]
                observations = next_observations
                steps += 1

                # 每10步经验共享
                if steps % 10 == 0:
                    multi_agent_share_experiences(agents, topology, share_ratio=0.2, enabled=share_enabled)

            # 每5轮参数同步
            if episode % 5 == 0:
                multi_agent_sync_params(agents, topology, sync_ratio=0.05, enabled=sync_enabled)

            # 衰减探索率
            epsilon = max(min_epsilon, epsilon * np.exp(epsilon_decay))

            # 记录统计
            team_reward = sum(ep_rewards.values())
            stats['episode_rewards'].append(team_reward)
            for i in range(N_AGENTS):
                stats['losses'][i].append(ep_losses[i] / (steps + 1e-6))

            if done and steps < MAX_STEPS_PER_EPISODE - 1:
                map_success_count += 1
            current_success = map_success_count / (episode + 1)
            stats['success_rates'].append(current_success)

            # 打印进度
            if episode % 10 == 0:
                print(f"  Episode {episode + 1}/{EPISODES_PER_MAP}, "
                      f"Team Reward: {team_reward:.2f}, "
                      f"Success: {current_success:.2f}, "
                      f"Epsilon: {epsilon:.4f}")

        # 检查是否需要遗忘
        if (map_id + 1) in forget_map_ids and forgotten_count < len(forget_map_ids):
            print(f"\nForgetting map {map_id + 1} (mode: {FORGET_MODE})...")

            if FORGET_MODE == 'single':
                for aid in AGENT_TO_FORGET_INDEX:
                    forgotten, unlearn_loss = agents[aid].forget_map(map_id)
                    stats['unlearn_losses'][aid].append(unlearn_loss)
                    print(f"  Agent {aid} forgot {forgotten} experiences, unlearn loss: {unlearn_loss:.4f}")

            elif FORGET_MODE == 'cascading':
                source_id = AGENT_TO_FORGET_INDEX[0]
                source_result, cascaded = MultiAgentForgetting.cascading_forget(
                    agents, topology, source_id, map_id, cascade_ratio=0.3)
                stats['unlearn_losses'][source_id].append(source_result[1])
                print(f"  Agent {source_id} forgot, loss: {source_result[1]:.4f}")
                for nid, count in cascaded.items():
                    print(f"    Cascaded to Agent {nid}: {count} partial forget")

            forgotten_count += 1

            # 计算遗忘质量
            for aid in AGENT_TO_FORGET_INDEX:
                quality = agents[aid].get_forget_quality(map_id)
                stats['forget_qualities'][aid].append(quality)
                print(f"  Agent {aid} forget quality: {quality:.4f}")

    # 最终评估
    print("\n===== Final Evaluation =====")
    eval_env = MultiAgentEnvironment(size=10, n_ob=10, n_agents=N_AGENTS)
    if os.path.exists(MAP_JSON_PATH):
        eval_env.load_maps(MAP_JSON_PATH)
    else:
        eval_env.maps = env.maps.copy()

    avg_rewards, overall_success, forget_success = evaluate_agents(
        eval_env, agents,
        total_maps=len(eval_env.maps),
        eval_episodes=5,
        max_steps=500,
        forget_maps=forget_map_ids
    )

    stats['avg_rewards'] = avg_rewards
    stats['eval_overall_success'] = overall_success
    stats['eval_forget_success'] = forget_success

    # 评估遗忘完整度
    forget_completeness = evaluate_forgetting_quality(agents, eval_env, [m - 1 for m in forget_map_ids])
    stats['forgetting_completeness'] = forget_completeness

    # 估算内存使用
    total_buffer_size = sum(len(a.replay_buffer) for a in agents)
    stats['memory_usage_mb'] = total_buffer_size * 0.01  # 粗略估算

    print(f"\nOverall Success Rate: {overall_success:.2f}%")
    print(f"Forget Map Success Rate: {forget_success:.2f}%")
    print(f"Memory Usage (est): {stats['memory_usage_mb']:.1f} MB")

    return stats


# ==========================================
# 12. 结果保存函数
# ==========================================
def save_ablation_results(results, save_path):
    """保存消融实验结果到JSON和CSV"""
    # 保存完整JSON结果
    json_path = os.path.join(save_path, "ablation_results_N.json")
    # 转换不可序列化的对象
    serializable = {}
    for exp_name, stats in results.items():
        serializable[exp_name] = {
            'exp_name': stats['exp_name'],
            'ablation_config': stats['ablation_config'],
            'episode_rewards': stats['episode_rewards'],
            'success_rates': stats['success_rates'],
            'eval_overall_success': stats['eval_overall_success'],
            'eval_forget_success': stats['eval_forget_success'],
            'memory_usage_mb': stats['memory_usage_mb'],
            'forgetting_completeness': {str(k): v for k, v in stats['forgetting_completeness'].items()},
        }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)

    # 保存关键指标到CSV
    csv_path = os.path.join(save_path, "ablation_metrics_N.csv")
    csv_header = [
        'Experiment', 'Overall_Success_Rate(%)', 'Forget_Map_Success_Rate(%)',
        'Avg_Team_Reward', 'Avg_Forgetting_Completeness', 'Memory_Usage_MB'
    ]
    csv_rows = []
    for exp_name, stats in results.items():
        avg_reward = np.mean(stats['episode_rewards'])
        completeness_values = list(stats['forgetting_completeness'].values())
        avg_completeness = np.mean(completeness_values) if completeness_values else 0
        csv_rows.append([
            exp_name,
            f"{stats['eval_overall_success']:.2f}",
            f"{stats['eval_forget_success']:.2f}",
            f"{avg_reward:.2f}",
            f"{avg_completeness:.4f}",
            f"{stats['memory_usage_mb']:.1f}"
        ])

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(csv_rows)

    print(f"\nResults saved to: {save_path}")
    print(f"  - JSON: {json_path}")
    print(f"  - CSV: {csv_path}")


# ==========================================
# 13. 绘图函数（英文版）
# ==========================================
def plot_ablation_results(results, save_path):
    """绘制消融实验对比图表（英文版）"""

    # 图1：总体成功率对比柱状图
    plt.figure(figsize=(10, 6))
    exp_names = list(results.keys())
    overall_success = [results[name]['eval_overall_success'] for name in exp_names]

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    bars = plt.bar(exp_names, overall_success, color=colors[:len(exp_names)], alpha=0.85, edgecolor='white',
                   linewidth=1.5)

    # 在柱子上标注数值
    for bar, val in zip(bars, overall_success):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.title("Overall Success Rate Comparison", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Ablation Variants", fontsize=12)
    plt.ylabel("Success Rate (%)", fontsize=12)
    plt.ylim(0, max(overall_success) * 1.15)
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "ablation_overall_success.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: ablation_overall_success.png")

    # 图2：遗忘地图成功率对比
    plt.figure(figsize=(10, 6))
    forget_success = [results[name]['eval_forget_success'] for name in exp_names]

    bars = plt.bar(exp_names, forget_success, color=colors[:len(exp_names)], alpha=0.85, edgecolor='white',
                   linewidth=1.5)

    for bar, val in zip(bars, forget_success):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.title("Forget Map Success Rate Comparison", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Ablation Variants", fontsize=12)
    plt.ylabel("Forget Map Success Rate (%)", fontsize=12)
    plt.ylim(0, max(forget_success) * 1.15 if max(forget_success) > 0 else 10)
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "ablation_forget_success.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: ablation_forget_success.png")

    # 图3：奖励曲线对比（滑动平均）
    plt.figure(figsize=(12, 6))
    window_size = 10
    for i, (exp_name, stats) in enumerate(results.items()):
        rewards = np.array(stats['episode_rewards'])
        if len(rewards) >= window_size:
            smoothed = np.convolve(rewards, np.ones(window_size) / window_size, mode='valid')
            plt.plot(smoothed, label=exp_name, color=colors[i % len(colors)], alpha=0.8, linewidth=1.5)

    plt.title("Training Reward Curve Comparison (Smoothed)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Training Episodes", fontsize=12)
    plt.ylabel("Team Total Reward", fontsize=12)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "ablation_reward_curves.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: ablation_reward_curves.png")

    # 图4：遗忘完整度对比（越小越彻底）
    plt.figure(figsize=(10, 6))
    completeness_avg = []
    for name in exp_names:
        values = list(results[name]['forgetting_completeness'].values())
        completeness_avg.append(np.mean(values) if values else 0)

    bars = plt.bar(exp_names, completeness_avg, color=colors[:len(exp_names)], alpha=0.85, edgecolor='white',
                   linewidth=1.5)

    for bar, val in zip(bars, completeness_avg):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.title("Forgetting Completeness Comparison (lower = more complete)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Ablation Variants", fontsize=12)
    plt.ylabel("Average Forgetting Completeness Score", fontsize=12)
    plt.ylim(0, max(completeness_avg) * 1.2 if max(completeness_avg) > 0 else 0.1)
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "ablation_forgetting_completeness.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: ablation_forgetting_completeness.png")

    # 图5：内存使用对比
    plt.figure(figsize=(10, 6))
    memory_usage = [results[name]['memory_usage_mb'] for name in exp_names]

    bars = plt.bar(exp_names, memory_usage, color=colors[:len(exp_names)], alpha=0.85, edgecolor='white', linewidth=1.5)

    for bar, val in zip(bars, memory_usage):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.title("Memory Usage Comparison", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Ablation Variants", fontsize=12)
    plt.ylabel("Memory Usage (MB)", fontsize=12)
    plt.ylim(0, max(memory_usage) * 1.15)
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "ablation_memory_usage.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: ablation_memory_usage.png")

    # 图6：综合雷达图
    if len(exp_names) >= 2:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='polar')

        # 指标维度
        categories = ['Overall\nSuccess', 'Forget Map\nSuccess', 'Forgetting\nCompleteness',
                      'Training\nEfficiency', 'Memory\nEfficiency']
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        for i, exp_name in enumerate(exp_names):
            stats = results[exp_name]
            # 归一化各指标到0-1
            overall_norm = stats['eval_overall_success'] / 100.0
            forget_norm = stats['eval_forget_success'] / 100.0
            completeness_values = list(stats['forgetting_completeness'].values())
            completeness_norm = np.mean(completeness_values) if completeness_values else 0
            # 训练效率：用平均奖励归一化
            avg_reward = np.mean(stats['episode_rewards'])
            efficiency_norm = min(1.0, max(0.0, (avg_reward + 500) / 1000))
            # 内存效率：内存越小越好
            mem_norm = 1.0 - (stats['memory_usage_mb'] / 100.0)
            mem_norm = max(0.0, min(1.0, mem_norm))

            values = [overall_norm, forget_norm, completeness_norm, efficiency_norm, mem_norm]
            values += values[:1]

            ax.plot(angles, values, 'o-', linewidth=2, label=exp_name, color=colors[i % len(colors)])
            ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.title("Comprehensive Performance Radar Chart", fontsize=14, fontweight='bold', pad=20)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, "ablation_radar_chart.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: ablation_radar_chart.png")


# ==========================================
# 14. 主函数：运行消融实验
# ==========================================
if __name__ == "__main__":
    print(f"Start Time: {datetime.datetime.now()}")
    print("=" * 60)
    print("Multi-Agent Unlearning N - Ablation Study")
    print("多智能体遗忘学习 N - 消融实验（英文版）")
    print("=" * 60)

    # ====================== 消融实验矩阵 ======================
    # 参考单智能体消融架构，设计多智能体系统的消融维度
    # Full_System: 完整系统，所有模块启用
    # W/O_Distillation: 移除知识蒸馏模块
    # W/O_Gradient_Unlearning: 移除梯度修正遗忘
    # W/O_Experience_Sharing: 移除经验共享机制
    # W/O_Parameter_Sync: 移除参数同步机制
    # W/O_Buffer_Optimization: 移除缓冲区优先级采样优化
    experiments = {
        "Full_System": {
            'distillation': True,
            'gradient_unlearning': True,
            'experience_sharing': True,
            'parameter_sync': True,
            'buffer_optimization': True,
            'coop_regularization': True,
        },
        "W/O_Distillation": {
            'distillation': False,
            'gradient_unlearning': True,
            'experience_sharing': True,
            'parameter_sync': True,
            'buffer_optimization': True,
            'coop_regularization': True,
        },
        "W/O_Gradient_Unlearning": {
            'distillation': True,
            'gradient_unlearning': False,
            'experience_sharing': True,
            'parameter_sync': True,
            'buffer_optimization': True,
            'coop_regularization': True,
        },
        "W/O_Experience_Sharing": {
            'distillation': True,
            'gradient_unlearning': True,
            'experience_sharing': False,
            'parameter_sync': True,
            'buffer_optimization': True,
            'coop_regularization': True,
        },
        "W/O_Parameter_Sync": {
            'distillation': True,
            'gradient_unlearning': True,
            'experience_sharing': True,
            'parameter_sync': False,
            'buffer_optimization': True,
            'coop_regularization': True,
        },
        "W/O_Buffer_Optimization": {
            'distillation': True,
            'gradient_unlearning': True,
            'experience_sharing': True,
            'parameter_sync': True,
            'buffer_optimization': False,
            'coop_regularization': True,
        },
    }
    # ==========================================================

    # 运行所有消融实验
    results = {}
    for exp_name, config in experiments.items():
        print(f"\n{'=' * 60}")
        print(f"Starting Experiment: {exp_name}")
        print(f"{'=' * 60}")
        try:
            results[exp_name] = train_multi_agent_ablation(config, exp_name=exp_name)
        except Exception as e:
            print(f"Error in experiment {exp_name}: {e}")
            import traceback

            traceback.print_exc()

    # 保存结果
    save_ablation_results(results, result_folder)

    # 绘制图表
    print("\n===== Generating Plots =====")
    plot_ablation_results(results, result_folder)

    # 打印核心指标汇总表
    print("\n" + "=" * 80)
    print("ABLATION STUDY RESULTS SUMMARY")
    print("消融实验结果汇总表")
    print("=" * 80)
    print(f"{'Experiment':<25} {'Overall(%)':<12} {'Forget(%)':<12} {'Completeness':<15} {'Memory(MB)':<12}")
    print("-" * 80)
    for exp_name, stats in results.items():
        completeness_values = list(stats['forgetting_completeness'].values())
        avg_completeness = np.mean(completeness_values) if completeness_values else 0
        print(f"{exp_name:<25} {stats['eval_overall_success']:<12.2f} "
              f"{stats['eval_forget_success']:<12.2f} "
              f"{avg_completeness:<15.4f} "
              f"{stats['memory_usage_mb']:<12.1f}")
    print("=" * 80)

    # 分析结论
    print("\n===== Key Findings =====")
    if len(results) > 1:
        # 找出总体成功率最高的
        best_overall = max(results.items(), key=lambda x: x[1]['eval_overall_success'])
        print(f"Best Overall Success: {best_overall[0]} ({best_overall[1]['eval_overall_success']:.2f}%)")

        # 找出遗忘最彻底的（completeness越高表示越接近随机，即遗忘越彻底）
        best_forget = max(results.items(),
                          key=lambda x: np.mean(list(x[1]['forgetting_completeness'].values())))
        best_completeness = np.mean(list(best_forget[1]['forgetting_completeness'].values()))
        print(f"Most Complete Forgetting: {best_forget[0]} (completeness: {best_completeness:.4f})")

        # 内存效率最高的
        best_memory = min(results.items(), key=lambda x: x[1]['memory_usage_mb'])
        print(f"Most Memory Efficient: {best_memory[0]} ({best_memory[1]['memory_usage_mb']:.1f} MB)")

    print(f"\nEnd Time: {datetime.datetime.now()}")
    print(f"All results saved to: {result_folder}")
