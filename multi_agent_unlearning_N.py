# -*- coding: utf-8 -*-
# @Author: 宁静致远
# @File: multi_agent_unlearning_N.py
# @Software: PyCharm
# @Datetime: 2025/6/12 14:30
# @Description: 多智能体(N个)强化遗忘学习 + 程序化地图生成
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
from tqdm import tqdm
import os
import datetime
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

# 解决某些库重复加载的问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300
# 当前文件夹下有自定义.ttc字体文件
font_path = os.path.join(os.getcwd(), "msyh.ttc")
# 加载.ttc字体（需指定具体字体名称，可通过fontManager.findfont()查看）
# 先将字体添加到字体管理器
fontManager.addfont(font_path)
# 查找.ttc中包含的字体名称（可选步骤，用于确认字体名称）
# 遍历字体管理器查找刚添加的字体
for font in fontManager.ttflist:
    if font_path in font.fname:
        print(f"发现.ttc中的字体: {font.name}")  # 输出字体名称，例如"SimSun"
# 手动指定.ttc中的字体名称（根据实际输出的名称修改）
# 例如，如果.ttc包含"Microsoft YaHei"字体
font_name = "Microsoft YaHei"  # 替换为实际的字体名称
# 设置全局字体
plt.rcParams["font.family"] = font_name
# 设置中文字体，解决中文乱码
# plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# 解决负号 '-' 显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

save_folder = 'multi_trained_unlearning_data/multi_agent_N'

if not os.path.exists(save_folder):
    os.makedirs(save_folder)
if not os.path.exists('models'):
    os.makedirs('models')

# 设置随机种子确保结果可复现
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


# ==========================================
# 1. 程序化地图生成器（已优化：随机目标T + 第一行随机出生点X）
# ==========================================
class MapGenerator:
    def __init__(self, size=10, n_ob=10):
        # 环境的大小
        self.size = size
        # 障碍物的数量
        self.n_ob = n_ob

    def generate_random(self):
        # 随机生成障碍物
        obstacles = [(np.random.randint(1, self.size - 1), np.random.randint(1, self.size - 1))
                     for _ in range(self.n_ob)]
        # 逻辑：遍历网格随机选择 非障碍物、非边界 的位置作为目标
        valid_targets = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in obstacles:
                    valid_targets.append((x, y))
        # 随机选取一个合法目标点
        target = random.choice(valid_targets)
        # 确保起点到目标可达
        obstacles = self._ensure_connectivity(list(obstacles), target)
        # 返回两个值
        return obstacles, target

    def generate_maze_like(self, density=0.25):
        # 生成类迷宫地图，按密度随机放置障碍物
        obstacles = set()
        for y in range(1, self.size - 1):
            for x in range(1, self.size - 1):
                if random.random() < density:
                    obstacles.add((x, y))
        # 筛选合法目标点
        valid_targets = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in obstacles:
                    valid_targets.append((x, y))
        target = random.choice(valid_targets)
        # 确保起点到目标可达
        obstacles = self._ensure_connectivity(list(obstacles), target)
        return obstacles, target

    def generate_corridor(self, num_corridors=3, width=1):
        # 生成走廊型地图，随机生成水平或垂直走廊
        obstacles = set()
        for _ in range(num_corridors):
            if random.random() < 0.5:
                # 水平走廊
                y = random.randint(2, self.size - 3)
                for x in range(1, self.size - 1):
                    for dy in range(-width, width + 1):
                        ny = y + dy
                        if 1 <= ny < self.size - 1:
                            obstacles.add((x, ny))
            else:
                # 垂直走廊
                x = random.randint(2, self.size - 3)
                for y in range(1, self.size - 1):
                    for dx in range(-width, width + 1):
                        nx = x + dx
                        if 1 <= nx < self.size - 1:
                            obstacles.add((nx, y))
        # 筛选合法目标点
        valid_targets = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in obstacles:
                    valid_targets.append((x, y))
        target = random.choice(valid_targets)
        # 确保起点到目标可达
        obstacles = self._ensure_connectivity(list(obstacles), target)
        return obstacles, target

    def generate_clusters(self, num_clusters=4, cluster_size=2):
        # 生成聚类型地图，障碍物以簇的形式分布
        obstacles = set()
        for _ in range(num_clusters):
            cx = random.randint(2, self.size - 3)
            cy = random.randint(2, self.size - 3)
            for dx in range(-cluster_size, cluster_size + 1):
                for dy in range(-cluster_size, cluster_size + 1):
                    nx, ny = cx + dx, cy + dy
                    if 1 <= nx < self.size - 1 and 1 <= ny < self.size - 1:
                        if random.random() < 0.7:
                            obstacles.add((nx, ny))
        # 筛选合法目标点
        valid_targets = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in obstacles:
                    valid_targets.append((x, y))
        target = random.choice(valid_targets)
        # 确保起点到目标可达
        obstacles = self._ensure_connectivity(list(obstacles), target)
        return obstacles, target

    def generate_spiral(self):
        # 生成螺旋型障碍物地图
        obstacles = set()
        x, y = self.size // 2, self.size // 2
        dx, dy = 1, 0
        seg_len = 1
        seg_passed = 0
        turns = 0
        for _ in range(self.n_ob * 3):
            if 1 <= x < self.size - 1 and 1 <= y < self.size - 1:
                obstacles.add((x, y))
            x += dx
            y += dy
            seg_passed += 1
            if seg_passed >= seg_len:
                seg_passed = 0
                dx, dy = -dy, dx
                turns += 1
                if turns % 2 == 0:
                    seg_len += 1
            if len(obstacles) >= self.n_ob:
                break
        # 筛选合法目标点
        valid_targets = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in obstacles:
                    valid_targets.append((x, y))
        target = random.choice(valid_targets)
        # 确保起点到目标可达
        obstacles = self._ensure_connectivity(list(obstacles), target)
        return obstacles, target

    def generate_mixed(self):
        # 混合策略，随机选择一种地图生成方式
        strategy = random.choice(['random', 'maze', 'corridor', 'cluster', 'spiral'])
        if strategy == 'random':
            return self.generate_random()
        elif strategy == 'maze':
            return self.generate_maze_like()
        elif strategy == 'corridor':
            return self.generate_corridor()
        elif strategy == 'cluster':
            return self.generate_clusters()
        else:
            return self.generate_spiral()

    def _ensure_connectivity(self, obstacles, target):
        # 确保起点到目标位置可达，若不可达则清除路径上的障碍物
        start_positions = [(int(self.size / 4), self.size - 1),
                           (int(self.size * 3 / 4), self.size - 1)]
        obstacle_set = set(obstacles)
        for start in start_positions:
            # 使用BFS检查可达性
            if not self._bfs_reachable(start, target, obstacle_set):
                # 若不可达，使用A*寻找路径并清除路径上的障碍物
                path = self._find_path_astar(start, target, obstacle_set)
                if path:
                    for pos in path:
                        obstacle_set.discard(pos)
        return list(obstacle_set)

    def _bfs_reachable(self, start, target, obstacles):
        # 使用BFS判断起点到目标是否可达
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
        # 使用A*算法寻找从起点到目标的路径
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

    # ===================== 【核心修改：generate_maps 函数】=====================
    def generate_maps(self, total_maps, strategy='mixed'):
        """
        批量生成地图，同时输出 JSON(程序用) + TXT(可视化) 双文件
        优化点：1.目标T全局随机  2.出生点X固定第一行、随机列（对齐参考txt）
        保存路径固定：./map_data/multi_agent_N/maps.json 和 maps-visual.txt
        """
        # 固定双文件路径
        base_dir = "./map_data/multi_agent_N"
        json_path = os.path.join(base_dir, "maps.json")
        txt_path = os.path.join(base_dir, "maps-visual.txt")
        # 强制创建目录，防止文件夹不存在报错
        os.makedirs(base_dir, exist_ok=True)

        maps = []  # 存储结构化地图数据（JSON用）
        visual_lines = []  # 存储可视化文本（TXT用）
        grid_size = self.size

        # 逐一生成每张地图
        for _ in range(total_maps):
            # 1. 根据策略生成障碍物 + 随机目标点T
            if strategy == 'mixed':
                obstacles, target = self.generate_mixed()
            elif strategy == 'maze':
                obstacles, target = self.generate_maze_like()
            elif strategy == 'corridor':
                obstacles, target = self.generate_corridor()
            elif strategy == 'cluster':
                obstacles, target = self.generate_clusters()
            elif strategy == 'spiral':
                obstacles, target = self.generate_spiral()
            else:
                obstacles, target = self.generate_random()

            # 添加地图边界（边界视为障碍物）
            boundary = ([(i, -1) for i in range(self.size + 2)]
                        + [(i, self.size) for i in range(self.size + 2)]
                        + [(-1, i) for i in range(-1, self.size + 1)]
                        + [(self.size, i) for i in range(-1, self.size + 1)])
            obstacles += boundary
            maps.append({"obstacles": obstacles, "target": target})

            # ========== 可视化网格绘制（重点修改：出生点X随机第一行）==========
            # 初始化网格：默认填充空格（可通行区域）
            grid = [[' ' for _ in range(grid_size)] for _ in range(grid_size)]

            # 标记障碍物/边界为 #
            for (x, y) in obstacles:
                if 0 <= x < grid_size and 0 <= y < grid_size:
                    grid[y][x] = '#'

            # 标记随机目标点 T
            t_x, t_y = target
            if 0 <= t_x < grid_size and 0 <= t_y < grid_size:
                grid[t_y][t_x] = 'T'

            # ----------------【修改点：出生点X 第一行随机列】----------------
            # 逻辑：X固定在 第一行(y=0)，随机选择合法列（非障碍物）
            valid_x_list = [x for x in range(grid_size) if grid[0][x] != '#']
            start_x = random.choice(valid_x_list)  # 第一行随机合法列
            start_y = 0  # 固定第一行
            grid[start_y][start_x] = 'X'
            # ----------------------------------------------------------------

            # 拼接单张地图边框与行
            border = '#' * 12  # 上下边框
            visual_lines.append(border)
            # 逐行拼接网格，每行首尾加 #
            for row in grid:
                line = '#' + ''.join(row) + '#'
                visual_lines.append(line)
            visual_lines.append(border)
            # =================================================================

        # 保存 JSON 结构化地图文件
        serializable = [[list(o) for o in m["obstacles"]] + [list(m["target"])] for m in maps]
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)

        # 保存 TXT 可视化地图文件
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(visual_lines))

        print(f"地图生成完成！")
        print(f"结构化JSON已保存至: {json_path}")
        print(f"可视化TXT已保存至: {txt_path}")
        return maps


# ==========================================
# 2. 经验回放缓冲区
# ==========================================
class ImprovedReplayBuffer():
    def __init__(self, capacity):
        # 缓冲区容量
        self.capacity = capacity
        # 主缓冲区，存储所有经验
        self.buffer = deque(maxlen=capacity)
        # 记录每个经验所属的地图ID
        self.map_ids = deque(maxlen=capacity)
        # 按地图ID分组存储经验
        self.map_experiences = defaultdict(deque)
        # 经验优先级
        self.priorities = deque(maxlen=capacity)
        # 优先级指数
        self.alpha = 0.6
        # 记录经验重要性权重
        self.importance_weights = deque(maxlen=capacity)
        # 记录经验时间戳
        self.timestamps = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, map_id, priority=1.0, importance=1.0, timestamp=0):
        # 检查状态维度，如果维度小于2才进行扩展
        if state.ndim < 2:
            state = np.expand_dims(state, 0)
        if next_state.ndim < 2:
            next_state = np.expand_dims(next_state, 0)
        # 确保状态和下一个状态的形状一致
        assert state.shape == next_state.shape, f"状态形状不匹配: {state.shape} vs {next_state.shape}"
        # 将经验数据添加到缓冲区
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        self.map_ids.append(map_id)
        self.map_experiences[map_id].append(experience)
        self.priorities.append(priority ** self.alpha)
        self.importance_weights.append(importance)
        self.timestamps.append(timestamp)

    def sample(self, batch_size, beta=0.4, map_id=None, exclude_forgotten=True, forgotten_maps=None):
        # 基于优先级的采样
        priorities = np.array(self.priorities)
        # 如果指定了地图ID，只从该地图采样
        if map_id is not None:
            map_indices = [i for i, mid in enumerate(self.map_ids) if mid == map_id]
            if not map_indices:
                return None, None, None, None, None, None, None
            probs = priorities[map_indices] / priorities[map_indices].sum()
            indices = np.random.choice(map_indices, min(batch_size, len(map_indices)), p=probs)
        else:
            # 排除已遗忘地图的经验（如果启用）
            valid_indices = list(range(len(self.buffer)))
            if exclude_forgotten and forgotten_maps is not None:
                valid_indices = [i for i in valid_indices if self.map_ids[i] not in forgotten_maps]
            if not valid_indices:
                return None, None, None, None, None, None, None
            probs = priorities[valid_indices] / priorities[valid_indices].sum()
            indices = np.random.choice(valid_indices, batch_size, p=probs)

        # 不足时补充采样，确保数量正确
        if len(indices) < batch_size:
            remaining = batch_size - len(indices)
            additional_indices = np.random.choice(indices, remaining, p=probs if len(probs) > 0 else None)
            indices = np.concatenate([indices, additional_indices])

        # 确保权重长度与索引长度一致
        samples = [self.buffer[i] for i in indices]
        weights = (len(self.buffer) * probs) ** (-beta)
        weights /= weights.max()
        if len(weights) < len(indices):
            # 重复权重以匹配索引长度
            weights = np.tile(weights, (len(indices) // len(weights) + 1))[:len(indices)]
        elif len(weights) > len(indices):
            weights = weights[:len(indices)]

        state, action, reward, next_state, done = zip(*samples)
        # 去掉多余的维度
        state = [np.squeeze(s) for s in state]
        next_state = [np.squeeze(ns) for ns in next_state]
        # 检查采样的状态数组形状是否一致
        first_shape = state[0].shape
        for s in state:
            assert s.shape == first_shape, f"采样状态形状不匹配: {s.shape} != {first_shape}"
        for ns in next_state:
            assert ns.shape == first_shape, f"采样下一状态形状不匹配: {ns.shape} != {first_shape}"
        state = np.stack(state)
        next_state = np.stack(next_state)
        return state, action, reward, next_state, done, indices, weights

    def update_priorities(self, indices, td_errors):
        # 更新经验优先级
        for i, idx in enumerate(indices):
            self.priorities[idx] = (abs(td_errors[i]) + 1e-6) ** self.alpha

    def partial_forget_map(self, map_id, importance_factor=0.1):
        # 部分遗忘机制 - 降低指定地图经验的重要性而非完全删除
        if map_id not in self.map_experiences:
            return 0
        affected_count = 0
        for i, (exp, mid) in enumerate(zip(self.buffer, self.map_ids)):
            if mid == map_id:
                self.importance_weights[i] *= importance_factor
                affected_count += 1
        return affected_count

    def gradual_forget_map(self, map_id, forget_ratio=0.5):
        # 渐进式遗忘 - 按比例删除指定地图的经验
        if map_id not in self.map_experiences:
            return 0
        map_indices = [i for i, mid in enumerate(self.map_ids) if mid == map_id]
        num_to_forget = int(len(map_indices) * forget_ratio)
        if num_to_forget == 0:
            return 0
        # 按优先级排序，优先删除低优先级经验
        prioritized_indices = sorted(map_indices, key=lambda x: self.priorities[x])
        indices_to_remove = set(prioritized_indices[:num_to_forget])
        # 重建缓冲区，移除选中的经验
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
        # 保留原有的完全遗忘机制 - 彻底删除指定地图的所有经验
        if map_id not in self.map_experiences:
            return 0
        # 记录要遗忘的经验数量
        all_experiences = list(self.map_experiences[map_id])
        forgotten_count = len(all_experiences)
        # 从主缓冲区中移除该地图的所有经验
        new_buffer = []
        new_map_ids = []
        new_priorities = []
        new_importance = []
        new_timestamps = []
        new_map_experiences = defaultdict(deque)
        # 重新构建缓冲区（仅保留非目标地图的经验）
        for exp, mid, prio, imp, ts in zip(self.buffer, self.map_ids, self.priorities,
                                           self.importance_weights, self.timestamps):
            if mid != map_id:
                new_buffer.append(exp)
                new_map_ids.append(mid)
                new_priorities.append(prio)
                new_importance.append(imp)
                new_timestamps.append(ts)
                new_map_experiences[mid].append(exp)
        # 更新缓冲区
        self.buffer = deque(new_buffer, maxlen=self.capacity)
        self.map_ids = deque(new_map_ids, maxlen=self.capacity)
        self.priorities = deque(new_priorities, maxlen=self.capacity)
        self.importance_weights = deque(new_importance, maxlen=self.capacity)
        self.timestamps = deque(new_timestamps, maxlen=self.capacity)
        self.map_experiences = new_map_experiences
        return forgotten_count

    def __len__(self):
        return len(self.buffer)


# ==========================================
# 3. 带知识蒸馏的深度Q网络
# ==========================================
class DistilledDQN(nn.Module):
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
        # 特征提取器（用于知识蒸馏和协作正则化）
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        # 主网络前向传播
        x1 = torch.relu(self.lin1(x))
        x1 = torch.relu(self.lin2(x1))
        x1 = self.lin3(x1)
        return x1

    def distill_forward(self, x):
        # 蒸馏网络前向传播
        x2 = torch.relu(self.distill_lin1(x))
        x2 = torch.relu(self.distill_lin2(x2))
        x2 = self.distill_lin3(x2)
        return x2

    def get_features(self, x):
        # 获取特征用于蒸馏和协作对齐
        return self.feature_extractor(x)


# ==========================================
# 4. 通信拓扑结构
# ==========================================
class CommunicationTopology:
    @staticmethod
    def fully_connected(n_agents):
        # 全连接拓扑：每个智能体与其他所有智能体通信
        return {i: list(set(range(n_agents)) - {i}) for i in range(n_agents)}

    @staticmethod
    def ring(n_agents):
        # 环形拓扑：每个智能体只与左右邻居通信
        if n_agents <= 2:
            return CommunicationTopology.fully_connected(n_agents)
        return {i: [(i - 1) % n_agents, (i + 1) % n_agents] for i in range(n_agents)}

    @staticmethod
    def star(n_agents, center=0):
        # 星型拓扑：中心智能体与所有其他智能体通信，其他智能体只与中心通信
        topology = {center: list(set(range(n_agents)) - {center})}
        for i in range(n_agents):
            if i != center:
                topology[i] = [center]
        return topology

    @staticmethod
    def grid_2d(rows, cols):
        # 二维网格拓扑：智能体按网格排列，只与上下左右邻居通信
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
        # 根据类型获取对应的通信拓扑
        # 全连接拓扑：每个智能体与其他所有智能体通信
        if topology_type == "fully_connected":
            return CommunicationTopology.fully_connected(n_agents)
        # 环形拓扑：每个智能体只与左右邻居通信
        elif topology_type == "ring":
            return CommunicationTopology.ring(n_agents)
        # 星型拓扑：中心智能体与所有其他智能体通信，其他智能体只与中心通信
        elif topology_type == "star":
            return CommunicationTopology.star(n_agents, center=kwargs.get('center', 0))
        # 二维网格拓扑：智能体按网格排列，只与上下左右邻居通信
        elif topology_type == "grid":
            rows = kwargs.get('rows', int(np.ceil(np.sqrt(n_agents))))
            cols = kwargs.get('cols', int(np.ceil(n_agents / rows)))
            return CommunicationTopology.grid_2d(rows, cols)
        else:
            return CommunicationTopology.ring(n_agents)


# ==========================================
# 5. 多智能体协作环境
# ==========================================
class MultiAgentEnvironment(gym.Env):
    def __init__(self, size=10, n_ob=10, n_agents=4):
        super(MultiAgentEnvironment, self).__init__()
        # 环境的大小
        self.size = size
        # 障碍物的数量
        self.n_ob = n_ob
        # 智能体数量
        self.n_agents = n_agents
        # 定义动作空间，包含4个离散动作
        self.action_space = spaces.Discrete(4)
        # 定义观察空间，形状为(10,)，取值范围为-1到size
        self.observation_space = spaces.Box(low=-1, high=self.size, shape=(10,), dtype=np.int32)
        # 所有智能体当前状态列表
        self.agent_states = [None] * n_agents
        # 障碍物列表
        self.obstacles = None
        # 目标位置
        self.target = None
        # 存储所有地图数据的列表
        self.maps = []
        # 记录发生碰撞的智能体对
        self.collision_pairs = set()

    def save_maps(self, filename):
        # 将地图数据保存到JSON文件中
        with open(filename, 'w') as f:
            maps = [[list(o) for o in m["obstacles"]] + [list(m["target"])] for m in self.maps]
            json.dump(maps, f)

    def load_maps(self, filename):
        # 从JSON文件中加载地图数据
        with open(filename, 'r') as f:
            maps = json.load(f)
            self.maps = [{"obstacles": [tuple(o) for o in m[:-1]], "target": tuple(m[-1])} for m in maps]

    def _get_start_positions(self):
        # 根据智能体数量计算起始位置，均匀分布在底部
        positions = []
        if self.n_agents == 1:
            positions.append((int(self.size / 2), self.size - 1))
        elif self.n_agents == 2:
            positions.append((int(self.size / 4), self.size - 1))
            positions.append((int(self.size * 3 / 4), self.size - 1))
        else:
            spacing = max(1, self.size // (self.n_agents + 1))
            for i in range(self.n_agents):
                x = spacing * (i + 1)
                x = min(x, self.size - 1)
                positions.append((x, self.size - 1))
        return positions

    def step(self, actions):
        # 确保动作数量与智能体数量一致
        assert len(actions) == self.n_agents, f"动作数量 {len(actions)} != 智能体数量 {self.n_agents}"
        # 保存旧状态
        old_states = self.agent_states.copy()
        new_states = list(old_states)

        # 根据动作更新每个智能体状态
        for i, action in enumerate(actions):
            x, y = old_states[i]
            if action == 0:  # 向上
                y = min(y + 1, self.size - 1)
            elif action == 1:  # 向下
                y = max(y - 1, 0)
            elif action == 2:  # 向左
                x = max(x - 1, 0)
            elif action == 3:  # 向右
                x = min(x + 1, self.size - 1)
            new_states[i] = (x, y)

        # 检测智能体间碰撞
        self.collision_pairs = set()
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if new_states[i] == new_states[j]:
                    self.collision_pairs.add(i)
                    self.collision_pairs.add(j)

        # 检测是否撞到障碍物
        hit_obstacles = [new_states[i] in self.obstacles for i in range(self.n_agents)]

        # 碰撞或撞障碍物时恢复旧状态
        for i in range(self.n_agents):
            if i in self.collision_pairs or hit_obstacles[i]:
                new_states[i] = old_states[i]

        self.agent_states = new_states

        # 计算每个智能体的奖励
        rewards = []
        any_done = False
        for i in range(self.n_agents):
            reward = -1  # 基础移动惩罚
            is_done = (new_states[i] == self.target)
            if is_done:
                reward += 100  # 到达目标奖励
            if i in self.collision_pairs:
                reward -= 20  # 碰撞惩罚
            if hit_obstacles[i]:
                reward -= 10  # 障碍物惩罚

            # 协作奖励：任一智能体靠近目标，所有智能体获得团队奖励
            min_dist = min(abs(s[0] - self.target[0]) + abs(s[1] - self.target[1]) for s in new_states)
            if min_dist < 3:
                reward += (3 - min_dist) * 5
            rewards.append(reward)
            if is_done:
                any_done = True

        # 获取每个智能体的观察
        observations = [self._get_obs(i) for i in range(self.n_agents)]
        return observations, rewards, any_done, {}

    def _get_obs(self, agent_id):
        # 获取指定智能体的周围环境观察
        pos = self.agent_states[agent_id]
        surrounding = np.full(8, 0)
        directions = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
        # 其他智能体的位置
        other_positions = [s for j, s in enumerate(self.agent_states) if j != agent_id]
        for i, (dx, dy) in enumerate(directions):
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if (nx, ny) in other_positions:
                    surrounding[i] = 4  # 其他智能体
                elif (nx, ny) == self.target:
                    surrounding[i] = 2  # 目标
                elif (nx, ny) in self.obstacles:
                    surrounding[i] = 3  # 障碍物
            else:
                surrounding[i] = 3  # 边界

        # 将自身坐标插入到观察最前面
        obs = np.insert(surrounding, 0, pos)
        return obs

    def reset(self, map_index=None, game_type="grid_world"):
        # 重置环境
        if map_index is None:
            # 如果没有指定地图索引，创建新的地图
            if game_type == "grid_world":
                self.agent_states = self._get_start_positions()
                self.target = (int(self.size / 2), 0)
                # 随机生成障碍物
                self.obstacles = [(np.random.randint(1, self.size - 1), np.random.randint(1, self.size - 1))
                                  for _ in range(self.n_ob)]
                # 添加边界作为障碍物
                self.obstacles += [(i, -1) for i in range(self.size + 2)]
                self.obstacles += [(i, self.size) for i in range(self.size + 2)]
                self.obstacles += [(-1, i) for i in range(-1, self.size + 1)]
                self.obstacles += [(self.size, i) for i in range(-1, self.size + 1)]
                # 保存地图数据
                map_data = {"obstacles": self.obstacles, "target": self.target}
                self.maps.append(map_data)
        else:
            # 如果指定了地图索引，加载对应的地图
            map_data = self.maps[map_index]
            self.agent_states = self._get_start_positions()
            self.target = map_data['target']
            self.obstacles = map_data['obstacles']

        # 重置碰撞状态
        self.collision_pairs = set()
        # 获取所有智能体的观察
        observations = [self._get_obs(i) for i in range(self.n_agents)]
        return observations

    def render(self, mode='human'):
        # 渲染环境
        for y in range(self.size + 1, -2, -1):
            for x in range(-1, self.size + 1):
                agent_here = False
                for i, s in enumerate(self.agent_states):
                    if s == (x, y):
                        # 用字母A-Z表示前26个智能体，超出用数字
                        if i < 26:
                            print(chr(65 + i), end='')
                        else:
                            print(str(i % 10), end='')
                        agent_here = True
                        break
                if not agent_here:
                    if self.target == (x, y):
                        print('T', end='')  # 目标
                    elif (x, y) in self.obstacles:
                        print('#', end='')  # 障碍物
                    else:
                        print(' ', end='')  # 空地
            print()


# ==========================================
# 6. 带遗忘增强的DQN智能体
# ==========================================
class EnhancedDQNAgent():
    def __init__(self, state_dim, action_dim, replay_buffer, agent_id):
        # 选择设备，如果有GPU则使用GPU，否则使用CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 动作空间的维度
        self.action_dim = action_dim
        # 折扣因子
        self.gamma = 0.99
        # 初始化DQN模型
        self.model = DistilledDQN(state_dim, action_dim).to(self.device)
        # 初始化优化器
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        # 经验回放缓冲区
        self.replay_buffer = replay_buffer
        # 损失函数，使用均方误差损失
        self.loss_fn = nn.MSELoss(reduction='mean')
        # 用于区分不同智能体
        self.agent_id = agent_id

        # 知识蒸馏参数
        self.distillation_weight = 0.5
        # 教师模型，用于知识蒸馏
        self.teacher_model = None

        # 遗忘后恢复参数
        self.restore_factor = 0.3  # 恢复学习率因子
        self.is_recovering = False  # 是否处于遗忘后恢复阶段
        self.recovery_progress = 0.0  # 恢复进度 (0-1)
        self.recovery_phase = 0  # 恢复阶段 (0: 调整, 1: 巩固, 2: 优化)
        self.recovery_episodes = 0  # 恢复阶段已进行的轮数
        self.total_recovery_steps = 0  # 总恢复步数目标
        self.pretrained_params = None  # 遗忘前的模型参数
        self.critical_layers = ['lin3']  # 关键层，恢复时重点保护
        self.protection_factor = 0.8  # 关键层保护因子

        # 记录已遗忘的地图ID
        self.forgotten_map_ids = set()

        # 遗忘策略参数
        self.forget_strategy = "gradual"  # 可选: "complete", "partial", "gradual"
        self.forget_ratio = 0.7  # 渐进式遗忘比例
        self.importance_factor = 0.1  # 部分遗忘的重要性因子
        self.current_map_id = 0  # 当前地图ID

        # 恢复检查点
        self.recovery_checkpoints = []

    def set_teacher_model(self, teacher_model):
        # 设置教师模型用于知识蒸馏
        self.teacher_model = teacher_model

    def save_pretrained_params(self):
        # 保存当前模型参数作为遗忘前的参考
        self.pretrained_params = {k: v.clone() for k, v in self.model.state_dict().items()}

    def save_recovery_checkpoint(self, step):
        # 保存恢复过程中的检查点
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'recovery_progress': self.recovery_progress,
            'recovery_phase': self.recovery_phase,
            'step': step
        }
        self.recovery_checkpoints.append(checkpoint)
        # 只保留最近的3个检查点
        if len(self.recovery_checkpoints) > 3:
            self.recovery_checkpoints.pop(0)
        return checkpoint

    def load_best_checkpoint(self):
        # 加载表现最好的检查点
        if not self.recovery_checkpoints:
            return False
        # 简单策略：选择最后一个检查点（可根据实际情况修改）
        best_checkpoint = self.recovery_checkpoints[-1]
        self.model.load_state_dict(best_checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(best_checkpoint['optimizer_state_dict'])
        self.recovery_progress = best_checkpoint['recovery_progress']
        self.recovery_phase = best_checkpoint['recovery_phase']
        return True

    def gradient_unlearning(self, map_id, steps=10, batch_size=32):
        # 梯度遗忘：通过梯度上升最大化与教师模型的差异，实现知识移除
        if map_id not in self.replay_buffer.map_experiences:
            return 0.0
        total_unlearn_loss = 0.0
        self.model.train()
        for _ in range(steps):
            # 只从要遗忘的地图采样
            state, action, reward, next_state, done, indices, weights = self.replay_buffer.sample(
                batch_size, map_id=map_id)
            if state is None:
                break
            state = torch.FloatTensor(state).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            action = torch.LongTensor(action).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            done = torch.FloatTensor(done).to(self.device)
            # 计算当前Q值
            q_values = self.model(state)
            q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
            # 用教师模型的Q值作为目标（而非自身），实现知识移除
            with torch.no_grad():
                target_q = self.teacher_model(next_state).max(1)[0]
                expected_q = reward + self.gamma * target_q * (1 - done)
            # 梯度修正：最大化与目标的差异（反向损失）
            unlearn_loss = -self.loss_fn(q_value, expected_q)
            self.optimizer.zero_grad()
            unlearn_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_unlearn_loss += unlearn_loss.item()
        return total_unlearn_loss / steps if steps > 0 else 0.0

    def update(self, batch_size, neighbor_agents=None, use_importance=True):
        # 从经验回放缓冲区采样并更新网络
        if len(self.replay_buffer) < batch_size:
            return 0.0
        # 采样带优先级的经验，排除已遗忘地图
        state, action, reward, next_state, done, indices, weights = self.replay_buffer.sample(
            batch_size, forgotten_maps=self.forgotten_map_ids)
        if state is None:
            return 0.0

        # 将数据转换为PyTorch张量并移动到指定设备
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)

        assert len(indices) == len(weights), f"索引数量 {len(indices)} 与权重数量 {len(weights)} 不匹配"

        # 如果启用重要性权重，将其应用于损失计算
        if use_importance:
            min_len = min(len(indices), len(weights))
            valid_indices = indices[:min_len]
            valid_weights = weights[:min_len]
            imp_weights = torch.FloatTensor([self.replay_buffer.importance_weights[i] for i in valid_indices]).to(
                self.device)
            weights = valid_weights * imp_weights

        assert state.shape[1] == self.model.lin1.in_features, \
            f"输入状态维度不匹配: {state.shape[1]} != {self.model.lin1.in_features}"

        # 计算当前状态的Q值
        q_values = self.model(state)
        # 计算下一个状态的Q值
        next_q_values = self.model(next_state)
        # 获取当前动作的Q值
        q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
        # 获取下一个状态的最大Q值
        next_q_value = next_q_values.max(1)[0]
        # 计算期望的Q值
        expected_q_value = reward + self.gamma * next_q_value * (1 - done)

        # 计算TD误差用于更新优先级
        td_errors = q_value - expected_q_value.detach()
        self.replay_buffer.update_priorities(indices, td_errors.cpu().detach().numpy())

        # 基础Q学习损失
        loss = (weights * self.loss_fn(q_value, expected_q_value.detach())).mean()

        # 知识蒸馏损失
        if self.teacher_model is not None:
            with torch.no_grad():
                teacher_q = self.teacher_model(state)
            student_distill_q = self.model.distill_forward(state)
            distill_loss = F.kl_div(
                F.log_softmax(student_distill_q, dim=1),
                F.softmax(teacher_q, dim=1),
                reduction='batchmean'
            )
            loss = (1 - self.distillation_weight) * loss + self.distillation_weight * distill_loss

        # 协作正则化：如果存在邻居智能体，增加特征一致性损失
        if neighbor_agents is not None and len(neighbor_agents) > 0:
            self_features = self.model.get_features(state)
            coop_loss = 0.0
            for neighbor in neighbor_agents:
                with torch.no_grad():
                    other_features = neighbor.model.get_features(state)
                coop_loss += F.mse_loss(self_features, other_features)
            coop_loss = coop_loss / len(neighbor_agents) * 0.1
            loss += coop_loss

        # 遗忘后恢复阶段：分阶段应用恢复损失
        recovery_loss = 0.0
        if self.is_recovering and self.pretrained_params is not None:
            current_params = self.model.state_dict()
            # 阶段0：快速调整，恢复主要知识
            if self.recovery_phase == 0:
                for name in current_params:
                    if name in self.pretrained_params:
                        weight = self.protection_factor if any(
                            layer in name for layer in self.critical_layers) else 0.3
                        recovery_loss += F.mse_loss(current_params[name], self.pretrained_params[name]) * weight
            # 阶段1：巩固，平衡新旧知识
            elif self.recovery_phase == 1:
                for name in current_params:
                    if name in self.pretrained_params:
                        weight = self.protection_factor * 0.7 if any(
                            layer in name for layer in self.critical_layers) else 0.2
                        recovery_loss += F.mse_loss(current_params[name], self.pretrained_params[name]) * weight
            # 阶段2：优化，微调适应
            elif self.recovery_phase == 2:
                for name in current_params:
                    if name in self.pretrained_params:
                        weight = self.protection_factor * 0.4 if any(
                            layer in name for layer in self.critical_layers) else 0.1
                        recovery_loss += F.mse_loss(current_params[name], self.pretrained_params[name]) * weight
            # 根据恢复进度动态调整恢复损失权重
            recovery_weight = max(0.01, 0.1 * (1 - self.recovery_progress))
            loss += recovery_loss * recovery_weight

        # 动态调整学习率
        if self.is_recovering:
            # 阶段0：较低学习率，稳定调整
            if self.recovery_phase == 0:
                current_lr = 1e-3 * self.restore_factor * 0.5
            # 阶段1：中等学习率，巩固知识
            elif self.recovery_phase == 1:
                current_lr = 1e-3 * self.restore_factor * 0.8
            # 阶段2：正常学习率，优化适应
            else:
                current_lr = 1e-3 * self.restore_factor * 1.0
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = current_lr

        # 清空优化器的梯度
        self.optimizer.zero_grad()
        # 反向传播计算梯度
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        # 更新模型参数
        self.optimizer.step()

        # 恢复阶段更新进度
        if self.is_recovering:
            self.recovery_episodes += 1
            self.recovery_progress = min(1.0, self.recovery_episodes / self.total_recovery_steps)
            # 检查是否需要切换阶段
            if self.recovery_progress >= 0.33 and self.recovery_phase == 0:
                self.recovery_phase = 1
                print(f"智能体 {self.agent_id} 恢复阶段切换到巩固阶段 (进度: {self.recovery_progress:.2f})")
                self.save_recovery_checkpoint(self.recovery_episodes)
            elif self.recovery_progress >= 0.66 and self.recovery_phase == 1:
                self.recovery_phase = 2
                print(f"智能体 {self.agent_id} 恢复阶段切换到优化阶段 (进度: {self.recovery_progress:.2f})")
                self.save_recovery_checkpoint(self.recovery_episodes)
            elif self.recovery_progress >= 1.0:
                self.end_recovery_phase()
                print(f"智能体 {self.agent_id} 恢复完成!")

        return loss.item()

    def get_action(self, state, epsilon=0.1):
        # 以epsilon的概率随机选择动作
        if random.random() < epsilon:
            return random.randrange(self.action_dim), epsilon
        # 将状态转换为PyTorch张量并添加一个维度
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        # 计算Q值
        with torch.no_grad():
            q_value = self.model.forward(state)
        # 获取最大Q值对应的动作
        action = q_value.max(1)[1].data[0].item()
        return action, epsilon

    def start_recovery_phase(self, total_steps):
        # 开始遗忘后的恢复阶段
        self.is_recovering = True
        self.recovery_progress = 0.0
        self.recovery_phase = 0
        self.recovery_episodes = 0
        self.total_recovery_steps = total_steps
        self.recovery_checkpoints = []  # 重置检查点
        print(f"智能体 {self.agent_id} 开始恢复阶段，总步数: {total_steps}")

    def end_recovery_phase(self):
        # 结束恢复阶段
        self.is_recovering = False
        self.recovery_progress = 0.0
        self.recovery_phase = 0
        self.recovery_episodes = 0
        self.total_recovery_steps = 0
        # 恢复正常学习率
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = 1e-3

    def forget_map(self, map_id):
        # 遗忘指定地图的经验
        if map_id in self.forgotten_map_ids:
            print(f"智能体 {self.agent_id} 已遗忘地图 {map_id}，无需重复遗忘")
            return 0, 0.0
        forgotten_count = 0
        unlearn_loss = 0.0
        # 根据选择的策略执行不同的遗忘方法
        # 完整遗忘：直接移除所有该地图的经验
        if self.forget_strategy == "complete":
            forgotten_count = self.replay_buffer.complete_forget_map(map_id)
        # 部分遗忘：降低指定地图经验的重要性
        elif self.forget_strategy == "partial":
            forgotten_count = self.replay_buffer.partial_forget_map(map_id, self.importance_factor)
        # 渐进遗忘：按比例删除指定地图的经验
        elif self.forget_strategy == "gradual":
            forgotten_count = self.replay_buffer.gradual_forget_map(map_id, self.forget_ratio)
        # 无论采用哪种策略，都进行梯度修正以增强遗忘效果
        unlearn_loss = self.gradient_unlearning(map_id)
        self.forgotten_map_ids.add(map_id)
        return forgotten_count, unlearn_loss


# ==========================================
# 7. 多智能体遗忘策略
# ==========================================
class MultiAgentForgetting:
    @staticmethod
    def single_agent_forget(agents, agent_id, map_id):
        # 单智能体遗忘：仅指定智能体遗忘指定地图
        return agents[agent_id].forget_map(map_id)

    @staticmethod
    def subset_forget(agents, agent_ids, map_id):
        # 子集遗忘：指定多个智能体同时遗忘
        results = {}
        for aid in agent_ids:
            forgotten, loss = agents[aid].forget_map(map_id)
            results[aid] = {'forgotten_count': forgotten, 'unlearn_loss': loss}
        return results

    @staticmethod
    def cascading_forget(agents, topology, source_agent_id, map_id, cascade_ratio=0.3):
        # 级联遗忘：源智能体完全遗忘，邻居智能体部分遗忘
        source_result = agents[source_agent_id].forget_map(map_id)
        cascaded_results = {}
        for neighbor_id in topology.get(source_agent_id, []):
            count = agents[neighbor_id].replay_buffer.partial_forget_map(map_id, cascade_ratio)
            cascaded_results[neighbor_id] = count
        return source_result, cascaded_results

    @staticmethod
    def consensus_forget(agents, map_id, threshold=0.5):
        # 共识遗忘：超过阈值的智能体投票同意后，所有智能体共同遗忘
        votes = sum(1 for a in agents if map_id not in a.forgotten_map_ids and random.random() < 0.6)
        if votes / len(agents) >= threshold:
            results = {}
            for aid, agent in enumerate(agents):
                if map_id not in agent.forgotten_map_ids:
                    forgotten, loss = agent.forget_map(map_id)
                    results[aid] = {'forgotten_count': forgotten, 'unlearn_loss': loss}
            return True, results
        return False, {}


# ==========================================
# 8. 多智能体经验共享与参数同步
# ==========================================
def multi_agent_share_experiences(agents, topology, share_ratio=0.2):
    # 根据通信拓扑，在邻居智能体之间共享经验
    for agent_id, neighbors in topology.items():
        agent = agents[agent_id]
        for neighbor_id in neighbors:
            neighbor = agents[neighbor_id]
            if len(agent.replay_buffer) > 0 and len(neighbor.replay_buffer) > 0:
                # 筛选有效经验（排除已遗忘地图）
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


def multi_agent_sync_params(agents, topology, sync_ratio=0.05):
    # 根据通信拓扑同步邻居智能体的网络参数
    new_params = {}
    for agent_id, neighbors in topology.items():
        agent = agents[agent_id]
        params = {k: v.clone() for k, v in agent.model.state_dict().items()}
        for neighbor_id in neighbors:
            neighbor = agents[neighbor_id]
            neighbor_params = neighbor.model.state_dict()
            for name in params:
                # 关键层（输出层）同步比例较低，避免过度干扰
                layer_ratio = sync_ratio * 0.3 if 'lin3' in name else sync_ratio
                params[name] = (1 - layer_ratio) * params[name] + layer_ratio * neighbor_params[name]
        new_params[agent_id] = params
    # 统一加载新参数
    for agent_id, params in new_params.items():
        agents[agent_id].model.load_state_dict(params)


# ==========================================
# 9. 评估函数
# ==========================================
def evaluate_recovery_N(agents, env, map_ids, episodes_per_map=5):
    # 评估智能体在指定地图上的恢复效果
    all_rewards = {i: [] for i in range(len(agents))}
    success_rates = []
    for agent in agents:
        agent.model.eval()
    for map_id in map_ids:
        total_rewards = {i: 0 for i in range(len(agents))}
        success_count = 0
        for _ in range(episodes_per_map):
            observations = env.reset(map_index=map_id)
            done = False
            steps = 0
            ep_rewards = {i: 0 for i in range(len(agents))}
            while not done and steps < 500:
                actions = []
                for i, agent in enumerate(agents):
                    # 评估时降低探索率
                    action, _ = agent.get_action(observations[i], epsilon=0.05)
                    actions.append(action)
                next_observations, rewards, done, _ = env.step(actions)
                for i in range(len(agents)):
                    ep_rewards[i] += rewards[i]
                observations = next_observations
                steps += 1
                if done:
                    success_count += 1
            for i in range(len(agents)):
                total_rewards[i] += ep_rewards[i]
        for i in range(len(agents)):
            all_rewards[i].append(total_rewards[i] / episodes_per_map)
        success_rates.append(success_count / episodes_per_map)
        print(f"地图 {map_id + 1} 恢复评估: 成功率 {success_count / episodes_per_map:.2f}")
    for agent in agents:
        agent.model.train()
    result = {
        'avg_rewards': {i: np.mean(r) for i, r in all_rewards.items()},
        'avg_success_rate': np.mean(success_rates)
    }
    return result


def evaluate_agents_N(env, agents, total_maps=20, eval_episodes=5, max_steps=1000,
                      forget_maps=None, epsilon=0.05):
    # 评估训练好的智能体在所有地图上的性能
    print("\n开始评估多智能体性能...")
    if forget_maps is not None:
        print(f"需要特别关注的遗忘地图: {forget_maps}")
    n_agents = len(agents)
    total_rewards = {i: 0 for i in range(n_agents)}
    success_count = 0
    total_episodes = 0
    # 单独记录遗忘地图的评估结果
    forget_rewards = {i: [] for i in range(n_agents)}
    forget_success = 0
    forget_total = 0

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
            # 记录遗忘地图的评估结果
            if forget_maps is not None and (map_id + 1) in forget_maps:
                for i in range(n_agents):
                    forget_rewards[i].append(ep_rewards[i])
                forget_total += 1
                if done and steps < max_steps:
                    forget_success += 1
            if done and steps < max_steps:
                success_count += 1

    # 计算平均奖励和成功率
    avg_rewards = {i: total_rewards[i] / total_episodes for i in range(n_agents)}
    overall_success = success_count / total_episodes * 100
    print(f"\n评估结果:")
    for i in range(n_agents):
        print(f"智能体 {i} 平均奖励: {avg_rewards[i]:.2f}")
    print(f"总体成功率: {overall_success:.2f}%")

    forget_success_rate = 0.0
    if forget_maps is not None and forget_total > 0:
        forget_avg = {i: np.mean(forget_rewards[i]) if forget_rewards[i] else 0 for i in range(n_agents)}
        forget_success_rate = forget_success / forget_total * 100 if forget_total > 0 else 0
        print(f"\n遗忘地图评估结果:")
        for i in range(n_agents):
            print(f"智能体 {i} 平均奖励: {forget_avg[i]:.2f}")
        print(f"遗忘地图成功率: {forget_success_rate:.2f}%")

    return avg_rewards, overall_success, forget_success_rate


# ==========================================
# 10. 遗忘完整度评估
# ==========================================
def evaluate_forgetting_completeness(agents, env, forgotten_maps, episodes=20):
    # 评估遗忘的完整程度：比较训练策略与随机策略在遗忘地图上的表现
    print("\n评估遗忘完整度...")
    n_agents = len(agents)
    completeness = {}

    for map_id in forgotten_maps:
        random_rewards = []
        trained_rewards = []
        for _ in range(episodes):
            observations = env.reset(map_index=map_id)
            done = False
            steps = 0
            agent_rewards = {i: 0 for i in range(n_agents)}
            random_agent_rewards = {i: 0 for i in range(n_agents)}
            while not done and steps < 500:
                # 训练策略动作
                trained_actions = []
                # 随机策略动作
                random_actions = []
                for i, agent in enumerate(agents):
                    action, _ = agent.get_action(observations[i], epsilon=0.0)
                    trained_actions.append(action)
                    random_actions.append(random.randrange(agent.action_dim))
                next_observations, rewards, done, _ = env.step(trained_actions)
                # 计算随机策略的奖励（使用相同环境状态但不同动作）
                _, random_r, _, _ = env.step(random_actions)
                for i in range(n_agents):
                    agent_rewards[i] += rewards[i]
                    random_agent_rewards[i] += random_r[i]
                observations = next_observations
                steps += 1
            trained_rewards.append(agent_rewards)
            random_rewards.append(random_agent_rewards)

        # 计算遗忘完整度：训练奖励越接近随机奖励，遗忘越彻底
        map_completeness = {}
        for i in range(n_agents):
            t_avg = np.mean([r[i] for r in trained_rewards])
            r_avg = np.mean([r[i] for r in random_rewards])
            if abs(t_avg) > 1e-6:
                ratio = r_avg / t_avg
            else:
                ratio = 1.0
            completeness_val = max(0, min(1, 1 - abs(ratio - 1)))
            map_completeness[i] = completeness_val
            print(f"地图 {map_id + 1}, 智能体 {i}: 遗忘完整度 {completeness_val:.4f} "
                  f"(训练奖励: {t_avg:.2f}, 随机奖励: {r_avg:.2f})")
        completeness[map_id] = map_completeness

    return completeness


# ==========================================
# 11. 主训练函数
# ==========================================
def train_multi_agent_system(n_agents=4, topology_type="ring", total_maps=50, max_episodes_per_map=100,
                             max_steps_per_episode=500, buffer_num=1500, save_freq=10, forget_min=3, forget_max=5,
                             num_episodes=2000, map_strategy='mixed', forget_mode='single',
                             agent_to_forget_ids=None,
                             # ========== 新增参数：地图加载配置 ==========
                             load_existing_maps: bool = True,  # 是否加载已有地图
                             map_json_path: str = "./map_data/multi_agent_N/maps.json"):
    # 训练多个智能在同一地图中协作完成任务
    print(f"\n{'=' * 60}")
    print(f"多智能体遗忘学习训练")
    print(f"智能体数量: {n_agents}, 通信拓扑: {topology_type}")
    print(f"地图数量(配置): {total_maps}, 地图生成策略: {map_strategy}")
    print(f"遗忘模式: {forget_mode}")
    print(f"地图加载模式: {'加载本地JSON' if load_existing_maps else '动态生成新地图'}")
    print(f"{'=' * 60}\n")

    # 初始化环境
    env = MultiAgentEnvironment(size=10, n_ob=10, n_agents=n_agents)

    # 生成地图数据
    map_gen = MapGenerator(size=10, n_ob=10)

    # ========== 核心分支：加载已有地图 / 动态生成地图 ==========
    if load_existing_maps:
        # 模式1：加载本地已有的maps.json
        if os.path.exists(map_json_path):
            print(f"正在加载地图文件: {map_json_path}")
            env.load_maps(map_json_path)
            # 用实际加载的地图数量覆盖配置值，防止索引越界
            total_maps = len(env.maps)
            print(f"地图加载成功！实际地图总数: {total_maps}")
        else:
            # 文件不存在，自动降级为动态生成
            print(f"警告：地图文件 {map_json_path} 不存在！自动切换为动态生成地图模式")
            generated_maps = map_gen.generate_maps(total_maps, strategy=map_strategy)
            for m in generated_maps:
                env.maps.append(m)
    else:
        # 模式2：原有逻辑，动态生成新地图
        print("正在动态生成地图...")
        generated_maps = map_gen.generate_maps(total_maps, strategy=map_strategy)
        for m in generated_maps:
            env.maps.append(m)
    # ======================================================

    print(f"最终可用地图数量: {len(env.maps)}")

    # 获取通信拓扑
    topology = CommunicationTopology.get_topology(n_agents, topology_type)
    print(f"通信拓扑: {topology}")

    # 获取环境状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # 初始化多个智能体，分配不同的遗忘策略
    agents = []
    strategies = ["complete", "partial", "gradual"]
    for i in range(n_agents):
        # 每个智能体的经验缓存区，默认1000
        buffer = ImprovedReplayBuffer(buffer_num)
        agent = EnhancedDQNAgent(state_dim, action_dim, buffer, agent_id=i)
        agent.forget_strategy = strategies[i % len(strategies)]
        agents.append(agent)
        print(f"智能体 {i}: 遗忘策略 = {agent.forget_strategy}")

    # 为每个智能体设置教师模型（取第一个邻居）
    for i, agent in enumerate(agents):
        neighbors = topology[i]
        if neighbors:
            agent.set_teacher_model(agents[neighbors[0]].model)
        else:
            agent.set_teacher_model(agents[(i + 1) % n_agents].model)

    # 随机选择要遗忘的地图ID并按顺序排序
    num_maps_to_forget = random.randint(forget_min, forget_max)
    possible_maps = list(range(1, total_maps))
    forget_map_ids = random.sample(possible_maps, min(num_maps_to_forget, len(possible_maps)))
    forget_map_ids.sort()
    print(f"将按顺序遗忘 {num_maps_to_forget} 张地图: {forget_map_ids}")

    # 选择要执行遗忘的智能体
    if agent_to_forget_ids is None:
        agent_to_forget_ids = [random.randint(0, n_agents - 1)]
    print(f"选择智能体 {agent_to_forget_ids} 进行遗忘操作")

    # 初始化所有智能体当前地图ID
    for agent in agents:
        agent.current_map_id = 0

    # 记录训练统计信息
    agent_stats = {i: {'episode_rewards': [], 'episode_steps': [], 'losses': [], 'unlearn_losses': []}
                   for i in range(n_agents)}
    team_stats = {'team_rewards': [], 'success_rate': [], 'recovery_metrics': [],
                  'forgetting_completeness': [], 'knowledge_retention': []}

    # 探索率参数
    epsilon = 1.0
    min_epsilon = 0.01
    # 指数衰减参数计算：从1衰减到0.01
    epsilon_decay = np.log(0.01) / num_episodes
    batch_size = 64
    forgotten_count = 0
    # 单张地图遗忘后的恢复轮数（根据遗忘地图数量动态调整）
    recovery_episodes_per_map = 50 * num_maps_to_forget
    total_episode = 0
    global_step = 0

    # 训练前保存初始模型参数，用于遗忘后恢复
    for agent in agents:
        agent.save_pretrained_params()

    # 遍历所有地图
    for map_id in range(total_maps):
        print(f"\n开始训练地图 {map_id + 1}/{total_maps}")
        map_success_count = 0
        for agent in agents:
            agent.current_map_id = map_id

        # 在当前地图上训练
        for episode in range(max_episodes_per_map):
            observations = env.reset(map_index=map_id)
            done = False
            ep_rewards = {i: 0 for i in range(n_agents)}
            steps = 0
            ep_losses = {i: 0.0 for i in range(n_agents)}

            while not done and steps < max_steps_per_episode:
                global_step += 1
                # 所有智能体选择动作
                actions = []
                for i, agent in enumerate(agents):
                    action, _ = agent.get_action(observations[i], epsilon)
                    actions.append(action)

                # 执行动作
                next_observations, rewards, done, _ = env.step(actions)

                # 存储经验到各智能体的回放缓冲区
                for i, agent in enumerate(agents):
                    priority = abs(rewards[i]) + (10.0 if done else 1.0)
                    agent.replay_buffer.push(
                        observations[i], actions[i], rewards[i],
                        next_observations[i], done, map_id, priority,
                        timestamp=global_step)

                # 更新各智能体网络，传入邻居智能体进行协作学习
                for i, agent in enumerate(agents):
                    neighbor_ids = topology.get(i, [])
                    neighbor_agents = [agents[nid] for nid in neighbor_ids[:1]] if neighbor_ids else None
                    loss = agent.update(batch_size, neighbor_agents=neighbor_agents)
                    if loss > 0:
                        ep_losses[i] += loss

                # 更新状态和奖励
                for i in range(n_agents):
                    ep_rewards[i] += rewards[i]
                observations = next_observations
                steps += 1

                # 每10步进行一次经验共享
                if steps % 10 == 0:
                    multi_agent_share_experiences(agents, topology, share_ratio=0.2)

            # 每5个episode同步一次模型参数
            if episode % 5 == 0:
                multi_agent_sync_params(agents, topology, sync_ratio=0.05)

            # 增加总训练轮数
            total_episode += 1
            # 衰减探索率
            epsilon = max(min_epsilon, np.exp(epsilon_decay * total_episode))

            # 记录统计信息
            team_reward = sum(ep_rewards.values())
            for i in range(n_agents):
                agent_stats[i]['episode_rewards'].append(ep_rewards[i])
                agent_stats[i]['episode_steps'].append(steps)
                agent_stats[i]['losses'].append(ep_losses[i] / (steps + 1e-6))
            team_stats['team_rewards'].append(team_reward)

            # 仅记录当前地图的成功次数
            if done and steps < max_steps_per_episode - 1:
                map_success_count += 1
            current_success_rate = map_success_count / (episode + 1)
            team_stats['success_rate'].append(current_success_rate)

            # 打印训练信息
            if episode % save_freq == 0:
                reward_str = ", ".join([f"Agent{i}: {ep_rewards[i]:.2f}" for i in range(n_agents)])
                print(f"地图 {map_id + 1}, 回合 {episode + 1}/{max_episodes_per_map}, "
                      f"{reward_str}, 成功率: {current_success_rate:.2f}, 探索率: {epsilon:.4f}")

        # 检查是否需要执行遗忘操作
        if map_id + 1 in forget_map_ids and forgotten_count < num_maps_to_forget:
            print(f"\n对地图 {map_id + 1} 执行遗忘操作 (模式: {forget_mode})...")

            # 根据遗忘模式执行不同的遗忘策略
            if forget_mode == 'single':
                # 单智能体遗忘模式
                for aid in agent_to_forget_ids:
                    forgotten, unlearn_loss = agents[aid].forget_map(map_id)
                    print(f"智能体 {aid} 遗忘了地图 {map_id + 1} 的 {forgotten} 条经验, 遗忘损失: {unlearn_loss:.4f}")
                    agent_stats[aid]['unlearn_losses'].append(unlearn_loss)

            elif forget_mode == 'cascading':
                # 级联遗忘模式：源智能体完全遗忘，邻居部分遗忘
                source_id = agent_to_forget_ids[0]
                source_result, cascaded = MultiAgentForgetting.cascading_forget(
                    agents, topology, source_id, map_id, cascade_ratio=0.3)
                print(f"智能体 {source_id} 遗忘了地图 {map_id + 1}, 遗忘损失: {source_result[1]:.4f}")
                agent_stats[source_id]['unlearn_losses'].append(source_result[1])
                for nid, count in cascaded.items():
                    print(f"  级联影响: 智能体 {nid} 部分遗忘 {count} 条经验")

            elif forget_mode == 'consensus':
                # 共识遗忘模式：投票决定是否共同遗忘
                success, results = MultiAgentForgetting.consensus_forget(agents, map_id, threshold=0.5)
                if success:
                    print(f"共识遗忘通过，所有智能体遗忘地图 {map_id + 1}")
                    for aid, res in results.items():
                        print(f"智能体 {aid}: 遗忘 {res['forgotten_count']} 条, 损失: {res['unlearn_loss']:.4f}")
                        agent_stats[aid]['unlearn_losses'].append(res['unlearn_loss'])
                else:
                    print(f"共识遗忘未通过，跳过地图 {map_id + 1}")

            elif forget_mode == 'subset':
                # 子集遗忘模式：指定子集智能体遗忘
                subset_ids = agent_to_forget_ids[:max(1, n_agents // 2)]
                results = MultiAgentForgetting.subset_forget(agents, subset_ids, map_id)
                for aid, res in results.items():
                    print(f"智能体 {aid}: 遗忘 {res['forgotten_count']} 条, 损失: {res['unlearn_loss']:.4f}")
                    agent_stats[aid]['unlearn_losses'].append(res['unlearn_loss'])

            forgotten_count += 1

            # 遗忘后开始恢复阶段
            print(f"开始恢复阶段，共 {recovery_episodes_per_map} 轮...")
            recovering_agents = [a for a in agents if a.is_recovering or
                                 (a.agent_id in agent_to_forget_ids and map_id in a.forgotten_map_ids)]
            for agent in recovering_agents:
                if not agent.is_recovering:
                    agent.start_recovery_phase(recovery_episodes_per_map)

            # 执行恢复训练
            recovery_episode = 0
            while any(a.is_recovering for a in agents) and recovery_episode < recovery_episodes_per_map:
                # 选择非遗忘地图进行恢复训练
                recovery_map_ids = [m for m in range(total_maps) if m not in forget_map_ids[:forgotten_count]]
                if not recovery_map_ids:
                    recovery_map_id = random.choice(range(total_maps))
                else:
                    recovery_map_id = random.choice(recovery_map_ids)

                observations = env.reset(map_index=recovery_map_id)
                done = False
                ep_rewards = {i: 0 for i in range(n_agents)}
                steps = 0
                ep_losses = {i: 0.0 for i in range(n_agents)}

                while not done and steps < max_steps_per_episode:
                    global_step += 1
                    # 选择动作（降低探索率促进利用）
                    actions = []
                    for i, agent in enumerate(agents):
                        action, _ = agent.get_action(observations[i], max(0.05, epsilon * 0.5))
                        actions.append(action)
                    next_observations, rewards, done, _ = env.step(actions)
                    # 存储经验
                    for i, agent in enumerate(agents):
                        priority = abs(rewards[i]) + (10.0 if done else 1.0)
                        agent.replay_buffer.push(
                            observations[i], actions[i], rewards[i],
                            next_observations[i], done, recovery_map_id, priority,
                            timestamp=global_step)
                        # 更新网络
                        neighbor_ids = topology.get(i, [])
                        neighbor_agents = [agents[nid] for nid in neighbor_ids[:1]] if neighbor_ids else None
                        loss = agent.update(batch_size, neighbor_agents=neighbor_agents)
                        if loss > 0:
                            ep_losses[i] += loss
                    for i in range(n_agents):
                        ep_rewards[i] += rewards[i]
                    observations = next_observations
                    steps += 1

                # 记录恢复阶段的统计信息
                for i in range(n_agents):
                    agent_stats[i]['episode_rewards'].append(ep_rewards[i])
                    agent_stats[i]['episode_steps'].append(steps)
                    agent_stats[i]['losses'].append(ep_losses[i] / (steps + 1e-6))
                team_stats['team_rewards'].append(sum(ep_rewards.values()))

                recovery_episode += 1
                if recovery_episode % (recovery_episodes_per_map // 5) == 0:
                    reward_str = ", ".join([f"Agent{i}: {ep_rewards[i]:.2f}" for i in range(n_agents)])
                    print(f"恢复进度: {recovery_episode}/{recovery_episodes_per_map}, {reward_str}")

            # 强制结束恢复阶段（如果尚未结束）
            for agent in agents:
                if agent.is_recovering:
                    agent.end_recovery_phase()

            # 恢复后评估
            eval_maps = [m for m in range(total_maps) if m not in forget_map_ids[:forgotten_count]]
            if eval_maps:
                # 评估前5个非遗忘地图
                eval_result = evaluate_recovery_N(agents, env, eval_maps[:5])
                team_stats['recovery_metrics'].append(eval_result)
                reward_str = ", ".join([f"Agent{i}: {v:.2f}" for i, v in eval_result['avg_rewards'].items()])
                print(f"恢复后评估: {reward_str}, 成功率: {eval_result['avg_success_rate']:.2f}")

            # 评估遗忘完整度
            completeness = evaluate_forgetting_completeness(agents, env, [map_id])
            team_stats['forgetting_completeness'].append(completeness)

    # 保存最终模型
    for i, agent in enumerate(agents):
        torch.save(agent.model.state_dict(), f"models/agent_{i}_final_N.pth")
    print("模型已保存")

    # 保存统计数据
    with open(f"{save_folder}/agent_stats_N.pkl", "wb") as f:
        pickle.dump(agent_stats, f)
    with open(f"{save_folder}/team_stats_N.pkl", "wb") as f:
        pickle.dump(team_stats, f)

    # 返回训练统计信息
    return agent_stats, team_stats, forget_map_ids


# ==========================================
# 12. 绘图函数
# ==========================================
def plot_training_results_N(agent_stats, team_stats, forget_map_ids, n_agents):
    # 绘制训练过程结果对比图
    total_episodes = len(team_stats['team_rewards'])
    episodes = np.arange(1, total_episodes + 1)

    # 绘制Rewards对比图
    plt.figure(figsize=(14, 7))
    for i in range(n_agents):
        if i < len(agent_stats):
            plt.plot(episodes[:len(agent_stats[i]['episode_rewards'])],
                     agent_stats[i]['episode_rewards'],
                     label=f'Agent {i} 奖励值', alpha=0.7)
    plt.plot(episodes, team_stats['team_rewards'], label='团队总奖励', alpha=0.9, linewidth=2)
    plt.xlabel('训练轮次')
    plt.ylabel('奖励值')
    plt.title(f'多智能体奖励对比 (N={n_agents}, 遗忘地图: {forget_map_ids})')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_folder, 'rewards_comparison_N.png'))
    plt.show()

    # 绘制损失图
    plt.figure(figsize=(14, 7))
    for i in range(n_agents):
        if i < len(agent_stats):
            plt.plot(episodes[:len(agent_stats[i]['losses'])],
                     agent_stats[i]['losses'],
                     label=f'Agent {i} 损失值', alpha=0.7)
    plt.xlabel('训练轮次')
    plt.ylabel('损失值')
    plt.title(f'多智能体损失对比 (N={n_agents}, 遗忘地图: {forget_map_ids})')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_folder, 'losses_comparison_N.png'))
    plt.show()

    # 确保x和y数据长度一致（取较短的那个）
    min_length = min(len(team_stats['success_rate']), len(episodes))
    # 绘制成功率图
    plt.figure(figsize=(12, 6))
    plt.plot(episodes[:min_length], team_stats['success_rate'][:min_length], label='成功率')
    plt.xlabel('训练轮次')
    plt.ylabel('成功率')
    plt.title(f'任务成功率变化 (N={n_agents}, 遗忘地图: {forget_map_ids})')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_folder, 'success_rate_N.png'))
    plt.show()

    # 绘制遗忘完整度图
    if team_stats['forgetting_completeness']:
        completeness_data = team_stats['forgetting_completeness']
        plt.figure(figsize=(12, 6))
        for i in range(n_agents):
            agent_comp = []
            for entry in completeness_data:
                for map_id, agents_comp in entry.items():
                    if i in agents_comp:
                        agent_comp.append(agents_comp[i])
            if agent_comp:
                plt.plot(range(1, len(agent_comp) + 1), agent_comp,
                         label=f'Agent {i}', marker='o', alpha=0.7)
        plt.xlabel('遗忘地图序号')
        plt.ylabel('遗忘完整度')
        plt.title(f'遗忘完整度对比 (N={n_agents})')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_folder, 'forgetting_completeness_N.png'))
    plt.show()

    # 绘制Steps图
    plt.figure(figsize=(14, 7))
    for i in range(n_agents):
        if i < len(agent_stats) and agent_stats[i]['episode_steps']:
            plt.plot(episodes[:len(agent_stats[i]['episode_steps'])],
                     agent_stats[i]['episode_steps'],
                     label=f'Agent {i} 步数', alpha=0.7)
    plt.xlabel('训练轮次')
    plt.ylabel('步数')
    plt.title(f'每轮训练步数变化 (N={n_agents}, 遗忘地图: {forget_map_ids})')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_folder, 'steps_plot_N.png'))
    plt.show()


# ==========================================
# 13. 主函数
# ==========================================
if __name__ == "__main__":
    # 获取当前时间
    print(f"开始时间: {datetime.datetime.now()}")

    # ====================== 地图/运行配置（按需修改）======================
    N_AGENTS = 4  # 智能体数量
    BUFFER_NUM = 1000  # 每个智能体的经验缓存区，默认1000，主要用来限制内存
    # 选择要执行遗忘的智能体，智能体数字从0开始，要是列表格式，例如[1]表示选择第二个智能体，[0, 2]表示选择第一个和第三个智能体
    AGENT_TO_FORGET_INDEX = [0]

    # 根据类型获取对应的通信拓扑
    TOPOLOGY_TYPE = "fully_connected"  # 全连接拓扑：每个智能体与其他所有智能体通信
    # TOPOLOGY_TYPE = "ring"  # 环形拓扑：每个智能体只与左右邻居通信
    # TOPOLOGY_TYPE = "star"  # 星型拓扑：中心智能体与所有其他智能体通信，其他智能体只与中心通信
    # TOPOLOGY_TYPE = "grid"  # 二维网格拓扑：智能体按网格排列，只与上下左右邻居通信

    # 根据遗忘模式执行不同的遗忘策略
    # FORGET_MODE = "single"  # 单智能体遗忘模式
    FORGET_MODE = "cascading"  # 级联遗忘模式：源智能体完全遗忘，邻居部分遗忘
    # FORGET_MODE = "consensus"  # 共识遗忘模式：投票决定是否共同遗忘
    # FORGET_MODE = "subset"  # 子集遗忘模式：指定子集智能体遗忘

    TOTAL_MAPS = 20  # 动态生成时的地图数量（加载模式下会被实际数量覆盖）
    MAP_STRATEGY = "mixed"  # 地图生成策略
    # 【核心开关】True=加载本地maps.json  False=动态生成新地图
    LOAD_EXIST_MAP = True
    # 地图JSON文件路径（默认对应你的数据集目录）
    MAP_JSON_PATH = "./map_data/grid_world/maps.json"
    # MAP_JSON_PATH = "./map_data/aircraft_landing/maps.json"
    # MAP_JSON_PATH = "./map_data/multi_agent_N/maps.json"
    # ===================================================================

    print(f"\n配置信息:")
    print(f"智能体数量: {N_AGENTS}")
    print(f"经验缓存区大小: {BUFFER_NUM}")
    print(f"通信拓扑: {TOPOLOGY_TYPE}")
    print(f"地图数量: {TOTAL_MAPS}")
    print(f"地图生成策略: {MAP_STRATEGY}")
    print(f"遗忘模式: {FORGET_MODE}")
    print(f"地图加载: {'启用(加载本地JSON)' if LOAD_EXIST_MAP else '关闭(动态生成)'}")
    if LOAD_EXIST_MAP:
        print(f"地图文件路径: {MAP_JSON_PATH}")

    # 启动训练（传入地图加载参数）
    agent_stats, team_stats, forget_maps = train_multi_agent_system(
        n_agents=N_AGENTS,
        topology_type=TOPOLOGY_TYPE,
        total_maps=TOTAL_MAPS,
        max_episodes_per_map=100,
        max_steps_per_episode=500,
        buffer_num=BUFFER_NUM,
        save_freq=10,
        forget_min=3,
        forget_max=5,
        num_episodes=2000,
        map_strategy=MAP_STRATEGY,
        forget_mode=FORGET_MODE,
        agent_to_forget_ids=AGENT_TO_FORGET_INDEX,
        load_existing_maps=LOAD_EXIST_MAP,
        map_json_path=MAP_JSON_PATH
    )

    # ========== 评估环境同步地图加载逻辑 ==========
    print("\n===== 初始化评估环境 =====")
    eval_env = MultiAgentEnvironment(size=10, n_ob=10, n_agents=N_AGENTS)
    map_gen = MapGenerator(size=10, n_ob=10)
    if LOAD_EXIST_MAP and os.path.exists(MAP_JSON_PATH):
        # 评估也加载同一批地图
        eval_env.load_maps(MAP_JSON_PATH)
        print(f"评估环境加载地图: {MAP_JSON_PATH}")
    else:
        # 动态生成地图
        generated_maps = map_gen.generate_maps(TOTAL_MAPS, strategy=MAP_STRATEGY)
        for m in generated_maps:
            eval_env.maps.append(m)
        print("评估环境动态生成地图")

    # 初始化评估智能体
    state_dim = eval_env.observation_space.shape[0]
    action_dim = eval_env.action_space.n
    eval_agents = []
    for i in range(N_AGENTS):
        buffer = ImprovedReplayBuffer(100)
        agent = EnhancedDQNAgent(state_dim, action_dim, buffer, agent_id=i)
        model_path = f"./models/agent_{i}_final_N.pth"
        if os.path.exists(model_path):
            agent.model.load_state_dict(torch.load(model_path))
        eval_agents.append(agent)

    # 评估智能体性能
    avg_rewards, overall_success, forget_success = evaluate_agents_N(eval_env, eval_agents,
                                                                     # 动态加载地图实际数量
                                                                     total_maps=len(eval_env.maps),
                                                                     eval_episodes=5, max_steps=1000,
                                                                     forget_maps=forget_maps)

    # 绘制训练过程结果对比图
    plot_training_results_N(agent_stats, team_stats, forget_maps, N_AGENTS)

    # 获取当前时间
    print(f"\n结束时间: {datetime.datetime.now()}")
