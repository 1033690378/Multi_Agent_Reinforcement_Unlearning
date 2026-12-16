# -*- coding: utf-8 -*-
"""
多智能体协作环境模块
====================
在网格世界中模拟多个智能体协同导航到同一目标：
处理智能体间碰撞、撞障碍回退、团队协作奖励，
并提供部分可观的局部邻域观察（自身坐标 + 八方向编码）。
"""
import json
import numpy as np
import gymnasium as gym
import gymnasium.spaces as spaces


class MultiAgentEnvironment(gym.Env):
    """多智能体合作式网格导航环境。"""

    def __init__(self, size: int = 10, n_ob: int = 10, n_agents: int = 4):
        super().__init__()
        # 网格边长
        self.size = size
        # 障碍物数量
        self.n_ob = n_ob
        # 智能体数量
        self.n_agents = n_agents

        # 四个离散动作：0 上、1 下、2 左、3 右
        self.action_space = spaces.Discrete(4)
        # 观察向量：自身两个坐标 + 八方向编码，共 10 维
        self.observation_space = spaces.Box(
            low=-1, high=self.size, shape=(10,), dtype=np.int32)

        # 各智能体当前坐标
        self.agent_states = [None] * n_agents
        # 当前地图障碍物集合
        self.obstacles = None
        # 当前目标位置
        self.target = None
        # 全部地图数据
        self.maps = []
        # 本步发生碰撞的智能体集合
        self.collision_pairs = set()

    # ------------------------------------------------------------------
    # 地图持久化
    # ------------------------------------------------------------------
    def save_maps(self, filename: str) -> None:
        """将当前地图列表保存为 JSON。"""
        with open(filename, "w", encoding="utf-8") as f:
            maps = [[list(o) for o in m["obstacles"]] + [list(m["target"])]
                    for m in self.maps]
            json.dump(maps, f)

    def load_maps(self, filename: str) -> None:
        """从 JSON 加载地图，最后一个坐标为目标，其余为障碍物。"""
        with open(filename, "r", encoding="utf-8") as f:
            raw_maps = json.load(f)
        self.maps = [
            {"obstacles": [tuple(o) for o in m[:-1]],
             "target": tuple(m[-1])}
            for m in raw_maps]

    # ------------------------------------------------------------------
    # 初始位置
    # ------------------------------------------------------------------
    def _get_start_positions(self):
        """根据智能体数量，在底部均匀分配出生点。"""
        positions = []
        if self.n_agents == 1:
            positions.append((int(self.size / 2), self.size - 1))
        elif self.n_agents == 2:
            positions.append((int(self.size / 4), self.size - 1))
            positions.append((int(self.size * 3 / 4), self.size - 1))
        else:
            spacing = max(1, self.size // (self.n_agents + 1))
            for i in range(self.n_agents):
                x = min(spacing * (i + 1), self.size - 1)
                positions.append((x, self.size - 1))
        return positions

    # ------------------------------------------------------------------
    # 环境步进
    # ------------------------------------------------------------------
    def step(self, actions):
        """执行所有智能体的联合动作，返回观察、奖励、终止标志与信息。"""
        assert len(actions) == self.n_agents, \
            f"动作数量 {len(actions)} != 智能体数量 {self.n_agents}"

        old_states = self.agent_states.copy()
        new_states = list(old_states)

        # 先按动作计算各自的候选新位置
        for i, action in enumerate(actions):
            x, y = old_states[i]
            if action == 0:      # 上
                y = min(y + 1, self.size - 1)
            elif action == 1:    # 下
                y = max(y - 1, 0)
            elif action == 2:    # 左
                x = max(x - 1, 0)
            elif action == 3:    # 右
                x = min(x + 1, self.size - 1)
            new_states[i] = (x, y)

        # 检测智能体间碰撞（同一候选位置）
        self.collision_pairs = set()
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if new_states[i] == new_states[j]:
                    self.collision_pairs.add(i)
                    self.collision_pairs.add(j)

        # 检测是否撞到障碍物
        hit_obstacles = [new_states[i] in self.obstacles
                         for i in range(self.n_agents)]

        # 碰撞或撞障碍的智能体回退到旧位置
        for i in range(self.n_agents):
            if i in self.collision_pairs or hit_obstacles[i]:
                new_states[i] = old_states[i]
        self.agent_states = new_states

        # 计算各智能体奖励
        rewards = []
        any_done = False
        # 团队中距离目标最近的曼哈顿距离
        min_dist = min(
            abs(s[0] - self.target[0]) + abs(s[1] - self.target[1])
            for s in new_states)

        for i in range(self.n_agents):
            reward = -1  # 基础移动惩罚
            is_done = new_states[i] == self.target
            if is_done:
                reward += 100            # 到达目标
            if i in self.collision_pairs:
                reward -= 20             # 智能体碰撞
            if hit_obstacles[i]:
                reward -= 10             # 撞障碍
            # 团队靠近目标时给予协作奖励
            if min_dist < 3:
                reward += (3 - min_dist) * 5
            rewards.append(reward)
            if is_done:
                any_done = True

        observations = [self._get_obs(i) for i in range(self.n_agents)]
        return observations, rewards, any_done, {}

    # ------------------------------------------------------------------
    # 局部观察
    # ------------------------------------------------------------------
    def _get_obs(self, agent_id: int):
        """构造部分可观观察：自身坐标 + 八方向实体编码。"""
        pos = self.agent_states[agent_id]
        surrounding = np.full(8, 0)
        # 八个方向，从正上方开始顺时针
        directions = [(0, 1), (1, 1), (1, 0), (1, -1),
                      (0, -1), (-1, -1), (-1, 0), (-1, 1)]
        other_positions = [s for j, s in enumerate(self.agent_states)
                           if j != agent_id]

        for i, (dx, dy) in enumerate(directions):
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if (nx, ny) in other_positions:
                    surrounding[i] = 4   # 其他智能体
                elif (nx, ny) == self.target:
                    surrounding[i] = 2   # 目标
                elif (nx, ny) in self.obstacles:
                    surrounding[i] = 3   # 障碍物
            else:
                surrounding[i] = 3       # 越界视为障碍

        # 自身坐标置于最前
        return np.insert(surrounding, 0, pos)

    # ------------------------------------------------------------------
    # 重置与渲染
    # ------------------------------------------------------------------
    def reset(self, map_index: int = None, game_type: str = "grid_world"):
        """重置环境：指定地图则加载该地图，否则随机生成一张新地图。"""
        if map_index is None:
            self.agent_states = self._get_start_positions()
            self.target = (int(self.size / 2), 0)
            # 随机内部障碍物
            self.obstacles = [
                (np.random.randint(1, self.size - 1),
                 np.random.randint(1, self.size - 1))
                for _ in range(self.n_ob)]
            # 追加四周边界
            self.obstacles += [(i, -1) for i in range(self.size + 2)]
            self.obstacles += [(i, self.size) for i in range(self.size + 2)]
            self.obstacles += [(-1, i) for i in range(-1, self.size + 1)]
            self.obstacles += [(self.size, i)
                               for i in range(-1, self.size + 1)]
            self.maps.append({"obstacles": self.obstacles,
                              "target": self.target})
        else:
            map_data = self.maps[map_index]
            self.agent_states = self._get_start_positions()
            self.target = map_data["target"]
            self.obstacles = map_data["obstacles"]

        self.collision_pairs = set()
        return [self._get_obs(i) for i in range(self.n_agents)]

    def render(self, mode: str = "human") -> None:
        """字符渲染当前局面，便于命令行调试。"""
        for y in range(self.size + 1, -2, -1):
            for x in range(-1, self.size + 1):
                agent_here = False
                for i, s in enumerate(self.agent_states):
                    if s == (x, y):
                        # 前 26 个智能体用字母，超出用数字
                        print(chr(65 + i) if i < 26 else str(i % 10), end="")
                        agent_here = True
                        break
                if not agent_here:
                    if self.target == (x, y):
                        print("T", end="")
                    elif (x, y) in self.obstacles:
                        print("#", end="")
                    else:
                        print(" ", end="")
            print()
