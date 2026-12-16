# -*- coding: utf-8 -*-
"""
经验回放缓冲区模块
====================
实现带优先级的经验回放（PER），并提供三种地图级遗忘操作：
部分遗忘（降权不删除）、渐进遗忘（按比例删除低优先级经验）、完全遗忘（整图删除）。
通过 use_priority 开关可在消融实验中切换为均匀采样。
"""
from collections import deque, defaultdict
import numpy as np


class ImprovedReplayBuffer:
    """支持优先级采样与定向遗忘的经验回放缓冲区。"""

    def __init__(self, capacity: int, use_priority: bool = True):
        # 缓冲区容量（同时是限制内存占用的关键参数）
        self.capacity = capacity
        # 是否启用优先级采样（消融点：关闭后为均匀采样）
        self.use_priority = use_priority

        # 主缓冲区：存储 (状态, 动作, 奖励, 下一状态, 终止标志) 五元组
        self.buffer = deque(maxlen=capacity)
        # 每条经验对应的地图 ID
        self.map_ids = deque(maxlen=capacity)
        # 各地图当前经验“数量”计数（只计数、不持有经验引用，避免内存无限增长）
        self.map_experiences = defaultdict(int)
        # 每条经验的优先级
        self.priorities = deque(maxlen=capacity)
        # 优先级指数 alpha
        self.alpha = 0.6
        # 重要性权重（部分遗忘时被下调）
        self.importance_weights = deque(maxlen=capacity)
        # 经验写入时间戳
        self.timestamps = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, map_id,
             priority: float = 1.0, importance: float = 1.0,
             timestamp: int = 0) -> None:
        """写入一条经验，并记录其地图归属与优先级。"""
        # 一维状态扩展为二维，保证后续堆叠形状一致
        if state.ndim < 2:
            state = np.expand_dims(state, 0)
        if next_state.ndim < 2:
            next_state = np.expand_dims(next_state, 0)
        assert state.shape == next_state.shape, \
            f"状态形状不匹配: {state.shape} vs {next_state.shape}"

        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        self.map_ids.append(map_id)
        # 仅累加该地图的经验计数，不保存经验引用，防止内存泄漏
        self.map_experiences[map_id] += 1
        # 优先级采样时按 alpha 缩放，否则统一记为 1（等价均匀）
        stored_priority = priority ** self.alpha if self.use_priority else 1.0
        self.priorities.append(stored_priority)
        self.importance_weights.append(importance)
        self.timestamps.append(timestamp)

    def sample(self, batch_size: int, beta: float = 0.4, map_id: int = None,
               exclude_forgotten: bool = True, forgotten_maps=None):
        """
        采样一个批次。
        指定 map_id 时只从该地图采样；否则从全部（可排除已遗忘地图）采样。
        返回状态、动作、奖励、下一状态、终止、索引、重要性权重七项。
        """
        priorities = np.array(self.priorities)

        if map_id is not None:
            # 仅在指定地图范围内筛选
            valid_indices = [i for i, mid in enumerate(self.map_ids)
                             if mid == map_id]
            if not valid_indices:
                return None, None, None, None, None, None, None
            probs = self._compute_probs(priorities, valid_indices)
            indices = np.random.choice(
                valid_indices, min(batch_size, len(valid_indices)),
                p=probs if self.use_priority else None)
        else:
            # 全部范围，可按需排除已遗忘地图
            valid_indices = list(range(len(self.buffer)))
            if exclude_forgotten and forgotten_maps is not None:
                valid_indices = [i for i in valid_indices
                                 if self.map_ids[i] not in forgotten_maps]
            if not valid_indices:
                return None, None, None, None, None, None, None
            probs = self._compute_probs(priorities, valid_indices)
            indices = np.random.choice(
                valid_indices, batch_size,
                p=probs if self.use_priority else None)

        # 有效经验不足一批时，从已选索引中重复采样补齐
        if len(indices) < batch_size:
            remaining = batch_size - len(indices)
            fill_p = probs if self.use_priority and len(probs) > 0 else None
            additional = np.random.choice(indices, remaining, p=fill_p)
            indices = np.concatenate([indices, additional])

        # 计算重要性采样权重并对齐索引长度
        samples = [self.buffer[i] for i in indices]
        if self.use_priority:
            weights = (len(self.buffer) * probs) ** (-beta)
            weights /= weights.max()
        else:
            weights = np.ones(len(valid_indices))

        if len(weights) < len(indices):
            weights = np.tile(weights,
                              (len(indices) // len(weights) + 1))[:len(indices)]
        elif len(weights) > len(indices):
            weights = weights[:len(indices)]

        # 拆包并堆叠为数组
        state, action, reward, next_state, done = zip(*samples)
        state = [np.squeeze(s) for s in state]
        next_state = [np.squeeze(ns) for ns in next_state]
        # 校验同批状态形状一致
        first_shape = state[0].shape
        for s in state:
            assert s.shape == first_shape, \
                f"采样状态形状不匹配: {s.shape} != {first_shape}"
        for ns in next_state:
            assert ns.shape == first_shape, \
                f"采样下一状态形状不匹配: {ns.shape} != {first_shape}"
        state = np.stack(state)
        next_state = np.stack(next_state)
        return state, action, reward, next_state, done, indices, weights

    def _compute_probs(self, priorities, valid_indices):
        """根据有效索引计算采样概率（优先级或均匀）。"""
        if self.use_priority:
            sub = priorities[valid_indices]
            return sub / sub.sum()
        # 均匀概率
        return np.ones(len(valid_indices)) / len(valid_indices)

    def update_priorities(self, indices, td_errors) -> None:
        """根据新的 TD 误差更新对应经验的优先级。"""
        for i, idx in enumerate(indices):
            self.priorities[idx] = (abs(td_errors[i]) + 1e-6) ** self.alpha

    # ------------------------------------------------------------------
    # 三种地图级遗忘操作
    # ------------------------------------------------------------------
    def partial_forget_map(self, map_id: int,
                           importance_factor: float = 0.1) -> int:
        """部分遗忘：下调指定地图经验的重要性权重，不删除数据。"""
        if map_id not in self.map_experiences:
            return 0
        affected = 0
        for i, mid in enumerate(self.map_ids):
            if mid == map_id:
                self.importance_weights[i] *= importance_factor
                affected += 1
        return affected

    def gradual_forget_map(self, map_id: int,
                           forget_ratio: float = 0.5) -> int:
        """渐进遗忘：删除指定地图中一定比例的低优先级经验。"""
        if map_id not in self.map_experiences:
            return 0
        map_indices = [i for i, mid in enumerate(self.map_ids)
                       if mid == map_id]
        num_to_remove = int(len(map_indices) * forget_ratio)
        if num_to_remove == 0:
            return 0
        # 优先级从低到高排序，删除最靠前的若干条
        ordered = sorted(map_indices, key=lambda x: self.priorities[x])
        remove_set = set(ordered[:num_to_remove])
        self._rebuild(keep_condition=lambda i, mid:
                      mid != map_id or i not in remove_set)
        return num_to_remove

    def complete_forget_map(self, map_id: int) -> int:
        """完全遗忘：删除指定地图的全部经验。"""
        if map_id not in self.map_experiences:
            return 0
        forgotten_count = self.map_experiences[map_id]
        self._rebuild(keep_condition=lambda i, mid: mid != map_id)
        return forgotten_count

    def _rebuild(self, keep_condition) -> None:
        """
        按保留条件重建全部内部队列，
        统一供渐进遗忘与完全遗忘调用，避免重复代码。
        """
        new_buffer, new_map_ids, new_priorities = [], [], []
        new_importance, new_timestamps = [], []
        new_map_experiences = defaultdict(int)

        for i, (exp, mid, prio, imp, ts) in enumerate(zip(
                self.buffer, self.map_ids, self.priorities,
                self.importance_weights, self.timestamps)):
            if keep_condition(i, mid):
                new_buffer.append(exp)
                new_map_ids.append(mid)
                new_priorities.append(prio)
                new_importance.append(imp)
                new_timestamps.append(ts)
                new_map_experiences[mid] += 1

        self.buffer = deque(new_buffer, maxlen=self.capacity)
        self.map_ids = deque(new_map_ids, maxlen=self.capacity)
        self.priorities = deque(new_priorities, maxlen=self.capacity)
        self.importance_weights = deque(new_importance, maxlen=self.capacity)
        self.timestamps = deque(new_timestamps, maxlen=self.capacity)
        self.map_experiences = new_map_experiences

    def __len__(self) -> int:
        return len(self.buffer)
