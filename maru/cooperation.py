# -*- coding: utf-8 -*-
"""
多智能体协同模块
================
实现两类协同通道：
1. 经验共享：沿拓扑邻居传递部分有效经验（排除已遗忘地图）；
2. 参数软同步：以 Polyak 平均方式融合邻居网络参数，关键层融合更保守。
两者均带 enabled 开关，供消融实验关闭。
"""
import random
import numpy as np


def multi_agent_share_experiences(agents, topology,
                                  share_ratio: float = 0.2,
                                  enabled: bool = True) -> None:
    """沿通信拓扑在邻居间共享一定比例的有效经验。"""
    # 消融开关：关闭经验共享时直接返回
    if not enabled:
        return

    for agent_id, neighbors in topology.items():
        agent = agents[agent_id]
        for neighbor_id in neighbors:
            neighbor = agents[neighbor_id]
            if len(agent.replay_buffer) == 0 or len(neighbor.replay_buffer) == 0:
                continue

            # 仅共享未被该智能体遗忘的地图经验
            valid = [exp for exp, mid in zip(
                agent.replay_buffer.buffer, agent.replay_buffer.map_ids)
                if mid not in agent.forgotten_map_ids]
            if not valid:
                continue

            n_samples = min(int(len(valid) * share_ratio), len(valid))
            if n_samples <= 0:
                continue
            samples = random.sample(valid, n_samples)

            # 生成不冲突的新时间戳
            ts = (max(list(neighbor.replay_buffer.timestamps) + [0]) + 1
                  if neighbor.replay_buffer.timestamps else 1)

            for state, action, reward, next_state, done in samples:
                state = np.squeeze(state) if state.ndim > 1 else state
                next_state = (np.squeeze(next_state)
                              if next_state.ndim > 1 else next_state)
                neighbor.replay_buffer.push(
                    state, action, reward, next_state, done,
                    neighbor.current_map_id, timestamp=ts)


def multi_agent_sync_params(agents, topology,
                            sync_ratio: float = 0.05,
                            critical_factor: float = 0.3,
                            enabled: bool = True) -> None:
    """沿拓扑对邻居网络参数做加权软同步，关键层同步比例更低。"""
    if not enabled:
        return

    new_params = {}
    for agent_id, neighbors in topology.items():
        agent = agents[agent_id]
        params = {k: v.clone()
                  for k, v in agent.model.state_dict().items()}

        for neighbor_id in neighbors:
            neighbor_params = agents[neighbor_id].model.state_dict()
            for name in params:
                # 输出关键层降低融合比例，避免被邻居过度扰动
                ratio = (sync_ratio * critical_factor
                         if "lin3" in name else sync_ratio)
                params[name] = ((1 - ratio) * params[name]
                                + ratio * neighbor_params[name])
        new_params[agent_id] = params

    # 全部计算完成后统一加载，避免顺序影响
    for agent_id, params in new_params.items():
        agents[agent_id].model.load_state_dict(params)
