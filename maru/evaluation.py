# -*- coding: utf-8 -*-
"""
评估模块
========
提供三类评估能力：
1. 恢复效果评估（遗忘后再训练的性能恢复情况）；
2. 综合性能评估（全部地图与遗忘地图的奖励、成功率）；
3. 遗忘完整度评估（训练策略与随机策略在遗忘地图上的奖励之比）。
"""
import random
import numpy as np
import torch


def evaluate_recovery(agents, env, map_ids,
                      episodes_per_map: int = 5,
                      max_steps: int = 500) -> dict:
    """评估智能体在指定地图上的恢复效果。"""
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

            while not done and steps < max_steps:
                actions = [agent.get_action(observations[i], epsilon=0.05)[0]
                           for i, agent in enumerate(agents)]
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

    for agent in agents:
        agent.model.train()

    return {
        "avg_rewards": {i: np.mean(r) for i, r in all_rewards.items()},
        "avg_success_rate": np.mean(success_rates),
    }


def evaluate_agents(env, agents, total_maps: int = 20,
                    eval_episodes: int = 5, max_steps: int = 1000,
                    forget_maps=None, epsilon: float = 0.05,
                    return_details: bool = False):
    """
    评估全部地图上的平均奖励、总体成功率，并分别统计
    遗忘地图与保留地图（非遗忘）的奖励、成功率。

    默认返回三元组 (avg_rewards, overall_success, forget_success_rate)，
    与历史调用方式兼容；当 return_details=True 时返回包含分组细节的字典，
    供终值落盘与知识保持率使用。
    """
    print("\n开始多智能体性能评估...")
    n_agents = len(agents)
    total_rewards = {i: 0 for i in range(n_agents)}
    success_count = 0
    total_episodes = 0

    # 遗忘地图专项统计
    forget_rewards = {i: 0 for i in range(n_agents)}
    forget_success = 0
    forget_total = 0

    # 保留地图（非遗忘）专项统计，用于知识保持率
    retained_rewards = {i: 0 for i in range(n_agents)}
    retained_success = 0
    retained_total = 0

    for map_id in range(total_maps):
        is_forget = (forget_maps is not None
                     and (map_id + 1) in forget_maps)
        for _ in range(eval_episodes):
            observations = env.reset(map_index=map_id)
            done = False
            ep_rewards = {i: 0 for i in range(n_agents)}
            steps = 0

            while not done and steps < max_steps:
                with torch.no_grad():
                    actions = [agent.get_action(
                        observations[i], epsilon=epsilon)[0]
                        for i, agent in enumerate(agents)]
                next_observations, rewards, done, _ = env.step(actions)
                for i in range(n_agents):
                    ep_rewards[i] += rewards[i]
                observations = next_observations
                steps += 1

            reached = done and steps < max_steps
            for i in range(n_agents):
                total_rewards[i] += ep_rewards[i]
                # 按地图类型分别累计奖励
                if is_forget:
                    forget_rewards[i] += ep_rewards[i]
                else:
                    retained_rewards[i] += ep_rewards[i]
            total_episodes += 1

            if reached:
                success_count += 1
            # 分组成功率
            if is_forget:
                forget_total += 1
                if reached:
                    forget_success += 1
            else:
                retained_total += 1
                if reached:
                    retained_success += 1

    # 保护：没有可评估的地图或回合时直接返回零值，避免除零
    if total_episodes == 0:
        empty_rewards = {i: 0.0 for i in range(n_agents)}
        if not return_details:
            return empty_rewards, 0.0, 0.0
        return {
            "avg_rewards": empty_rewards,
            "overall_success_rate": 0.0,
            "forget": {"avg_rewards": empty_rewards, "success_rate": 0.0,
                       "episodes": 0},
            "retained": {"avg_rewards": empty_rewards, "success_rate": 0.0,
                         "episodes": 0},
        }

    avg_rewards = {i: total_rewards[i] / total_episodes
                   for i in range(n_agents)}
    overall_success = success_count / total_episodes * 100

    forget_success_rate = 0.0
    forget_avg_rewards = {i: 0.0 for i in range(n_agents)}
    if forget_total > 0:
        forget_success_rate = forget_success / forget_total * 100
        forget_avg_rewards = {i: forget_rewards[i] / forget_total
                              for i in range(n_agents)}

    retained_success_rate = 0.0
    retained_avg_rewards = {i: 0.0 for i in range(n_agents)}
    if retained_total > 0:
        retained_success_rate = retained_success / retained_total * 100
        retained_avg_rewards = {i: retained_rewards[i] / retained_total
                                for i in range(n_agents)}

    if not return_details:
        return avg_rewards, overall_success, forget_success_rate

    # 完整分组细节：保留地图指标即知识保持的绝对水平
    return {
        "avg_rewards": avg_rewards,
        "overall_success_rate": overall_success,
        "forget_success_rate": forget_success_rate,
        "forget": {
            "avg_rewards": forget_avg_rewards,
            "success_rate": forget_success_rate,
            "episodes": forget_total,
        },
        "retained": {
            "avg_rewards": retained_avg_rewards,
            "success_rate": retained_success_rate,
            "episodes": retained_total,
        },
    }


def evaluate_forgetting_completeness(agents, env, forgotten_maps,
                                     episodes: int = 20,
                                     max_steps: int = 500) -> dict:
    """
    以训练策略（确定性）与随机策略在遗忘地图上的奖励之比衡量遗忘完整度，
    两者奖励越接近，说明训练策略越接近随机、遗忘越彻底，取值裁剪到 [0,1]。
    """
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
            trained_ep_reward = {i: 0 for i in range(n_agents)}
            random_ep_reward = {i: 0 for i in range(n_agents)}

            while not done and steps < max_steps:
                trained_actions = []
                random_actions = []
                for i, agent in enumerate(agents):
                    # 确定性策略（epsilon=0）
                    trained_actions.append(
                        agent.get_action(observations[i], epsilon=0.0)[0])
                    random_actions.append(
                        random.randrange(agent.action_dim))

                # 先执行训练动作推进环境
                next_observations, rewards, done, _ = env.step(trained_actions)
                # 再在推进后的状态执行随机动作（沿用原实验的对照方式）
                _, random_r, _, _ = env.step(random_actions)

                for i in range(n_agents):
                    trained_ep_reward[i] += rewards[i]
                    random_ep_reward[i] += random_r[i]
                observations = next_observations
                steps += 1

            trained_rewards.append(trained_ep_reward)
            random_rewards.append(random_ep_reward)

        # 逐智能体计算奖励比并转换为完整度
        map_completeness = {}
        for i in range(n_agents):
            t_avg = np.mean([r[i] for r in trained_rewards])
            r_avg = np.mean([r[i] for r in random_rewards])
            ratio = r_avg / t_avg if abs(t_avg) > 1e-6 else 1.0
            value = max(0, min(1, 1 - abs(ratio - 1)))
            map_completeness[i] = value
        completeness[map_id] = map_completeness

    return completeness
