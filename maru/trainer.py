# -*- coding: utf-8 -*-
"""
训练器模块
==========
封装 MARU 的完整训练—遗忘—恢复闭环：
组装环境与地图、构建通信拓扑与智能体、随机或固定选取遗忘地图，
按四种遗忘模式执行遗忘，并在非遗忘地图上完成分阶段恢复，
最后保存模型权重与全部统计数据，同时监控峰值显存/内存。
"""
import os
import time
import random
import numpy as np
import torch

from .config import MARUConfig
from .environment import MultiAgentEnvironment
from .map_generator import MapGenerator
from .topology import CommunicationTopology
from .replay_buffer import ImprovedReplayBuffer
from .agent import EnhancedDQNAgent
from .forgetting import MultiAgentForgetting
from .cooperation import (multi_agent_share_experiences,
                          multi_agent_sync_params)
from .evaluation import (evaluate_recovery,
                         evaluate_forgetting_completeness)
from .utils import (ensure_dirs, save_pickle, ResourceMonitor)


class MARUTrainer:
    """多智能体强化遗忘训练器。"""

    def __init__(self, config: MARUConfig, use_fixed_forget: bool = False,
                 result_dir: str = None):
        self.cfg = config
        # 消融实验使用固定遗忘地图，主实验随机选取
        self.use_fixed_forget = use_fixed_forget
        # 结果输出目录
        self.result_dir = result_dir
        # 资源监控器
        self.monitor = ResourceMonitor()

        # 运行期占位
        self.env = None
        self.map_gen = None
        self.topology = None
        self.agents = []
        self.total_maps = 0
        self.forget_map_ids = []      # 1-based 遗忘地图 ID
        self.agent_stats = {}
        self.team_stats = {}

    # ------------------------------------------------------------------
    # 环境与地图
    # ------------------------------------------------------------------
    def _build_environment(self) -> None:
        """初始化环境并按配置加载或动态生成地图。"""
        cfg = self.cfg
        self.env = MultiAgentEnvironment(
            size=cfg.grid_size, n_ob=cfg.n_obstacles,
            n_agents=cfg.n_agents)
        self.map_gen = MapGenerator(
            size=cfg.grid_size, n_obstacles=cfg.n_obstacles)

        map_path = cfg.map_json
        if cfg.load_existing_maps and os.path.exists(map_path):
            # 加载本地地图，并用实际数量覆盖配置
            self.env.load_maps(map_path)
            self.total_maps = len(self.env.maps)
            print(f"加载地图 {map_path}，共 {self.total_maps} 张")
        else:
            # 文件缺失或关闭加载时动态生成；
            # 地图写入结果目录下的独立子目录，避免覆盖 map_data 中的原始数据集
            gen_dir = os.path.join(self.result_dir, "generated_maps")
            generated = self.map_gen.generate_maps(
                cfg.total_maps, strategy=cfg.map_strategy,
                base_dir=gen_dir)
            for m in generated:
                self.env.maps.append(m)
            self.total_maps = len(self.env.maps)
            print(f"动态生成地图，共 {self.total_maps} 张")

    # ------------------------------------------------------------------
    # 拓扑与智能体
    # ------------------------------------------------------------------
    def _build_agents(self) -> None:
        """构建通信拓扑、智能体，并分配遗忘策略与教师模型。"""
        cfg = self.cfg
        self.topology = CommunicationTopology.get_topology(
            cfg.n_agents, cfg.topology_type)

        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n

        self.agents = []
        for i in range(cfg.n_agents):
            # 缓冲区优先级开关由缓冲区优化模块控制
            buffer = ImprovedReplayBuffer(
                cfg.buffer_capacity,
                use_priority=cfg.enable_buffer_optimization)
            agent = EnhancedDQNAgent(
                state_dim, action_dim, buffer, agent_id=i, config=cfg)
            # 源智能体使用本次运行指定的源遗忘策略；
            # 其余智能体按策略表循环分配（级联中邻居实际走轻度波及，
            # 这里保留各自策略以便 subset/consensus 等模式使用）
            source_id = (cfg.agent_to_forget_ids[0]
                         if cfg.agent_to_forget_ids else -1)
            if i == source_id:
                agent.forget_strategy = cfg.source_forget_strategy
            else:
                agent.forget_strategy = cfg.agent_strategies[
                    i % len(cfg.agent_strategies)]
            self.agents.append(agent)

        # 教师取每个智能体的第一个邻居；无邻居则取下一个智能体
        for i, agent in enumerate(self.agents):
            neighbors = self.topology[i]
            teacher_idx = (neighbors[0] if neighbors
                           else (i + 1) % cfg.n_agents)
            agent.set_teacher_model(self.agents[teacher_idx].model)

        # 打印各智能体实际使用的遗忘策略，便于确认源方法与波及关系
        strategy_desc = ", ".join(
            f"Agent {i}:{a.forget_strategy}" for i, a in enumerate(self.agents))
        print(f"遗忘策略分配（{cfg.forget_mode}）：{strategy_desc}")

    def _select_forget_maps(self) -> None:
        """选择遗忘地图：固定列表（消融）或随机选取（主实验）。"""
        cfg = self.cfg
        if self.use_fixed_forget:
            self.forget_map_ids = sorted(cfg.fixed_forget_map_ids)
            print(f"本次固定遗忘 {len(self.forget_map_ids)} 张地图："
                  f"{self.forget_map_ids}")
            return

        # 从 1..total_maps-1 中随机抽取（跳过首图与末图）
        num = random.randint(cfg.forget_min, cfg.forget_max)
        candidates = list(range(1, self.total_maps))
        self.forget_map_ids = sorted(
            random.sample(candidates, min(num, len(candidates))))
        print(f"随机遗忘 {len(self.forget_map_ids)} 张地图："
              f"{self.forget_map_ids}")

    # ------------------------------------------------------------------
    # 统计容器初始化
    # ------------------------------------------------------------------
    def _init_stats(self) -> None:
        n = self.cfg.n_agents
        self.agent_stats = {
            i: {"episode_rewards": [], "episode_steps": [],
                "losses": [], "unlearn_losses": []}
            for i in range(n)}
        self.team_stats = {
            "team_rewards": [], "success_rate": [],
            "recovery_metrics": [], "forgetting_completeness": [],
            "knowledge_retention": []}

    # ------------------------------------------------------------------
    # 主训练循环
    # ------------------------------------------------------------------
    def train(self):
        """运行完整的训练—遗忘—恢复流程，返回统计与遗忘地图。"""
        cfg = self.cfg
        self._build_environment()
        self._build_agents()
        self._select_forget_maps()
        self._init_stats()
        # 记录训练起始时间，用于进度打印时估算剩余时间
        self.train_start_time = time.time()

        # 遗忘地图数量与恢复预算
        n_forget = len(self.forget_map_ids)
        recovery_budget = cfg.recovery_episodes_base * n_forget

        # 探索率指数衰减
        epsilon = cfg.epsilon_start
        epsilon_decay = np.log(0.01) / cfg.epsilon_num_episodes
        total_episode = 0
        global_step = 0
        forgotten_count = 0

        # 保存遗忘前参数，供恢复对齐
        for agent in self.agents:
            agent.save_pretrained_params()

        # 逐地图序贯训练
        for map_id in range(self.total_maps):
            for agent in self.agents:
                agent.current_map_id = map_id
            print(f"\n===== 地图 {map_id + 1}/{self.total_maps} 开始训练 =====")
            map_success = 0

            for episode in range(cfg.max_episodes_per_map):
                obs = self.env.reset(map_index=map_id)
                done = False
                ep_rewards = {i: 0 for i in range(cfg.n_agents)}
                ep_losses = {i: 0.0 for i in range(cfg.n_agents)}
                steps = 0

                while not done and steps < cfg.max_steps_per_episode:
                    global_step += 1
                    actions = [agent.get_action(obs[i], epsilon)[0]
                               for i, agent in enumerate(self.agents)]
                    next_obs, rewards, done, _ = self.env.step(actions)

                    # 写入经验
                    for i, agent in enumerate(self.agents):
                        priority = abs(rewards[i]) + (
                            10.0 if done else 1.0)
                        agent.replay_buffer.push(
                            obs[i], actions[i], rewards[i],
                            next_obs[i], done, map_id, priority,
                            timestamp=global_step)

                    # 网络更新：仅在更新间隔命中时执行，大幅减少 CPU-GPU 同步次数
                    if global_step % cfg.update_interval == 0:
                        # 仅取第一个邻居参与协同
                        for i, agent in enumerate(self.agents):
                            neighbor_ids = self.topology.get(i, [])
                            neighbor_agents = (
                                [self.agents[n] for n in neighbor_ids[:1]]
                                if neighbor_ids else None)
                            loss = agent.update(
                                cfg.batch_size,
                                neighbor_agents=neighbor_agents)
                            if loss > 0:
                                ep_losses[i] += loss

                    for i in range(cfg.n_agents):
                        ep_rewards[i] += rewards[i]
                    obs = next_obs
                    steps += 1

                    # 周期性经验共享
                    if steps % cfg.share_interval_steps == 0:
                        multi_agent_share_experiences(
                            self.agents, self.topology,
                            share_ratio=cfg.share_ratio,
                            enabled=cfg.enable_experience_sharing)

                # 周期性参数软同步
                if episode % cfg.sync_interval_episodes == 0:
                    multi_agent_sync_params(
                        self.agents, self.topology,
                        sync_ratio=cfg.sync_ratio,
                        critical_factor=cfg.critical_layer_sync_factor,
                        enabled=cfg.enable_parameter_sync)

                total_episode += 1
                epsilon = max(
                    cfg.epsilon_min, np.exp(epsilon_decay * total_episode))

                # 记录统计
                team_reward = sum(ep_rewards.values())
                for i in range(cfg.n_agents):
                    self.agent_stats[i]["episode_rewards"].append(
                        ep_rewards[i])
                    self.agent_stats[i]["episode_steps"].append(steps)
                    self.agent_stats[i]["losses"].append(
                        ep_losses[i] / (steps + 1e-6))
                self.team_stats["team_rewards"].append(team_reward)

                if done and steps < cfg.max_steps_per_episode - 1:
                    map_success += 1
                self.team_stats["success_rate"].append(
                    map_success / (episode + 1))

                # 周期性进度打印（含已耗时与预估剩余时间）
                is_last = episode == cfg.max_episodes_per_map - 1
                if ((episode + 1) % cfg.progress_print_episodes == 0
                        or is_last):
                    self._print_progress(
                        map_id, episode + 1, total_episode,
                        team_reward, steps, map_success)

            # 当前地图需要遗忘时执行遗忘与恢复
            if (map_id + 1 in self.forget_map_ids
                    and forgotten_count < n_forget):
                self._run_forgetting(map_id)
                self._run_recovery(
                    map_id, recovery_budget, forgotten_count,
                    epsilon, global_step)
                forgotten_count += 1

                # 恢复后在非遗忘地图上抽样评估
                self._post_recovery_evaluate(map_id, forgotten_count)

            # 每张地图结束后保存中间检查点（覆盖式，不堆积），便于观察与中断恢复
            if cfg.save_interim_checkpoint:
                self._save_interim()

            # 采样资源占用
            self.monitor.sample()

        self._save_outputs()
        return self.agent_stats, self.team_stats, self.forget_map_ids

    # ------------------------------------------------------------------
    # 进度打印与中间检查点
    # ------------------------------------------------------------------
    @staticmethod
    def _fmt_duration(seconds: float) -> str:
        """把秒数格式化为“Xh Ym”或“Ym”的可读字符串。"""
        seconds = int(max(0, seconds))
        hours, minutes = divmod(seconds // 60, 60)
        return f"{hours}h {minutes}m" if hours else f"{minutes}m"

    def _print_progress(self, map_id, episode_in_map, total_episode,
                        team_reward, steps, map_success) -> None:
        """打印当前总进度、本回合指标、已耗时与预估剩余时间。"""
        cfg = self.cfg
        total_planned = self.total_maps * cfg.max_episodes_per_map
        elapsed = time.time() - self.train_start_time
        # 以已完成回合的平均耗时估算剩余时间
        avg_per_episode = elapsed / max(1, total_episode)
        remain = avg_per_episode * max(0, total_planned - total_episode)
        print(
            f"  [地图 {map_id + 1} 回合 {episode_in_map}/"
            f"{cfg.max_episodes_per_map}] "
            f"总进度 {total_episode}/{total_planned} "
            f"({total_episode / total_planned * 100:.1f}%) | "
            f"本回合团队奖励 {team_reward:.1f}、步数 {steps}、"
            f"本地成功率 {map_success / episode_in_map * 100:.1f}% | "
            f"已耗时 {self._fmt_duration(elapsed)}，"
            f"预估剩余 {self._fmt_duration(remain)}")

    def _save_interim(self) -> None:
        """保存覆盖式中间检查点到 checkpoint 子目录，便于观察进度与中断恢复。"""
        ckpt_dir = os.path.join(self.result_dir, "checkpoint")
        ensure_dirs(ckpt_dir)
        for i, agent in enumerate(self.agents):
            torch.save(
                agent.model.state_dict(),
                os.path.join(ckpt_dir, f"interim_agent_{i}.pth"))
        save_pickle(self.agent_stats,
                    os.path.join(ckpt_dir, "interim_agent_stats.pkl"))
        save_pickle(self.team_stats,
                    os.path.join(ckpt_dir, "interim_team_stats.pkl"))

    # ------------------------------------------------------------------
    # 遗忘执行
    # ------------------------------------------------------------------
    def _run_forgetting(self, map_id: int) -> None:
        """按配置的遗忘模式对目标地图执行遗忘。"""
        cfg = self.cfg
        print(f"\n对地图 {map_id + 1} 执行遗忘（{cfg.forget_mode}）")

        if cfg.forget_mode == "single":
            for aid in cfg.agent_to_forget_ids:
                _, unlearn_loss = self.agents[aid].forget_map(map_id)
                self.agent_stats[aid]["unlearn_losses"].append(unlearn_loss)

        elif cfg.forget_mode == "cascading":
            source = cfg.agent_to_forget_ids[0]
            source_result, cascaded = MultiAgentForgetting.cascading_forget(
                self.agents, self.topology, source, map_id,
                cascade_ratio=cfg.cascade_ratio)
            self.agent_stats[source]["unlearn_losses"].append(
                source_result[1])

        elif cfg.forget_mode == "consensus":
            success, results = MultiAgentForgetting.consensus_forget(
                self.agents, map_id, threshold=0.5)
            if success:
                for aid, res in results.items():
                    self.agent_stats[aid]["unlearn_losses"].append(
                        res["unlearn_loss"])

        elif cfg.forget_mode == "subset":
            subset = cfg.agent_to_forget_ids[
                :max(1, cfg.n_agents // 2)]
            results = MultiAgentForgetting.subset_forget(
                self.agents, subset, map_id)
            for aid, res in results.items():
                self.agent_stats[aid]["unlearn_losses"].append(
                    res["unlearn_loss"])

    # ------------------------------------------------------------------
    # 恢复阶段
    # ------------------------------------------------------------------
    def _run_recovery(self, map_id, budget, forgotten_count,
                      epsilon, global_step) -> None:
        """在非遗忘地图上执行分阶段恢复训练。"""
        cfg = self.cfg

        # 让参与遗忘的智能体进入恢复状态
        recovering = [a for a in self.agents
                      if a.agent_id in cfg.agent_to_forget_ids
                      and map_id in a.forgotten_map_ids]
        for agent in recovering:
            if not agent.is_recovering:
                agent.start_recovery_phase(budget)

        recovery_episode = 0
        while (any(a.is_recovering for a in self.agents)
               and recovery_episode < budget):
            # 从尚未遗忘的地图中随机选图恢复
            valid_maps = [m for m in range(self.total_maps)
                          if (m + 1) not in
                          self.forget_map_ids[:forgotten_count + 1]]
            rec_map = (random.choice(valid_maps) if valid_maps
                       else random.randrange(self.total_maps))

            obs = self.env.reset(map_index=rec_map)
            done = False
            ep_rewards = {i: 0 for i in range(cfg.n_agents)}
            ep_losses = {i: 0.0 for i in range(cfg.n_agents)}
            steps = 0

            while not done and steps < cfg.max_steps_per_episode:
                global_step += 1
                # 恢复时降低探索率以促进利用
                rec_epsilon = max(0.05, epsilon * 0.5)
                actions = [agent.get_action(obs[i], rec_epsilon)[0]
                           for i, agent in enumerate(self.agents)]
                next_obs, rewards, done, _ = self.env.step(actions)

                for i, agent in enumerate(self.agents):
                    priority = abs(rewards[i]) + (
                        10.0 if done else 1.0)
                    agent.replay_buffer.push(
                        obs[i], actions[i], rewards[i],
                        next_obs[i], done, rec_map, priority,
                        timestamp=global_step)
                    neighbor_ids = self.topology.get(i, [])
                    neighbor_agents = (
                        [self.agents[n] for n in neighbor_ids[:1]]
                        if neighbor_ids else None)
                    loss = agent.update(
                        cfg.batch_size, neighbor_agents=neighbor_agents)
                    if loss > 0:
                        ep_losses[i] += loss

                for i in range(cfg.n_agents):
                    ep_rewards[i] += rewards[i]
                obs = next_obs
                steps += 1

            for i in range(cfg.n_agents):
                self.agent_stats[i]["episode_rewards"].append(
                    ep_rewards[i])
                self.agent_stats[i]["episode_steps"].append(steps)
                self.agent_stats[i]["losses"].append(
                    ep_losses[i] / (steps + 1e-6))
            self.team_stats["team_rewards"].append(
                sum(ep_rewards.values()))
            recovery_episode += 1

        # 兜底：未自动结束的强制结束
        for agent in self.agents:
            if agent.is_recovering:
                agent.end_recovery_phase()

        # 记录当前地图的遗忘完整度
        completeness = evaluate_forgetting_completeness(
            self.agents, self.env, [map_id],
            episodes=cfg.completeness_episodes,
            max_steps=cfg.max_steps_per_episode)
        self.team_stats["forgetting_completeness"].append(completeness)

    # ------------------------------------------------------------------
    # 恢复后评估与结果保存
    # ------------------------------------------------------------------
    def _post_recovery_evaluate(self, map_id, forgotten_count) -> None:
        """在部分非遗忘地图上评估恢复效果。"""
        valid_maps = [m for m in range(self.total_maps)
                      if (m + 1) not in
                      self.forget_map_ids[:forgotten_count]]
        if valid_maps:
            result = evaluate_recovery(
                self.agents, self.env, valid_maps[:5],
                episodes_per_map=5,
                max_steps=self.cfg.max_steps_per_episode)
            self.team_stats["recovery_metrics"].append(result)

    def _save_outputs(self) -> None:
        """保存模型权重、统计数据与资源峰值，全部统一到实验目录。"""
        ensure_dirs(self.result_dir)

        # 模型权重与统计、图片放在同一个实验目录，便于整组归档
        for i, agent in enumerate(self.agents):
            torch.save(
                agent.model.state_dict(),
                os.path.join(self.result_dir,
                             f"agent_{i}_final_N.pth"))

        save_pickle(self.agent_stats,
                    os.path.join(self.result_dir, "agent_stats_N.pkl"))
        save_pickle(self.team_stats,
                    os.path.join(self.result_dir, "team_stats_N.pkl"))
        # 额外保存资源峰值，便于论文中的内存对比
        save_pickle(
            {"peak_gpu_mb": self.monitor.peak_gpu_mb,
             "peak_ram_mb": self.monitor.peak_ram_mb},
            os.path.join(self.result_dir, "resource_usage.pkl"))
        print(f"结果已保存至 {self.result_dir}")
