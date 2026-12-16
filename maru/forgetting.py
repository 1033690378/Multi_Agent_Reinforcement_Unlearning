# -*- coding: utf-8 -*-
"""
多智能体遗忘模式模块
====================
实现四种遗忘组织方式：
单智能体、子集、级联、共识。
它们决定"由哪些智能体、以何种协作方式"完成对目标地图的遗忘。
"""


class MultiAgentForgetting:
    """多智能体遗忘策略集合（全部为静态方法）。"""

    @staticmethod
    def single_agent_forget(agents, agent_id: int, map_id: int):
        """单智能体模式：仅指定智能体遗忘目标地图。"""
        return agents[agent_id].forget_map(map_id)

    @staticmethod
    def subset_forget(agents, agent_ids, map_id: int) -> dict:
        """子集模式：指定的一组智能体同时遗忘目标地图。"""
        results = {}
        for aid in agent_ids:
            forgotten, loss = agents[aid].forget_map(map_id)
            results[aid] = {"forgotten_count": forgotten,
                            "unlearn_loss": loss}
        return results

    @staticmethod
    def cascading_forget(agents, topology, source_agent_id: int,
                         map_id: int, cascade_ratio: float = 0.3):
        """
        级联模式：源智能体完整遗忘，
        其拓扑邻居以部分遗忘方式降权，形成遗忘的扩散。
        """
        source_result = agents[source_agent_id].forget_map(map_id)
        cascaded = {}
        for neighbor_id in topology.get(source_agent_id, []):
            count = agents[neighbor_id].replay_buffer.partial_forget_map(
                map_id, cascade_ratio)
            cascaded[neighbor_id] = count
        return source_result, cascaded

    @staticmethod
    def consensus_forget(agents, map_id: int, threshold: float = 0.5):
        """
        共识模式：各智能体按概率投票，
        赞成比例达到阈值后全体共同遗忘，否则不执行。
        """
        import random
        votes = sum(
            1 for a in agents
            if map_id not in a.forgotten_map_ids and random.random() < 0.6)

        if votes / len(agents) < threshold:
            return False, {}

        results = {}
        for aid, agent in enumerate(agents):
            if map_id not in agent.forgotten_map_ids:
                forgotten, loss = agent.forget_map(map_id)
                results[aid] = {"forgotten_count": forgotten,
                                "unlearn_loss": loss}
        return True, results
