# -*- coding: utf-8 -*-
"""
通信拓扑模块
============
定义四种智能体通信结构：全连接、环形、星形、二维网格。
拓扑以邻接表（字典）表示：键为智能体索引，值为其可通信邻居索引列表。
"""
import numpy as np


class CommunicationTopology:
    """通信拓扑构造器，统一以邻接表描述智能体间的连接关系。"""

    @staticmethod
    def fully_connected(n_agents: int) -> dict:
        """全连接拓扑：每个智能体与其余所有智能体直接相连。"""
        return {i: list(set(range(n_agents)) - {i})
                for i in range(n_agents)}

    @staticmethod
    def ring(n_agents: int) -> dict:
        """环形拓扑：每个智能体仅与左右两个邻居相连。"""
        # 智能体数不超过 2 时退化为全连接
        if n_agents <= 2:
            return CommunicationTopology.fully_connected(n_agents)
        return {i: [(i - 1) % n_agents, (i + 1) % n_agents]
                for i in range(n_agents)}

    @staticmethod
    def star(n_agents: int, center: int = 0) -> dict:
        """星形拓扑：中心节点连接所有节点，其余节点只与中心相连。"""
        topology = {center: list(set(range(n_agents)) - {center})}
        for i in range(n_agents):
            if i != center:
                topology[i] = [center]
        return topology

    @staticmethod
    def grid_2d(rows: int, cols: int) -> dict:
        """二维网格拓扑：节点按行列排布，仅与上下左右邻居相连。"""
        n_agents = rows * cols
        topology = {i: [] for i in range(n_agents)}
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                # 右侧邻居
                if c + 1 < cols:
                    topology[idx].append(idx + 1)
                    topology[idx + 1].append(idx)
                # 下方邻居
                if r + 1 < rows:
                    topology[idx].append(idx + cols)
                    topology[idx + cols].append(idx)
        return topology

    @staticmethod
    def get_topology(n_agents: int, topology_type: str = "ring",
                     **kwargs) -> dict:
        """根据类型名称统一获取对应拓扑，未知类型默认环形。"""
        if topology_type == "fully_connected":
            return CommunicationTopology.fully_connected(n_agents)
        if topology_type == "ring":
            return CommunicationTopology.ring(n_agents)
        if topology_type == "star":
            return CommunicationTopology.star(
                n_agents, center=kwargs.get("center", 0))
        if topology_type == "grid":
            # 未指定行列时，按接近正方形的方式自动排布
            rows = kwargs.get("rows", int(np.ceil(np.sqrt(n_agents))))
            cols = kwargs.get("cols", int(np.ceil(n_agents / rows)))
            return CommunicationTopology.grid_2d(rows, cols)
        # 兜底：未知类型使用环形
        return CommunicationTopology.ring(n_agents)
