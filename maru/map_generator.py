# -*- coding: utf-8 -*-
"""
程序化地图生成模块
====================
实现六种地图生成策略（随机、迷宫、走廊、簇状、螺旋、混合），
并通过 BFS 可达性检查与 A* 路径清障保证起点到目标始终连通。
支持批量生成结构化 JSON（程序读取）与可视化 TXT（人工查看）。
"""
import os
import json
import heapq
import random
from collections import deque


class MapGenerator:
    """程序化网格地图生成器。"""

    def __init__(self, size: int = 10, n_obstacles: int = 10):
        # 网格边长
        self.size = size
        # 障碍物目标数量
        self.n_ob = n_obstacles

    # ------------------------------------------------------------------
    # 六种基础生成策略
    # ------------------------------------------------------------------
    def generate_random(self):
        """随机策略：在内部网格随机放置障碍物。"""
        obstacles = [(random.randint(1, self.size - 1),
                      random.randint(1, self.size - 1))
                     for _ in range(self.n_ob)]
        # 收集所有非障碍物位置作为候选目标
        target = self._pick_target(obstacles)
        # 保证起点到目标可达
        obstacles = self._ensure_connectivity(list(obstacles), target)
        return obstacles, target

    def generate_maze_like(self, density: float = 0.25):
        """迷宫策略：按密度随机填充内部格子。"""
        obstacles = set()
        for y in range(1, self.size - 1):
            for x in range(1, self.size - 1):
                if random.random() < density:
                    obstacles.add((x, y))
        target = self._pick_target(obstacles)
        return self._ensure_connectivity(list(obstacles), target), target

    def generate_corridor(self, num_corridors: int = 3, width: int = 1):
        """走廊策略：随机生成若干水平或垂直走廊墙体。"""
        obstacles = set()
        for _ in range(num_corridors):
            if random.random() < 0.5:
                # 水平走廊：固定一行，沿列延伸
                y = random.randint(2, self.size - 3)
                for x in range(1, self.size - 1):
                    for dy in range(-width, width + 1):
                        ny = y + dy
                        if 1 <= ny < self.size - 1:
                            obstacles.add((x, ny))
            else:
                # 垂直走廊：固定一列，沿行延伸
                x = random.randint(2, self.size - 3)
                for y in range(1, self.size - 1):
                    for dx in range(-width, width + 1):
                        nx = x + dx
                        if 1 <= nx < self.size - 1:
                            obstacles.add((nx, y))
        target = self._pick_target(obstacles)
        return self._ensure_connectivity(list(obstacles), target), target

    def generate_clusters(self, num_clusters: int = 4, cluster_size: int = 2):
        """簇状策略：以多个随机中心生成块状障碍簇。"""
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
        target = self._pick_target(obstacles)
        return self._ensure_connectivity(list(obstacles), target), target

    def generate_spiral(self):
        """螺旋策略：按螺旋轨迹逐步放置障碍物。"""
        obstacles = set()
        x, y = self.size // 2, self.size // 2
        dx, dy = 1, 0
        segment_length = 1
        segment_passed = 0
        turns = 0
        for _ in range(self.n_ob * 3):
            if 1 <= x < self.size - 1 and 1 <= y < self.size - 1:
                obstacles.add((x, y))
            x += dx
            y += dy
            segment_passed += 1
            # 走完当前段后顺时针转向
            if segment_passed >= segment_length:
                segment_passed = 0
                dx, dy = -dy, dx
                turns += 1
                # 每转两次，段长加一
                if turns % 2 == 0:
                    segment_length += 1
            if len(obstacles) >= self.n_ob:
                break
        target = self._pick_target(obstacles)
        return self._ensure_connectivity(list(obstacles), target), target

    def generate_mixed(self):
        """混合策略：随机选择上述五种策略之一。"""
        strategy = random.choice(
            ["random", "maze", "corridor", "cluster", "spiral"])
        dispatch = {
            "random": self.generate_random,
            "maze": self.generate_maze_like,
            "corridor": self.generate_corridor,
            "cluster": self.generate_clusters,
            "spiral": self.generate_spiral,
        }
        return dispatch[strategy]()

    # ------------------------------------------------------------------
    # 目标选取与连通性保证
    # ------------------------------------------------------------------
    def _pick_target(self, obstacles):
        """从所有非障碍物位置中随机选取一个目标点。"""
        obstacle_set = set(obstacles)
        valid_targets = [(x, y)
                         for x in range(self.size)
                         for y in range(self.size)
                         if (x, y) not in obstacle_set]
        return random.choice(valid_targets)

    def _ensure_connectivity(self, obstacles, target):
        """检查两个默认起点到目标的连通性，不通则清除路径障碍。"""
        # 两个默认出生点：底部分别位于 1/4 与 3/4 处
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
        """BFS 判断起点到目标是否四方向可达。"""
        visited = {start}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            if (x, y) == target:
                return True
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if (0 <= nx < self.size and 0 <= ny < self.size
                        and (nx, ny) not in visited
                        and (nx, ny) not in obstacles):
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return False

    def _find_path_astar(self, start, target, obstacles):
        """A* 寻找起点到目标的路径，障碍物给予更高代价。"""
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
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    continue
                tentative_g = g_score[current] + 1
                # 路径经过障碍物时附加代价，优先绕开
                if (nx, ny) in obstacles:
                    tentative_g += 10
                neighbor = (nx, ny)
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + abs(nx - target[0]) + abs(ny - target[1])
                    heapq.heappush(open_set, (f_score, neighbor))
        return None

    # ------------------------------------------------------------------
    # 批量生成并落盘
    # ------------------------------------------------------------------
    def generate_maps(self, total_maps: int, strategy: str = "mixed",
                      base_dir: str = None):
        """
        批量生成地图，同时输出 JSON 与可视化 TXT。
        返回结构化地图列表（含障碍物与目标）。
        """
        if base_dir is None:
            base_dir = os.path.join("map_data", "multi_agent_N")
        json_path = os.path.join(base_dir, "maps.json")
        txt_path = os.path.join(base_dir, "maps-visual.txt")
        os.makedirs(base_dir, exist_ok=True)

        maps = []
        visual_lines = []

        for _ in range(total_maps):
            # 按策略生成障碍物与目标
            if strategy == "mixed":
                obstacles, target = self.generate_mixed()
            elif strategy == "maze":
                obstacles, target = self.generate_maze_like()
            elif strategy == "corridor":
                obstacles, target = self.generate_corridor()
            elif strategy == "cluster":
                obstacles, target = self.generate_clusters()
            elif strategy == "spiral":
                obstacles, target = self.generate_spiral()
            else:
                obstacles, target = self.generate_random()

            # 把地图边界也加入障碍物列表
            boundary = ([(i, -1) for i in range(self.size + 2)]
                        + [(i, self.size) for i in range(self.size + 2)]
                        + [(-1, i) for i in range(-1, self.size + 1)]
                        + [(self.size, i) for i in range(-1, self.size + 1)])
            obstacles += boundary
            maps.append({"obstacles": obstacles, "target": target})

            # 构建可视化字符网格
            visual_lines.extend(
                self._render_visual_grid(obstacles, target))

        # 结构化 JSON：每张地图为障碍物坐标列表 + 末尾目标坐标
        serializable = [[list(o) for o in m["obstacles"]] + [list(m["target"])]
                        for m in maps]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(visual_lines))

        print(f"地图生成完成：{json_path}")
        print(f"可视化文件：{txt_path}")
        return maps

    def _render_visual_grid(self, obstacles, target):
        """生成单张地图的字符画行列表（含边框与出生点）。"""
        grid = [[" " for _ in range(self.size)] for _ in range(self.size)]

        # 标记障碍物
        for x, y in obstacles:
            if 0 <= x < self.size and 0 <= y < self.size:
                grid[y][x] = "#"

        # 标记目标
        t_x, t_y = target
        if 0 <= t_x < self.size and 0 <= t_y < self.size:
            grid[t_y][t_x] = "T"

        # 出生点固定在第一行（y=0），随机选取一个合法列
        valid_cols = [x for x in range(self.size) if grid[0][x] != "#"]
        start_x = random.choice(valid_cols)
        grid[0][start_x] = "X"

        border = "#" * (self.size + 2)
        lines = [border]
        lines.extend("#" + "".join(row) + "#" for row in grid)
        lines.append(border)
        return lines
