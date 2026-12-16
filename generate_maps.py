# -*- coding: utf-8 -*-
"""
地图生成入口脚本
================
单独调用程序化地图生成器，批量生成地图，输出 maps.json 与 maps-visual.txt。

直接运行即可（全部参数已内置默认值）：
    python generate_maps.py
    # 默认：20 张、10×10、每张 10 个障碍、mixed 策略、输出到 map_data/multi_agent_N

需要自定义时再追加参数：
    python generate_maps.py --num 30 --strategy maze --out map_data/my_maps
"""
import os
import sys
import argparse

# 脚本位于项目根目录，把当前目录加入模块搜索路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from maru import MapGenerator  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="程序化地图生成")
    parser.add_argument("--num", type=int, default=20,
                        help="生成地图数量")
    parser.add_argument("--size", type=int, default=10,
                        help="网格边长")
    parser.add_argument("--obstacles", type=int, default=10,
                        help="每张地图障碍物数量")
    parser.add_argument("--strategy", default="mixed",
                        choices=["random", "maze", "corridor",
                                 "cluster", "spiral", "mixed"],
                        help="地图生成策略")
    parser.add_argument("--out", default="map_data/multi_agent_N",
                        help="输出目录")
    return parser.parse_args()


def main():
    args = parse_args()
    generator = MapGenerator(size=args.size, n_obstacles=args.obstacles)
    generator.generate_maps(
        total_maps=args.num, strategy=args.strategy,
        base_dir=args.out)


if __name__ == "__main__":
    main()
