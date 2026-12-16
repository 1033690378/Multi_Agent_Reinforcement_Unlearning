# -*- coding: utf-8 -*-
"""
通用工具模块
================
提供随机种子、目录管理、设备选择、绘图字体、资源（显存/内存）监控
以及对象序列化等与具体算法无关的基础能力。
"""
import os
import json
import pickle
import random
import numpy as np
import torch

# 解决部分环境下底层库重复加载的问题
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# ----------------------------------------------------------------------
# 随机种子
# ----------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """固定 Python、NumPy、Torch 的随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # 多 GPU 场景下同步设置
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# 目录管理
# ----------------------------------------------------------------------
def ensure_dirs(*paths: str) -> None:
    """批量创建目录，已存在时跳过。"""
    for path in paths:
        os.makedirs(path, exist_ok=True)


# ----------------------------------------------------------------------
# 运行设备选择
# ----------------------------------------------------------------------
def get_device(prefer: str = None) -> torch.device:
    """
    选择运行设备：
    显式指定时优先使用；否则有 GPU 用 GPU，没有则回退 CPU。
    """
    if prefer is not None:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# Matplotlib 字体（英文 Times New Roman / 中文微软雅黑）
# ----------------------------------------------------------------------
def setup_figure_font(language: str = "en") -> str:
    """
    按绘图语言配置 matplotlib 字体。
    en：使用 Times New Roman（serif，缺失时回退 Liberation/DejaVu Serif）；
    zh：优先加载项目自带 msyh.ttc 使用微软雅黑，失败则回退默认字体。
    返回最终使用的字体族名称。
    """
    import matplotlib
    from matplotlib import font_manager

    # 负号正常显示、默认输出分辨率
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 300

    if language == "zh":
        # 可能存在的中文字体文件：项目自带、Windows 系统目录、常见 Linux 目录
        windir = os.environ.get("WINDIR", r"C:\Windows")
        candidate_paths = [
            os.path.join(os.getcwd(), "msyh.ttc"),
            os.path.join(windir, "Fonts", "msyh.ttc"),
            os.path.join(windir, "Fonts", "simhei.ttf"),
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
        for font_path in candidate_paths:
            if os.path.exists(font_path):
                try:
                    font_manager.fontManager.addfont(font_path)
                except Exception:
                    # 单个字体注册失败不影响其余候选
                    continue
        # 按中文字体名依次回退，系统已安装的字体无需 addfont 也能直接匹配
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
            "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
            "DejaVu Sans"]
        return matplotlib.rcParams["font.sans-serif"][0]

    # 英文：指定 serif 字体族，Times New Roman 优先，其余作为兜底，
    # 即使服务器没有 Times New Roman 也不会出现缺字形乱码
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = [
        "Times New Roman", "Liberation Serif", "DejaVu Serif",
        "Nimbus Roman", "Computer Modern Roman"]
    return "Times New Roman"


def setup_chinese_font(font_path: str = None) -> str:
    """
    兼容保留的中文字体配置入口，内部直接调用通用字体设置。
    """
    return setup_figure_font("zh")


# ----------------------------------------------------------------------
# 资源监控（显存 / 内存）
# ----------------------------------------------------------------------
class ResourceMonitor:
    """
    轻量级资源监控器，用于记录峰值显存与内存占用。
    适配 4090 等单卡环境，psutil 不可用时仅监控 GPU 显存。
    """

    def __init__(self):
        # 峰值显存（MB）
        self.peak_gpu_mb = 0.0
        # 峰值进程内存（MB）
        self.peak_ram_mb = 0.0
        # 尝试导入 psutil，缺失时降级运行
        try:
            import psutil
            self._process = psutil.Process(os.getpid())
        except Exception:
            self._process = None

    def sample(self) -> dict:
        """采样一次当前资源占用，并更新峰值。"""
        gpu_mb = 0.0
        if torch.cuda.is_available():
            # 先让缓存分配器同步，再读取已分配显存
            torch.cuda.synchronize()
            gpu_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            self.peak_gpu_mb = max(self.peak_gpu_mb, gpu_mb)

        ram_mb = 0.0
        if self._process is not None:
            ram_mb = self._process.memory_info().rss / (1024 ** 2)
            self.peak_ram_mb = max(self.peak_ram_mb, ram_mb)

        return {"gpu_mb": gpu_mb, "ram_mb": ram_mb}


# ----------------------------------------------------------------------
# 序列化辅助
# ----------------------------------------------------------------------
def save_pickle(obj, path: str) -> None:
    """将对象以 pickle 形式保存。"""
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    """读取 pickle 文件。"""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj, path: str) -> None:
    """将对象保存为 UTF-8 编码的 JSON 文件。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    """读取 JSON 文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# 多种子统计
# ----------------------------------------------------------------------
def mean_std(values):
    """
    计算一组数值的均值与样本标准差（ddof=1）。
    空序列返回 (0,0)；只有一个值时标准差为 0。
    用于多种子实验的 mean ± std 汇总。
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std
