# MARU：多智能体强化遗忘框架

**Multi-Agent Reinforcement Unlearning（MARU）** 是一个面向通信拓扑约束的多智能体协同遗忘框架。它解决强化学习智能体在序贯环境中**定向删除特定任务知识、同时保持其余任务性能**的问题，系统刻画了智能体数量扩展带来的协同与干扰，并回答了"通信结构如何影响遗忘效果"这一关键问题。

当前正式代码以模块化 Python 包 `maru/` 组织，全部含**中文注释**；主实验与消融实验共用同一套核心模块，入口脚本位于项目根目录。

---

## 一、核心特性

- **四种通信拓扑**：全连接（fully_connected）、环形（ring）、星形（star）、二维网格（grid）。
- **四种遗忘模式**：单智能体（single）、级联（cascading）、共识（consensus）、子集（subset）。
- **三种缓冲区遗忘方法**：完全（complete）、部分（partial）、渐进（gradual），默认在同一源智能体上各跑一次，形成方法对比。
- **统一协同框架**：差异化经验回放、蒸馏 Q 网络、梯度上升定向遗忘、协同特征正则、经验共享与参数软同步。
- **训练稳定性保障**：独立目标网络 + Q/TD 裁剪 + 双重梯度裁剪 + 非有限损失跳过，防止 Q 值发散（详见第九节）。
- **分阶段恢复机制**：调整 / 巩固 / 优化三阶段，保护关键输出层，避免遗忘后性能崩塌。
- **遗忘完整度评估**：以训练策略与随机策略在被遗忘任务上的奖励之比度量遗忘是否彻底。
- **资源可控**：内置显存 / 内存监控与峰值记录，适配单卡 48GB 环境。

---

## 二、代码演进层次

本项目保留了从原始实验到当前多智能体框架的完整演进链路，便于追溯与复现：

| 层次 | 位置 | 说明 |
| --- | --- | --- |
| ① 最原始强化学习/遗忘实验 | 原始代码目录（若仍保留 `Reinforcement-Unlearning-main/`） | 源头代码，含 `decremental.py`、`poisoning.py` 及独立的 `map_data`、`trained_data`、`trained_result`，**仅供参考**；当前项目内该目录可能已移除 |
| ② 单智能体版本 | 根目录 `multi_agent_unlearning*.py` | 单智能体主代码、消融、内存阉割版与绘图脚本，**仅供参考** |
| ③ 当前正式多智能体代码 | `maru/`（包）+ 根目录入口脚本 | 本项目维护与运行的主体 |

> `运行结果.txt` 是层次①最原始强化学习实验（`decremental.py`）的运行日志，记录了普通模型与遗忘模型的训练 / 测试过程；其余 `*结果.txt`、`*记录.txt` 为各阶段历史实验结果，均为参考资料。

---

## 三、项目结构

```
Multi-Agent-Reinforcement-Unlearning/
├── maru/                          # 【正式】核心 Python 包
│   ├── __init__.py                # 包入口，统一导出主要类与函数
│   ├── config.py                  # 全部超参数、路径与消融矩阵配置
│   ├── utils.py                   # 随机种子、目录、设备、字体、资源监控、序列化
│   ├── map_generator.py           # 程序化地图生成器（六种策略 + 连通性保证）
│   ├── replay_buffer.py           # 优先级回放缓冲区 + 三种地图级遗忘
│   ├── networks.py                # 带蒸馏旁路的 DQN 网络
│   ├── topology.py                # 四种通信拓扑
│   ├── environment.py             # 多智能体协作网格环境
│   ├── agent.py                   # 增强型 DQN 智能体（遗忘/恢复/蒸馏/协同）
│   ├── forgetting.py              # 四种多智能体遗忘模式
│   ├── cooperation.py             # 经验共享与参数软同步
│   ├── evaluation.py              # 恢复、性能、遗忘完整度评估
│   ├── trainer.py                 # 训练—遗忘—恢复闭环训练器
│   ├── plotting.py                # 训练过程与消融结果绘图（中英文切换）
│   └── csv_export.py              # 结果数据导出为通用 CSV
├── run_experiment.py              # 【入口】主实验
├── run_ablation.py                # 【入口】三方法 × 六变体消融（支持多数据集分目录）
├── replot_results.py              # 【入口】离线重画 / 补 CSV
├── generate_maps.py               # 【入口】单独生成随机地图
├── make_report_figures.py         # 【入口】多风格综合展示图（中彩/英彩/黑白）
├── analyze_results.py             # 【工具】汇总 results 生成总表 CSV
├── map_data/                      # 数据集目录
│   ├── grid_world/                # 网格世界（只读，禁止修改）
│   ├── aircraft_landing/          # 飞行器着陆（只读，禁止修改）
│   └── multi_agent_N/             # 随机生成的多智能体地图（可重新生成）
├── models/                        # 历史目录（早期单文件版本的 1231-* 产物，当前代码不再写入）
├── results/                       # 【当前输出】按实验命名的独立文件夹，见第七节
├── report_figures/                # 综合展示图输出目录（按风格/数据集分目录）
├── images/                        # 历史实验结果图片
├── requirements.txt               # 依赖清单
└── README.md                      # 本说明文档
```

> 原始 `Reinforcement-Unlearning-main/` 目录当前已不在项目内；如另行保留，仅作参考，不参与正式运行。

---

## 四、环境依赖与安装

- Python 3.8 及以上，推荐使用 Anaconda 环境。

```bash
pip install -r requirements.txt
```

| 依赖 | 用途 | 是否必需 |
| --- | --- | --- |
| torch | 网络、梯度上升、GPU 加速 | 必需 |
| numpy | 数值与经验数组处理 | 必需 |
| gymnasium | 强化学习环境接口 | 必需 |
| matplotlib | 结果绘图 | 必需 |
| psutil | 进程内存监控 | 可选，缺失时仅监控 GPU 显存 |
| pandas | 辅助绘图脚本数据处理 | 仅根目录 `make_figure_*.py` 需要 |
| tqdm | 历史单文件脚本进度条 | 仅参考脚本需要，正式 `maru` 包不依赖 |

---

## 五、数据集说明

数据集位于 `map_data/`，每个子目录包含 `maps.json`（结构化数据，程序读取）与 `maps-visual.txt`（字符可视化，人工查看）。

| 数据集 | 路径 | 性质 |
| --- | --- | --- |
| grid_world | `map_data/grid_world/maps.json` | 论文主数据集，**只读、不可修改** |
| aircraft_landing | `map_data/aircraft_landing/maps.json` | 论文主数据集，**只读、不可修改** |
| multi_agent_N | `map_data/multi_agent_N/maps.json` | 随机生成地图（20 张），可随时重新生成，也可直接作为 `--dataset` 运行 |

随机地图可直接重新生成（无需任何参数，默认 20 张、mixed 策略、输出到 `map_data/multi_agent_N`）：

```bash
# 直接运行即可
python generate_maps.py

# 需要自定义时再追加参数
python generate_maps.py --num 30 --strategy maze --out map_data/my_maps
```

生成后可直接用 `--dataset multi_agent_N` 运行（与两个主数据集用法完全一致）：

```bash
# 随机多智能体地图 + 全连接拓扑
python run_experiment.py --dataset multi_agent_N --topology fully_connected

# 随机地图 + 全部拓扑
python run_experiment.py --dataset multi_agent_N --topology all --forget-agent 0
```

---

## 六、快速开始

所有命令均在**项目根目录**下执行。

### 1. 运行主实验

```bash
# 网格世界 + 全连接拓扑 + 级联遗忘
python run_experiment.py --dataset grid_world --topology fully_connected

# 飞行器着陆 + 星形拓扑，由第 2 个智能体（代码索引 1）执行遗忘
python run_experiment.py --dataset aircraft_landing --topology star --forget-agent 1

# 指定智能体数量、缓冲区容量与遗忘智能体
python run_experiment.py --n-agents 4 --buffer 1000 --forget-agent 0

# 一次性跑完四种拓扑（4 大轮），只需指定遗忘智能体，无需逐个选择拓扑
python run_experiment.py --topology all --forget-agent 1

# 多种子：单拓扑跑 3 个随机种子，自动汇总均值±标准差
python run_experiment.py --topology star --seeds 42 43 44

# 【推荐】三数据集 × 全拓扑 × 补跑 43/44：按遗忘位置只跑两次即可
# 一次顺序跑完三个数据集，各自自动分目录、互不覆盖
python run_experiment.py --dataset all --topology all --seeds 43 44 --forget-agent 0
python run_experiment.py --dataset all --topology all --seeds 43 44 --forget-agent 1

# 多种子 + 全部拓扑（单数据集）：4 拓扑 × 3 种子，并生成跨拓扑误差棒对比图
python run_experiment.py --topology all --seeds 42 43 44 --forget-agent 1

# 默认 --forget-strategy all：源智能体用 complete/partial/gradual 三种方法各跑一次
# 若只想跑某一种方法（结果直接放拓扑目录，不再分策略子目录）
python run_experiment.py --topology star --forget-strategy complete

# 图表默认英文 Times New Roman；如需中文图则显式指定
python run_experiment.py --topology star --figure-language zh
```

主要命令行参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--dataset` | grid_world | 数据集名称：`grid_world` / `aircraft_landing` / `multi_agent_N`；取 `all` 时顺序跑完三个数据集并自动分目录 |
| `--topology` | fully_connected | 通信拓扑类型；取 `all` 时一次跑完四种拓扑 |
| `--forget-mode` | cascading | 遗忘模式 |
| `--n-agents` | 4 | 智能体数量 |
| `--buffer` | 1000 | 每个智能体回放缓冲区容量 |
| `--forget-agent` | 0 | 执行遗忘的智能体索引（0–3，对应编号 1–4） |
| `--forget-strategy` | all | 源智能体遗忘方法：`all`=complete/partial/gradual 三种各跑一次对比（默认），或指定单种 |
| `--device` | 自动 | 强制指定 `cpu` 或 `cuda` |
| `--seed` | 42 | 单种子模式使用的随机种子 |
| `--seeds` | 无 | 多种子列表（如 `--seeds 42 43 44`），给出后进入多种子模式 |
| `--figure-language` | en | 绘图语言：`en`=英文 Times New Roman（默认），`zh`=中文（微软雅黑） |

以下为训练调度配置项（在 `maru/config.py` 中修改，非命令行参数）：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `update_interval` | 4 | 每多少个环境步执行一次网络更新，DQN 经典值；调大可进一步加速 |
| `progress_print_episodes` | 10 | 每多少回合打印一行进度 |
| `save_interim_checkpoint` | True | 每张地图结束后保存覆盖式中间检查点 |
| `target_soft_tau` | 0.005 | 目标网络 Polyak 软更新系数，越小目标越平滑 |
| `q_clip_value` | 200 | Q 值 / TD 目标裁剪幅度，阻断 Q 值无界放大 |
| `grad_value_clip` | 10 | 逐元素梯度裁剪，与梯度范数裁剪配合 |
| `skip_nonfinite_loss` | True | 遇到 NaN/Inf 损失时跳过该步，避免坏数据污染参数 |

### 2. 运行消融实验

```bash
# 默认 --dataset all：顺序跑完 grid_world 与 aircraft_landing 两个数据集，自动分目录
python run_ablation.py

# 只跑单个数据集
python run_ablation.py --dataset grid_world

# 消融图同样默认英文 Times New Roman，可切换语言
python run_ablation.py --dataset aircraft_landing --figure-language en
```

在 complete、partial、gradual **每一种源遗忘方法下**，各运行完整系统（Full_System）与分别移除知识蒸馏、梯度上升、经验共享、参数同步、缓冲区优化的五个变体，即每个数据集 3×6=18 次训练，最后输出指标汇总表、每方法对比图与总览图。

### 3. 在 Python 中调用

```python
from maru import MARUConfig, MARUTrainer

config = MARUConfig(dataset="grid_world", topology_type="star")
trainer = MARUTrainer(config, result_dir=config.experiment_dir())
agent_stats, team_stats, forget_maps = trainer.train()
```

---

## 七、输出说明（实验目录命名与文件去向）

### 1. 一次运行 = 一个独立实验

运行一次 `python run_experiment.py` 只对应**一个实验配置**：一个数据集、一个拓扑、一个遗忘智能体位置。拓扑由 `--topology` 指定，遗忘智能体由 `--forget-agent` 指定。

需要注意：一次运行内部会对该数据集的**多张地图（默认随机 3–5 张）**执行遗忘，这属于同一个实验内的多地图遗忘，并不是多个独立实验。因此要跑完 4 个遗忘位置，需要运行 4 次（`--forget-agent` 取 0/1/2/3），产生 4 个独立文件夹。

默认 `--forget-strategy all` 时，一次运行内部还会让源智能体依次用 complete、partial、gradual **三种方法各跑一次**，这属于同一实验内的方法对比，也不是三个独立实验；指定单种方法（`--forget-strategy complete` 等）则只跑一种。综合来看，一次默认完整运行的内部规模为「拓扑数 × 3 方法 × 地图数」，总耗时约为单方法的 3 倍。

当 `--topology all` 时，一次运行会把**四种拓扑依次各跑一轮（共 4 大轮）**，但只通过 `--forget-agent` 控制遗忘位置，结果归集到同一个总目录下。为保证拓扑间对比公平，4 个拓扑共享同一组遗忘地图：单种子时在运行开始随机一次；多种子时每个种子各自随机一组（该种子内 4 拓扑共享），从而让跨种子结果同时覆盖不同遗忘地图的变异。每次实际遗忘的地图记录在对应目录的 `final_evaluation.json` 中。

### 2. 实验目录命名规则

每次运行的全部产物（模型、统计、图片）统一保存在 `results/` 下的一个独立文件夹，命名为：

```
results/数据集-拓扑-批次标签-遗忘智能体编号
```

- **数据集**：grid_world 或 aircraft_landing；
- **拓扑**：fully_connected / ring / star / grid；
- **批次标签**：默认 1234，可在 `config.py` 的 `batch_label` 修改；
- **遗忘智能体编号**：对外 1-based，等于代码索引 + 1（代码 0–3 对应编号 1–4）。

示例：

| 命令关键参数 | 生成目录 |
| --- | --- |
| `--forget-agent 0`（默认） | `results/grid_world-fully_connected-1234-1` |
| `--forget-agent 1` | `results/grid_world-fully_connected-1234-2` |
| `--dataset aircraft_landing --topology star --forget-agent 2` | `results/aircraft_landing-star-1234-3` |

不同实验目录互不覆盖，可整组归档。

> **为什么遗忘智能体固定指定、而不是随机选一个？** 源智能体由 `--forget-agent` 显式固定（默认 0），不做随机选择，原因有三：
> 1. **拓扑角色不同**：星形拓扑中中心节点（索引 0）与叶子节点的波及范围差异很大，随机选点会让结果混入"角色差异"这一无关变量，无法干净对比；
> 2. **可复现**：固定编号 + 固定种子，任何人重跑都能得到相同结果，符合论文实验的可复现要求；
> 3. **防覆盖、可追溯**：目录后缀（如 1234-1）直接标识遗忘对象，不同位置的结果各自独立、不会互相覆盖，事后能清楚区分每组结果对应哪个智能体。
>
> 因此即使默认只跑一个遗忘位置，也保留 `1234-1` 这样的后缀；需要考察不同位置时，再显式改变 `--forget-agent` 分多次运行。

**all 模式（`--topology all`）**：总目录不含拓扑段，命名为 `results/数据集-批次标签-遗忘智能体编号`，其下再按四种拓扑各建一个同名子目录。**默认种子（42）使用不带后缀的标准目录名；其他种子各自一个独立顶层目录，在标准目录名后追加 `-seedxxx`，内部结构与默认目录完全一致：**

```
results/
├── grid_world-1234-1/                  # 默认种子 42
│   ├── cross_topology_summary.json     # 四拓扑各指标汇总（单种子 std 为 0）
│   ├── cross_topology_comparison.png
│   ├── fully_connected/
│   │   ├── complete/  (模型、pkl、过程图、CSV、final_evaluation.json)
│   │   ├── partial/
│   │   └── gradual/
│   ├── ring/
│   ├── star/
│   └── grid/
├── grid_world-1234-1-seed43/           # 种子 43，内部结构同默认目录
│   ├── fully_connected/
│   ├── ring/
│   ├── star/
│   └── grid/
└── grid_world-1234-1-seed44/           # 种子 44
```

> 这样默认的 seed42 结果（`grid_world-1234-1`）无需改动，补跑其他种子也不会与它混杂或覆盖。跨种子的均值±标准差不在训练流程内生成，由 `make_report_figures.py` 自动扫描这些目录后聚合出图。

| 命令关键参数 | 生成目录 |
| --- | --- |
| `--topology all --forget-agent 0` | `results/grid_world-1234-1`（默认 seed42，下含 4 拓扑） |
| `--topology all --seeds 43 44 --forget-agent 0` | `grid_world-1234-1-seed43`、`grid_world-1234-1-seed44` |
| `--topology all --seeds 42 43 44 --forget-agent 1` | `grid_world-1234-2`（seed42）、`-seed43`、`-seed44` |

**源遗忘策略维度（`--forget-strategy`，默认 all）**：默认情况下，源智能体分别用 complete、partial、gradual 三种方法各做一次完整遗忘（含梯度上升），其他智能体仍按拓扑轻度波及。因此在每个拓扑目录（单拓扑模式即实验目录本身）下，再按方法分三个子目录，每个子目录是一套完整产物，并在该拓扑目录生成 `strategy_summary.json` 与 `strategy_comparison.png`：

```
results/grid_world-1234-1/fully_connected/
├── strategy_summary.json        # 三种方法各指标的均值/标准差
├── strategy_comparison.png      # 三种方法带误差棒对比图
├── complete/
│   ├── agent_*_final_N.pth、*.pkl、5 张过程图、CSV
│   ├── final_evaluation.json
│   └── config_snapshot.json
├── partial/
└── gradual/
```

指定单种方法（如 `--forget-strategy complete`）时不增加方法这一层，产物直接放拓扑目录。多种子与策略维度可叠加：方法目录在不同种子的顶层目录下各自存在。

**单拓扑多种子（如 `--topology star --seeds 42 43 44`）**：同样按种子拆成独立顶层目录，默认种子用标准名，其他种子在目录名后追加 `-seedxxx`，每个目录内部结构一致：

```
results/
├── grid_world-star-1234-2/              # seed42（默认）
│   └── (final_evaluation.json、config_snapshot.json、模型、pkl、过程图)
├── grid_world-star-1234-2-seed43/       # seed43
└── grid_world-star-1234-2-seed44/       # seed44
```

### 3. 单个实验目录内的文件

以 4 智能体为例，目录内包含：

| 文件 | 产生位置 | 说明 |
| --- | --- | --- |
| `agent_0_final_N.pth` … `agent_3_final_N.pth` | 训练器 | 每个智能体最终网络权重，数量等于智能体数 |
| `agent_stats_N.pkl` | 训练器 | 各智能体逐回合奖励、步数、损失、遗忘损失 |
| `team_stats_N.pkl` | 训练器 | 团队奖励、成功率、恢复指标、遗忘完整度、知识保持率 `knowledge_retention` |
| `resource_usage.pkl` | 训练器 | 峰值显存 `peak_gpu_mb` 与峰值内存 `peak_ram_mb` |
| `final_evaluation.json` | 入口 | 终值评估（总体/遗忘/保留分组）、本次遗忘地图、资源与扁平指标 |
| `config_snapshot.json` | 入口 | 本次运行的完整超参快照（含实际使用的种子与拓扑） |
| `rewards_comparison_N.png` | 绘图 | 智能体与团队奖励曲线 |
| `losses_comparison_N.png` | 绘图 | 各智能体损失曲线 |
| `success_rate_N.png` | 绘图 | 任务成功率变化 |
| `forgetting_completeness_N.png` | 绘图 | 遗忘完整度对比 |
| `steps_plot_N.png` | 绘图 | 每回合步数变化 |
| `cross_topology_summary.json` / `cross_topology_comparison.png` | 入口 | 仅 all 模式顶层出现：四拓扑汇总与对比图 |
| `strategy_summary.json` / `strategy_comparison.png` | 入口 | 仅默认三策略模式出现：complete/partial/gradual 三方法汇总与对比 |
| `generated_maps/` | 地图生成 | 仅动态生成时出现，见下 |
| `checkpoint/` | 训练器 | 中间检查点（interim 模型与统计），每地图覆盖更新，运行中即可见 |
| `curves.csv` | CSV | 逐回合过程曲线：各智能体/团队奖励、损失、遗忘损失、步数、团队成功率 |
| `forgetting_completeness.csv` | CSV | 每次遗忘的完整度（逐智能体），地图为 1-based |
| `recovery_metrics.csv` | CSV | 每次恢复评估的平均成功率与逐智能体平均奖励 |
| `final_summary.csv` | CSV | 终值汇总：总体/遗忘/保留成功率、平均奖励、知识保持率、资源峰值 |
| `ablation_summary.csv` | CSV | 仅消融出现：18 个「方法×变体」的成功率、完整度与资源峰值汇总（含 strategy、variant 两列） |

**绘图语言与字体。** 所有图表默认以**英文**输出、使用 **Times New Roman** 衬线字体（`--figure-language en`，默认值），与英文期刊论文风格一致；在未安装 Times New Roman 的 Linux 服务器上会自动回退到 Liberation Serif、DejaVu Serif 等衬线字体，因此不会出现缺字形、方块或乱码警告。需要中文图时加 `--figure-language zh`，自动使用微软雅黑（缺失时回退黑体、Noto Sans CJK、文泉驿）。图面文字在 `maru/plotting.py` 的中英字典中统一维护，切换语言无需改动训练代码。历史结果可在不重训的情况下，依据 `agent_stats_N.pkl`、`team_stats_N.pkl` 用新语言重新出图。

**CSV 与离线重画。** 每次运行结束后，结果目录会自动生成上述 CSV（utf-8-sig 编码，Excel 双击不乱码），可直接用 Excel、Origin、pandas 或 R 读取绘图，无需安装 PyTorch。针对已经跑完、但当时没有 CSV 的历史结果，可用 `replot_results.py` 在不重训的情况下重新出图并补 CSV：

```bash
# 遍历 results 全部实验，用英文 Times New Roman 重新出图
python replot_results.py
# 重新出图并补 CSV
python replot_results.py --with-csv
# 只处理指定实验目录
python replot_results.py --target "results/grid_world-1231-1/fully_connected" --with-csv
```

### 4. 综合展示图（多风格一键出图）

`make_report_figures.py` 直接读取 `results/` 下所有 `final_evaluation.json`，无需重训，按数据集生成一组图表，覆盖分组柱状图、热力图、箱线图、雷达图、权衡散点图、折线图、资源对比图等 10–11 种类型。通过 `--style` 切换三种成图风格：

| 风格 | 语言/字体 | 配色 | 用途 |
| --- | --- | --- | --- |
| `zh_color` | 中文、雅黑 | 全彩色 | 自己看 |
| `en_color` | 英文、Times New Roman | 全彩色 | 论文插图（默认） |
| `en_bw` | 英文、Times New Roman | 灰度 + 填充纹理/线型/标记 | 黑白印刷论文 |

```bash
# 英文彩色版（默认，论文用）
python make_report_figures.py --style en_color
# 中文彩色版（自己看）
python make_report_figures.py --style zh_color
# 英文黑白版（灰度 + 纹理，黑白打印可区分）
python make_report_figures.py --style en_bw
# 一次生成三种风格
python make_report_figures.py --style all
# 只处理指定数据集
python make_report_figures.py --dataset grid_world --style en_bw
```

输出统一放在 `report_figures/<风格>/<数据集>/`，文件以序号开头（如 `01_overall_success.png`、`05_completeness_heatmap.png`、`07_performance_radar.png`）。黑白版柱状图用不同灰度加 `///`、`xxx` 等纹理，折线/雷达用不同线型和标记，保证去色后仍可区分。

**多种子自动识别。** 脚本递归扫描所有 `final_evaluation.json`，同时兼容单种子与多种子目录：默认种子目录（如 `grid_world-1234-1`）与带 `-seedxxx` 后缀的目录（如 `grid_world-1234-1-seed43`）都会被识别为同一数据集，把同一「拓扑×方法」下的多个种子自动取均值后再绘图（单种子则直接使用），无需手动合并；消融目录（`ablation_*`）会被自动跳过。

### 5. 动态生成地图

仅当关闭地图加载（`load_existing_maps=False`）或地图文件缺失时，新地图才写入实验目录下的 `generated_maps/`，不覆盖 `map_data` 原始数据。默认加载本地地图时不会触发。

### 6. 消融实验目录

消融结果按数据集分目录，命名为 `results/ablation_results_N_<数据集>/`，两个数据集各自独立、互不覆盖。其下先按三种源遗忘方法分目录，方法目录内再按 6 个变体分目录（**变体目录名用连字符 `W-O_`，不是斜杠 `W/O_`**，原因见下）：

```
results/ablation_results_N_grid_world/
├── ablation_summary.pkl            # 18 个「方法×变体」总结果
├── ablation_summary.csv            # 18 行汇总（strategy、variant、成功率、完整度、资源）
├── ablation_success_comparison.png # 18 条目总览对比图
├── complete/
│   ├── ablation_success_comparison.png  # 该方法 6 变体对比图
│   ├── Full_System/  (模型、pkl、过程图、CSV、final_evaluation.json)
│   ├── W-O_Distillation/
│   ├── W-O_Gradient_Unlearning/
│   ├── W-O_Experience_Sharing/
│   ├── W-O_Parameter_Sync/
│   └── W-O_Buffer_Optimization/
├── partial/  (同样 6 个变体)
└── gradual/  (同样 6 个变体)
```

> **目录名与显示名的区别。** 变体在论文、打印日志和汇总 CSV 中仍写作 `W/O_Distillation`（without，标准写法）；但 `/` 是文件系统路径分隔符，若直接拿它当目录名，会被错误拆成 `W/O_Distillation/` 两层目录。代码通过 `safe_dir_name()` 在拼目录时把 `/` 替换为 `-`，因此实际文件夹是 `W-O_Distillation/`，而 `ablation_summary.csv` 里的 `variant` 列、图中横坐标仍显示 `W/O_Distillation`，两者不冲突。

`--dataset all` 时还会生成并列的 `results/ablation_results_N_aircraft_landing/`。根目录的 `ablation_results/` 为历史产物，当前代码不再写入。**服务器上此前已生成的错误 `W/` 嵌套目录需要删除后重跑才会得到上面的平铺结构。**

---

## 八、资源约束与内存优化

框架针对单卡 **48GB 显存 + 48GB 内存**（如 RTX 4090 Plus）设计：

1. **回放缓冲区容量受限**：`buffer_capacity` 默认 1000，定长 `deque` 超出自动淘汰，是限制内存的主要手段；显存紧张时可进一步调小 `--buffer`。
2. **小批量更新**：默认批大小 64，三层全连接网络（128→64），单智能体参数量小。
3. **梯度裁剪**：所有更新先裁剪梯度范数至 1.0，再做逐元素裁剪（详见第九章），防止梯度爆炸导致的瞬时显存波动。
4. **检查点限量**：恢复检查点仅保留最近 3 个。
5. **动态生成不污染数据集**：动态生成的地图写入结果目录下的 `generated_maps`，不会覆盖 `map_data` 中的原始数据。
6. **CPU 回退**：无 GPU 或指定 `--device cpu` 时可纯 CPU 运行；`psutil` 缺失时资源监控自动降级。
7. **地图经验只计数不存引用**：缓冲区的 `map_experiences` 仅记录各地图经验数量（整数），不再持有历史经验对象，避免长时间训练时内存无限增长（修复同进程连跑导致的退出码 137 / OOM）。
8. **拓扑间显式回收**：`all` 模式每跑完一个拓扑，主动执行垃圾回收并清空 CUDA 缓存，保证后续拓扑从干净的内存基线开始。
9. **按间隔更新而非每步更新**：默认每 4 个环境步更新一次网络，避免大量重复的 CPU-GPU 同步，实测相比每步更新提速约 4 倍，且符合 DQN 标准实践。
10. **进度可见与中间落盘**：运行时逐地图、逐回合打印总进度与预估剩余时间；每张地图结束后把覆盖式检查点写入 `checkpoint/`，运行中即可在输出文件夹看到文件，中断也不会全部丢失。

**耗时参考（GPU 实测，最坏情况）**：在默认 20 地图、每地图 100 回合、每回合 500 步上限下，按间隔 4 更新，**单方法**单拓扑约 1–2 小时、`--topology all` 四拓扑约 5–8 小时；**默认三策略（`--forget-strategy all`）**因方法数 ×3，单拓扑约 3–6 小时、`--topology all` 四拓扑约 15–24 小时。回合提前结束（智能体学会后步数变少）会明显更短。若需进一步加速，可在 `config.py` 调大 `update_interval`、调小 `max_episodes_per_map`，或先用 `--forget-strategy` 跑单方法。

---

## 九、训练稳定性保障（目标网络与梯度防护）

**问题根因。** 早期版本在 `update()` 中用**同一个在线网络**计算下一状态的最大 Q 值来构造 TD 目标（在线自举），且没有独立目标网络、没有 Q 值/TD 裁剪。`max` 自举本身带高估偏差，目标又随每次更新立即变化，形成正反馈，叠加梯度上升的负损失扰动，使 Q 值与损失在训练中期持续发散（实测损失最高冲到约 1.75×10¹⁹）。

**四项稳定化修复（均已内置，可在 `config.py` 调整）：**

1. **独立目标网络**：每个智能体额外持有一个不参与梯度优化的 `target_model`，TD 目标改用目标网络计算；每次更新后通过 Polyak 软更新缓慢追踪主网络（`target_soft_tau=0.005`），切断自举正反馈。
2. **Q 值 / TD 目标裁剪**：对下一状态 Q 和 TD 目标统一 `clamp` 到 ±`q_clip_value`（默认 200）。环境单步奖励仅 −31~+110、合理 Q 在 ±100 内，200 既保留正常回报，又能在 Q 值放大初期果断截断。
3. **双重梯度裁剪**：反向后先做梯度范数裁剪（`gradient_clip=1.0`），再做逐元素裁剪（`grad_value_clip=10`）兜底，防止个别参数梯度异常。
4. **非有限损失跳过**：检测到 NaN/Inf 损失时跳过该步更新（`skip_nonfinite_loss`），避免一次坏数据污染参数。

**验证结果：**

| 对照（1500 次更新压力测试） | Q 峰值 | 末次损失 | 是否有限 |
| --- | --- | --- | --- |
| 修复后（目标网络 + 裁剪） | 130.3 | 2.4×10³（含人为注入的极端奖励） | 是 |
| 旧逻辑（在线自举、无裁剪） | 1456（持续增长） | 6.8×10⁶ | 是但无界 |

在真实地图小训练中，损失均值约 8.2、末尾稳定在 8~27、全程有限，仅偶有孤立尖峰并快速回落，不再持续发散。

> **注意**：稳定化作用于训练过程，因此**此前已生成、包含发散损失的旧结果需要重新训练才能体现**；`replot_results.py` 只能基于已保存的 pkl 更换图面语言/字体，无法改变当时已经发生的训练数据。

---

## 十、模块与原始单文件对应关系

| 原始单文件中的组成 | 模块化后位置 |
| --- | --- |
| 全局配置 / 超参数 | `maru/config.py` |
| MapGenerator | `maru/map_generator.py` |
| ImprovedReplayBuffer | `maru/replay_buffer.py` |
| DistilledDQN | `maru/networks.py` |
| CommunicationTopology | `maru/topology.py` |
| MultiAgentEnvironment | `maru/environment.py` |
| EnhancedDQNAgent | `maru/agent.py` |
| MultiAgentForgetting | `maru/forgetting.py` |
| 经验共享 / 参数同步 | `maru/cooperation.py` |
| 评估函数 | `maru/evaluation.py` |
| train_multi_agent_system | `maru/trainer.py` |
| plot_training_results_N | `maru/plotting.py` |
| 主实验 main 入口 | `run_experiment.py` |
| 消融 main 入口 | `run_ablation.py` |
