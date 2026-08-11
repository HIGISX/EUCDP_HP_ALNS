# EUCDP HP-ALNS：最小可复现代码

本项目保留论文核心比较所需的三种算法：LNS、ALNS 和 HP-ALNS，以及 27 个 EUCDP 基准实例。压缩包不含任何预先计算的实验结果、日志或图片；所有输出均由下面的命令重新生成。

## 目录

```text
EUCDP_HP_ALNS_MRE/
├── data/                  # 27 个输入实例（JSON）
├── src/                   # 数据结构、目标函数、约束检查与算法
├── run.py                 # 统一求解入口
├── plot.py                # 路线与收敛曲线绘图入口
├── eucdp_solver_LNS.py    # LNS 核心实现
├── eucdp_solver_ALNS.py   # ALNS 核心实现
└── requirements.txt
```

## 环境安装

建议使用 Python 3.10 或更高版本：

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1. 最小复现

对一个 20 客户实例运行三种算法：

```bash
python run.py --instances data/c-B-20-k4-s1.json --iterations 1000 --repeats 1
```

输出会新建在 `outputs/`：

- `summary.csv`：每次运行的成本、时间、EV/UAV 分配和距离；
- `solutions/*.json`：可复核的最终路径与服务分配；
- `histories/*.csv`：逐迭代最优目标值。

固定的 `--seed` 保证同一软件环境下可重复运行。快速检查可将 `--iterations` 改为 20。

## 2. 运行全部 27 个实例

```bash
python run.py --instances data --iterations 50000 --repeats 20 --seed 2026
```

也可只运行指定算法：

```bash
python run.py --instances data --methods HP-ALNS --iterations 50000 --repeats 20
```

## 3. 绘图

先运行求解代码，再执行：

```bash
python plot.py --instance data/c-B-20-k4-s1.json --output outputs --figures figures
```

绘图脚本会生成：

- `figures/c-B-20-k4-s1__routes.png/.pdf`：LNS、ALNS、HP-ALNS 路径与分配对比；
- `figures/c-B-20-k4-s1__convergence.png/.pdf`：三种算法的收敛曲线。

## 复现说明

- 目标函数与可行性检查集中在 `src/core/`，三种算法使用同一套计算逻辑。
- 客户编号从 1 开始，0 表示仓库；EV 路径必须以 0 起止。
- UAV 客户采用仓库—客户—仓库的独立往返任务，并检查载荷与航程约束。
- `run.py` 在保存结果前会强制执行完整可行性检查；不可行解会直接报错。
- 正式论文实验应统一算法预算、迭代次数、重复次数和随机种子集合。
