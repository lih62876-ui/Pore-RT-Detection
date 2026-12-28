# P40 环境与重建步骤

2026-12-28 采集。Linux 6.8.0-40-generic，x86_64，Python 3.12.16，8 张 Tesla P40，驱动 580.196.07。PyTorch 2.8.0+cu126，Torchvision 0.23.0+cu126，torch.version.cuda 为 12.6，cuDNN 返回 91002，CUDA 可见。采集时 pip check 通过。未测 GPU 训练或推理，未记录系统 CUDA 工具包版本。

[65 个 Python 分发包](08_versions.txt)与[91 条 Conda 记录](08_conda.csv)存在重叠。后者包括 30 个非 pypi_0 条目和 61 个 pypi_0 条目。[历史记录](runtime.csv)的 33 行均列出相同的七个核心版本，与本次当前环境对应。历史记录无法证明所有运行的完整依赖完全相同。

## 在 Linux x86_64 的独立目录尝试重建

从 research_supplement 目录运行。仅在有权限的工作站上执行。使用已初始化 Conda 的 Bash 和可写工作盘。RT_RUNS 指向新实验输出区。默认 channels 是重建假设，原始通道、包文件摘要、离线安装包及驱动安装程序未采集。以下为按快照生成的候选安装步骤，尚未在新机器验证。指定版本无法获取时保留报错，不要自动升级历史环境。

```bash
(
set -e
test -d "${RT_RUNS:?set RT_RUNS first}"
work=$(mktemp -d "$RT_RUNS/rt08-env-XXXXXX")
echo "$work"
export PIP_CACHE_DIR="$work/pip-cache" CONDA_PKGS_DIRS="$work/conda-cache" PYTHONNOUSERSITE=1
conda env create -p "$work/env" -f environment/08_base.yml
py="$work/env/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 torchvision==0.23.0+cu126
"$py" -m pip install -r environment/08_pip.txt -c environment/08_versions.txt
"$py" -m pip check
"$py" -B code/08_restore.py --environment
"$py" -B -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.backends.cudnn.version())'
)
```

环境检查将当前解释器和 65 个指定包的版本与快照比较，不校验额外包或驱动。另用 nvidia-smi 核实设备。作图使用 [独立绘图依赖](batch05/requirements-replay.txt)及总说明第 6 节。

## 依赖边界

[选定模块导入位置](../code/08_imports.csv)是 147 处静态引用，覆盖 12 个指定模块。RT11 未找到的五个包也未出现在本次安装列表中。matplotlib 有 25 处引用，wandb 有 4 处，defusedxml、rich、timm 各有 1 处，分别涉及 VOC 数据读取、分布式辅助和骨干网络模块。按入口确认是否实际执行、是否有条件导入。不能把任意版本写成原训练依赖。另有七个工程模块需要检查目录和导入路径，见[候选位置](../evaluation/07_rt11_modules.csv)。
