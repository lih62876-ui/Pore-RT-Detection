# 工程恢复与运行说明

## 1. 只读检查与可选恢复

在 research_supplement 内使用 Python 3.12。第一条只读校验，逐个核对公开副本、解析 Python 并从锁中重新读取引擎摘要。第二条可选命令在已有工作盘上新建目录，保留原相对布局。请设置 RT_RUNS，目录已存在时程序会停止。不要把恢复结果覆盖到实验原件上。

```bash
python -B code/08_restore.py
python -B code/08_restore.py --assemble "${RT_RUNS:?}/source08"
```

[工程清单](08_inventory.csv)按 NAS 相对路径登记。REPO 指向仓库内同摘要文件，KIT 指向[补充源码包](08_sources.zip)内部的同摘要成员。RELATIVE_TEMPLATE 为移除机器专属前缀的配置模板，使用发布摘要核对。UPSTREAM 和 EXTERNAL 不会自动生成。源文件相同的不同路径会分别恢复。无须执行任何历史调度脚本。

## 2. 准备完整工程

1. 获取获授权的原工程副本，设其根目录为 RT_ROOT。将 D-FINE 放在 Pore_RT_DFINE_N15_P40_Check/D-FINE，按清单对照 112 个上游路径。SOURCE_COMMIT.txt 的摘要与第八批说明中的提交号加 LF 一致。需核对本地修改，不能仅凭提交号替代源码树核查。
2. 由[归档索引](../data/07_nas_index.csv)定位初始化权重、历史权重及数据。按[前置路径](08_inputs.csv)放置。S3 两个路径取其一，已找到包含日期的版本。不要解封封存集。
3. 对照[训练锁](../configs/08_locks.csv)和[历史路径](08_paths.csv)。H0/H/I 与 F 的锁是相对路径模板，严格复现实验须取得原锁并核实路径处理逻辑。另行取得 eval_lock.json、数据登记、训练资产、确认集与面板映射等输入。RT12 未遍历所有 JSON、数据包或第三方资源。
4. 对照[环境说明](../environment/08_setup.md)准备独立环境。以下示例仅适用于完整 H0/H/I 工程，不能只凭公开源码包直接训练。RT_ROOT 与 RT_RUNS 均须为绝对路径，前者包含原实验各套件，后者为专用输出目录。按调度安排选择一张可用 GPU。先确认源码及锁，然后执行。

## 3. H 方案、种子 42 的命令示例

命令按归档入口的参数和调度顺序整理，未在 GPU 上执行。预检本身包含短训练步骤。正式训练可能长时间占用显卡。分两步执行，在同一 Bash 终端中保留变量。

```bash
prepare_h42() {
    test -d "${RT_ROOT:?}/Pore_RT_H0_H_I384" && test -d "${RT_RUNS:?}" || return 1
    export CUDA_VISIBLE_DEVICES="${GPU_ID:?set GPU_ID to an allocated GPU}"
    OUT=$(mktemp -d "$RT_RUNS/H42-XXXXXX") || return 1
    echo "$OUT"
    cd "$RT_ROOT/Pore_RT_H0_H_I384" || return 1
    CUDA_VISIBLE_DEVICES="" python -B register_train.py --root "$RT_ROOT" --out "$OUT" &&
    CUDA_VISIBLE_DEVICES="" python -B eval_prereq.py --root "$RT_ROOT" --out "$OUT" &&
    python -B preflight_pair.py --root "$RT_ROOT" --out "$OUT" --arm H --seed 42 --device cuda
}
prepare_h42
```

确认新输出 H/S42/preflight/summary.json 中 status 为 passed、device 为 cuda 且 arm 与 seed 正确。预检失败停止，不复制历史预检记录。准备好完整训练预算后运行下段。

```bash
python -B train_pair.py --root "$RT_ROOT" --out "${OUT:?}" --arm H --seed 42 &&
python -B evaluate_pair.py --root "$RT_ROOT" --out "$OUT" --arm H --seed 42 &&
python -B evaluate_pair.py --root "$RT_ROOT" --out "$OUT" --arm H --seed 42 --check
```

训练检查 H/S42/H/summary.json 与模型摘要。评价入口含推理及评分，会同时引用 E1、F 对照，检查 eval_sources.json 及 H/S42/Evaluation/calibration.json。其余方案不能直接替换参数套用。其他入口见[第二批调用示例](../BATCH_02.md)、[训练清单](../evaluation/07_splits.csv)及[主说明](../README.md)。图表复核独立于训练。
