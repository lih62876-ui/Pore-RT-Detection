# 第二批实验代码与配置

配套第一批 research_supplement 材料。按原回传包分组，保留同名脚本的历史版本。未变更论文结论。源码索引见 [sources.csv](code/batch02/sources.csv)，收录 89 个历史 Python 文件，88 个逐字节保留，1 个已将服务器默认路径改为占位符。索引同时列原始摘要与当前摘要。配置汇总 [frozen.json](configs/batch02/frozen.json) 保留各归档内部相对位置和原始摘要，共 38 条，含历史重复引用和后续 J 记录，不能按 38 次独立训练统计。B 的种子 42 未找到独立 frozen_config.json。旧配置内的任务名称或 IoU 字样不能替代论文的最终评价规则。

## Windows 复核

从 GitHub 下载仓库 ZIP 并全部解压，在 research_supplement 下打开 PowerShell。建议使用原始 ZIP 字节，Git 自动转换换行符可能造成 SHA-256 差异。若校验失败先核对版本和换行，不要重写清单。

以下两条只需要 Python 标准库，第二条使用第一批文件。

```powershell
py -3.12 -B code/batch02/verify_batch.py
py -3.12 -B code/verify.py
```

预期依次看到 89 份脚本和 38 条配置，及 187 个均值、T3 T4 T5 OK。校验覆盖各自清单，不包括网站上单独编写的 README。第二批的 SHA256SUMS_02 不包含清单自身。

## 重新绘制与模拟示例

新写的 rebuild.py 使用第一批 CSV。验证环境为 Linux、Python 3.12.16，依赖记录只适用于复核工具。Windows 命令未在本机实测。请在仓库外使用未占用的环境名和输出目录。

```powershell
py -3.12 -m venv ../../pore-review
../../pore-review/Scripts/python.exe -m pip install -r environment/batch02/requirements-review.txt
../../pore-review/Scripts/python.exe -B code/batch02/rebuild.py ../../pore-review-output
```

|复核图|第一批数据文件名|复核内容|
|---|---|---|
|F1_profiles.png|Fig1_profiles.csv|物理投影及单双孔剖面，未还原图像底图|
|F2_FROC.png|table3_curve_coordinates.csv|11 组全孔与弱孔曲线|
|F3_tradeoff.png|table1_all_11_arms_frozen.csv|双孔定位、宽孔误拆和配对正确率|
|F4_interactions.png|table2_paired_deltas_and_interactions.csv|交互项和原有区间，单位为百分点|
|F5_grid.png|table4_nine_grid_and_subgroups.csv|B、C、E1、F 九格分层|
|F6_response.png|Fig6_shallow_response.csv|单个案例的浅层响应，未还原预测框底图|
|DEMO_only.png|S081 的 background、layout_pores、render|固定种子 12345 新生成的演示，不纳入历史统计|

重绘仅供数值核对，不声称与论文插图像素一致。原图、原始数值位置、导出命令及摘要见 [第一批索引](FIGURE_INDEX.md)。最终绘图工程仍需恢复。

## 历史源码导读

以下路径以 code/batch02 为起点。每组的 method 或 design 目录单独使用，混合导入会导致同名模块冲突。

|子目录|用途和入口|
|---|---|
|S081/Pore_RT_Main_Simulation|prepare_main_simulation.py、projection.py、dataset.py 和 measure_annotations.py，模拟背景、投影、移植与标注测量|
|BC、D、E|B/C 训练与面板，D 配对对照设计，E 浅层增强和历史训练参考|
|EG、F、HHI|E1/G、F、H0/H/I 的 train_pair.py、training_engine.py、arm_models.py 等。HHI 含 ppds.py、evaluate_pair.py、plot_hhi.py|
|S030、N60|N60 生成、训练及评价，区分种子 42 和后续种子|
|PANEL/design|prepare_panel.py、infer_panel.py、score_panel.py 和 joint_effects.py|
|J/method|后续 P3 实验 train.py、infer.py、eval_j.py、p3.py 及分析脚本。J1 未纳入|

## 训练复现仍需哪些材料

以下仅展示经源码核对的参数格式。需在各自完整、获授权的原工程副本中满足前置检查后使用。每次使用全新输出目录，勿在历史结果目录直接运行。

```bash
python train_pair.py --root "$RT_ROOT" --out "$HHI_OUT" --arm H --seed 42
python evaluate_pair.py --root "$RT_ROOT" --out "$HHI_OUT" --arm H --seed 42
python infer_panel.py --root "$RT_ROOT" --panel "$PANEL_ROOT" --out "$PANEL_OUT" --seed 42
```

前两条对应 HHI/method，最后一条对应 PANEL/design。仍需匹配 D-FINE 原工程、COCO 初始化、ablation_core、工作目录资源、预检文件、训练与面板数据、依赖及权重。训练记录见 environment/runtime.csv，索引见 checkpoints/index.csv 及 predictions/index.csv。本批仅做源码编译、数值核查和示例重绘，未执行 GPU 训练或推理。禁止将封存数据用于开发核验。原始底片、内部目录和日志、模型二进制、未确认授权的第三方模型源码不包含在本批。
