# 已知问题与处理状态

[研究补充材料总览](README.md) · 截至 2026-12-28，覆盖第 01 至 07 批

本页记录问题的处理结果、证据边界与后续工作。批次报告保留当时的判断。后续核查结果以本页为准。

## 已解决

|问题|处理结果与证据|
|---|---|
|部分最终权重仅有登记|此前待核的 36 份均已在授权归档中匹配。按运行 ID 查询[权重记录](data/07_nas_index.csv)中的 weight_check_06 分类。|
|B 种子 42 缺损失与配置|找回[逐轮损失](logs/07_B_S42.csv)和[冻结配置](configs/07_B_S42.json)。[三个种子的 180 条记录](evaluation/07_B_loss_check.csv)均通过日志精度核对。逐轮验证指标的完整性仍未确认。|
|第一批未提供最终绘图脚本|第五批已提供[图表索引](figures/batch05/index.csv)、[重绘程序](figures/batch05/replay.py)和归档输入。跨平台重绘差异另列如下。|

## 部分解决

|事项|已确认的范围|仍需处理|
|---|---|---|
|首次评分分解失败|[错误摘录](evaluation/07_score_failure.csv)显示三个种子在 residual 阶段均无法唯一配对 SIM_G010_blank 的框和分数。已保留 R2 对齐工具。|继续追溯首次完整作业输出，区分原始失败与后续修订。|
|J1、J2、K 的 9 次运行|[压缩包记录](evaluation/07_rt11_archives.csv)与[9 条提示](evaluation/07_rt11_review.csv)显示，按文件主名直接匹配时跳过 3,000 个成员。尚不能判为缺失。|用 image_hashes.csv 的 member 对照完整成员路径，逐项核对 PNG 与像素摘要，再按方案和种子关联场景表。|
|训练工程|[旧路径](evaluation/07_rt11_paths.csv)含 18 个待适配位置。[运行检查](evaluation/07_rt11_runtime.csv)仅通过 CPU 矩阵运算与 NMS。隔离检查未找到 defusedxml、rich、timm、matplotlib、wandb。|逐入口确认必需依赖、[本地模块](evaluation/07_rt11_modules.csv)和运行命令。补查 N60-B 三次运行的直接提交号、环境锁及驱动。全流程训练与 GPU 推理未验证。|
|跨平台重绘|[原始重绘记录](figures/batch05/verification.csv)可供对照。Linux 复核中 11 张 PNG 的像素存在差异。|固定字体、绘图库和渲染设置后逐图定位差异。保留原图和复核输出。|
|归档访问|[来源与摘要](data/07_nas_index.csv)可定位受控副本。仓库未附完整原图、权重二进制及全部处理缓存。|由保管人确认长期保存位置、授权和副本可读性。摘要匹配仅反映核查时的状态。|

## 尚未解决

|事项|待补材料与使用限制|
|---|---|
|样本标注与响应数据|开发集 420 个孔中，125 个缺可靠强弱分层，不能直接归为强孔。部分病例仅保留响应差异图，尚缺完整通道激活。|
|独立验证|回顾确认集与面板共享部分输入，不能作为独立盲测。真实底片仍需工件级归属核对、授权及独立验证。|
|未归档实验|待查 SFIF 原始失败及重试记录。J1-B（MBQS）仅有运行包线索，需确认实际运行状态和结果，不能用早期 J1 代替。|

## 负结果与解释限制

物理投影和浅层增强的检出收益未稳定转化为单双孔分辨收益。扩充背景时观察到空白误报增加。应结合[误拆分解](evaluation/batch03/false_splitting_decomposition.csv)与[配对结果](figures/batch05/Tables/Table5.csv)判断，避免只报告双孔检出率。[早期 CPU 与频域重评分对照](evaluation/batch03/table5_confirmation40_and_early_baselines.csv)及[J-P3 逐种子结果](evaluation/batch03/J_per_seed.csv)单列，评价口径与主分析分开。

后续找回的材料须登记来源、运行编号和摘要。补跑使用新的运行编号，保留原始失败记录与不利结果。
