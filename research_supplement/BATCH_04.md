# 第四批 · 七项材料核对与恢复清单

前三批本地交付副本共 194 个文件，另有手工 README。第四批仅补已有记录与核验工具。运行以阶段、方案、种子、配置与权重摘要识别。多次评估、阈值扫描和同一运行的不同备份不能重复计入训练。36 次仅覆盖论文主分析 33 次及后续 J 的 3 次。历史项目总运行数待查。

|要求|本次核对结果|缺口、恢复来源与验收方法|
|---|---|---|
|1 原始与处理数据|[13 个归档](data/batch03/archives.csv)及[数据成员](data/batch03/data_members.csv)有索引。保留模拟和开发用途区分|从电脑或 NAS 找回原包、模拟图、背景、标签、处理缓存及生成参数。核对大小和 SHA-256，再由保管人记录可访问路径、权限及读取方法。受控资料仅给脱敏编号。|
|2 处理、训练、推理、评价、绘图代码|[第二批](BATCH_02.md)有 89 份历史源码，本次[新增 59 份](code/batch04/sources.csv)，含早期训练、生成检查、分析与可视化。按文件摘要去重|从训练机查 D-FINE 源码版本、未提交改动、ablation_core.py、入口和相对目录依赖。从写稿机查原始绘图程序。源码通过语法检查，未做端到端复跑。|
|3 权重、日志、预测、配置|[逐次清单](configs/batch04/run_audit.csv)含 35 份逐轮记录共 2100 行。B/C/D 共 9 份权重与 72 份预测有归档定位。38 条冻结配置含重复引用|E、E1、F、G、H0、H、I、N60-B、J 各 3 份 model.pth 只有登记。优先对照[权重摘要](checkpoints/batch03/locations.csv)核实 27 份。另查 dfine_n_coco.pth、B_S42 原始逐轮日志和独立 frozen_config.json、各次控制台输出。二进制未上传。|
|4 数据划分|[划分统计](configs/batch04/dataset_splits_audit.csv)、[背景交集](configs/batch04/overlap.csv)、[冻结分析](configs/batch04/analysis_lock.json)。36 次训练背景编号均与登记一致，和开发 20、配对 40 背景均无交集。15 个训练背景均包含于 60 个中|只验证既有模拟编号。回顾确认与配对面板共用背景。核对原始图像到工件的映射、版本及既有分区登记。封存分区仅由保管人确认登记，禁止读图、读取标签或计算封存内容摘要。|
|5 图表与数值|[图表索引](FIGURE_INDEX.md)的 6 图 5 表逐项导出并核对 SHA-256。新增 [E/G 逐场景重建表](evaluation/batch04/table1_E_G_scene_reconstruction.csv)。主表 561 项及 J 的 51 项计数一致|当前基于中文版 v2。写稿机需找最终稿、原始出图与制表脚本、图 1 底图及图 6 案例图和响应张量。核对最终稿编号、输入和输出。存档导出无法证明从原始数据重新制图。|
|6 环境与命令|[运行记录](environment/runtime.csv)、[本次补充的历史依赖](environment/batch04/sources.csv)及[第二批示例](BATCH_02.md)|查作业脚本、提交记录、工作目录、原始启动参数、Python、系统与驱动、容器或环境锁。早期 CPU 依赖不能替代 D-FINE GPU 环境。|
|7 失败和未完成工作|[既有问题](GAPS.md)、[历史对照](evaluation/batch03/table5_confirmation40_and_early_baselines.csv)保留早期 CPU、FFT 重评分等。扩背景伴随空白误报上升，浅层增强与物理投影未稳定改善单双孔区分|从调度记录和实验笔记逐条对账，保留错误日志、中断、重试和未达预期运行。J1 是否完成待核，真实盲测没有完成证据。历史资料缺失原因及可恢复性未确定，不以补跑替换。|

## 核验方法

在解压的 research_supplement 下执行。只使用 Python 标准库，不读受控数据或运行训练。

```powershell
py -3 -B evaluation/batch04/check_archive.py
py -3 -B code/batch03/check_counts.py
py -3 -B code/batch02/verify_batch.py
py -3 -B code/verify.py
```

第一条用本地交付摘要核查前三批和第四批。也可在后面追加下载的仓库 ZIP 路径，核对第三批提交时的 194 个文件或含第四批的版本。手工 README 和其他额外文件不在比较范围。后续三条分别核对主表和 J、第二批源码与配置、历史汇总。未验证远端存储或训练可重复性。

第四批源码为历史快照。存档名含摘要前缀以避免重名。根据 sources.csv 的 archive_id 与 member 在独立副本恢复原始名称和目录，第二批同类文件另查 code/batch02/sources.csv。勿直接执行历史调度、生成和写入程序。核查结果如有差异，保留两版及来源，不要覆盖历史文件。
