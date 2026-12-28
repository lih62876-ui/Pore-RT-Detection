# 第三批 · 训练记录与逐项评价

批次表示材料上传顺序。按研究阶段、方案和随机种子查找训练，按评价集和指标查找结果。相同模型的多种评价、阈值和图表不重复计入训练。本文只核查既有材料，未重新训练、开启封存测试或修改论文结论。

## 从哪份记录开始

[训练索引](configs/batch03/runs.csv) 每行对应一个方案与一个种子。论文主分析为 B、C、D、E、E1、F、G、H0、H、I、N60-B 共 11 个方案，各有 42、142、242 三个种子。后续 J 单列 3 次。B_S42 的视图清单来自 S030/N15 对照。目录中的 N60B 与 N60-B 表示同一方案。source_log 与 source_view 是归档来源标识，log 为本仓库路径。

早期 CNN 的 A/B/C 各 3 个种子，每次 40 轮，另有 64 行可训练性检查，见 [早期日志](logs/batch03/early_cnn.csv)。[历史表](evaluation/batch03/table5_confirmation40_and_early_baselines.csv) 保留 8 类历史评价记录，包括 CPU 基线、输入、分辨率、傅里叶重评分和回顾确认。与主表评价规则有差异，不能直接混算。回顾确认和配对面板共享背景。36 次训练只描述训练索引的范围，项目全部历史运行总数尚待核实。

## 七项材料与缺口

| 项目 | 现有证据 | 仍待补齐或确认 |
|---|---|---|
| 原始及处理数据 | [归档](data/batch03/archives.csv) 与 [成员](data/batch03/data_members.csv) 按 id 和 archive_id 连接，记录包名、包内路径、大小和 SHA-256 | 仅为已有模拟材料的索引，未附完整原图、缓存。需由授权保管人核实 NAS 地址与读取权限 |
| 代码 | [第二批](BATCH_02.md) 的源码和配置，本批计数核验脚本 | 逐项确认训练入口、外部依赖及原始绘图程序 |
| 模型与输出 | [权重](checkpoints/batch03/locations.csv)、[预测](predictions/batch03/locations.csv)、[逐轮摘录](logs/batch03/epoch_summary.csv) 及 35 份原始逐轮 CSV | 9 份权重和 72 份 NPZ 有归档定位，未附二进制。verified 表示历史归档核验，record_only 的 27 份权重仅有登记。B_S42 逐轮日志和独立冻结配置未找到，待查训练机和备份，能否恢复未知 |
| 划分 | [训练视图](configs/batch03/training_views.csv) 按 run 连接，36 × 1440 条，含变体和重复使用。另见 [背景划分](configs/background_split.csv) | 视图条数不能当作独立原图数。开发、配对与回顾集用途分开，真实盲测另行管理 |
| 图表 | [图表索引](FIGURE_INDEX.md) 和第一批表格。本批 evaluation/batch03 下有表 1 背景计数、表 3 阈值、表 5 历史评价及机制分析，J_ 文件独立 | 原绘图命令、输出及校验值需逐项与最终稿核实并汇入总 README |
| 环境与复核 | [环境](environment/runtime.csv)、第二批环境记录和下方命令 | 仅核验归档，完整训练环境锁和端到端复现仍待确认 |
| 失败与未完成 | [缺口](GAPS.md)、false_splitting_decomposition.csv、train_dev_gap_and_strata.csv 记录误拆和泛化问题 | 保留负结果。J1、早期失败运行与中断记录待盘点，未按已完成处理 |

授权人员可按 archive_id 查包名，核对包大小和摘要后，按 member 取出指定文件并核对成员摘要。无路径或权限时请向保管人查询，勿公开受限目录和真实底片。

## 从逐项结果复核

predictions/batch03 下 dev_films 为每次 240 张开发图，weak104 为 104 个弱孔，blank_fp 为 40 张面板空白图，per_scene 为 1080 对场景。空白图与开发集定阈值用的 20 张图分开。E、G 的 wide_correct_single、pair_correct、exact_joint 取自历史 table1_E_G_scene_reconstruction.csv。四表为整理后的判定记录，不含原始检测框。核验从判定记录开始，不重新匹配检测框。

在 Windows 将 GitHub 仓库 ZIP 全部解压，进入 research_supplement，在地址栏输入 powershell 并回车。使用 Python 3.9 及以上标准库。

```powershell
py -3 -B code/batch03/verify_download.py
py -3 -B code/batch03/check_counts.py
```

第一条核对三批清单，前两批各 36 和 95 条，另校验两份清单自身。第三批文件见 [校验清单](SHA256SUMS_03)，清单自身除外。手工创建的总 README 未列入。第二条对照第一批 table1_per_seed_counts.csv 和本批 J_per_seed.csv，预期论文 561 项、J 51 项分别通过。若不一致，保留原文件，检查版本和换行。未对在线仓库、远端权重或完整训练流程作验证。
