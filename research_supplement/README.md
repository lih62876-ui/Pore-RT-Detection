# 焊缝射线图像气孔检测｜研究补充材料

**Pore_RT · 中文论文第二版 · 九批归档 · 2026-12-29**

本目录用于追溯弱气孔检测与近邻单双孔分辨实验。论文主分析采用受控模拟射线图像，使用灰度 384 × 384 输入和 D-FINE-N 检测器。冻结分析日期为 2026-12-18。后续实验与主分析分开报告。

**查论文结果**　[图表索引 CSV](figures/batch05/index.csv) · [正文表 3：开发集](figures/batch05/Tables/Table3.csv) · [正文表 5：单双孔](figures/batch05/Tables/Table5.csv) · [全部逐种子计数](evaluation/02_master_tables/table1_per_seed_counts.csv)

**查实验材料**　[归档及运行索引](data/07_nas_index.csv) · [训练划分](evaluation/07_splits.csv) · [已知问题与处理状态](GAPS.md)

主分析覆盖 11 个方案、每个方案 3 个训练种子。此目录支持核对已归档的统计量、逐项计数和图表。完整训练与推理还需取得授权数据、权重及匹配的工程环境。论文没有据此报告真实工业底片独立盲测性能。

**第九批**　[44 件清单](evaluation/09_manifest44.csv) · [历史六图生成依据](figures/09_generation.md) · [逐框匹配与复算](BATCH_09.md) · [120 锚点](evaluation/09_anchors.csv) · [空片](evaluation/09_blanks.csv) · [阈值](evaluation/09_thresholds.csv)

九批共 489 个登记文件，含 480 个内容文件和 9 份校验清单。README 单独维护。第 6 节给出当前版本的核验方法。批次报告和旧索引保留原始登记状态。

## 1. 原始数据与处理后数据

|需要查找的材料|入口与使用方法|
|---|---|
|模拟数据、回传包和历史来源|[32 个外部归档的大小与摘要](data/archive_check_06.csv)。包含不同用途的压缩包，不能当作 32 套独立数据。|
|包内文件|在[来源编号表](data/batch03/archives.csv)按 id 查询包名，再在[成员表](data/batch03/data_members.csv)按 archive_id 查相对路径、字节数和 SHA-256。该表覆盖部分归档。|
|训练样本与处理视图|[训练视图明细](configs/batch03/training_views.csv)记录图像、背景、增强变体和随机种子。用 run 连接[运行索引](configs/batch03/runs.csv)。|
|制图用模拟病例|[病例说明](figures/batch05/Plotting_Scripts/README_cases.md)和[像素及响应数据](figures/batch05/Plotting_Scripts/case_data/case_pixels.npz)仅供重绘选定病例。|

两轮本机核查见[文件核查](evaluation/local_scan_06.csv)和[压缩包成员复核](evaluation/member_check_06.csv)。32 个归档均有摘要匹配记录。完整原始影像、处理缓存和模型二进制未随本目录公开，长期存储位置及读取权限仍待保管人确认。获授权后，按登记包名取得副本，先核对大小与 SHA-256，再按 member 取出所需文件并比对成员摘要。Windows 可使用以下命令，将示例文件名替换为实际路径。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath "已授权的归档文件路径"
```

不得用同名但摘要不同的压缩包替代原件。真实底片、客户资料、账户信息及内部绝对路径留在受控位置。封存集只查既有分区登记，不开封、不读取标签、不计算内容摘要。

**数据核查**　[原始数据核对表](evaluation/07_raw_data.csv)和[宽单孔映射](evaluation/07_rt11_wide.csv)补充了 820 项图像及配套记录与 33 个宽单孔编号的核查。

## 2. 数据处理、训练、推理、评价与绘图代码

|环节|主要入口|
|---|---|
|模拟、移植及物理投影|[生成流程](code/batch02/S081/Pore_RT_Main_Simulation/prepare_main_simulation.py) · [投影](code/batch02/S081/Pore_RT_Main_Simulation/projection.py) · [数据加载](code/batch02/S081/Pore_RT_Main_Simulation/dataset.py)|
|训练与消融|[B/C 训练](code/batch02/BC/method/train_models.py) · [消融核心](code/batch05/ablation_core.py) · [H0/H/I 训练](code/batch02/HHI/method/train_pair.py) · [后续 J](code/batch02/J/method/train.py)|
|推理与逐项评价|[面板推理](code/batch02/PANEL/design/infer_panel.py) · [配对评价](code/batch02/HHI/method/evaluate_pair.py) · [检测框对齐](code/batch05/archive_match.py)|
|统计与制图|[逐项计数核查](code/batch03/check_counts.py) · [图表重绘入口](figures/batch05/replay.py) · [制表程序](figures/batch05/Plotting_Scripts/tables.py)|

源码来源和原文件名分别见[第二批](code/batch02/sources.csv)、[第四批](code/batch04/sources.csv)、[第五批](code/batch05/sources.csv)。同名脚本可能属于不同实验阶段。训练前应在独立副本按原目录恢复匹配版本，核实第三方许可和本地改动。[训练与推理参数示例](BATCH_02.md)需配合对应的原工程、预检文件和数据使用。禁止直接向历史结果目录写入。

[工程清单](code/08_inventory.csv) · [源码恢复与 H 方案运行步骤](code/08_workflow.md) · [训练锁复核](configs/08_locks.csv)

**工程核查范围**　[RT10 复查记录](evaluation/07_review.csv)对应 31 个提示。265 个 Python 文件与 14 个 Shell 文件通过语法检查，另有 44 个文件仅核对摘要。[运行环境检查](evaluation/07_rt11_runtime.csv)验证了 CPU 算子。依赖和[历史路径](evaluation/07_rt11_paths.csv)仍需逐入口确认。

## 3. 权重、日志、预测及实验配置

主分析使用种子 42、142、242。[方法登记](configs/01_methods_and_configs/methods_registry.csv)列出各方案实现与模型规模，[冻结配置](configs/batch02/frozen.json)含 38 条记录和重复引用。按方案、种子、阶段及权重摘要识别一次运行。

|方案|实验内容|
|---|---|
|B、C、D|B 为普通气孔移植基线，C 为物理投影，D 在 C 的基础上引入宽单孔样本。|
|E、E1、F|E 与 E1 比较局部对比度增强的不同初始化，F 联合物理投影和浅层增强。|
|G、H0、H|G 加入中心热图监督，H0 为配对训练对照，H 加入单双孔辨别辅助监督。|
|N60-B、I|N60-B 将训练背景从 15 个扩充到 60 个，I 再叠加浅层增强。|
|扩展实验|早期 J1、J2、K 和 J-P3 各 3 个模型。J-P3 对应第三批 J。新的 J1-B（MBQS）另行跟踪。|

[归档索引](data/07_nas_index.csv)按 category 和 id 查询。243 项登记包含本节的权重、训练记录、预测和第 1 节的 32 个归档。其中 242 项标记 MATCH，B_S42 损失标记 RECOVERED_RT09。归档与成员分别登记。

|材料|当前覆盖范围|文件与来源|
|---|---|---|
|模型权重|主分析 33 份、扩展 12 份最终权重，另有 COCO 初始化权重 1 份。全部有摘要匹配记录。|[模型来源](checkpoints/batch05/models.csv) · [本机核查表](checkpoints/weight_check_06.csv) · [其他检查点](checkpoints/batch05/other_checkpoints.csv)|
|逐轮训练记录|主分析 33 份、扩展 12 份、早期 9 份，共 54 份、3,240 行。|[汇总表](logs/batch05/epochs.csv)含 3,180 行，另读 [B_S42 的 60 行](logs/07_B_S42.csv)。[来源登记](logs/training_index_06.csv)中的 18 份独立 CSV 已纳入汇总。|
|预测|主分析 78 条、扩展 33 条。84 条直接匹配，早期 J1、J2、K 的 27 条通过归档成员匹配。|[归档与成员](predictions/batch05/index.csv) · [本机核查表](predictions/prediction_check_06.csv)|
|实验配置|按运行编号与种子对应。B_S42 独立配置与此前冻结配置表分开保存。|[独立配置](configs/07_B_S42.json) · [回传证据](evaluation/07_evidence.csv)|

合并训练记录时，为独立损失表指定 run_scope 为 paper_v2、run_arm 为 B、run_seed 为 42，再按 epoch 对齐共有列。旧索引中的 file_match 表示独立文件匹配，member_match 表示压缩包和成员均匹配，pending 仅表示当次未确认。

## 4. 训练、开发与评价数据对应关系

|分区|背景数|图像或场景|使用方式|
|---|---:|---|---|
|N15 移植与投影|15|各 360 个图像 ID|每轮 1,440 个训练视图。宽孔版本为 393 个 ID。|
|N60 移植|60|1,440 个图像 ID|包含原有 15 个背景及 45 个新增背景。|
|模拟开发集|20|240 张图，420 孔，含 104 个已登记弱孔|20 张空白图用于各模型各种子阈值校准，总误报不超过 20 个。另在全部开发图比较 FROC。|
|近邻配对面板|40|1,080 对真双孔与宽单孔，加 40 张共享空白图，共 2,200 张|双孔完整定位和宽单孔误拆分别统计，同时正确要求同一对两侧均判对。|
|历史回顾确认|40|480 张图，840 孔|沿用开发阈值，与配对面板共享背景及部分输入，不作为独立盲测。|

[表 1](figures/batch05/Tables/Table1.csv)区分图像 ID 与去重后的输入。[背景编号](configs/background_split.csv)和[交集表](configs/batch04/overlap.csv)显示训练与开发、面板的登记背景 ID 无交集。真实工件归属和授权须另核。

[冻结分析规则](configs/batch04/analysis_lock.json)采用中心距离除以孔半径不超过 1 的一对一匹配。复查可从[逐图结果](predictions/batch03/dev_films.csv)、[弱孔判定](predictions/batch03/weak104.csv)、[配对场景](predictions/batch03/per_scene.csv)及[面板空白图](predictions/batch03/blank_fp.csv)开始。表 3 的开发全图误报和表 5 的面板空白误报分母不同，例如 N60-B 分别为 0.926 与 1.450 个/图。

**划分核查**　[45 组清单](evaluation/07_splits.csv)中 [主分析与 J-P3 的 36 组](configs/batch04/run_audit.csv)有第三批基准。J1、J2、K 的 9 组与同名训练登记表摘要匹配，尚缺 JK 压缩包逐图映射。[18 组视图核对](evaluation/07_rt11_coverage.csv)每组覆盖 1,440 个训练 ID。[开发集](evaluation/07_dev.csv)与训练集在已核编号中未见交叉。尚未完成全量像素排重，封存集未开启。

## 5. 论文图表与原始数值

正文 9 图、9 表，补充 2 图、3 表。下列编号对应中文第二版。旧版[六图五表索引](FIGURE_INDEX.md)仅供追溯，不能混用编号。例：开发集 FROC 在本版为图 5，在旧索引为 F2。

[机器可读索引](figures/batch05/index.csv) · [绘图说明](figures/batch05/README.md) · [多格式原件及摘要](figures/batch05/archive_hashes.csv) · [历史重绘记录](figures/batch05/verification.csv)

以下命令在本目录、已配置依赖的 Python 环境运行。每条命令会生成同组的全部图或表。展开条目可查看脚本、输入、预期输出路径及归档 SHA-256。输出路径相对于新建的重绘结果目录。原始文件名可点击下载或预览。

### 正文图

<details>
<summary>图 1　固定预算与评价路径</summary>

- 脚本 [design_figures.py](figures/batch05/Plotting_Scripts/design_figures.py)
- 输入 [analysis_lock.json](figures/batch05/Evidence_Index/frozen/analysis_lock.json) · [dataset_splits_audit.csv](figures/batch05/Evidence_Index/frozen/dataset_splits_audit.csv) · [table1_operating_points.csv](figures/batch05/Evidence_Index/frozen/table1_operating_points.csv)
- 命令 `python figures/batch05/replay.py design_figures`
- 预期输出 [Figures/Fig1.png](figures/batch05/Figures/Fig1.png)
- SHA-256 `f9f3135fc202e4675ec7cb89103888f173de861c2b8d108ca1dc468858ef8550`

</details>

<details>
<summary>图 2　普通移植和物理投影剖面</summary>

- 脚本 [plot_cases.py](figures/batch05/Plotting_Scripts/plot_cases.py)
- 输入 [cases.json](figures/batch05/Plotting_Scripts/case_data/cases.json) · [case_pixels.npz](figures/batch05/Plotting_Scripts/case_data/case_pixels.npz) · [Fig2_profiles.csv](figures/batch05/Plotting_Scripts/case_data/Fig2_profiles.csv)
- 命令 `python figures/batch05/replay.py plot_cases`
- 预期输出 [Figures/Fig2.png](figures/batch05/Figures/Fig2.png)
- SHA-256 `38b46faa97bf036ca8654ccf7ced1585c0d65b01834da3f25033b4c14a0040c7`

</details>

<details>
<summary>图 3　检测器结构及干预位置</summary>

- 脚本 [design_figures.py](figures/batch05/Plotting_Scripts/design_figures.py)
- 输入 [analysis_lock.json](figures/batch05/Evidence_Index/frozen/analysis_lock.json) · [methods_registry.csv](figures/batch05/Evidence_Index/frozen/methods_registry.csv)
- 命令 `python figures/batch05/replay.py design_figures`
- 预期输出 [Figures/Fig3.png](figures/batch05/Figures/Fig3.png)
- SHA-256 `d2fdd77fcb510db3381484a66b010ecde28754a788551568d43401bc0a552c92`

</details>

<details>
<summary>图 4　配对双孔和宽单孔九格面板</summary>

- 脚本 [plot_cases.py](figures/batch05/Plotting_Scripts/plot_cases.py)
- 输入 [cases.json](figures/batch05/Plotting_Scripts/case_data/cases.json) · [case_pixels.npz](figures/batch05/Plotting_Scripts/case_data/case_pixels.npz) · [Fig4_profiles.csv](figures/batch05/Plotting_Scripts/case_data/Fig4_profiles.csv)
- 命令 `python figures/batch05/replay.py plot_cases`
- 预期输出 [Figures/Fig4.png](figures/batch05/Figures/Fig4.png)
- SHA-256 `fbfa10603c99ba56d888c1440ee4c5aa02d2b35c57b5a4483d8aeded156893de`

</details>

<details>
<summary>图 5　开发集全孔及弱孔 FROC</summary>

- 脚本 [statistics_figures.py](figures/batch05/Plotting_Scripts/statistics_figures.py)
- 输入 [table3_curve_coordinates.csv](figures/batch05/Evidence_Index/frozen/table3_curve_coordinates.csv) · [table3_froc_all_arms.csv](figures/batch05/Evidence_Index/frozen/table3_froc_all_arms.csv)
- 命令 `python figures/batch05/replay.py statistics_figures`
- 预期输出 [Figures/Fig5.png](figures/batch05/Figures/Fig5.png)
- SHA-256 `c2c59c1d72c14c69fef7c7390d82312c6859db5e3645eca51386a71c88ad2bcb`

</details>

<details>
<summary>图 6　同种子配对效应与区间</summary>

- 脚本 [statistics_figures.py](figures/batch05/Plotting_Scripts/statistics_figures.py)
- 输入 [table2_paired_deltas_and_interactions.csv](figures/batch05/Evidence_Index/frozen/table2_paired_deltas_and_interactions.csv)
- 命令 `python figures/batch05/replay.py statistics_figures`
- 预期输出 [Figures/Fig6.png](figures/batch05/Figures/Fig6.png)
- SHA-256 `5f8ae68ebd435c2ac09a5e605634bb762a41a60b9ae712b076a55dc428e00d60`

</details>

<details>
<summary>图 7　完整定位、误拆与同时正确</summary>

- 脚本 [statistics_figures.py](figures/batch05/Plotting_Scripts/statistics_figures.py)
- 输入 [table1_all_11_arms_frozen.csv](figures/batch05/Evidence_Index/frozen/table1_all_11_arms_frozen.csv) · [false_splitting_decomposition.csv](figures/batch05/Evidence_Index/frozen/false_splitting_decomposition.csv)
- 命令 `python figures/batch05/replay.py statistics_figures`
- 预期输出 [Figures/Fig7.png](figures/batch05/Figures/Fig7.png)
- SHA-256 `f58bd91a54116ba36872341f396ecb8af0dbc0c79d45f4e73b3bf32be830d0cb`

</details>

<details>
<summary>图 8　间距与模糊分层</summary>

- 脚本 [statistics_figures.py](figures/batch05/Plotting_Scripts/statistics_figures.py)
- 输入 [table4_nine_grid_and_subgroups.csv](figures/batch05/Evidence_Index/frozen/table4_nine_grid_and_subgroups.csv)
- 命令 `python figures/batch05/replay.py statistics_figures`
- 预期输出 [Figures/Fig8.png](figures/batch05/Figures/Fig8.png)
- SHA-256 `6fcaf4af990531411e39e68aaad8e38f71397810b77e80cc874945bec7d8557d`

</details>

<details>
<summary>图 9　孤立弱孔与空白的特征变化</summary>

- 脚本 [plot_cases.py](figures/batch05/Plotting_Scripts/plot_cases.py)
- 输入 [cases.json](figures/batch05/Plotting_Scripts/case_data/cases.json) · [case_pixels.npz](figures/batch05/Plotting_Scripts/case_data/case_pixels.npz) · [feature_measurements.csv](figures/batch05/Plotting_Scripts/case_data/feature_measurements.csv)
- 命令 `python figures/batch05/replay.py plot_cases`
- 预期输出 [Figures/Fig9.png](figures/batch05/Figures/Fig9.png)
- SHA-256 `7acfaee99a22c5116ac7c064c21c2bca519bff239a82b76d9c8633a4b372d6e0`

</details>

### 补充图

<details>
<summary>图 S1　双孔、误拆和多孔定性病例</summary>

- 脚本 [plot_cases.py](figures/batch05/Plotting_Scripts/plot_cases.py)
- 输入 [cases.json](figures/batch05/Plotting_Scripts/case_data/cases.json) · [case_pixels.npz](figures/batch05/Plotting_Scripts/case_data/case_pixels.npz) · [candidate_scores.csv](figures/batch05/Plotting_Scripts/case_data/candidate_scores.csv) · [matched_outcomes.csv](figures/batch05/Plotting_Scripts/case_data/matched_outcomes.csv)
- 命令 `python figures/batch05/replay.py plot_cases`
- 预期输出 [Figures/Fig10.png](figures/batch05/Figures/Fig10.png)
- SHA-256 `2bef127f9c2019ec0c8d3433a5fba6727fddf6751d25a5b93985930a8b24b84d`

</details>

<details>
<summary>图 S2　两个双因素交互</summary>

- 脚本 [statistics_figures.py](figures/batch05/Plotting_Scripts/statistics_figures.py)
- 输入 [table1_all_11_arms_frozen.csv](figures/batch05/Evidence_Index/frozen/table1_all_11_arms_frozen.csv) · [table2_paired_deltas_and_interactions.csv](figures/batch05/Evidence_Index/frozen/table2_paired_deltas_and_interactions.csv)
- 命令 `python figures/batch05/replay.py statistics_figures`
- 预期输出 [Figures/Fig11.png](figures/batch05/Figures/Fig11.png)
- SHA-256 `39b70d095c3cdc0435b38cfd3812ea145a9f6f7dc0de5b3eff508192cef30a3d`

</details>

### 正文表

<details>
<summary>表 1　模拟数据的分区、图像构成及训练复用程度</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [unique.json](figures/batch05/Evidence_Index/unique.json) · [dataset_splits_audit.csv](figures/batch05/Evidence_Index/frozen/dataset_splits_audit.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table1.csv](figures/batch05/Tables/Table1.csv)
- SHA-256 `a248e599902d485a7a7e06907190bc87492cded291a8be9173ed6915833032db`

</details>

<details>
<summary>表 2　检测器、增补方式及预定比较对象</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [methods_registry.csv](figures/batch05/Evidence_Index/frozen/methods_registry.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table2.csv](figures/batch05/Tables/Table2.csv)
- SHA-256 `e8cffa8cea4ce1c518f4a276330de143b0e9b1e50382c89169457699ebd74169`

</details>

<details>
<summary>表 3　冻结工作点的开发集检测性能</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [table1_all_11_arms_frozen.csv](figures/batch05/Evidence_Index/frozen/table1_all_11_arms_frozen.csv) · [table1_per_seed_counts.csv](figures/batch05/Evidence_Index/frozen/table1_per_seed_counts.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table3.csv](figures/batch05/Tables/Table3.csv)
- SHA-256 `bf9fd8a3e06b8ed52b4196ee50d39a7f8ecf54280a5035916840e3b9e3ea9479`

</details>

<details>
<summary>表 4　开发全图等误报预算下的总体与弱孔召回率</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [table3_froc_all_arms.csv](figures/batch05/Evidence_Index/frozen/table3_froc_all_arms.csv) · [table3_thresholds.csv](figures/batch05/Evidence_Index/frozen/table3_thresholds.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table4.csv](figures/batch05/Tables/Table4.csv)
- SHA-256 `95362a6c12fda3707178b5d1d407e2e0e18df213159d5e11c403bc9fe7e8d85c`

</details>

<details>
<summary>表 5　同背景真双孔与宽单孔的配对评价</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [table1_all_11_arms_frozen.csv](figures/batch05/Evidence_Index/frozen/table1_all_11_arms_frozen.csv) · [table1_per_seed_counts.csv](figures/batch05/Evidence_Index/frozen/table1_per_seed_counts.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table5.csv](figures/batch05/Tables/Table5.csv)
- SHA-256 `522b237622d6bdfd924b06db5b6964df607dc58094fd13cb0adc04d2723c3518`

</details>

<details>
<summary>表 6　冻结工作点的主要配对差及背景聚类区间</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [table2_paired_deltas_and_interactions.csv](figures/batch05/Evidence_Index/frozen/table2_paired_deltas_and_interactions.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table6.csv](figures/batch05/Tables/Table6.csv)
- SHA-256 `79cc91e83027751d1ac40a9d7cae3cb312a9ae9a509bee8a4515bef9566b1cce`

</details>

<details>
<summary>表 7　增补方式和背景多样性与浅层增强的交互</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [table2_paired_deltas_and_interactions.csv](figures/batch05/Evidence_Index/frozen/table2_paired_deltas_and_interactions.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table7.csv](figures/batch05/Tables/Table7.csv)
- SHA-256 `cda84a630ace3f9d9170a6d38186d6330c051dc415b461496873222b5b5f623d`

</details>

<details>
<summary>表 8　训练与部署参数量、估算计算量及单图推理时间</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [methods_registry.csv](figures/batch05/Evidence_Index/frozen/methods_registry.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table8.csv](figures/batch05/Tables/Table8.csv)
- SHA-256 `f7c6a03cd9742e40a9e721658b38c79881b64bc37237765b3e28c427e07487d6`

</details>

<details>
<summary>表 9　冻结开发阈值在 40 个背景上的回顾性评价</summary>

- 脚本 [tables.py](figures/batch05/Plotting_Scripts/tables.py)
- 输入 [table5_confirmation40_and_early_baselines.csv](figures/batch05/Evidence_Index/frozen/table5_confirmation40_and_early_baselines.csv)
- 命令 `python figures/batch05/replay.py tables`
- 预期输出 [Tables/Table9.csv](figures/batch05/Tables/Table9.csv)
- SHA-256 `f8dd330c7cbe5b75ee8678ca46d15766573d27777f3ab2b5c441727fab3d0ffb`

</details>

### 补充表

<details>
<summary>表 S1　冻结配对差及方向</summary>

- 脚本 [weak_background.py](figures/batch05/Plotting_Scripts/weak_background.py)
- 输入 [table2_paired_deltas_and_interactions.csv](figures/batch05/Evidence_Index/frozen/table2_paired_deltas_and_interactions.csv)
- 命令 `python figures/batch05/replay.py weak_background`
- 预期输出 [Supplementary/Table_S1_directions.csv](figures/batch05/Supplementary/Table_S1_directions.csv)
- SHA-256 `ffbc8bd9a84b7ddc6b10d762ab59a4d100fb1fc05652d8ca6339ed8ca50110ce`

</details>

<details>
<summary>表 S2　同锚点间距与模糊</summary>

- 脚本 [spacing_sensitivity.py](figures/batch05/Plotting_Scripts/spacing_sensitivity.py)
- 输入 [paired_conditions.csv](figures/batch05/Evidence_Index/paired_conditions.csv) · [analysis_lock.json](figures/batch05/Evidence_Index/frozen/analysis_lock.json)
- 命令 `python figures/batch05/replay.py spacing_sensitivity`
- 预期输出 [Supplementary/spacing_sensitivity.csv](figures/batch05/Supplementary/spacing_sensitivity.csv)
- SHA-256 `13fa00223c59fac59c4d738ffff54611ee90ae03c12c7b2f2ed1be43145c4764`

</details>

<details>
<summary>表 S3　逐背景弱孔变化</summary>

- 脚本 [weak_background.py](figures/batch05/Plotting_Scripts/weak_background.py)
- 输入 [weak_matches.csv](figures/batch05/Evidence_Index/weak_matches.csv) · [analysis_lock.json](figures/batch05/Evidence_Index/frozen/analysis_lock.json)
- 命令 `python figures/batch05/replay.py weak_background`
- 预期输出 [Supplementary/Table_S3_weak_by_background.csv](figures/batch05/Supplementary/Table_S3_weak_by_background.csv)
- SHA-256 `78d322c137d560ed15c5ffe77d6e718e59e002a5499bbca370fd68cb2ce2475c`

</details>

## 6. 软件环境与复现步骤

[P40 软件版本与独立重建步骤](environment/08_setup.md) · [第八批工程覆盖范围](BATCH_08.md)

### 当前九批合并版核验

下载仓库 ZIP 并解压，进入 research_supplement，在地址栏输入 powershell 后回车。复制以下整段，使用 Python 3 标准库只读核验。成功时显示 `OK 489 registered files including 9 manifests`。此检查不读取外部归档，也不运行模型。

第一批清单保留 GAPS.md 的初版摘要。下方程序先检查九份清单，再对 GAPS.md 使用本版 SHA-256，其余文件沿用原摘要。单独运行旧版 code/verify.py、check_archive.py 或第一批清单会报告 GAPS.md 差异。若当前命令报错，请检查下载版本、遗漏及换行变化，不要重新生成摘要覆盖原记录。

```powershell
@'
from pathlib import Path
from hashlib import sha256
def check(data, expected, label):
    if sha256(data).hexdigest() != expected:
        raise SystemExit('Mismatch: ' + label)
manifests = {'SHA256SUMS': '37d3a3dc25d402f119e43d7144882aac6a1a6e8f2920773bfabf70272954199f',
             'SHA256SUMS_02': '2bd76d61ae2dd1d876af6c748c25a8eb7d9dd330b88c3085f5449171d785eae9',
             'SHA256SUMS_03': '694f109da2ae343059449686d26961225988977642ed9d0f38a023bcbbc83cc8',
             'SHA256SUMS_04': 'd404ccf9e5e5248218d79531bd3701c5914ecff04427b58989c28dd4821faabe',
             'SHA256SUMS_05': '34f93a12b2bbf6b5567aa404ca26d03726aa84632d357600016b8fa09bb4b030',
             'SHA256SUMS_06': '45dd73761c9876262d9da5242f63a6f1df138fe8969e0c9bceb693517101d9c6',
             'SHA256SUMS_07': '2bf51c69b38b3c90c87bac4e2cd045851e006ccda6ad9709bcf6083f6f4251ea',
             'SHA256SUMS_08': '2d4c9d59dbebe078efc8b7f84abf360cbf125b1bf5dfbc2695f1c435e65b6f9c',
             'SHA256SUMS_09': '8510e3e68c58b1aa45194be6225fe72767bc949e97b9d34b4e938d2598298cc7'}
seen = set()
for name, digest in manifests.items():
    raw = Path(name).read_bytes()
    check(raw, digest, name)
    for line in raw.decode('utf-8-sig').splitlines():
        expected, rel = line.split('  ', 1)
        if rel in seen:
            raise SystemExit('Duplicate: ' + rel)
        seen.add(rel)
        data = Path(rel).read_bytes()
        if rel == 'GAPS.md':
            expected = 'c1db81f5e55b35743e49e2011f223fe644f5f56242505169b914e71189eb00bf'

        check(data, expected, rel)
if len(seen) != 480 or 'GAPS.md' not in seen:
    raise SystemExit('Unexpected file count')
print('OK 489 registered files including 9 manifests')
'@ | py -3 -B -
```

### 按需核对实验统计

在同一目录运行下表命令。各脚本只核对所属批次的固定输入。第五、六批脚本读取原汇总中的 53 份日志，独立补回的 B_S42 由上方九批命令核验。

|PowerShell 命令|核查范围|
|---|---|
|`py -3 -B -c "import runpy; runpy.run_path('evaluation/replay.py')['audit']()"`|187 项均值|
|`py -3 -B evaluation/check_tables.py`|早期 T3–T5 汇总|
|`py -3 -B code/batch02/verify_batch.py`|89 个历史脚本与 38 条配置记录|
|`py -3 -B code/batch03/check_counts.py`|主分析 561 项及 J-P3 的 51 项计数|
|`py -3 -B verify_batch05.py`|98 个文件摘要及图表、模型、预测、日志登记|
|`py -3 -B evaluation/verify_06.py`|26 个文件摘要、逐轮记录、外部归档、模型与预测计数|

### 从归档数值重绘图表

[绘图环境](environment/batch05/requirements-replay.txt)记录 Windows、Python 3.12.7 上的依赖，优先使用 Arial 字体。用以下命令创建独立环境，不改动历史文件。若某个版本无法安装，应保留报错和实际版本。

```powershell
$envDir = Join-Path $env:TEMP ("PoreRT-" + [guid]::NewGuid().ToString())
py -3.12 -m venv $envDir
$python = Join-Path $envDir "Scripts\python.exe"
& $python -m pip install -r environment/batch05/requirements-replay.txt
& $python -B figures/batch05/replay.py all
```

脚本将生成物和 `verification.csv` 写入 `research_reproduced` 下的新目录。原归档的 Windows 记录为 23 项字节一致。另一次 Linux 复核使用 NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0、Matplotlib 3.10.8、Pillow 13.0.0，9 张正文表逐字节一致，3 张补表单元格一致，图像复核未通过，脚本以非零状态退出，详见 [GAPS.md](GAPS.md)。重绘使用既有统计和病例，不运行训练或重新选例。

训练环境另见[运行版本](environment/runtime.csv)和[依赖来源](environment/batch04/sources.csv)。早期 CPU、D-FINE GPU 和图表复核环境分开管理。

## 7. 已知问题、失败实验与待补材料

[已知问题与处理状态](GAPS.md)列出已解决、部分解决和未解决事项，附失败证据及负结果。引用数据时请区分文件完整性、实验可运行性与独立验证。

## 附录 · 九批交付记录

|批次|文件数（含清单）|材料说明|清单|
|---|---:|---|---|
|01|37|[早期图表与汇总](FIGURE_INDEX.md) · [问题跟踪](GAPS.md)|[SHA256SUMS](SHA256SUMS)|
|02|96|[代码与配置](BATCH_02.md)|[SHA256SUMS_02](SHA256SUMS_02)|
|03|61|[训练、逐图及逐场景评价](BATCH_03.md)|[SHA256SUMS_03](SHA256SUMS_03)|
|04|76|[历史代码、划分审计与恢复清单](BATCH_04.md)|[SHA256SUMS_04](SHA256SUMS_04)|
|05|99|[中文第二版图表、脚本及扩展实验](BATCH_05.md)|[SHA256SUMS_05](SHA256SUMS_05)|
|06|27|[本机核查与新增逐轮日志](BATCH_06.md)|[SHA256SUMS_06](SHA256SUMS_06)|
|07|20|[NAS 核查、补回日志与配置、数据划分及工程检查](BATCH_07.md)|[SHA256SUMS_07](SHA256SUMS_07)|
|08|15|[工程源码、训练锁及环境快照](BATCH_08.md)|[SHA256SUMS_08](SHA256SUMS_08)|
|09|58|[原始清单、六图依据、逐框配对及阈值复核](BATCH_09.md)|[SHA256SUMS_09](SHA256SUMS_09)|
