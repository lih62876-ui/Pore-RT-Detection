# 焊缝射线图像气孔检测｜研究补充材料

**Pore_RT · 中文论文第二版 · 六批归档 · 2026-12-28**

本目录用于追溯弱气孔检测与近邻单双孔分辨实验。论文主分析采用受控模拟射线图像，使用灰度 384 × 384 输入和 D-FINE-N 检测器。冻结分析日期为 2026-12-18。后续实验与主分析分开报告。

**查论文结果**　[图表索引 CSV](figures/batch05/index.csv) · [正文表 3：开发集](figures/batch05/Tables/Table3.csv) · [正文表 5：单双孔](figures/batch05/Tables/Table5.csv) · [全部逐种子计数](evaluation/02_master_tables/table1_per_seed_counts.csv)

**查实验材料**　[数据归档](data/archive_check_06.csv) · [模型权重](checkpoints/weight_check_06.csv) · [逐轮日志](logs/training_index_06.csv) · [预测结果](predictions/prediction_check_06.csv) · [划分](configs/batch04/dataset_splits_audit.csv)

> 六批材料共 396 个登记文件，另有本说明。归档批次只表示材料提交顺序。主分析为 11 个方案 × 3 个种子，共 33 个模型。可在本地核验已有计数、表格和归档文件。完整训练复跑仍需授权数据、原工程、模型和环境。未据此报告真实工业底片的独立盲测性能。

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

## 2. 数据处理、训练、推理、评价与绘图代码

|环节|主要入口|
|---|---|
|模拟、移植及物理投影|[生成流程](code/batch02/S081/Pore_RT_Main_Simulation/prepare_main_simulation.py) · [投影](code/batch02/S081/Pore_RT_Main_Simulation/projection.py) · [数据加载](code/batch02/S081/Pore_RT_Main_Simulation/dataset.py)|
|训练与消融|[B/C 训练](code/batch02/BC/method/train_models.py) · [消融核心](code/batch05/ablation_core.py) · [H0/H/I 训练](code/batch02/HHI/method/train_pair.py) · [后续 J](code/batch02/J/method/train.py)|
|推理与逐项评价|[面板推理](code/batch02/PANEL/design/infer_panel.py) · [配对评价](code/batch02/HHI/method/evaluate_pair.py) · [检测框对齐](code/batch05/archive_match.py)|
|统计与制图|[逐项计数核查](code/batch03/check_counts.py) · [图表重绘入口](figures/batch05/replay.py) · [制表程序](figures/batch05/Plotting_Scripts/tables.py)|

源码来源和原文件名分别见[第二批](code/batch02/sources.csv)、[第四批](code/batch04/sources.csv)、[第五批](code/batch05/sources.csv)。同名脚本可能属于不同实验阶段。训练前应在独立副本按原目录恢复匹配版本，核实第三方许可和本地改动。[训练与推理参数示例](BATCH_02.md)需配合对应的原工程、预检文件和数据使用。禁止直接向历史结果目录写入。

## 3. 权重、日志、预测及实验配置

主分析使用种子 42、142、242。[方法登记](configs/01_methods_and_configs/methods_registry.csv)列出各方案实现与模型规模，[冻结配置](configs/batch02/frozen.json)含 38 条记录和重复引用。按方案、种子、阶段及权重摘要识别一次运行。

|方案|实验内容|
|---|---|
|B、C、D|B 为普通气孔移植基线，C 为物理投影，D 在 C 的基础上引入宽单孔样本。|
|E、E1、F|E 与 E1 比较局部对比度增强的不同初始化，F 联合物理投影和浅层增强。|
|G、H0、H|G 加入中心热图监督，H0 为配对训练对照，H 加入单双孔辨别辅助监督。|
|N60-B、I|N60-B 将训练背景从 15 个扩充到 60 个，I 再叠加浅层增强。|
|扩展实验|早期 J1、J2、K 和 J-P3 各 3 个模型。J-P3 对应第三批 J。新的 J1-B（MBQS）另行跟踪。|

|材料|本机核查结果|查阅入口|
|---|---|---|
|45 个最终模型|论文主分析 33 个，扩展 12 个。B、C、D 共 9 个已匹配，余下主分析 24 个、扩展 12 个待核实。COCO 初始化权重另计，已匹配。|[模型来源](checkpoints/batch05/models.csv) · [最新状态](checkpoints/weight_check_06.csv) · [其他检查点](checkpoints/batch05/other_checkpoints.csv)|
|53 份逐轮日志|主分析 32 份、扩展 12 份、早期 9 份，共 3,180 行。B 种子 42 缺逐轮记录。第六批补齐的 18 份独立 CSV 已计入汇总。|[逐份文件与摘要](logs/training_index_06.csv) · [合并明细](logs/batch05/epochs.csv)|
|111 条预测登记|论文 78 条，扩展 33 条。84 条直接匹配，27 条由早期 J1/J2/K 的回传包逐项匹配。|[归档与成员](predictions/batch05/index.csv) · [最新状态](predictions/prediction_check_06.csv)|

`file_match` 表示本机独立文件摘要一致，`member_match` 表示归档和成员摘要均一致，`pending` 表示本轮未确认。核对结果来自归档时的本机记录，不能证明服务器当前仍然保留每个文件。较早批次中的缺口说明保留作历史记录。

## 4. 训练、开发与评价数据对应关系

|分区|背景数|图像或场景|使用方式|
|---|---:|---|---|
|N15 移植与投影|15|各 360 个图像 ID|每轮 1,440 个训练视图。宽孔版本为 393 个 ID。|
|N60 移植|60|1,440 个图像 ID|包含原有 15 个背景及 45 个新增背景。|
|模拟开发集|20|240 张图，420 孔，含 104 个已登记弱孔|20 张空白图用于各模型各种子阈值校准，总误报不超过 20 个。另在全部开发图比较 FROC。|
|近邻配对面板|40|1,080 对真双孔与宽单孔，加 40 张共享空白图，共 2,200 张|双孔完整定位和宽单孔误拆分别统计，同时正确要求同一对两侧均判对。|
|历史回顾确认|40|480 张图，840 孔|沿用开发阈值，与配对面板共享背景及部分输入，不作为独立盲测。|

[表 1](figures/batch05/Tables/Table1.csv)区分图像 ID 与去重后的输入。[背景编号](configs/background_split.csv)和[交集表](configs/batch04/overlap.csv)显示训练与开发、面板的登记背景 ID 无交集。[36 次运行核对](configs/batch04/run_audit.csv)覆盖主分析及 J-P3，未覆盖早期 J1/J2/K 的 9 次扩展运行。真实工件归属和授权须另核。

[冻结分析规则](configs/batch04/analysis_lock.json)采用中心距离除以孔半径不超过 1 的一对一匹配。复查可从[逐图结果](predictions/batch03/dev_films.csv)、[弱孔判定](predictions/batch03/weak104.csv)、[配对场景](predictions/batch03/per_scene.csv)及[面板空白图](predictions/batch03/blank_fp.csv)开始。表 3 的开发全图误报和表 5 的面板空白误报分母不同，例如 N60-B 分别为 0.926 与 1.450 个/图。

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

### 快速核查下载副本

从仓库主页选择 **Code → Download ZIP**，解压后进入 `research_supplement`。在 Windows 文件资源管理器地址栏输入 `powershell` 并回车。以下脚本只读归档，不加载模型。建议使用 Python 3.12，核查部分仅用标准库。其他系统可将 `py -3` 换为 `python3`。

```powershell
py -3 -B evaluation/batch04/check_archive.py
py -3 -B verify_batch05.py
py -3 -B evaluation/verify_06.py
py -3 -B code/batch03/check_counts.py
py -3 -B code/batch02/verify_batch.py
py -3 -B code/verify.py
```

|程序|预期结果|
|---|---|
|check_archive.py|前四批 270/270。该脚本不统计第五、六批。|
|verify_batch05.py|98 个文件摘要、23 项输出、45 个最终模型登记、111 条预测、53 份日志。|
|verify_06.py|26 个文件摘要、53 份逐轮记录、32 个外部归档登记及模型和预测计数。|
|check_counts.py|主分析 33 × 17 = 561 项分子、分母与表格一致，J-P3 另核 51 项。|
|verify_batch.py|89 个历史脚本、38 条配置记录。|
|code/verify.py|187 项均值及早期 T3–T5 汇总核查通过。|

### 核验六批文件清单

396 个登记文件包括 390 个内容文件和 6 份校验清单。本 README 单独维护。下面的 PowerShell 命令先核对各清单本身，再逐个核对其登记的文件。若失败，先保留副本并查明版本、遗漏和换行差异，不要直接重新生成摘要。

```powershell
$manifests = @{
    'SHA256SUMS' = '37d3a3dc25d402f119e43d7144882aac6a1a6e8f2920773bfabf70272954199f'
    'SHA256SUMS_02' = '2bd76d61ae2dd1d876af6c748c25a8eb7d9dd330b88c3085f5449171d785eae9'
    'SHA256SUMS_03' = '694f109da2ae343059449686d26961225988977642ed9d0f38a023bcbbc83cc8'
    'SHA256SUMS_04' = 'd404ccf9e5e5248218d79531bd3701c5914ecff04427b58989c28dd4821faabe'
    'SHA256SUMS_05' = '34f93a12b2bbf6b5567aa404ca26d03726aa84632d357600016b8fa09bb4b030'
    'SHA256SUMS_06' = '45dd73761c9876262d9da5242f63a6f1df138fe8969e0c9bceb693517101d9c6'
}
$seen = @{}
foreach ($name in $manifests.Keys) {
    if ((Get-FileHash -LiteralPath $name -Algorithm SHA256 -ErrorAction Stop).Hash -ne $manifests[$name]) {
        throw "Check manifest $name"
    }
    foreach ($line in (Get-Content -LiteralPath $name -Encoding UTF8 -ErrorAction Stop)) {
        $pair = $line -split '  ', 2
        $file = $pair[1]
        if ($seen.ContainsKey($file)) { throw "Duplicate $file" }
        if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $pair[0]) {
            throw "Check file $file"
        }
        $seen[$file] = $true
    }
}
if ($seen.Count -ne 390) { throw "Check file count" }
Write-Output "OK 396 registered files including 6 manifests"
```

### 从归档数值重绘图表

[绘图环境](environment/batch05/requirements-replay.txt)记录 Windows、Python 3.12.7 上的依赖，优先使用 Arial 字体。用以下命令创建独立环境，不改动历史文件。若某个版本无法安装，应保留报错和实际版本。

```powershell
$envDir = Join-Path $env:TEMP ("PoreRT-" + [guid]::NewGuid().ToString())
py -3.12 -m venv $envDir
$python = Join-Path $envDir "Scripts\python.exe"
& $python -m pip install -r environment/batch05/requirements-replay.txt
& $python -B figures/batch05/replay.py all
```

脚本将生成物和 `verification.csv` 写入 `research_reproduced` 下的新目录。原归档的 Windows 记录为 23 项字节一致。另一次 Linux 复核使用 NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0、Matplotlib 3.10.8、Pillow 13.0.0，9 张正文表逐字节一致，3 张补表单元格一致，11 张 PNG 像素有差异，脚本因此以非零状态退出。差异原因尚未隔离，原图已保留。重绘使用既有统计和病例，不运行训练或重新选例。

训练环境另见[运行版本](environment/runtime.csv)和[依赖来源](environment/batch04/sources.csv)。早期 CPU、D-FINE GPU 和图表复核环境分开管理。

## 7. 已知问题、失败实验与待补材料

|项目|证据、影响及恢复办法|
|---|---|
|双孔检出与宽孔误拆|[误拆分解](evaluation/batch03/false_splitting_decomposition.csv)和[配对表](figures/batch05/Tables/Table5.csv)同时保留增益和代价。只看双孔检出率会高估分辨能力。|
|历史失败与负结果|早期评分分解在 `SIM_G010_blank` 无法唯一匹配框与分数，首次失败日志未找到。保留 R2 对齐工具，另查作业输出及备份。[早期对照](evaluation/batch03/table5_confirmation40_and_early_baselines.csv)含 CPU 和频域重评分等不同口径的结果。SFIF 原始运行与失败重试记录仍待追溯。|
|模型与配置|论文主分析 24 份及扩展 12 份最终权重待训练机或备份核对。B 种子 42 的逐轮日志及独立冻结配置未在已收归档定位，不能由最终权重还原损失曲线。|
|环境与依赖|N60-B 三次运行缺直接记录的源码提交号。完整训练工程、原始作业命令、驱动及环境锁需查原工作区。当前机器版本不能代替历史版本。|
|标注与数据边界|420 个孔中 125 个缺可靠强弱分层，不能直接当作强孔。部分病例仅保留响应差异图，未保留全部通道激活。真实底片工件级复核、授权及独立验证仍待完成。|
|后续工作|[J-P3 逐种子结果](evaluation/batch03/J_per_seed.csv)与主表分开。J1-B（MBQS）仅见运行包线索，实际运行状态和结果待回传。不得用早期 J1 结果替代。|

未定位的材料需先核实原始来源，再登记缺失原因与可恢复性。保留失败、重复与不利结果。不得覆盖历史记录、用补跑冒充原始结果或改变论文结论。

## 附录 · 六批交付记录

|批次|文件数（含清单）|材料说明|清单|
|---|---:|---|---|
|01|37|[早期图表与汇总](FIGURE_INDEX.md) · [初始缺口](GAPS.md)|[SHA256SUMS](SHA256SUMS)|
|02|96|[代码与配置](BATCH_02.md)|[SHA256SUMS_02](SHA256SUMS_02)|
|03|61|[训练、逐图及逐场景评价](BATCH_03.md)|[SHA256SUMS_03](SHA256SUMS_03)|
|04|76|[历史代码、划分审计与恢复清单](BATCH_04.md)|[SHA256SUMS_04](SHA256SUMS_04)|
|05|99|[中文第二版图表、脚本及扩展实验](BATCH_05.md)|[SHA256SUMS_05](SHA256SUMS_05)|
|06|27|[本机核查与新增逐轮日志](BATCH_06.md)|[SHA256SUMS_06](SHA256SUMS_06)|
