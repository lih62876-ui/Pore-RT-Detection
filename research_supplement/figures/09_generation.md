# 图注与数据出处

图示均来自模拟射线图像。图 2–5 的点估计是种子 42、142、242 的等权均值。区间保持同一背景下的图像、锚点、条件、方案和种子配对，按背景重抽 20,000 次，取配对差的第 2.5 和 97.5 百分位。图 1 和图 6 展示已有样本。PDF 中坐标、文字、曲线及标注为矢量，原始图像与特征图保留栅格信息。所有 PNG 以 300 dpi 导出。

[PNG](../figures/04_figures/Fig1_physics_and_panel_examples.png) · [PDF](../figures/09_Fig1_physics_and_panel_examples.pdf)

## Fig1　物理投影增补与近邻双孔配对面板

**a**　从 N15 训练集 180 张物理投影增补图中选取单孔、双孔和五孔群各 1 张，扣除同一背景的零信号裁块并统一极性。亮度范围为 0–15 灰度级（DN）。下方为沿虚线采集的 33 个原始像素值，单孔和五孔群沿水平方向，双孔沿垂直方向。截线只表示该方向上的信号，不代表孔的数量。

**b–c**　九格面板包含 40 个背景、120 个锚点，每格 120 对，共 1,080 对。固定锚点 `N60CF_G023_pair110`，每格并排显示相同位置的 13×13 像素原图窗口，左为真双孔，右为宽单孔。灰度窗口统一为 101–121 DN。孔径 D 为 3 原图像素，σ 为模糊的标准差，单位为原图像素。沿双孔中心连线双线性采样，蓝点依次为两孔中心和中点的三个采样位置，着色带跨越两个中心。间距 1.10D、σ = 0.6 时，较低孔心与中点的灰度差为 4.02 DN，相当于局部噪声的 1.19 倍，属于 25/120 组特异凹谷样本。间距 0.55D、σ = 1.6 时，两张图逐像素相同，属于 29/120 组同像素样本。单个锚点展示两种可辨识条件，不能据此估算总体检出率。

来源为 S3 N15 增补图和实例表、Spacing–Blur 面板原图及 H0/H/I 归档的 `B/S142/Evaluation/per_scene.csv`。图像 ID、几何、SHA-256 和剖面值见 [Fig1_image_register.csv](../figures/04_figures/Fig1_image_register.csv) 与 [Fig1_profiles.csv](../figures/04_figures/Fig1_profiles.csv)。

[PNG](../figures/04_figures/Fig2_development_froc_curves.png) · [PDF](../figures/09_Fig2_development_froc_curves.pdf)

## Fig2　同一开发集上不同误报预算下的召回率

两图共用 240 张完整开发图，来自 20 个模拟背景。左图分母为 420 个气孔，右图为其中 104 个已标记弱孔。横轴为全图误报框总数除以 240。图示 B、C、E1、F、G、N60-B、H 和 I。每个种子在 0–480 个误报的各整数预算下选取可达工作点，阶梯线不作平滑。此图用全部开发图调整阈值，与 20 张空白图校准的冻结主表分开解释。

每图 0.50 和 1.00 个误报时，N60-B 相对 B 的总体召回率均提高 5.32 个百分点，95% 区间分别为 [1.27, 9.52] 和 [1.67, 10.24]。弱孔召回率分别提高 3.85 和 5.45 个百分点，两区间均包含 0。

数据见[曲线坐标](../evaluation/02_master_tables/table3_curve_coordinates.csv)、[工作点及区间](../evaluation/02_master_tables/table3_froc_all_arms.csv)和[逐种子阈值](../evaluation/batch03/table3_thresholds.csv)。

[PNG](../figures/04_figures/Fig3_pair_vs_split_tradeoff.png) · [PDF](../figures/09_Fig3_pair_vs_split_tradeoff.pdf)

## Fig3　真双孔完整定位与宽单孔误拆的权衡

左图每个点代表一种方案。横轴为宽单孔中心 3r 内出现至少两个过阈值框的比例，纵轴为真双孔独立定位率，颜色表示两张配对图同时正确的比例（PairCorrect）。三者分母各为 1,080 对场景，涉及 40 个背景。右图圆、方、菱形依次表示完整定位、误拆和同时正确的配对差，横线表示背景配对 95% 区间。横轴单位为百分点，误拆增加表示错误增多。

与 B 相比，C 完整定位提高 3.09 个百分点，宽单孔误拆增加 4.41 个百分点，PairCorrect 变化为 −0.37 个百分点。N60-B 的相应变化为 +10.99、+9.14、+2.10 个百分点。两项比较的 PairCorrect 区间都包含 0。

数据见[冻结主表](../evaluation/02_master_tables/table1_all_11_arms_frozen.csv)与[配对差](../evaluation/02_master_tables/table2_paired_deltas_and_interactions.csv)。

[PNG](../figures/04_figures/Fig4_factorial_interactions.png) · [PDF](../figures/09_Fig4_factorial_interactions.pdf)

## Fig4　增补方式、背景数量与浅层特征增强的交互

每行对应一个指标。弱孔召回分母为 104 孔，双孔完整、宽孔误拆、PairCorrect 各为 1,080 对。左侧在 N15 比较普通移植与物理投影，交互项为 (F−E1)−(C−B)。右侧在普通移植下比较 15 与 60 个训练背景，交互项为 (I−N60-B)−(E1−B)。两个因素的联合变化按原始比例做差，再换算为百分点。

左侧四项交互的 95% 区间均包含 0。右侧双孔完整定位的交互为 −4.01 个百分点 [−5.83, −2.16]，表明增加训练背景后，E1 结构相对原版的双孔定位增量较小。对应的 PairCorrect 交互为 −0.03 个百分点 [−2.07, 2.01]。

端点见[冻结主表](../evaluation/02_master_tables/table1_all_11_arms_frozen.csv)，交互见[配对差表](../evaluation/02_master_tables/table2_paired_deltas_and_interactions.csv)中 kind 为 interaction 的相应行。

[PNG](../figures/04_figures/Fig5_nine_grid_heatmaps.png) · [PDF](../figures/09_Fig5_nine_grid_heatmaps.pdf)

## Fig5　间距和模糊共同变化时的双孔结果

四列依次为 B、C、F 和 N60-B，三行依次为双孔完整定位、宽单孔 3r 误拆和 PairCorrect。孔间距以组成孔直径 D 为单位，模糊 σ 以原图像素为单位。各格使用同样的 120 个锚点，来自 40 个背景，色标单位为百分数。每个格子的分母为 120，九格合计 1,080 对。

在 1.10D、σ = 0.6 条件下，N60-B 的三项比例分别为 40.0%、32.2% 和 15.0%。在 0.55D、σ = 1.6 的 29 对同像素子集中，所有方案的严格联合与 PairCorrect 均为 0。后者是相同输入下两类目标无法同时满足的结果。25 组凹谷样本和 29 组同像素样本均已包含在各自单元内。

数据见[九格及子集](../evaluation/02_master_tables/table4_nine_grid_and_subgroups.csv)，子集标记为 clue25 和 identical29。

[PNG](../figures/04_figures/Fig6_qualitative_cases.png) · [PDF](../figures/09_Fig6_qualitative_cases.pdf)

## Fig6　弱孔、双孔、宽单孔和空白图的配对病例

选择种子 142 的 5 个模拟观察病例，含孔或宽单孔图及其背景对照均来自原始存档。白十字为真孔中心，白线为 5 原图像素。各行使用同一裁窗和灰度映射，先统一极性，再按图像中位数 ±23 DN 显示，配对空白沿用含孔图的窗口。模型使用完整图像预测。图中仅绘制中心落在窗口内的过阈值框，黄、青、粉按窗口内分数从高到低排列，框下的同色数字为置信度，按两位小数显示。各模型阈值分别由原 20 张开发空白图冻结。下两行加入 N60-B，按各列下方方案名阅读。

**a–b**　从 21 个孤立弱孔中选取 `SIM_G099_single_ellipse`。B 和 F 漏检，C 和 E1 检出。b 行首格为配对空白 `SIM_G099_blank`，其余为步长 4 浅层特征在含孔与空白间的通道均方根差，以各自空白环带的特征尺度归一化，亮度范围 0–1.01。下方数字为孔区均值减环带中位数后的归一化响应，四组为 0.544–0.550。该例浅层变化接近，最终定位仍不同。

**c–d**　c 来自 25 个灰度凹谷场景，B 独立命中 1 孔，C、E1 和 F 分别命中 2 孔。d 来自另一场景，B 对宽单孔只报 1 框，C、E1 和 F 在 3r 内均报 2 框。两行展示不同错误类型，不能跨行计算同一锚点的 PairCorrect。

**e–f**　`SIM_G051_pair085` 含两个来自多孔场景的已标记弱孔。N60-B 在 1r 内分别定位两孔，另有 1 处误报。匹配空白 `SIM_G051_blank` 的相近位置也出现 1 个过阈值框。病例按现象选取，仅用于说明表现差异，发生率以全体 104 个弱孔、1,080 组配对及相应空白图结果为准。

来源为 B/C 跨种子、E1/G、F 和 N60-B 三种子回传包内的开发或面板预测，F 回传包的 `F/S142/Visual/normalized_maps` 与 `layer_responses.csv`，以及 H0/H/I 归档的冻结阈值。含窗外预测的原图框、分数和样本信息见 [Fig6_predictions.csv](../figures/04_figures/Fig6_predictions.csv) 与 [Fig6_shallow_response.csv](../figures/04_figures/Fig6_shallow_response.csv)。
