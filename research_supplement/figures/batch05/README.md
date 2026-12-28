# Pore_RT 中文论文第二版图表复现

正文图 1–9 和表 1–9、补图 S1–S2 和补表 S1–S3 共 23 项。补图 S1 和 S2 对应 Fig10 和 Fig11。每项按原文编号列在 [索引](index.csv)。所有图均附 PNG、PDF，图 1 和图 3 另有 SVG。PDF 和 SVG 的时间戳、对象编号可能随绘图环境变化，因此逐图重现优先核对 PNG。原件各格式的 SHA-256 及字节数见 [原件清单](archive_hashes.csv)。

## 如何重现

在 research_supplement 根目录运行。以下命令将原脚本和模拟数据副本放到 research_reproduced 下的唯一新目录，再执行绘图、生成表格和逐项校验。不写入原论文或历史结果。可用环境变量 PORE_OUTPUT 指定其他输出父目录。

```bash
python figures/batch05/replay.py all
```

复核环境为 Windows、Python 3.12.7、NumPy 2.5.3、pandas 2.3.3、SciPy 1.18.1、Matplotlib 3.11.2、Pillow 12.3.0。字体优先 Arial，回退字体或不同版本可改变渲染。运行不需要 GPU、模型权重、网络或封存测试数据。[复核日志](verification.csv) 记录这次重绘的 11 个 PNG、9 张正文表和 3 张补表，23 项 SHA-256 逐字节一致。此项复现从既有统计量、冻结事件及选定样本开始，不涉及训练和重新选例。

- [原图注与依据](Supplementary/图注及绘图索引.md) 记录逐图来源。[病例说明](Plotting_Scripts/README_cases.md) 区分原始像素、已保留的特征差异图、剖面及局部预测。通道级原始激活未全量保留。病例依据沿用 v2 既定图号和裁窗。
- [原表布局](Evidence_Index/tables.json) 保留中英文标题和备注。制表程序 tables.py 复用 v2 工作区原脚本，补入相对路径和标准库读取函数。表 1 中开发图、面板、回顾图及表 2 分组由原代码直接写定，另附核对清单。表 9 只取 Part A，不混入早期 IoU 实验。
- 表 1 训练统计的 unique.json 按背景数、每背景曝光次数、图像 ID 数、原图像素去重数、预处理像素去重数、按 ID 的标注孔数、每轮累计孔次、空白曝光数、双孔曝光数排列。原始模拟训练图的四组像素及曝光计数已用 check_unique.py 从本地历史清单复算，与 unique.json 各项一致。若有原实验目录授权，可在已有原目录结构下运行 `python figures/batch05/Plotting_Scripts/check_unique.py "实验过程数据的路径"`。它调用原计数程序 unique_historical.py，只读取训练图，在当前目录临时计算后比对。
- 本目录仅保留实际绘图与复表所需的证据子集及相关明细。CSV 中 ID、真值、预测和背景沿用原模拟记录。原病例重建工具 extract_case_data.py 仅供核查来源，不在批量重绘中调用。若重提取务必在副本运行。历史 20,000 次配对区间复核另见上级 evaluation 目录。不要对历史目录原地执行单个生成脚本。

## 逐项复核

以下命令相对于 research_supplement 根目录。每条命令会重绘同一脚本负责的一组图或表。完整数据依赖见 [index.csv](index.csv)。

|编号|图表|命令|原始文件|
|---|---|---|---|
|图 1|固定预算与评价路径|`python figures/batch05/replay.py design_figures`|[Fig1.png](Figures/Fig1.png)|
|图 2|普通移植和物理投影剖面|`python figures/batch05/replay.py plot_cases`|[Fig2.png](Figures/Fig2.png)|
|图 3|检测器结构及干预位置|`python figures/batch05/replay.py design_figures`|[Fig3.png](Figures/Fig3.png)|
|图 4|配对双孔和宽单孔九格面板|`python figures/batch05/replay.py plot_cases`|[Fig4.png](Figures/Fig4.png)|
|图 5|开发集全孔及弱孔 FROC|`python figures/batch05/replay.py statistics_figures`|[Fig5.png](Figures/Fig5.png)|
|图 6|同种子配对效应与区间|`python figures/batch05/replay.py statistics_figures`|[Fig6.png](Figures/Fig6.png)|
|图 7|完整定位、误拆与同时正确|`python figures/batch05/replay.py statistics_figures`|[Fig7.png](Figures/Fig7.png)|
|图 8|间距与模糊分层|`python figures/batch05/replay.py statistics_figures`|[Fig8.png](Figures/Fig8.png)|
|图 9|孤立弱孔与空白的特征变化|`python figures/batch05/replay.py plot_cases`|[Fig9.png](Figures/Fig9.png)|
|图 S1|双孔、误拆和多孔定性病例|`python figures/batch05/replay.py plot_cases`|[Fig10.png](Figures/Fig10.png)|
|图 S2|两个双因素交互|`python figures/batch05/replay.py statistics_figures`|[Fig11.png](Figures/Fig11.png)|
|表 1|模拟数据的分区、图像构成及训练复用程度|`python figures/batch05/replay.py tables`|[Table1.csv](Tables/Table1.csv)|
|表 2|检测器、增补方式及预定比较对象|`python figures/batch05/replay.py tables`|[Table2.csv](Tables/Table2.csv)|
|表 3|冻结工作点的开发集检测性能|`python figures/batch05/replay.py tables`|[Table3.csv](Tables/Table3.csv)|
|表 4|开发全图等误报预算下的总体与弱孔召回率|`python figures/batch05/replay.py tables`|[Table4.csv](Tables/Table4.csv)|
|表 5|同背景真双孔与宽单孔的配对评价|`python figures/batch05/replay.py tables`|[Table5.csv](Tables/Table5.csv)|
|表 6|冻结工作点的主要配对差及背景聚类区间|`python figures/batch05/replay.py tables`|[Table6.csv](Tables/Table6.csv)|
|表 7|增补方式和背景多样性与浅层增强的交互|`python figures/batch05/replay.py tables`|[Table7.csv](Tables/Table7.csv)|
|表 8|训练与部署参数量、估算计算量及单图推理时间|`python figures/batch05/replay.py tables`|[Table8.csv](Tables/Table8.csv)|
|表 9|冻结开发阈值在 40 个背景上的回顾性评价|`python figures/batch05/replay.py tables`|[Table9.csv](Tables/Table9.csv)|
|表 S1|冻结配对差及方向|`python figures/batch05/replay.py weak_background`|[Table_S1_directions.csv](Supplementary/Table_S1_directions.csv)|
|表 S2|同锚点间距与模糊|`python figures/batch05/replay.py spacing_sensitivity`|[spacing_sensitivity.csv](Supplementary/spacing_sensitivity.csv)|
|表 S3|逐背景弱孔变化|`python figures/batch05/replay.py weak_background`|[Table_S3_weak_by_background.csv](Supplementary/Table_S3_weak_by_background.csv)|
