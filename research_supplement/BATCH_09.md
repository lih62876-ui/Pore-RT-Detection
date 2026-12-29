# 第九批 · 原始证据包与逐框复核

[总览](README.md) · [已知问题](GAPS.md) · [本批校验值](SHA256SUMS_09)

## 1. 2026-12-18 证据包

[44 件清单](evaluation/09_manifest44.csv)逐项记录原路径、字节数、SHA-256、用途、来源编号、仓库同内容文件以及 Word 内嵌图片路径。已读取 Manuscript_Evidence_Pack_20261218 原包并核对 43 个载荷文件。第 44 件 SHA256.json 不自校验，表中另记本次计算的摘要。载荷按相对路径排序的汇总 SHA-256 为 `33beccfe47bb188077e322109ad5bc622cdf09ea357057571037d32eaba8c69e`。

仓库中 37 件可按原摘要直接读取。其余 7 件保留登记，含历史索引、实现说明、旧状态、真实底片清单、算术日志、来源登记与原 JSON。空路径表示未提供字节相同的公开副本。受控资料和内部路径未随本批发布。另附[算术复核](evaluation/09_arithmetic_audit.csv)、[工作点核对](evaluation/09_operating_point_audit.csv)及[配对区间核对](evaluation/09_paired_ci_audit.csv)。

## 2. 六幅历史图

[原图注与生成依据](figures/09_generation.md)按 F1–F6 说明样本、取值、计算与显示规则，并链接原 PNG、此次补齐的原 PDF 和输入表。六张 PNG 均与所核中文稿 Word 内嵌图逐字节相同。原图注的未改动副本为 figures/09_figure_captions_zh.txt，保留原包相对路径，阅读请用上方修订链接版。

[原图导出命令](FIGURE_INDEX.md)只导出归档文件。历史六图的完整原始绘图入口仍未确认。[另版图表](figures/batch05/index.csv)的编号与脚本独立，不能按图号直接替代。

## 3. 逐框配对

依据[冻结规则](configs/batch04/analysis_lock.json)，从[预测索引](predictions/batch05/index.csv)取 paper_v2 的 dev 和 panel，共 66 份 NPZ。先核对摘要再重算，无训练、推理或封存集读取。

|入口|内容|
|---|---|
|[开发真值](data/09_dev.csv) · [面板几何](data/09_conditions.csv)|420 个开发孔。面板 40 个背景、120 个锚点，每锚点 9 对，合计 1,080 对。|
|[逐框文件](predictions/)|按 09_boxes_方案_种子.csv 存放 33 份。包含全部过阈值有效框，双孔 56,104、宽单孔 54,015、开发非空 11,006、两类空片 2,055。|
|[逐对记录](evaluation/09_pairs.csv) · [逐锚点计数](evaluation/09_anchors.csv)|35,640 个方案×种子×条件组合，8 项二值结果全部与第三批一致。3,960 行锚点汇总各以 9 对为分母。|
|[工作点](evaluation/09_thresholds.csv) · [校准分数](evaluation/09_calibration.csv)|每次运行单独校准。20 张开发空片按有效框分数降序排列，整组保留同分框，总误报不超过 20。33 次均满足第 20 名分数等于阈值且高于第 21 名。比较符为 ≥。另见[开发全图 FROC 阈值](evaluation/batch03/table3_thresholds.csv)。|
|[空片图像](data/09_blank_images.zip) · [摘要](data/09_blank_index.csv) · [逐片误报](evaluation/09_blanks.csv)|每次运行 20 张开发空片、40 张面板空片，合计 1,980 行，含零误报。开发 PNG 从 S3 按摘要取回。面板用原 background(seed) 和 8 位量化重建，40 张均通过原始像素摘要核对，PNG 编码字节有差异。面板空片不参与校准。|

按方案和种子打开对应逐框表，用 pair_image 或 wide_image 对应 image_id。rank 从 1 开始，按分数稳定降序，raw_index0 为原数组下标。框心为两端坐标之和减 1 再除以 2。真值中心距离除以半径不超过 1 时可匹配，优先最大匹配数，再最小化总归一化距离。gt_id 为空表示未匹配。开发图可用 instance_id 查真值，双孔 1、2 对应 x1/y1、x2/y2。缺失的 pair_rank 表示该孔漏检。无过阈值框的图可在[开发逐片表](predictions/batch03/dev_films.csv)、逐对表或空片表查询。

宽孔按两半轴乘积的平方根判定中心命中。proxy_site 只表示用双孔位置复核误拆时的匹配。local3r 使用单个组分孔半径。双孔两处均命中且宽孔 3r 内恰一框并命中中心才算 pair_correct。exact_joint 还要求双孔 3r 内恰好两框。120 个锚点共享背景，不能将 35,640 行作为独立样本。

## 4. 在 research_supplement 目录核验

只需 Python 3 标准库，保持断言开启。

```bash
python -B code/09_verify.py
```

如有授权原始预测，将对应 NPZ 按 方案_种子_dev.npz 和 方案_种子_panel.npz 命名，例如 B_42_dev.npz。使用 NumPy 和 SciPy 运行下列命令，替换输入路径，输出目录须尚未创建。

```bash
python -B code/09_match.py /path/to/npz ../replay09
```

重算输出包括 33 个逐框表以及 09_pairs.csv、09_blanks.csv、09_thresholds.csv。附加的逐锚点表、校准分数与空片文件为归档附件。重算程序逐张核对开发 TP、FP、真值数及空片误报，逐对核对面板判定。所有结论限于模拟实验。
