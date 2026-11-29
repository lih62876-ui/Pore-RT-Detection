# Pore_RT 相关工作对照表

更新日期：2026 年 11 月 29 日。

本文整理本项目使用的 10 篇参考文献。点击表中的论文标题即可通过 DOI 进入论文页面；文末另列出版社或作者所在机构的页面链接。

本项目研究焊缝射线图像中的气孔检测，重点比较常规增强、普通气孔移植和物理投影增补，观察物理投影增补能否在控制误报的条件下提高弱气孔检出能力，并改善相邻气孔的分别检出与计数。

**阅读说明**：分类、目标检测、像素分割和成像模拟属于不同任务，不能直接用不同论文的指标数字判断谁更好。下表“局限”主要指这些工作与本课题目标之间仍存在的差距；其中属于我们的分析判断的内容，不能当作作者自己的结论。“我们的研究切入点”包含正在验证的方案，不表示已经取得相应提升。

## 一、十篇相关工作对照表

| 文献（点击标题打开） | 任务 | 数据 | 方法 | 指标与重要结果 | 局限及与本课题的差距 | 我们的研究切入点 |
| --- | --- | --- | --- | --- | --- | --- |
| **[1] Zhao 等，2025**：[SWRD: A Dataset of Radiographic Image of Seam Weld for Defect Detection](https://doi.org/10.1007/s10921-025-01186-w) | 建立真实焊缝射线图像数据集，并提供缺陷检测基线。 | 原始图像共 3,675 张，包括 2,420 张普通焊缝图和 1,255 张 T 形接头焊缝图；采用多边形标注，涉及气孔等六类缺陷。原图数量与后续裁剪图数量需要区分。 | 对图像进行调整、焊缝裁剪和滑动窗口裁剪，使用 YOLOv8 系列进行检测。 | YOLOv8m 的 mAP50 为 0.66，mAP50–95 为 0.49。 | 重点是数据集建设与多类缺陷检测基线。这组结果不能直接回答物理投影增补相对普通移植是否更有帮助，也不能代替弱气孔和密集气孔的专项评价。 | 借鉴原图、标注和裁剪图之间的对应关系；在真实资料复核后按工件或来源划分数据，单独统计弱孔、相邻孔和每张图的误报数量。 |
| **[2] Lindgren 与 Wirdelius，2012**：[X-ray modeling of realistic synthetic radiographs of thin titanium welds](https://doi.org/10.1016/j.ndteint.2012.06.007) | 建立薄钛焊缝的射线成像模型，生成与真实成像特征接近的模拟图像。 | 薄钛激光焊接件的几何模型、模拟射线图像及用于核对的真实数字射线图像。 | 使用射线衰减模型、几何投影、探测器响应和噪声模型；检验简化成像假设的适用范围。 | 通过空间分辨率评价、双丝像质计响应和噪声功率谱等核对模拟与真实成像；不是以检测 mAP 或 F1 为主要结果。 | 模型针对特定材料、厚度和成像几何建立。成像相似并不自动证明其生成样本能提高深度学习检测效果。 | 将孔的投影形状、模糊和噪声作为增补设计依据；在同一背景、相同孔布局和增补数量下，与普通气孔移植比较，直接检验训练收益。当前相对灰度模拟不能称为完整设备标定后的成像模型。 |
| **[3] Yang 等，2026**：[A Boundary-Guided Feature Modulation Network for Weld Radiographic Defect Segmentation](https://doi.org/10.3390/app16136579) | 精细分割焊缝缺陷，改善边界外扩和背景误检。 | 私有真实管道焊缝数据，10,079 个含缺陷的图像区域，七类缺陷；每个区域作为一个图像样本。 | 多尺度特征融合、边界引导的双注意力、针对背景误检的损失约束。训练时使用由标签生成的边界带；验证和测试时不输入真值边界。 | Dice 为 0.810 ± 0.003，精确率为 0.809 ± 0.004，3 像素容差下的 Surface Dice 为 0.394 ± 0.008。 | 指标主要评价像素区域和轮廓；区域分割较好仍不等于每个相邻气孔都能分别检出。含缺陷区域的评价也不能直接替代整张底片误报评价。 | 借鉴对边界模糊和背景误报的分析；本项目当前先固定检测器研究增补收益，分别记录弱孔漏检、相邻孔合并和正常纹理误报，后续再决定是否加入分割模块。 |
| **[4] Tyystjärvi 等，2022**：[Automated defect detection in digital radiography of aerospace welds using deep learning](https://doi.org/10.1007/s40194-022-01257-w) | 自动分析航空焊缝射线图像，并按无损检测中的可靠性要求评价。 | 223 张计算机射线成像原图，约 3,500 个缺陷标记，缺陷以气孔为主；额外制造 5 条热疲劳裂纹补充裂纹训练资料。 | 语义分割网络配合虚拟缺陷增补；比较常规增强、虚拟缺陷增强及二者混合，考察训练数据减少时的效果，并进行现场试用。 | 报告检出概率 POD、达到指定可靠性要求的缺陷尺寸 a90/95、误报和尺寸测量表现。论文发现虚拟缺陷增补对少样本和稀少缺陷类型有帮助。 | 结论来自特定航空部件和成像条件；虚拟缺陷增补的收益不能直接等同于我们当前物理投影方案相对普通移植的收益。 | 采用相同检测器和训练预算比较三种增强方案；同时报告检出与误报，并在不同训练数量、弱孔和相邻孔条件下检验收益。真实图上的可靠性仍需独立验证。 |
| **[5] Palma-Ramírez 等，2024**：[Deep convolutional neural network for weld defect classification in radiographic images](https://doi.org/10.1016/j.heliyon.2024.e30590) | 判断图像属于裂纹、气孔、未焊透或无缺陷中的哪一类。 | RIAWELC、GDXray 和低质量私有图像；从 RIAWELC 选择平衡的 1,600 张图用于训练与验证，另选 400 张用于测试；采用五折分层交叉验证。 | 基于 ResNet50 的卷积网络与迁移学习，结合数据增强和正则化。 | 三个数据来源上的分类准确率分别为 98.75%、90.255% 和 75.83%。 | 分类准确率回答的是图像类别是否判断正确，不能说明整片上找到了多少气孔、是否多报或是否把两个孔合并。跨数据来源的性能变化也值得关注。 | 面向每个气孔的位置和数量评价，报告召回、误报、检测 F1 及计数误差；补充真实测试，避免将分类准确率直接与本项目的检测 F1 比较。 |
| **[6] Li 等，2024**：[Synthetic data augmentation for high-resolution X-ray welding defect detection and classification based on a small number of real samples](https://doi.org/10.1016/j.engappai.2024.108379) | 用少量真实缺陷构造高分辨率训练样本，开展分类和目标检测。 | 真实焊缝图、局部缺陷与无缺陷焊缝区域；建立 WDC 分类数据和 HRXWDD 检测数据。 | 将真实局部缺陷与背景融合；提供单图单缺陷 SISD、单图多缺陷 SIMD 两种合成方式，同时生成图像和 VOC 标注；使用 YOLO 系列检测。 | YOLOv8X、YOLOv5.6.1X 的 mAP50 分别为 66.6%、72.8%，mAP50–95 分别为 47.7%、52.4%。这些是论文自身实验设置下的结果。 | 是普通缺陷移植的重要参考。需要进一步区分“增加了样本数量”的作用与“生成信号方式”的作用；整体 mAP 也不能代替弱孔和相邻孔的专项结果。 | 将普通气孔移植作为必要对照，与物理投影增补共用背景、孔布局和增补数量；比较弱孔检出与相邻孔同时检出，并检查是否以增加误报为代价。 |
| **[7] Bosse 等，2024**：[Automated Porosity Characterization for Aluminum Die Casting Materials Using X-ray Radiography, Synthetic X-ray Data Augmentation by Simulation, and Machine Learning](https://doi.org/10.3390/s24092933) | 识别铝压铸件中的气孔，并统计气孔形状、尺寸和分布。 | CAD 构造的孔及模拟射线图像、不同质量设备获取的真实射线图和微 CT；像素分类器使用的合成图像集有 10 张，每张包含 100 个参数化气孔。 | CAD 建模与射线模拟提供标签；训练像素卷积分类器，并与 SAM 分割方案比较；结合聚类和椭圆拟合进行气孔分析。 | 评价像素判别错误及误报、漏报表现，并分析气孔面积和分布。论文展示噪声、分辨率和不同设备对气孔统计的影响，不宜压缩为一个统一检测准确率。 | 对象是铝压铸件，不能直接将其结论移用于焊缝。论文也指出模拟存在简化，真实资料中的气孔真值与设备差异会影响评价。 | 在焊缝场景中检查模拟与真实差异；按信号强弱、孔径、孔间距和模糊程度分层，记录适用范围；对真实图中可分开的气孔群单独评价计数。 |
| **[8] Shen 等，2026（2025 年在线发表）**：[A physics-guided memory-enhanced semi-supervised approach for detecting weld defects in radiographic images](https://doi.org/10.1016/j.ndteint.2025.103521) | 在标注较少时定位、分割并分类焊缝缺陷。 | 自建真实焊缝数据与 GDXray；使用正常图、少量带标注缺陷图和物理引导生成的伪缺陷；GDXray 用于外部测试。 | PMSDM 半监督框架，结合物理引导合成、定位记忆模块、分类记忆模块、多尺度融合和空间注意力。 | 自建测试集表 1 报告 Dice 为 0.85 ± 0.02、IoU 为 0.74 ± 0.03、mAP 为 0.86 ± 0.02；结果来自五次运行。这组数值不能写成外部测试集结果。 | 已经涉及物理引导合成，因此“使用物理知识合成缺陷”本身不能作为我们的独立新意。该方案同时改变合成与网络模块，仍需区分各因素对我们目标的作用。 | 固定检测器，控制背景、孔布局、样本数量和训练预算，检验物理投影与普通移植的差别；重点回答弱孔和相邻孔在相同误报水平下是否受益。 |
| **[9] Xue 等，2025**：[MADet: A Multi-Dimensional Feature Fusion Model for Detecting Typical Defects in Weld Radiographs](https://doi.org/10.3390/ma18153646) | 检测焊缝中的五类典型缺陷，改善小目标和低对比度缺陷识别。 | 自行采集并补充公开来源的 6,379 张焊缝缺陷图，按类别以 8:1:1 划分训练、验证和测试。 | 基于 YOLOv11，加入多维特征融合、CBAM 与 GAM 注意力、基于锚框的检测头，并使用 Mosaic 增强。 | 表 4 和结论中的总体 mAP50 为 91.05%，还报告各类缺陷结果和模块消融。 | 主要研究检测器结构。其 mAP50 与本项目当前模拟数据、IoU 匹配设置下的检测 F1 不同，不能直接比较。论文摘要与结论对提升幅度的表述不同，引用时应回到具体表格。 | 保留成熟检测器作为统一基线，先检验增补方式的作用；如果后续改网络，应单独做实验，避免同时改数据和网络后无法解释收益来源。 |
| **[10] Wang 等，2024**：[A new method for deep learning detection of defects in X-ray images of pressure vessel welds](https://doi.org/10.1038/s41598-024-56794-9) | 扩充压力容器焊缝缺陷样本、分割缺陷并辅助评级。 | GDXray 焊缝资料；使用 W0001 系列的 20 张完整焊缝样本训练扩充模型，扩充实验数据为 1,500 张，圆形、条形和其他缺陷各 500 张。 | 带注意力的 DA-DCGAN 生成样本，使用 MAU-Net 分割，并结合缺陷类型、数量和面积进行评级。 | 正文表 5：mIoU 77.36%、mPA 79.63%、平均精确率 84.75%、平均召回率 83.45%；摘要报告评级正确率 95%。84.75% 在摘要中的概括与表 5 指标名称应区分。 | 属于生成、分割和评级的组合流程；上述分割指标并不等于弱气孔的逐孔召回。对扩充样本的评价也需要关注原始母片与测试图之间的关系。 | 明确保留母片与合成图对应关系；生成样本仅从允许的训练来源取材，真实测试独立划分；单独核对密集孔是否合并及计数是否准确。 |

## 二、我们与这些工作的关系

### 1. 研究依据

- 文献 [2] 支持从射线投影、模糊和噪声考虑合成气孔外观。
- 文献 [4]、[6]、[7] 和 [8] 表明，虚拟缺陷、移植或物理引导合成已有研究基础，需要针对具体用途验证收益。
- 文献 [1] 为真实焊缝数据组织、标注和检测基线提供参考。
- 文献 [3]、[5]、[9] 和 [10] 分别提供边界、分类、检测结构和生成后分割方面的参考。

### 2. 当前拟解决的具体问题

我们准备验证：**在同一检测器、相同训练预算和可比较的误报水平下，物理投影增补相对普通气孔移植，是否能多检出弱气孔，是否能把相邻气孔分别找出来，以及这些变化在什么条件下能够重复出现。**

主要控制背景、孔的位置和数量、增补预算及训练设置。按信号强弱、孔径、相邻孔间距和模糊程度分析结果。真实图中的密集孔只在人工能够可靠区分各个孔的情况下统计逐孔计数；无法可靠区分的重叠情况另行登记。

### 3. 当前进展与结论边界

已经开展常规增强、普通气孔移植和物理投影增补的模拟对照，使用统一的 D-FINE-N 检测器，每种方法训练三个随机种子、每次 60 轮，并进行了独立模拟测试及误报复核。

当前模拟结果中，物理投影增补在部分弱孔和相邻孔指标上有小幅改善，但误报也可能增加；在相同实际误报数量下复核后，收益缩小，尚不能写成稳定优于普通气孔移植。真实资料仍需完成来源、标注和划分复核，之后进行独立真实测试。

因此，目前可报告的是**已经完成对照流程并识别了收益有限的问题**；“稳定提升弱孔检测”和“降低真实密集孔合并”仍是需要验证的目标。

## 三、指标简释

| 指标 | 通俗解释 | 使用时需要注意 |
| --- | --- | --- |
| 分类准确率 Accuracy | 有多少张图的类别被判断正确。 | 不说明每个缺陷的位置是否找准，也不说明每张图有几个误报。 |
| 目标检测 mAP50 | 在框重叠要求为 IoU 0.50 时，综合不同置信度下的检出与误报，并对类别求平均。 | 与固定阈值下的召回、F1 不是同一个指标。 |
| mAP50–95 | 在 IoU 0.50 到 0.95 的多个要求下计算平均结果。 | 对定位准确程度的要求更全面。 |
| Dice、分割 IoU | 模型标出的缺陷像素与人工标注重合得有多好。 | 区域重合较好，仍可能存在相邻实例无法分别计数的问题。 |
| POD | 不同尺寸的缺陷有多大概率被检出。 | 必须结合数据量、尺寸范围和误报评价解释。 |
| a90/95 | 在 95% 置信水平下，达到 90% 检出概率所对应的缺陷尺寸。 | 需要足够、适用的数据及相应模型检验，当前不把本项目的模拟召回直接改称 POD。 |
| 每张图的误报数量 | 平均每张图把多少个非缺陷位置错报成缺陷。 | 单位为个/图，可以大于 1。 |
| 计数平均绝对误差 MAE | 每组气孔的预测数量与真值相差多少个，先取绝对值再平均。 | 本项目使用时需写明按组还是按图统计，单位不能省略。 |

## 四、完整出处与备用链接

以下 DOI 均已与上传的 PDF 核对。核对日期为 2026 年 11 月 29 日；已通过出版社或作者所在机构的页面、检索结果交叉核对题名。部分 DOI 的直接抓取受访问限制，不能据此保证所有网络都可以直接阅读全文。

1. **Zhao, X.; Wu, J.; Zhang, B.; Wen, H.; Wang, X.; Li, Y.; Yu, X.** SWRD: A Dataset of Radiographic Image of Seam Weld for Defect Detection. *Journal of Nondestructive Evaluation*, **44**, 50, 2025. [DOI](https://doi.org/10.1007/s10921-025-01186-w) · [出版社页面](https://link.springer.com/article/10.1007/s10921-025-01186-w)。内容依据：上传 PDF 的摘要、数据章节和实验结果。
2. **Lindgren, E.; Wirdelius, H.** X-ray modeling of realistic synthetic radiographs of thin titanium welds. *NDT & E International*, **51**, 111–119, 2012. [DOI](https://doi.org/10.1016/j.ndteint.2012.06.007) · [作者所在机构页面](https://research.chalmers.se/en/publication/161432)。内容依据：上传 PDF 的成像模型、验证和结论。
3. **Yang, X.; Yang, F.; Wu, J.; Rong, R.; Hu, W.; Shen, Y.; Hu, J.** A Boundary-Guided Feature Modulation Network for Weld Radiographic Defect Segmentation. *Applied Sciences*, **16**(13), 6579, 2026. [DOI](https://doi.org/10.3390/app16136579) · [出版社页面](https://www.mdpi.com/2076-3417/16/13/6579)。内容依据：上传 PDF 的摘要及第 4 节。
4. **Tyystjärvi, T.; Virkkunen, I.; Fridolf, P.; Rosell, A.; Barsoum, Z.** Automated defect detection in digital radiography of aerospace welds using deep learning. *Welding in the World*, **66**, 643–671, 2022. [DOI](https://doi.org/10.1007/s40194-022-01257-w) · [出版社页面](https://link.springer.com/article/10.1007/s40194-022-01257-w)。内容依据：上传 PDF 第 2 节、结果与可靠性分析。
5. **Palma-Ramírez, D.; Ross-Veitía, B. D.; Font-Ariosa, P.; Espinel-Hernández, A.; Sanchez-Roca, A.; Carvajal-Fals, H.; Nuñez-Alvarez, J. R.; Hernández-Herrera, H.** Deep convolutional neural network for weld defect classification in radiographic images. *Heliyon*, **10**(9), e30590, 2024. [DOI](https://doi.org/10.1016/j.heliyon.2024.e30590) · [出版社页面](https://www.sciencedirect.com/science/article/pii/S2405844024066210)。内容依据：上传 PDF 的摘要、第 2.1 节及实验。
6. **Li, L.; Wang, P.; Ren, J.; Lü, Z.; Li, X.; Gao, H.; Di, R.** Synthetic data augmentation for high-resolution X-ray welding defect detection and classification based on a small number of real samples. *Engineering Applications of Artificial Intelligence*, **133**, 108379, 2024. [DOI](https://doi.org/10.1016/j.engappai.2024.108379) · [出版社页面](https://www.sciencedirect.com/science/article/pii/S0952197624005372)。内容依据：上传 PDF 的数据构造、实验和结论。
7. **Bosse, S.; Lehmhus, D.; Kumar, S.** Automated Porosity Characterization for Aluminum Die Casting Materials Using X-ray Radiography, Synthetic X-ray Data Augmentation by Simulation, and Machine Learning. *Sensors*, **24**(9), 2933, 2024. [DOI](https://doi.org/10.3390/s24092933) · [出版社页面](https://www.mdpi.com/1424-8220/24/9/2933)。内容依据：上传 PDF 第 8 节和第 10 节。
8. **Shen, M.; Yang, J.; Jiang, W.; Wang, Y.** A physics-guided memory-enhanced semi-supervised approach for detecting weld defects in radiographic images. *NDT & E International*, **157**, 103521, 2026；2025 年 8 月在线发表。 [DOI](https://doi.org/10.1016/j.ndteint.2025.103521) · [出版社页面](https://www.sciencedirect.com/science/article/pii/S0963869525002026)。内容依据：上传 PDF 第 3.3 节、表 1、消融与外部测试。参考文献年份按卷期年份 2026 记录。
9. **Xue, S.; Xu, W.; Xiong, Z.; Zhang, J.; Liang, Y.** MADet: A Multi-Dimensional Feature Fusion Model for Detecting Typical Defects in Weld Radiographs. *Materials*, **18**(15), 3646, 2025. [DOI](https://doi.org/10.3390/ma18153646) · [出版社页面](https://www.mdpi.com/1996-1944/18/15/3646)。内容依据：上传 PDF 第 3 节、表 4 和结论。
10. **Wang, X.; He, F.; Huang, X.** A new method for deep learning detection of defects in X-ray images of pressure vessel welds. *Scientific Reports*, **14**, 6312, 2024. [DOI](https://doi.org/10.1038/s41598-024-56794-9) · [出版社页面](https://www.nature.com/articles/s41598-024-56794-9)。内容依据：上传 PDF 的数据、表 5、表 6 及评级实验。

## 五、在本仓库中使用

建议将本文件保存为 `docs/related-work.md`。GitHub 会自动将 Markdown 标题、表格和链接显示成网页，不需要额外部署网站。

如果希望在仓库首页增加入口，可以在根目录 `README.md` 中添加：

```markdown
## 相关工作

[查看十篇参考文献及对照表](docs/related-work.md)
```

本页通过 DOI 和出版社页面链接论文；仅为实现文献跳转，无需把十篇 PDF 再上传到仓库。用于 LaTeX 自动引用的 `paper/references.bib` 是另一份文件，需要另行维护。
