# Porosity Detection and Close-Pair Resolving Characteristics in Weld Radiographs: A Physics-Constrained Simulation and Paired Evaluation Study

> **Manuscript Version**: Draft v1 (English version for *NDT & E International*, strictly aligned with all 44 verified evidence files and 6 vector/300-dpi figures in `Manuscript_Evidence_Pack_20261218`)

---

## Abstract

Automated detection of low-contrast weak porosity indications and resolution of closely spaced porosity pairs remain major bottlenecks in deep-learning-based weld radiographic testing (RT). Existing studies frequently confound data augmentation modality, background diversity, and architectural modifications, while evaluating close-pair separation without matched wide single-pore negative controls. Under a unified grayscale `384 × 384` `D-FINE-N` detector and a strictly frozen training budget, we conduct a controlled simulation study comprising 11 experimental arms across three random seeds to disentangle the independent effects and factorial interactions of physics-guided projection augmentation versus ordinary copy-paste augmentation, shallow multi-scale local contrast enhancement (`MLCE`), training-only shallow auxiliary supervision (`PCAS` and `PPDS`), and training background expansion (from 15 to 60 backgrounds). Evaluation is anchored by a frozen `1r` equivalent-radius one-to-one center-distance matching protocol, equal-false-positive free-response receiver operating characteristic (FROC) analysis, and a nine-grid spacing–blur paired discrimination panel comprising 1,080 matched true-pair versus wide single-pore scenes with background-clustered paired Bootstrap confidence intervals.

Four main findings emerge. First, a pervasive **wide-single false-splitting trap** undermines conventional close-pair metrics: 51%–66% of newly localized true pairs simultaneously trigger local false splitting on the matched wide single pore, explaining why physics-guided projection alone improves pair localization without enhancing true paired discrimination (`PairCorrect`). Second, **training background diversity** is the dominant driver of detection gains: expanding backgrounds from 15 to 60 increases overall simulated recall from 40.40% to 48.33% and preserves statistically significant gains across equal-FP FROC operating points, albeit with elevated unseen-blank false positives. Third, two `2 × 2` factorial analyses reveal negative interactions when shallow contrast enhancement is combined with either physics-guided projection or expanded backgrounds, whereas training-only shallow auxiliary heads mainly induce conservative output suppression. Fourth, mechanism diagnostics trace these limits to severe small-background memorization and the coarse stride-16/32 spatial resolution funnel of the detector neck. All quantitative findings are strictly scoped to controlled simulated radiographs, establishing an anti-over-splitting paired evaluation protocol and prioritizing background diversity and high-resolution feature pathways over shallow module stacking.

**Keywords**: Weld radiographic testing; Porosity detection; Physics-guided projection augmentation; Close-pair resolution

---

## Highlights

- A nine-grid paired panel (1,080 true-pair vs. wide-single scenes) and frozen `1r` protocol expose a false-splitting trap: 51%–66% of newly localized pairs split the matched wide single pore.
- Eleven three-seed controlled arms and two `2 × 2` factorial designs under a unified `D-FINE-N` budget disentangle physics projection, background diversity, and shallow interventions.
- Expanding training backgrounds (`N15 → N60`) dominates overall recall and equal-FP FROC gains, whereas shallow `MLCE` exhibits negative interactions with both physics projection and `N60` backgrounds.
- Gradient-ratio, gating, and stride-16/32 resolution-funnel diagnostics explain why shallow enhancement and auxiliary heads fail to overcome close-pair physical and structural bottlenecks.

---

## 1. Introduction

Radiographic testing (RT) is widely employed for the nondestructive evaluation of welds in pressure vessels, oil and gas pipelines, and aerospace structures owing to its high sensitivity to volumetric internal discontinuities and permanent imaging record. Among weld discontinuities, **porosity** is one of the most prevalent defect types, and industrial acceptance codes impose strict quantitative limits on pore count, inter-pore spacing, and cluster density. In automated radiographic interpretation, two challenging regimes continue to limit reliability: (i) **weak-display porosity**, where small pores exhibit local contrast-to-noise ratios (CNRs) approaching background grain and weld-crown texture variations due to thickness gradients, scattered radiation, film granularity, and geometric unsharpness; and (ii) **closely spaced and clustered porosity**, where convolution with the imaging point spread function (PSF) rapidly fills the intensity valley between adjacent pores as inter-pore spacing approaches the pore diameter, causing detectors to merge neighboring pores into a single bounding box and systematically underestimate cluster counts.

Deep learning has substantially advanced automated weld radiograph analysis. Regarding datasets and general detection baselines, Zhao et al. [1] introduced the SWRD dataset comprising 3,675 real seam-weld radiographs and benchmarked YOLOv8 models across six defect classes, while Palma-Ramírez et al. [5] applied transfer-learned ResNet50 classification across RIAWELC, GDXray, and private low-quality radiographs, observing marked cross-domain degradation and noting that image-level classification cannot provide per-pore localization or counts. On the architectural side, Yang et al. [3] proposed a boundary-guided feature modulation network to curb boundary over-expansion and background false positives in weld defect segmentation, and Xue et al. [9] developed MADet with multi-dimensional feature fusion and attention modules to enhance small and low-contrast weld defect detection. Nevertheless, pixel-level segmentation scores (e.g., Dice or IoU) and aggregate detection metrics (e.g., mAP50) do not directly reflect whether closely spaced pores are resolved as separate instances, nor do they isolate weak-pore recall under controlled false-positive budgets.

Because expertly annotated real weld radiographs are scarce, synthetic and simulation-based data augmentation has become an important research direction in nondestructive testing. Lindgren and Wirdelius [2] formulated a radiographic imaging model incorporating X-ray attenuation, projection geometry, detector response, and noise for thin titanium welds, validating synthetic-to-real fidelity via spatial resolution and noise power spectra. Bosse et al. [7] combined CAD pore modeling, X-ray simulation, and machine learning for aluminum die-casting porosity characterization, while highlighting the impact of simulation simplifications and hardware differences on evaluation boundaries. For deep-learning augmentation, Li et al. [6] blended local real defects into defect-free weld backgrounds (ordinary defect transplantation) to boost high-resolution YOLO detection; Wang et al. [10] employed attention-augmented DA-DCGAN synthesis with MAU-Net segmentation for pressure-vessel weld rating; Tyystjärvi et al. [4] systematically compared conventional and virtual-defect augmentation in aerospace weld digital radiography using reliability metrics (probability of detection, POD, and $a_{90/95}$), demonstrating benefits in low-data regimes; and Shen et al. [8] recently proposed a physics-guided memory-enhanced semi-supervised framework (PMSDM) in *NDT & E International*, combining physics-guided defect synthesis with localization/classification memory modules.

Despite these advances, three methodological gaps remain unresolved from a strict causal-attribution and evaluation-rigor perspective:

1. **Confounding between augmentation signal modality and sample/background diversity**. Prior studies introducing physics-guided synthesis frequently alter training background counts, defect layouts, or network modules simultaneously (e.g., jointly adding memory or attention modules [8, 9]). Without holding the detector, background set, pore layout, and optimizer update budget strictly fixed, it is impossible to separate gains attributable to physically consistent projection signals from those driven by increased background or sample volume.
2. **Neglect of the "wide-single false-splitting trap" in close-pair evaluation**. Conventional evaluations report only whether two adjacent pores receive two separate detections (pair localization rate), omitting a **matched elongated wide single pore** negative control placed at the identical background location, orientation, and peak contrast. Any modification that merely lowers the detector's threshold for splitting elongated dark blobs into two boxes will inflate apparent pair localization while simultaneously over-splitting wide single pores into false pairs.
3. **Unclear interactions among shallow feature enhancement, auxiliary supervision, and data scale**. Although injecting local contrast enhancement or auxiliary center/discrimination losses at shallow backbone stages (stride 4) appears intuitive for weak small pores, whether such shallow modifications survive the downsampling bottleneck of modern lightweight end-to-end detectors—such as `D-FINE-N` [11], whose `HGNetv2-B0` backbone feeds only stride-16 and stride-32 features to the encoder—and whether their effects remain additive across augmentation modalities and background scales have not been tested via factorial experiments and internal diagnostics.

To address these gaps, this study conducts a strictly controlled multi-factor investigation of weak-pore detection and close-pair resolution in simulated weld radiographs. Our main contributions and explicit scope boundaries are:

1. **An anti-over-splitting physics-constrained simulation and paired evaluation benchmark**. We implement a 3D parallel-beam ellipsoid ray-chord union projection model (`C`) paired with matched ordinary pore copy-paste (`B`), define an observable robust plane-detrended MAD CNR criterion for frozen weak-pore stratification, and construct a `3 × 3` spacing–blur paired panel of 1,080 true-pair versus wide-single scenes across 40 unseen backgrounds, quantifying both true resolving power (`PairCorrect`) and the physical pixel-identity limit at `0.55D, σ = 1.6`.
2. **Eleven controlled three-seed experimental arms and two `2 × 2` factorial designs under a fixed budget**. Using grayscale `384 × 384` `D-FINE-N`, we systematically evaluate ordinary paste (`B`), physics projection (`C`), paired wide-single hard-negative replacement (`D`), shallow multi-scale local contrast enhancement (`MLCE` in `E / E1 / F / I`), training-only pore-center auxiliary supervision (`PCAS` in `G`), paired pair-vs.-wide discrimination loss (`PPDS` in `H0 / H`), and training background scaling (`N60-B`), with all paired contrasts quantified via 20,000-draw background-clustered paired Bootstrap 95% confidence intervals (CIs).
3. **Empirical identification of the false-splitting trap and causal factor hierarchy**. We demonstrate that 51.1%–66.2% of newly localized true pairs across `C`, `E1`, `F`, and `N60-B` coincide with local false splitting on the matched wide single pore; that expanding training backgrounds (`N15 → N60`) is the only intervention yielding robust recall gains across both frozen thresholds and equal-FP FROC budgets; and that shallow `MLCE` exhibits statistically significant negative interactions with both physics projection and `N60` backgrounds.
4. **Mechanistic diagnosis and strict scientific scope boundaries**. Through gradient-norm ratios, spatial gate selectivity, train–dev memorization audits, and stride-16/32 resolution-funnel analysis, we explain why shallow interventions fail to improve close-pair resolution. All completed quantitative results are strictly bounded to simulated radiographs rather than real-film industrial POD; we transparently report the current admission status of our archived real 16-bit weld films and define interfaces for future blind real-film validation.

---

## 2. Physics-Constrained Porosity Projection Modeling and Dataset Design

### 2.1 Relative Gray-Level Physics Projection Model (Arm `C`)

To synthesize porosity indications with consistent 3D geometry and imaging blur, we employ a 3D parallel-beam ellipsoid ray-chord integration model (`projection.py`). Let $(x, y)$ denote the radiograph plane and $z$ the beam propagation depth. For the $m$-th 3D ellipsoidal pore with semi-axes $(a_m, b_m, c_m)$, center $(x_m, y_m, z_m)$, and in-plane orientation $\theta_m$, rotating a sub-ray coordinate $(x, y)$ into the ellipsoid's local principal frame $(u_m, v_m)$ yields the depth half-chord length:

$$
h_m(x, y) = c_m \sqrt{\max\!\left(0,\; 1 - \frac{u_m^2}{a_m^2} - \frac{v_m^2}{b_m^2}\right)}. \tag{1}
$$

When adjacent pores partially overlap in projection, simple additive summation would double-count overlapping path lengths. Instead, we compute the measure of the depth-interval union across all intersecting ellipsoids along each sub-ray:

$$
L_{\text{ray}}(x, y) = \operatorname{meas}\!\left(\bigcup_{m:\, h_m(x,y) > 0} \bigl[z_m - h_m(x, y),\; z_m + h_m(x, y)\bigr]\right). \tag{2}
$$

Within each native detector pixel, $L_{\text{ray}}(x, y)$ is averaged over a uniform $9 \times 9$ sub-ray grid to obtain the pixel-level equivalent chord length $L(x, y)$. The relative gray-level pore increment is then rendered via linear attenuation approximation and convolution with a 2D Gaussian PSF $G_{\sigma}$:

$$
\Delta(x, y) = G_{\sigma} * \left[ s \, q \, \sigma_b \, \frac{L(x, y)}{2r} \right], \tag{3}
$$

where $s \in \{-1, +1\}$ is background polarity, $q$ is the nominal target CNR parameter, $\sigma_b$ is the simulated noise scale of the input defect-free background, $2r$ is the reference diameter chord, and $\sigma \in \{0.6, 1.0, 1.6\}$ native pixels is the PSF standard deviation. The increment $\Delta(x, y)$ is added to the defect-free simulated background patch (central `96 × 96` crop for training augmentation), clipped, and quantized to 8-bit grayscale.

We explicitly note that Eq. (3) represents a **relative gray-level physical projection model** that preserves 3D ellipsoidal geometry, overlapping chord unions, and PSF blur coupling, rather than an absolute equipment-calibrated X-ray attenuation simulation incorporating tube spectrum hardening, scatter buildup, or film characteristic curves [2].

### 2.2 Matched Ordinary Pore Copy-Paste (`B`) and Paired Wide-Single Hard Negatives (`D`)

To cleanly isolate signal generation modality from background, layout, and sample-count effects, the ordinary copy-paste baseline (`B`, `dataset.py`) shares the exact same training backgrounds, pore centers, ellipse geometries, and per-epoch view budget as physics projection (`C`). Specifically, `B` extracts isolated single-pore donor templates exclusively from the current training split's simulated base images: the median intensity within a normalized elliptical annulus $1.3 \le \rho \le 1.9$ is subtracted, multiplied by donor polarity and a smooth taper mask $\operatorname{clip}\bigl((1 - \rho)/0.18,\, 0,\, 1\bigr)$, then rotated, bilinearly scaled to each target ellipse, and summed into a scene template $T(x, y)$. For non-blank scenes, $T(x, y)$ is peak-matched to the corresponding physics-projection increment $\Delta$:

$$
\Delta_{\text{paste}}(x, y) = s \, T(x, y) \, \frac{\max |\Delta|}{\max T}. \tag{4}
$$

Both augmentation arms match the scene-level expected peak increment without forcing per-pore integral or post-hoc CNR equality; zero-signal views remain defect-free blanks. All donors originate strictly from the simulated training subset, preventing cross-split leakage.

To directly target wide-single false splitting, Arm `D` (and subsequent `H0 / H` arms sharing `D` data) retains the exact `1,440` views/epoch budget and `420` true-pair views while introducing `33` paired wide single-pore images generated from training physics-projection layouts (sharing identical background, anchor, orientation, and peak amplitude with their paired true-pair scenes, but annotated with a single ground-truth box). Each wide single-pore image is exposed twice per epoch, replacing `66` round single-pore training slots of Arm `C`. Post-hoc pixel inspection revealed that `15` of these `33` training true-pair vs. wide-single pairs differed by a maximum of only `1 DN` across all pixels—a near-degenerate physical property that critically informs our mechanism analysis in Sections 4.3 and 4.6.

### 2.3 Observable Robust Plane-Detrended CNR and Frozen Weak-Pore Stratification

To define weak pores purely from observable image content rather than latent simulation parameters $q$, we compute a **local robust plane-detrended MAD CNR** for every annotated pore (`measure_annotations.py`). Constructing an axis-aligned ellipse from each half-open ground-truth box with pixel centers at $(i+0.5, j+0.5)$ and normalized elliptical radius $\rho$, we define the pore core as $\rho \le 0.8$ and the reference annulus as $1.45 \le \rho \le 2.65$ excluding any pixels within a 1-pixel dilation of other ground-truth boxes. A local tilted plane $p(x, y) = \beta_0 + \beta_x \,\mathrm{d}x + \beta_y \,\mathrm{d}y$ is fitted to the reference annulus via three iterations of robust least squares: at each iteration, full-annulus residuals $d = I - p$ yield the median $m = \operatorname{median}(d)$ and robust noise scale $\hat{\sigma} = 1.4826 \operatorname{median}|d - m|$, and inliers satisfying $|d - m| \le 3.5\hat{\sigma}$ are retained for the next fit. The observable CNR is then defined as:

$$
\mathrm{CNR} = \frac{\bigl|\operatorname{median}_{\text{core}}(I - p) - m\bigr|}{\hat{\sigma}}. \tag{5}
$$

Pores with fewer than `3` valid core pixels, fewer than `24` annulus pixels, fewer than `12` inliers, design-matrix rank `< 3`, or $\hat{\sigma} \le 10^{-10}$ are marked as weak-label unknown; they remain in the overall recall denominator but are excluded from the weak-pore subset. The weak-pore threshold is permanently frozen at the lower tertile of historical training measurable CNRs, **$\mathrm{CNR} \le 0.8275$** (`0.8275460247153593`), without re-computing quantiles on `N15`, `N60`, development, or panel sets.

### 2.4 Zero-Overlap Data Partitioning and the Nine-Grid Paired Panel

All datasets undergo strict zero-overlap auditing by background source ID and generation seed (`dataset_splits_audit.csv`):

1. **Training Sets**:
   - `N15-B/C` (used by `B, C, E, E1, F, G`): `15` training backgrounds, `180` base + `180` augmented images (`360` image IDs, `651` pores), exposed `4×` per epoch to yield `1,440` views/epoch (`1,200` positive + `240` blank), or `96` exposures per background per epoch.
   - `N15-D` (used by `D, H0, H`): `N15-C` plus `33` paired wide single-pore IDs (`393` image IDs total), preserving `1,440` views/epoch (`1,200` positive + `240` blank).
   - `N60-B` (used by `N60-B, I`): the original `15` training backgrounds plus `45` independent simulated backgrounds (`60` backgrounds, `1,440` image IDs representing `1,320` unique pixel inputs due to blank reuse), **strictly reusing the same `15` simulated donor templates as `N15-B`**, preserving `1,440` views/epoch (`1,200` positive + `240` blank) while reducing per-background exposure from `96` to `24` per epoch.
2. **Fixed Development Set (`S3_val`)**: `20` unseen backgrounds, `240` full `128 × 128` simulated radiographs (`20` blanks), `420` pores, including `104` labeled weak pores (`21` isolated single-pore + `83` multi-pore) and `125` weak-label-unknown pores (retained in the `420` total denominator). The `20` blanks calibrate frozen thresholds; all `240` images evaluate equal-FP development FROC.
3. **Spacing–Blur Paired Discrimination Panel (`Panel`)**: `40` unseen backgrounds disjoint from both training and development sets, with `120` fixed anchors. Each anchor is rendered across a `3 × 3` grid of normalized inter-pore spacing (`0.55D, 0.85D, 1.10D`, where $D$ is component pore diameter, typically `3 px`) and Gaussian blur ($\sigma \in \{0.6, 1.0, 1.6\}$ native pixels) as a matched **true-pair** and **wide single-pore** image sharing identical background, anchor, and peak amplitude (`120` pairs/cell, `1,080` pairs total; `2,160` positive + `40` shared blank = `2,200` images). Two physically diagnostic subsets are identified:
   - **`clue25` (measurable-valley subset, `25/120` pairs)**: located in the easiest cell (`1.10D, σ = 0.6`), exhibiting a measurable intensity valley between the lower pore peak and the midpoint along the center-to-center line;
   - **`identical29` (pixel-identical limit subset, `29/120` pairs)**: located in the hardest cell (`0.55D, σ = 1.6`), where the 8-bit quantized true-pair and wide single-pore images are **pixel-for-pixel identical**, defining an absolute physical identifiability ceiling for any single-image detector.
4. **40-Background Retrospective Confirmation Set (`N60CF`)**: `480` standard simulated radiographs (`40` blanks, `840` pores, `181` weak pores, `80` close pairs) used to verify ranking stability across `B, E1, N60-B, I`. Because `N60CF` shares all `40` backgrounds and `160` pixel inputs with `Panel`, it is reported strictly as a consistency check rather than an independent external test set.

Fig. 1 illustrates background-subtracted physics-projection signals and line profiles for single, pair, and five-pore cluster examples from `N15` (Fig. 1a), alongside the `3 × 3` paired true-pair versus wide-single windows and center-line profiles for fixed anchor `N60CF_G023_pair110` (Fig. 1b–c), showing the physical transition from a clear valley at `1.10D, σ = 0.6` (`4.02 DN`, `1.19×` local noise) to complete pixel identity at `0.55D, σ = 1.6`.

> **[Insert Fig. 1 here]**: [Fig1_physics_and_panel_examples.png](file:///D:/RT新课题/论文初稿/Manuscript_Evidence_Pack_20261218/04_figures/Fig1_physics_and_panel_examples.png)
> **Fig. 1. Physics-guided projection augmentation signals and the `3 × 3` spacing–blur paired discrimination panel.** (a) Representative single-pore, pair, and five-pore cluster examples from `N15` physics-projection augmentation (zero-signal background subtracted, polarity aligned, display range `0–15 DN`) with 33-pixel line profiles along the dashed transects; (b–c) `13 × 13` native-pixel paired windows (left: true pair; right: wide single pore; fixed display window `101–121 DN`) and bilinearly sampled center-line profiles for fixed anchor `N60CF_G023_pair110` across three spacings (`0.55D, 0.85D, 1.10D`) and three blur levels (`σ = 0.6, 1.0, 1.6` native pixels). The `1.10D, σ = 0.6` cell exhibits a measurable valley (`clue25`), whereas `0.55D, σ = 1.6` is pixel-identical (`identical29`).

---

## 3. Detection Framework, Interventions, and Frozen Evaluation Protocol

### 3.1 Unified Detector Baseline and Grayscale Preprocessing

All 11 experimental arms employ the lightweight real-time end-to-end detector **`D-FINE-N`** [11] with an `HGNetv2-B0` backbone initialized from COCO weights. Crucially, while `backbone.stages.0` produces stride-4 shallow features (`64 × 96 × 96`), the default neck configuration (`return_idx: [2, 3]`) passes only stride-16 (`24 × 24`) and stride-32 (`12 × 12`) feature maps into the hybrid encoder and decoder.

All images undergo identical grayscale preprocessing and inverse box mapping (`method/training_engine.py`): intensities are normalized to $[0, 1]$ (inverting negative-polarity images via $1 - I$), quantized to 8-bit, bilinearly upsampled by `3×`, rescaled to $[0, 1]$ to yield $J$, and median-centered via $X = \operatorname{clip}\bigl(J - \operatorname{median}(J) + 0.5,\, 0,\, 1\bigr)$. Full `128 × 128` radiographs map directly to `384 × 384`; `96 × 96` augmented crops upsample to `288 × 288` and receive 48-pixel constant `0.5` padding on all four sides to reach `384 × 384`, replicated across three input channels. Predicted boxes are mapped back to native pixel coordinates by subtracting padding, dividing by `3`, filtering valid centers, and clipping to image bounds, with half-open box centers defined as $\bigl((x_0 + x_1 - 1)/2,\, (y_0 + y_1 - 1)/2\bigr)$.

To eliminate hyperparameter confounding, all 11 arms share an identical training budget: **FP32 precision**, AdamW optimizer (backbone learning rate $10^{-5}$, encoder/decoder and added modules $10^{-4}$, weight decay $10^{-4}$, gradient-norm clipping `0.1`), batch size `8`, `1,440` views/epoch (`180` batches), and `60` epochs (**`10,800` optimizer updates**), always evaluating the final epoch-60 checkpoint without development-set early stopping. Every arm is trained and evaluated across three independent seeds (`42, 142, 242`).

### 3.2 Four Architectural and Training Interventions

Building upon baseline `B`, we systematically evaluate four targeted interventions:

1. **Multi-Scale Local Contrast Enhancement (`MLCE`, Arms `E / E1 / F / H0 / H / I`)**:
   Attached at `backbone.stages.0` (stride 4, $F \in \mathbb{R}^{64 \times 96 \times 96}$; `method/mlce.py`), `MLCE` computes FP32 local standardized contrast maps across three pooling kernels $k \in \{3, 5, 7\}$ (stride-1 average pooling $A_k$ excluding padding):

   $$
   C_k = \operatorname{clip}\!\left(\frac{F - A_k F}{\sqrt{\max\!\bigl(A_k(F^2) - (A_k F)^2,\, 0\bigr) + 10^{-4}}},\; -5,\; 5\right). \tag{6}
   $$

   Concatenating $C_3, C_5, C_7$ (`192` channels) through two bias-free `1 × 1` convolutions (`192 → 16 → 64` with ReLU) produces update $U$, modulated by a zero-initialized spatial gate $g = \sigma(\operatorname{Conv}_{1\times 1}(F))$ (initial value `0.5`) and learnable scalar residual coefficient $\alpha$:

   $$
   F_{\text{out}} = F + \alpha \, g \odot U. \tag{7}
   $$

   Arm `E` initializes $\alpha_0 = 10^{-4}$; after observing near-identity behavior in `E`, Arms `E1, F, H0, H, I` raise the initialization to $\alpha_0 = 0.1$. `MLCE` adds only `4,162` deployed parameters (`+0.11%`) and `0.19 GFLOPs`.

2. **Training-Only Pore-Center Auxiliary Supervision (`PCAS`, Arm `G`)**:
   To inject fine spatial center gradients into stride-4 features with zero inference overhead, Arm `G` attaches a training-only heatmap head (`55,521` parameters, discarded at deployment) to unmodified `backbone.stages.0`. Ground-truth centers $(x, y)$ map to stride-4 grid coordinates $u = ((x+0.5)\cdot 3 + p)/4 - 0.5$ with feature radius $r_f = 3r/4$. Gaussian standard deviations clamp $r_f/3$ to $[0.5, 2.0]$ and further cap at $d/3$ when a finite nearest-neighbor center distance $d$ exists to prevent peak merging. Taking the pixel-wise maximum over Gaussians and setting nearest integer centers to `1`, the per-image modified Gaussian Focal Loss is:

   $$
   L_c = -\frac{1}{Z} \left[ \sum_{y_i = 1} (1 - p_i)^2 \log p_i + \sum_{y_i < 1} p_i^2 (1 - y_i)^4 \log(1 - p_i) \right], \tag{8}
   $$

   where $Z$ is the number of positive peaks (or total grid cells for blank images), yielding total loss $L_{\text{det}} + 0.1 L_c$.

3. **Paired Batching and Training-Only Pair-vs.-Wide Discrimination Loss (`PPDS`, Arms `H0 / H`)**:
   Arm `H0` combines `D` data with `MLCE` ($\alpha_0 = 0.1$) and paired batching, grouping the `33` true-pair views (2nd and 4th exposures) with their `2×` matched wide single-pore views into `66` pairs assigned to `66` distinct batches per epoch. Arm `H` reuses the exact batch sequence of `H0` and adds a training-only `PPDS` head (`23,385` parameters, removed at inference) on post-`MLCE` stride-4 features via `7 × 7` `ROIAlign` (scale `0.25`, sampling ratio `2`, `aligned=True`) over an anchor-centered square of side `1.5×` the wide-pore major axis, outputting pair and wide-single logits $z_d, z_w$:

   $$
   L_{\text{PPDS}} = 0.1 \left[ \frac{1}{2}\bigl(\operatorname{BCEWithLogits}(z_d, 1) + \operatorname{BCEWithLogits}(z_w, 0)\bigr) + 0.5\,\operatorname{softplus}(0.5 - z_d + z_w) \right]. \tag{9}
   $$

   Contrasting `H` against `H0` isolates the exact net effect of `PPDS`.

4. **Training Background Diversity Expansion (`N60-B / I`)**:
   Holding `1,440` views/epoch, `10,800` updates, and the `15` donor templates constant, `N60-B` expands training backgrounds from `15` to `60`, while `I` combines `N60-B` with `MLCE` ($\alpha_0 = 0.1$). Together with `B, C, E1, F`, this establishes two orthogonal `2 × 2` factorial matrices: **Augmentation Modality × MLCE** and **Background Diversity × MLCE**.

Table 1 summarizes the configurations and NVIDIA Tesla P40 computational footprint across all 11 arms. Deployed complexity remains tightly matched (`3.732M–3.736M` parameters, `3.16–3.35 GFLOPs`, `23.0–28.7 ms/image` FP32 latency).

**Table 1. Configuration and computational footprint of all 11 frozen experimental arms (grayscale `384 × 384` `D-FINE-N`, 60 epochs / 10,800 updates, seeds 42/142/242).**

| Arm | Train BGs | Training Data & Augmentation | Architectural / Loss Intervention | Aux Head at Inference | Total / Deployed Params | GFLOPs | P40 Latency (ms/img) | Train Peak Mem (MiB) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **B** | 15 | Ordinary paste (15 donors) | None (unified baseline) | No | 3,731,817 / 3,731,817 | 3.155 | 27.78 | 1,411.2* |
| **C** | 15 | Relative physics projection | None | No | 3,731,817 / 3,731,817 | 3.155 | 27.70 | N/R |
| **D** | 15 | C + 33 wide-single (66 slots) | None | No | 3,731,817 / 3,731,817 | 3.155 | 27.71 | N/R |
| **E** | 15 | Ordinary paste (same as B) | `MLCE` ($\alpha_0=10^{-4}$) | No | 3,735,979 / 3,735,979 | 3.345 | 24.88† | 1,793.9* |
| **E1** | 15 | Ordinary paste (same as B) | `MLCE` ($\alpha_0=0.1$) | No | 3,735,979 / 3,735,979 | 3.345 | 28.70 | 1,792.3* |
| **F** | 15 | Relative physics projection (same as C) | `MLCE` ($\alpha_0=0.1$) | No | 3,735,979 / 3,735,979 | 3.345 | 28.70 | 1,847.6 |
| **G** | 15 | Ordinary paste (same as B) | Training-only `PCAS` (+55,521) | No | 3,787,338 / 3,731,817 | 3.155 | 22.99† | 1,602.3* |
| **H0** | 15 | D data + 66 paired batches | `MLCE` ($\alpha_0=0.1$) | No | 3,735,979 / 3,735,979 | 3.345 | 28.71 | 1,841.6 |
| **H** | 15 | D data + 66 paired batches | `MLCE` ($\alpha_0=0.1$) + `PPDS` (+23,385) | No | 3,759,364 / 3,735,979 | 3.345 | 28.70 | 2,004.4 |
| **N60-B** | 60 | Ordinary paste (same 15 donors) | None (BGs `15 → 60`) | No | 3,731,817 / 3,731,817 | 3.155 | 27.67 | N/R |
| **I** | 60 | Ordinary paste (same as N60-B) | `MLCE` ($\alpha_0=0.1$) | No | 3,735,979 / 3,735,979 | 3.345 | 28.70 | 1,847.6 |

> *Notes*: Same-card paired P40 timing in the HHI round covers 9 arms (`B, C, D, E1, F, H0, H, N60-B, I`; 20 dev blanks rotated 9 times); `†` values for `E, G` come from their original 8-repeat rounds and are not directly comparable for cross-round speedups. `*` denotes preflight peak memory; other recorded values are 3-seed means of 60-epoch training log maxima. N/R: not recorded under the same protocol.

### 3.3 Frozen Evaluation Protocol, Paired Discrimination Metrics, and Statistical Inference

Because `IoU ≥ 0.50` is overly sensitive to 1-pixel boundary shifts on small pores (`3–5` native pixels), all primary evaluations use a frozen **equivalent-radius `1r` one-to-one center-distance matching rule** (`evaluate_n60.py`, `score_panel.py`): Hungarian linear assignment maximizes the number of distinct prediction-to-ground-truth matches with normalized center distance $d / r \le 1$, then minimizes total normalized distance, ensuring two adjacent pores require two distinct predicted boxes.

To prevent threshold-tuning artifacts, every model and seed is **independently calibrated on the same `20` development blanks** by selecting the highest-recall threshold achieving `≤ 20` total false positives (`≤ 1.0 FP/image` on blanks; all `33` models hit exact `20/20`), and then **permanently frozen** when applied to positive development images, the paired panel, and retrospective confirmation. Three false-positive denominators are strictly separated: (1) full development FP (`Dev FP/img`, denominator `240` images); (2) panel shared-blank FP (`Panel Blank FP/img`, denominator `40` unseen blanks); and (3) retrospective confirmation FP (`480` images). Additionally, full-development **equal-FP FROC curves** re-select achievable thresholds at exact budgets of `0.25, 0.50, 1.00, 2.00 FP/image` (`60, 120, 240, 480` total FPs across `240` images) to remove calibration-drift confounding.

On the `1,080`-pair panel, for each anchor-matched true-pair and wide-single scene (`score_bc.py`, `eval_rows.py`):
- $T$: true pair has both component pores independently matched within `1r` (**pair localized**);
- $V$: wide single pore produces two matches at the two virtual pair sites;
- $n_d, n_w$: counts of above-threshold predictions within `3r` of the anchor on the true-pair and wide-single images, respectively ($r$ = component pore radius);
- **Wide-single `3r` local false split**: $n_w \ge 2$;
- **Wide-single correct single detection ($W$)**: $n_w = 1$ with center within $\sqrt{a_w b_w}$ of the wide-pore center ($a_w, b_w$ = semi-axes);
- **Strict joint success**: $T \land (n_w < 2)$ (allows wide-pore misses);
- **Paired simultaneous correctness (`PairCorrect`)**: $T \land W$ (requires independent true-pair localization **and** exact wide-single detection; our primary metric of true resolving power);
- **Local exact `2+1` rate**: $T \land W \land (n_d = 2)$ (additionally excludes spurious third detections within `3r` on the true pair).

Point estimates report three-seed `mean ± sd`. All pairwise contrasts $\Delta = M_A - M_B$ and `2 × 2` factorial interactions use **20,000-draw paired background-cluster Bootstrap** resampling (resampling `20` development backgrounds or `40` panel backgrounds while keeping all scenes, arms, and seeds paired within each background), reporting the 2.5th and 97.5th percentiles as 95% CIs.

---

## 4. Experimental Results and Mechanism Analysis

### 4.1 Overall Performance at Frozen Operating Points

Table 2 reports the complete development and nine-grid panel performance across all 11 arms at their frozen 20-blank operating points. Three first-order patterns stand out:

1. **Within `N15`, single-factor gains are modest and tightly coupled to wide-single false splitting**. Baseline `B` achieves `40.40%` overall recall, `18.59%` weak recall, `44.60%` F1, `0.714 Dev FP/img`, `17.84%` pair localization, `18.12%` wide-single false splitting, and `7.16%` `PairCorrect`. Switching to physics projection (`C`) leaves overall (`40.95%`) and weak (`18.27%`) recall virtually unchanged while raising pair localization to `20.93%` at the expense of higher wide-single splitting (`22.53%`), slightly lowering `PairCorrect` (`6.79%`). Activating `MLCE` at $\alpha_0 = 0.1$ on `B` (`E1`) yields modest gains in overall recall (`42.38%`, `+1.98 pp`), F1 (`46.28%`, `+1.68 pp`), and pair localization (`20.22%`), but again raises wide-single splitting (`22.56%`) and reduces `PairCorrect` (`6.33%`). Combining `C` and `MLCE` (`F`) reaches the highest `N15` weak recall (`21.15%`) and pair localization (`22.07%`), yet pushes wide-single splitting to `26.67%` and drops `PairCorrect` to the lowest value among all 11 arms (`5.68%`).
2. **Training-only shallow auxiliary heads (`PCAS` in `G` and `PPDS` in `H`) act conservatively**. Arm `G` achieves the lowest panel shared-blank FP (`0.733 FP/img`, `−0.275` vs. `B`) and slightly higher precision (`50.84%`), but trails `B` in overall recall (`39.92%`), pair localization (`17.07%`), and `PairCorrect` (`6.23%`). Similarly, `H` reduces wide-single splitting relative to its matched paired-batch control `H0` (`21.67% → 18.46%`), but simultaneously degrades overall recall (`41.27% → 39.21%`), weak recall (`20.83% → 16.67%`), and pair localization (`19.17% → 16.85%`).
3. **Expanding training backgrounds to `N60` (`N60-B`) drives a step-change improvement, whereas adding `MLCE` (`I`) degrades it**. `N60-B` leads all 11 arms across detection metrics: overall recall `48.33%` (`+7.94 pp` vs. `B`), weak recall `27.24%` (`+8.65 pp`), isolated weak recall `47.62%` (`+12.70 pp`), F1 `48.03%` (`+3.43 pp`), pair localization `28.83%` (`+10.99 pp`), strict joint `9.44%` (`+2.22 pp`), and `PairCorrect` `9.26%` (`+2.10 pp`), accompanied by higher unseen-image FPs (`0.926 Dev FP/img`, `1.450 Panel Blank FP/img`) and wide-single splitting (`27.25%`). Adding `MLCE` to `N60-B` (Arm `I`) underperforms `N60-B` in overall recall (`46.59%`), weak recall (`24.68%`), pair localization (`27.19%`), and `PairCorrect` (`8.40%`), while further elevating wide-single splitting (`29.04%`).

**Table 2. Primary development-set and nine-grid paired-panel metrics across all 11 arms at frozen operating points (3-seed `mean ± sd`).**

| Arm | Recall (%) | Weak Recall (%) | Isolated Weak (%) | Precision (%) | F1 (%) | Dev FP (/img) | Count MAE | Panel Blank FP (/img) | Pair Localized (%) | Wide Split (%) | Wide Single (%) | Strict Joint (%) | PairCorrect (%) | Exact 2+1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B** | 40.40±0.36 | 18.59±1.47 | 34.92±7.27 | 49.81±2.04 | 44.60±0.89 | 0.714±0.058 | 1.024±0.047 | 1.008±0.138 | 17.84±0.99 | 18.12±1.92 | **40.40±3.25** | 7.22±0.72 | 7.16±0.70 | 6.05±0.83 |
| **C** | 40.95±1.04 | 18.27±1.92 | 36.51±9.91 | **52.74±2.74** | 46.06±0.36 | **0.646±0.084** | 1.046±0.038 | 0.983±0.401 | 20.93±3.47 | 22.53±5.62 | 36.02±2.10 | 6.94±0.52 | 6.79±0.44 | 5.65±0.09 |
| **D** | 41.11±1.45 | 18.91±1.47 | 34.92±2.75 | 50.24±3.12 | 45.18±1.37 | 0.717±0.100 | 1.056±0.039 | 1.100±0.050 | 19.63±1.60 | 23.27±1.48 | 37.01±2.04 | 6.48±0.33 | 6.42±0.30 | 4.97±0.42 |
| **E** | 40.16±0.36 | 19.23±0.96 | 34.92±7.27 | 50.77±0.95 | 44.84±0.20 | 0.682±0.032 | 1.007±0.032 | 0.842±0.138 | 18.67±1.33 | 18.67±2.03 | 38.55±1.31 | 6.91±0.66 | 6.79±0.66 | 5.49±0.53 |
| **E1** | 42.38±2.08 | 20.51±2.78 | 36.51±2.75 | 51.02±1.03 | 46.28±1.25 | 0.713±0.050 | 1.026±0.086 | 1.000±0.175 | 20.22±1.35 | 22.56±1.96 | 35.68±1.75 | 6.42±0.54 | 6.33±0.53 | 5.03±0.37 |
| **F** | 41.83±3.57 | 21.15±3.85 | 33.33±4.76 | 48.58±1.00 | 44.89±2.16 | 0.775±0.072 | 1.068±0.009 | 1.150±0.175 | 22.07±2.63 | 26.67±4.99 | 33.30±2.24 | 5.86±0.11 | 5.68±0.21 | 4.23±0.93 |
| **G** | 39.92±1.92 | 19.87±2.42 | 34.92±7.27 | 50.84±1.71 | 44.70±1.41 | 0.676±0.055 | 1.039±0.054 | **0.733±0.138** | 17.07±1.10 | 18.43±3.29 | 38.27±1.15 | 6.27±0.51 | 6.23±0.46 | 5.12±0.51 |
| **H0** | 41.27±2.08 | 20.83±4.84 | 34.92±16.72 | 50.49±0.56 | 45.40±1.28 | 0.708±0.038 | **0.978±0.078** | 1.000±0.238 | 19.17±0.93 | 21.67±1.21 | 38.06±2.49 | 6.76±0.67 | 6.64±0.77 | 5.43±0.69 |
| **H** | 39.21±1.31 | 16.67±2.94 | 26.98±2.75 | 51.53±2.59 | 44.51±1.42 | 0.647±0.063 | 0.997±0.100 | 1.000±0.300 | 16.85±0.88 | 18.46±2.42 | 39.04±2.36 | 6.60±0.28 | 6.36±0.37 | 5.34±0.21 |
| **N60-B** | **48.33±0.48** | **27.24±1.11** | **47.62±4.76** | 47.73±0.59 | **48.03±0.53** | 0.926±0.013 | 1.000±0.022 | 1.450±0.205 | **28.83±0.62** | 27.25±1.17 | 38.89±0.67 | **9.44±0.64** | **9.26±0.61** | **6.98±0.84** |
| **I** | 46.59±1.10 | 24.68±2.42 | 41.27±2.75 | 47.26±1.19 | 46.90±0.49 | 0.911±0.059 | 1.043±0.068 | 1.358±0.426 | 27.19±2.85 | 29.04±4.39 | 37.59±2.94 | 8.46±0.19 | 8.40±0.19 | 6.20±0.28 |

> *Notes*: Development denominators are 240 images, 420 pores, and 104 weak pores (21 isolated + 83 multi-pore); panel denominators are 1,080 matched pairs and 40 shared blanks. Boldface highlights the best column mean (excluding Wide Split).

### 4.2 Equal-False-Positive Development FROC Analysis

Because `N60-B` and `I` incur higher actual development FPs (`0.926` and `0.911 FP/img`) than `B` (`0.714`) and `C` (`0.646`) at their blank-calibrated thresholds, equal-FP development FROC analysis is essential to verify whether recall gains persist under identical false-positive budgets (Fig. 2 and Table 3).

**When full-development FP counts are matched exactly, `N60-B` retains statistically significant overall recall advantages across all four operating points**: `+5.71 pp [+1.27, +10.71]` at `0.25 FP/img`, `+5.32 pp [+1.27, +9.52]` at `0.50 FP/img`, `+5.32 pp [+1.67, +10.24]` at `1.00 FP/img`, and `+7.54 pp [+3.49, +10.79]` at `2.00 FP/img`—with all four 95% CI lower bounds strictly above zero. Weak recall for `N60-B` reaches `28.21%` (`+5.45 pp`) at `1.00 FP/img` and `36.54%` (`+8.97 pp`) at `2.00 FP/img`, though CIs span zero due to the 20-background sample size.

By contrast, `N15` arms (`C, E1, F, G`) show small overall recall differences versus `B` across `0.25–1.00 FP/img` with all CIs crossing zero. Although `G` lifts weak recall slightly at `1.00 FP/img` (`26.28%`, `+3.53 pp [−0.30, +6.87]`), pore-level auditing shows `~73%` of that gain stems from five-pore clusters (only `+1.59 pp` on isolated weak pores) and recedes by `2.00 FP/img`. Meanwhile, `I` trails `N60-B` at every FROC operating point (`46.98%` vs. `48.81%` at `1.00 FP/img`; `52.38%` vs. `54.76%` at `2.00 FP/img`), confirming that its deficit is not a threshold-calibration artifact.

> **[Insert Fig. 2 here]**: [Fig2_development_froc_curves.png](file:///D:/RT新课题/论文初稿/Manuscript_Evidence_Pack_20261218/04_figures/Fig2_development_froc_curves.png)
> **Fig. 2. Equal-FP development FROC curves (20 backgrounds, 240 full images).** Left: overall porosity recall (420 pores); right: labeled weak-pore recall (104 pores). Curves represent unsmoothed 3-seed means of achievable integer-FP operating points.

**Table 3. Equal-FP development FROC overall recall and weak recall at four exact FP budgets (3-seed mean and paired Δ vs. `B` with 95% CI, in `%` / `pp`).**

| Arm | 0.25 FP/img Recall (Δ vs B) | 0.50 FP/img Recall (Δ vs B) | 1.00 FP/img Recall (Δ vs B) | 2.00 FP/img Recall (Δ vs B) | 1.00 FP/img Weak (Δ vs B) | 2.00 FP/img Weak (Δ vs B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B** | 30.63 (ref) | 36.90 (ref) | 43.49 (ref) | 47.22 (ref) | 22.76 (ref) | 27.56 (ref) |
| **C** | 31.83 (+1.19 [−5.00, +5.95]) | 38.25 (+1.35 [−1.03, +4.37]) | 45.63 (+2.14 [−0.16, +4.52]) | 50.24 (**+3.02 [+0.16, +5.40]**) | 24.04 (+1.28 [−4.31, +8.46]) | 32.05 (+4.49 [−1.02, +9.48]) |
| **E1** | 31.83 (+1.19 [−1.03, +5.16]) | 40.24 (+3.33 [−0.16, +5.32]) | 44.21 (+0.71 [−0.63, +2.70]) | 48.81 (+1.59 [−0.24, +2.78]) | 23.40 (+0.64 [−2.75, +5.07]) | 31.09 (+3.53 [−0.57, +5.71]) |
| **F** | 32.06 (+1.43 [−1.90, +5.32]) | 38.73 (+1.83 [−1.67, +4.60]) | 44.52 (+1.03 [−1.83, +4.52]) | 49.68 (+2.46 [−0.24, +4.76]) | 25.00 (+2.24 [−4.38, +9.67]) | 33.33 (**+5.77 [+0.95, +10.68]**) |
| **G** | 31.19 (+0.56 [−2.54, +5.08]) | 36.98 (+0.08 [−2.06, +2.38]) | 43.89 (+0.40 [−1.51, +2.46]) | 47.62 (+0.40 [−1.51, +1.83]) | 26.28 (+3.53 [−0.30, +6.87]) | 29.81 (+2.24 [−0.96, +5.13]) |
| **H0** | 31.35 (+0.71 [−2.70, +4.92]) | 37.94 (+1.03 [−1.75, +3.81]) | 44.68 (+1.19 [−1.35, +4.13]) | 48.97 (+1.75 [−0.87, +4.29]) | 26.28 (+3.53 [−2.85, +9.89]) | 31.73 (+4.17 [−2.30, +10.71]) |
| **H** | 30.16 (−0.48 [−4.84, +4.52]) | 36.67 (−0.24 [−4.29, +2.70]) | 42.14 (−1.35 [−4.05, +1.51]) | 46.59 (−0.63 [−3.73, +2.70]) | 21.79 (−0.96 [−6.51, +3.75]) | 28.21 (+0.64 [−4.85, +5.84]) |
| **N60-B** | **36.35** (**+5.71 [+1.27, +10.71]**) | **42.22** (**+5.32 [+1.27, +9.52]**) | **48.81** (**+5.32 [+1.67, +10.24]**) | **54.76** (**+7.54 [+3.49, +10.79]**) | **28.21** (+5.45 [−2.99, +15.58]) | **36.54** (+8.97 [−0.83, +17.87]) |
| **I** | 35.00 (**+4.37 [+0.48, +10.40]**) | 40.71 (+3.81 [−0.16, +7.94]) | 46.98 (**+3.49 [+0.48, +7.62]**) | 52.38 (**+5.16 [+1.83, +8.49]**) | 25.32 (+2.56 [−3.64, +10.36]) | 34.62 (+7.05 [+0.00, +12.84]) |

### 4.3 Close-Pair Localization vs. Wide-Single False Splitting: The False-Splitting Trap

The central methodological finding of this study emerges from the 1,080-pair trade-off plane (Fig. 3), paired Bootstrap contrasts (Table 4), and per-scene fate decomposition (Table 5). As shown in Fig. 3 (left), all 11 arms lie along a positively sloped diagonal band in the wide-single splitting vs. pair localization plane: every intervention that substantially raises true-pair localization (`C, E1, F, H0, N60-B, I`) simultaneously drives up wide-single false splitting.

**Table 4. Paired contrasts at frozen operating points with 20,000-draw background-clustered Bootstrap 95% CIs.**

| Contrast | Recall (pp) | Weak Recall (pp) | Precision (pp) | F1 (pp) | Panel Blank FP (/img) | Pair Localized (pp) | Wide Split (pp) | Strict Joint (pp) | PairCorrect (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C − B** | +0.56 [−1.43, +2.70] | −0.32 [−4.64, +4.55] | +2.93 [−0.96, +6.88] | +1.46 [−0.57, +3.42] | −0.025 [−0.175, +0.125] | **+3.09 [+0.96, +5.25]** | **+4.41 [+1.94, +6.94]** | −0.28 [−1.79, +1.14] | −0.37 [−1.85, +1.05] |
| **D − C** | +0.16 [−1.27, +1.59] | +0.64 [−2.96, +3.98] | −2.49 [−6.80, +1.58] | −0.88 [−2.40, +0.81] | +0.117 [−0.092, +0.308] | −1.30 [−2.87, +0.25] | +0.74 [−1.54, +3.09] | −0.46 [−1.79, +0.86] | −0.37 [−1.67, +0.93] |
| **E − B** | −0.24 [−2.30, +1.90] | +0.64 [−3.68, +5.49] | +0.96 [−3.32, +4.84] | +0.24 [−1.92, +2.23] | **−0.167 [−0.333, −0.008]** | +0.83 [−0.22, +1.94] | +0.56 [−1.27, +2.28] | −0.31 [−1.42, +0.83] | −0.37 [−1.42, +0.71] |
| **E1 − B** | **+1.98 [+0.32, +3.81]** | +1.92 [−1.45, +5.13] | +1.21 [−2.53, +4.97] | **+1.68 [+0.15, +3.23]** | −0.008 [−0.150, +0.142] | **+2.38 [+1.14, +3.61]** | **+4.44 [+2.31, +6.70]** | −0.80 [−2.16, +0.43] | −0.83 [−2.16, +0.37] |
| **F − B** | +1.43 [−0.71, +3.97] | +2.56 [−1.72, +7.37] | −1.23 [−5.62, +3.33] | +0.29 [−2.27, +2.84] | +0.142 [−0.042, +0.333] | **+4.23 [+2.41, +6.05]** | **+8.55 [+6.11, +11.08]** | −1.36 [−2.75, +0.03] | **−1.48 [−2.90, −0.09]** |
| **F − C** | +0.87 [−0.32, +2.06] | +2.88 [+0.00, +5.44] | −4.16 [−8.88, +0.40] | −1.16 [−3.37, +0.94] | +0.167 [−0.008, +0.342] | +1.14 [−0.46, +2.78] | **+4.14 [+2.16, +6.14]** | −1.08 [−2.16, +0.00] | **−1.11 [−2.16, −0.03]** |
| **G − B** | −0.48 [−1.98, +1.11] | +1.28 [−1.85, +4.71] | +1.03 [−2.37, +4.16] | +0.10 [−1.46, +1.76] | **−0.275 [−0.450, −0.117]** | −0.77 [−1.88, +0.31] | +0.31 [−1.88, +2.31] | −0.96 [−2.01, +0.00] | −0.93 [−1.94, +0.00] |
| **H − H0** | **−2.06 [−3.41, −0.71]** | **−4.17 [−7.95, −0.42]** | +1.04 [−3.76, +5.86] | −0.89 [−3.24, +1.25] | +0.000 [−0.217, +0.208] | **−2.31 [−3.92, −0.80]** | **−3.21 [−5.86, −0.74]** | −0.15 [−1.02, +0.71] | −0.28 [−1.11, +0.56] |
| **N60-B − B** | **+7.94 [+4.29, +12.14]** | +8.65 [−0.98, +18.48] | −2.08 [−8.58, +3.90] | +3.43 [−0.19, +7.39] | **+0.442 [+0.133, +0.767]** | **+10.99 [+7.90, +14.17]** | **+9.14 [+5.15, +13.30]** | **+2.22 [+0.06, +4.32]** | +2.10 [−0.06, +4.23] |
| **I − N60-B** | **−1.75 [−3.57, −0.24]** | −2.56 [−7.14, +1.49] | −0.47 [−3.78, +3.51] | −1.12 [−2.88, +0.54] | −0.092 [−0.300, +0.100] | −1.64 [−3.30, −0.00] | +1.79 [−0.59, +4.20] | −0.99 [−2.44, +0.43] | −0.86 [−2.28, +0.56] |

> *Notes*: Boldface denotes 95% CIs strictly excluding zero. Positive values indicate improvement for recall/F1/PairCorrect, and degradation for FPs and wide-single splitting.

Per-scene tracking of every newly localized true pair (Table 5) exposes a striking consistency: **51.1%–66.2% of newly localized true pairs simultaneously suffer `3r` local false splitting on the matched wide single pore**:
- In `C − B`, `C` gains `74.3` newly localized true pairs per seed on average, but `42.0` (**`55.9%`**) coincide with wide-single splitting (`28.0` newly induced + `14.0` pre-existing), while only `30.7` (`41.8%`) preserve correct wide-single detection; accounting for losses on previously correct baseline scenes yields a net `PairCorrect` change of `−4.0` pairs (`−0.37 pp`).
- In `E1 − B` and `F − B`, simultaneous wide-single splitting reaches **`51.1%`** and **`66.2%`**, respectively; in `F − B`, `57.0` of `86.3` newly localized pairs trigger wide-single splitting, causing a statistically significant net drop in `PairCorrect` (`−16.0` pairs, `−1.48 pp [−2.90, −0.09]`).
- Even in the strongest arm (`N60-B − B`), `91.0` of `149.0` newly localized pairs (**`61.5%`**) coincide with wide-single splitting; however, its large absolute gain still yields `56.0` simultaneous correct wide-single detections, producing a net gain of `+22.7` `PairCorrect` pairs (`+2.10 pp`) and `+24.0` strict-joint pairs (`+2.22 pp [+0.06, +4.32]`).
- Conversely, hard-negative wide-single replacement (`D − C`) fails to curb splitting (`+0.74 pp [−1.54, +3.09]`), while `PPDS` (`H − H0`) reduces wide-single splitting (`−34.7` pairs, `−3.21 pp`) only by suppressing true-pair localization (`−25.0` pairs, `−2.31 pp`), leaving `PairCorrect` virtually unchanged (`−0.28 pp`).

These results demonstrate that **evaluating close-pair localization without matched wide single-pore negative controls mistakes over-splitting of elongated indications for genuine resolving power in more than half of newly gained cases.**

> **[Insert Fig. 3 here]**: [Fig3_pair_vs_split_tradeoff.png](file:///D:/RT新课题/论文初稿/Manuscript_Evidence_Pack_20261218/04_figures/Fig3_pair_vs_split_tradeoff.png)
> **Fig. 3. Trade-off between true-pair localization and wide-single `3r` false splitting across 1,080 paired scenes.** Left: all 11 arms colored by `PairCorrect`; right: paired contrasts and 20,000-draw background-clustered 95% CIs for pair localization (circles), wide-single splitting (squares), and `PairCorrect` (diamonds).

**Table 5. Per-scene fate decomposition of newly localized true pairs on the 1,080-pair panel (3-seed mean counts and percentages).**

| Contrast | Newly Localized Pairs | With Wide Split (Share) | Newly Induced Split | With Correct Wide Single (Share) | Net Pair Δ | Net Split Δ | Net PairCorrect Δ | Net Exact 2+1 Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C − B** | 74.3 | 42.0 (**55.9%**) | 28.0 | 30.7 (41.8%) | +33.3 | +47.7 | −4.0 | −4.3 |
| **E1 − B** | 61.7 | 31.3 (**51.1%**) | 19.0 | 29.3 (47.2%) | +25.7 | +48.0 | −9.0 | −11.0 |
| **F − B** | 86.3 | 57.0 (**66.2%**) | 38.0 | 27.7 (31.7%) | +45.7 | +92.3 | −16.0 | −19.7 |
| **H − H0** | 34.7 | 16.3 (**46.8%**) | 9.7 | 17.3 (50.6%) | −25.0 | −34.7 | −3.0 | −1.0 |
| **N60-B − B** | 149.0 | 91.0 (**61.5%**) | 64.7 | 56.0 (37.2%) | +118.7 | +98.7 | +22.7 | +10.0 |
| **I − E1** | 121.0 | 79.0 (**63.1%**) | 57.0 | 41.3 (36.3%) | +75.3 | +70.0 | +22.3 | +12.7 |
| **I − N60-B** | 51.3 | 31.0 (**58.0%**) | 20.7 | 19.7 (40.6%) | −17.7 | +19.3 | −9.3 | −8.3 |

### 4.4 Two `2 × 2` Factorial Interaction Analyses

To test whether module gains remain additive across data regimes, Fig. 4 and Table 6 present two orthogonal `2 × 2` factorial interaction analyses:

1. **Augmentation Modality (`B` vs. `C`) × Shallow Enhancement (None vs. `MLCE α0=0.1`), interaction $(F - E1) - (C - B)$**: Combining `MLCE` with physics projection yields statistically significant **negative interactions** on development precision (**`−5.37 pp [−9.54, −1.08]`**) and F1 (**`−2.84 pp [−4.69, −1.03]`**), with an adverse trend in `Dev FP/img` (`+0.131 [−0.007, +0.274]`). Panel interactions (`−1.23 pp` pair localized, `−0.31 pp` wide split, `−0.28 pp` `PairCorrect`) all span zero.
2. **Background Diversity (`N15` vs. `N60`) × Shallow Enhancement (None vs. `MLCE α0=0.1`), interaction $(I - \text{N60-B}) - (E1 - B)$**: Stronger **statistically significant negative interactions** emerge as background diversity increases: `MLCE`'s marginal effect reverses from positive on `N15-B` to negative on `N60-B`, yielding interactions of **`−3.73 pp [−6.43, −1.35]`** on overall recall, **`−2.80 pp [−5.13, −0.59]`** on F1, and **`−4.01 pp [−5.83, −2.16]`** on true-pair localization.

Collectively, these factorial tests show that `MLCE`'s small gain on `N15-B` (`+1.98 pp` recall) is a limited compensation under severe background scarcity that turns counterproductive once background diversity expands (`N60`) or physics-projected signals (`C`) are introduced.

> **[Insert Fig. 4 here]**: [Fig4_factorial_interactions.png](file:///D:/RT新课题/论文初稿/Manuscript_Evidence_Pack_20261218/04_figures/Fig4_factorial_interactions.png)
> **Fig. 4. Two `2 × 2` factorial interaction plots.** Left: Augmentation Modality × `MLCE` under `N15`, `(F−E1)−(C−B)`; right: Background Diversity × `MLCE` under ordinary paste, `(I−N60-B)−(E1−B)`. Rows show weak recall, true-pair localization, wide-single false splitting, and `PairCorrect` with 95% CIs.

**Table 6. Summary of the two `2 × 2` factorial interactions (20,000-draw paired Bootstrap 95% CIs).**

| Factorial Interaction | Recall (pp) | Weak Recall (pp) | Precision (pp) | F1 (pp) | Dev FP (/img) | Count MAE | Pair Localized (pp) | Wide Split (pp) | PairCorrect (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(F − E1) − (C − B)**<br>*(Augmentation × MLCE)* | −1.11 [−2.78, +0.56] | +0.96 [−2.44, +4.52] | **−5.37 [−9.54, −1.08]** | **−2.84 [−4.69, −1.03]** | +0.131 [−0.007, +0.274] | +0.019 [−0.082, +0.154] | −1.23 [−3.40, +1.02] | −0.31 [−2.93, +2.25] | −0.28 [−1.54, +1.02] |
| **(I − N60-B) − (E1 − B)**<br>*(Backgrounds × MLCE)* | **−3.73 [−6.43, −1.35]** | −4.49 [−10.39, +1.27] | −1.69 [−6.14, +2.77] | **−2.80 [−5.13, −0.59]** | −0.014 [−0.165, +0.143] | +0.040 [−0.062, +0.143] | **−4.01 [−5.83, −2.16]** | −2.65 [−6.14, +0.62] | −0.03 [−2.07, +2.01] |

### 4.5 Spacing–Blur Stratification, Physical Identifiability Limits, and Retrospective Consistency

Fig. 5 maps pair localization, wide-single splitting, and `PairCorrect` across the `3 × 3` spacing–blur grid (`120` pairs/cell) for `B, C, F, N60-B`. Performance rises monotonically as spacing increases from `0.55D` to `1.10D` and blur decreases from `1.6` to `0.6` native pixels; in the easiest cell (`1.10D, σ = 0.6`), `N60-B` reaches `40.0%` pair localization, `32.2%` wide-single splitting, and `15.0%` `PairCorrect`.

Examining the two physical diagnostic subsets reveals clear boundaries:
- **`identical29` (`0.55D, σ = 1.6`, `29/120` pairs)**: Because the 8-bit true-pair and wide-single images are pixel-identical, **strict joint success and `PairCorrect` are identically `0.00%` across all 11 arms**, establishing an insurmountable single-image physical limit.
- **`clue25` (`1.10D, σ = 0.6`, `25/120` pairs)**: Even where a clear inter-pore valley exists, `PairCorrect` remains only `14.67%` (`B`) to `21.33%` (`H0`). Although `N60-B` pushes pair localization to `70.67%` (vs. `45.33%` for `B`), its wide-single splitting surges to `62.67%` (vs. `38.67%`), cutting wide-single accuracy from `52.00%` to `30.67%` and yielding only `18.67%` `PairCorrect` (`20.00%` for `C` and `I`). Thus, current detectors fail to exploit the physical midpoint valley to separate true pairs from wide single pores.

On the 40-background retrospective confirmation set (`N60CF`, `480` images, `840` pores, `181` weak pores; Table 7), arm rankings closely mirror the 20-background development set: `N60-B` leads in overall recall (`49.33%` vs. `40.48%` for `B`), weak recall (`30.94%` vs. `20.07%`), and close-pair localization (`30.42%` vs. `14.17%`), while `I` (`48.33%`, `29.83%`, `27.50%`) still trails `N60-B`, and both exhibit higher full-image and blank FPs than `B`. As noted in Section 2.4, `N60CF` shares all 40 backgrounds with `Panel` and serves strictly as a cross-scene consistency check.

For historical continuity while preserving strict metric separation (`table5_confirmation40_and_early_baselines.csv`), our initial CPU handcrafted baseline (fixed multi-scale DoG proposals + 7 features + L2 logistic regression) attained `36.35%` overall recall and `7.87%` weak recall under the historical `IoU ≥ 0.15` (`1.0 FP/img` validation threshold) criterion (dropping to `18.89%` overall and `1.87%` weak recall at `IoU ≥ 0.50`). Transitioning to grayscale `D-FINE-N` and increasing input resolution from `256 × 256` to `384 × 384` substantially improved small-pore localization and motivated our frozen `1r` center-distance evaluation protocol; due to differing criteria, historical IoU-era figures are not subtracted directly from Table 2.

> **[Insert Fig. 5 here]**: [Fig5_nine_grid_heatmaps.png](file:///D:/RT新课题/论文初稿/Manuscript_Evidence_Pack_20261218/04_figures/Fig5_nine_grid_heatmaps.png)
> **Fig. 5. Stratified `3 × 3` spacing–blur heatmaps for `B, C, F, N60-B`.** Rows show true-pair localization, wide-single `3r` false splitting, and `PairCorrect` (in `%`, `120` pairs per cell).

**Table 7. Frozen operating-point consistency check on the 40-background retrospective confirmation set (`N60CF`: 480 images, 840 pores, 181 weak pores; 3-seed `mean ± sd`).**

| Arm | Recall (%) | Weak Recall (%) | Isolated Weak (%) | Close Pair (%) | Precision (%) | F1 (%) | Full FP (/img) | Blank FP (/img) | Count MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B** | 40.48±0.21 | 20.07±0.32 | 22.55±1.70 | 14.17±5.91 | 48.79±4.05 | 44.19±1.58 | 0.751±0.128 | 1.008±0.138 | 1.085±0.034 |
| **E1** | 41.79±0.31 | 22.65±1.46 | 27.45±4.49 | 18.33±3.15 | 49.65±3.93 | 45.34±1.77 | 0.747±0.112 | 1.000±0.175 | 1.097±0.046 |
| **N60-B** | **49.33±0.50** | **30.94±2.53** | **31.37±1.70** | **30.42±1.91** | 44.67±2.11 | 46.87±1.38 | 1.072±0.081 | 1.450±0.205 | 1.208±0.062 |
| **I** | 48.33±0.94 | 29.83±1.46 | 27.45±1.70 | 27.50±4.51 | 46.80±6.05 | **47.38±2.60** | 0.984±0.245 | 1.358±0.426 | 1.173±0.094 |

### 4.6 Internal Feature, Gradient-Flow, and Mechanism Diagnostics

Combining qualitative paired cases (Fig. 6) with quantitative internal diagnostics (`module_diagnostics_summary.csv`, `train_dev_gap_and_strata.csv`) uncovers four mechanistic causes explaining why `N60` succeeds while `MLCE`, `PCAS`, and `PPDS` stall:

1. **Non-selective `MLCE` spatial gating and decoupled downstream outcomes**:
   At $\alpha_0 = 10^{-4}$ (`E`), final $\alpha$ remains near zero (`−0.0049, −0.0058, +0.0062`; normalized paired residual RMS `0.00037`). Raising $\alpha_0$ to `0.1` (`E1, F, H0, H, I`) stabilizes final $\alpha$ around `0.1018–0.1039` (paired residual `0.0064–0.0066`), yet the spatial gate shows virtually zero selectivity between the 21 isolated weak-pore cores and their surrounding annuli: `0.5064` vs. `0.5059` (`+0.00044`) in `E1` and `0.5030` vs. `0.5036` (`−0.00053`) in `F`, remaining stuck near its `0.5` initialization. In Fig. 6a–b (`SIM_G099_single_ellipse`), all four arms (`B, C, E1, F`) exhibit nearly identical stride-4 paired shallow responses (`0.544–0.550`), yet produce diverging final predictions (`C, E1` detect while `B, F` miss), proving shallow contrast amplitude is not the decisive bottleneck.
2. **Swamped shallow gradients in `PCAS` (`G`)**:
   Across 60 epochs, the median ratio of weighted `0.1 × L_c` gradient norm to primary detection loss gradient norm at `backbone.stages.0` is merely **`0.109%`** (mean `0.231%`). Consequently, the auxiliary heatmap head achieves `sigmoid ≥ 0.5` peaks within `1r` on only `1, 0, 0` of the `21` isolated weak pores across the three seeds and averages only `61.7` double peaks across `1,080` panel scenes.
3. **Training-set memorization and negative gradient alignment in `PPDS` (`H`)**:
   The `PPDS` head reaches **`99.49%`** epoch-60 classification accuracy on the `66` training pairs (`131/132, 132/132, 131/132`), yet its median weighted gradient-norm ratio on the shared backbone is only **`0.050%`** with consistently **negative** mean gradient cosine similarity across all three seeds (**`−0.0097`**; `−0.0027, −0.0134, −0.0131`). Given that `15/33` training pairs differ by at most `1 DN`, `PPDS` memorizes subtle training background/quantization cues and slightly perturbs shared features into conservative box suppression rather than learning transferable geometry.
4. **Severe `N15` background memorization coupled with the stride-16/32 spatial resolution funnel**:
   In our `E2-3` train–dev generalization audit of `N15-B 384` (`IoU ≥ 0.50`, `1 FP/img` dev-threshold replay), recall on the `15` training backgrounds reached **`79.89%`** (weak recall **`90.24%`**, close-pair `77.78%`, training blank FP `0.000 FP/img`), but collapsed to **`23.25%`** on the `20` unseen development backgrounds (weak recall **`5.13%`**, close-pair `7.50%`). This `56.6 pp` cliff proves that exposing `15` backgrounds `96×` per epoch induces severe background-texture memorization. Expanding to `60` backgrounds (`24×` per epoch) breaks this memorization and drives broad recall and FROC gains (though still triggering localized false positives on unseen textures resembling pores, Fig. 6e–f).

   Simultaneously, close-pair resolution remains structurally bottlenecked by `D-FINE-N`'s **spatial resolution funnel**: despite `3×` upsampling to `384 × 384`, `HGNetv2-B0` (`return_idx: [2, 3]`) passes only stride-16 (`24 × 24`) and stride-32 (`12 × 12`) features to the encoder and decoder. Projected back to native `128 × 128` coordinates, a single stride-16 cell spans **`5.33` native pixels**—meaning a `3 px` pore occupies `~0.56` cells, and a close pair spaced `0.55D–1.10D` (`4.65–6.30 px` center-to-center) falls almost entirely within one or two adjacent encoder cells. Without high-resolution (e.g., stride-8 or stride-4) neck pathways directly feeding the decoder, shallow stride-4 modifications (`MLCE`, `PCAS`, `PPDS`) cannot reliably transmit subtle inter-pore valley cues to final box regression.

> **[Insert Fig. 6 here]**: [Fig6_qualitative_cases.png](file:///D:/RT新课题/论文初稿/Manuscript_Evidence_Pack_20261218/04_figures/Fig6_qualitative_cases.png)
> **Fig. 6. Qualitative paired cases across weak pores, close pairs, wide single pores, and matched blanks (seed 142).** (a–b) Isolated weak pore `SIM_G099_single_ellipse` and normalized stride-4 paired shallow responses (`0.544–0.550` across arms despite diverging detections); (c–d) a `clue25` valley pair and a wide-single false-splitting case illustrating the coupled "more pair hits – more wide splits" behavior of `C, E1, F`; (e–f) multi-pore weak scene `SIM_G051_pair085` and its matched blank showing `N60-B` detecting both weak pores while firing one FP on similar background texture.

---

## 5. Discussion, Limitations, and Future Work

### 5.1 Implications for NDT Deep-Learning Methodology and Evaluation Standards

First, the wide-single false-splitting trap carries direct operational significance for radiographic weld inspection. Under industrial cluster-porosity acceptance codes, splitting an elongated single pore or linear inclusion into multiple detections inflates defect counts and triggers unnecessary weld repairs. Future close-defect detection benchmarks should routinely pair dense-target localization with **geometry- and contrast-matched wide single-target negative controls** and report joint metrics such as `PairCorrect`.

Second, our two `2 × 2` factorial experiments caution against extrapolating minor gains from small-background benchmarks (`N15`) to larger-scale regimes (`N60`). For industrial RT, **expanding background texture diversity to break film memorization** delivers substantially higher marginal returns than stacking shallow contrast or auxiliary heatmap branches onto coarse-stride backbones. Addressing close-pair resolution structurally requires targeting the stride-16/32 resolution funnel directly (e.g., evaluating stride-8 neck pathways) rather than adding stride-4 residual perturbations.

### 5.2 Study Limitations and Real-Radiograph Validation Gap

In keeping with strict scientific transparency, three limitations bound our conclusions:

1. **Simulated-only evidence**: All completed results derive from controlled simulated radiographs. Our relative gray-level PSF projection model (Eq. (3)) omits X-ray beam hardening, Compton scatter, nonlinear film sensitometry, and complex weld-cap/undercut artifacts. Simulated recall must never be equated with industrial POD or $a_{90/95}$ [4].
2. **Incomplete real-film admission**: Nine archived real 16-bit weld TIFF radiographs and XML annotations have not yet completed workpiece-level deduplication, defect-free background extraction, and blind-test admission auditing (`0` admitted independent workpieces, backgrounds, or blind-test films). Consequently, no real-film performance claims are made herein.
3. **Pending high-background physics-projection interactions**: While `N60-B` and `I` are completed, the companion arms testing whether physics projection `C` surpasses ordinary paste `B` at richer background scales (`J1: N60-C`, `J2: N120-B`, `K: N120-C`) have completed only local CPU preflight and await server three-seed training.

### 5.3 Future Work Interfaces

Prior to final journal submission, two direct extensions are structured to plug into this framework:
- **Interface A (Background Scale × Augmentation Modality)**: Complete three-seed frozen runs for `J1 (N60-C)`, `J2 (N120-B)`, and `K (N120-C)` to chart `B` vs. `C` scaling curves and blank-FP dynamics across `N15 / N60 / N120`;
- **Interface B (Standalone Section 4.7: Blind Real-Film Validation)**: Following workpiece-level source auditing and strict blind splitting of real weld radiographs, evaluate simulation-trained and real-fine-tuned models under the identical `1r` center-distance, per-image FP, and countable-cluster MAE protocol.

---

## 6. Conclusions

Through 11 three-seed controlled experimental arms and two `2 × 2` factorial designs on grayscale `384 × 384` `D-FINE-N` using a frozen `1r` protocol and a 1,080-pair true-pair versus wide-single panel, this study establishes four conclusions:

1. **The wide-single false-splitting trap dominates apparent close-pair gains**: Across `C−B`, `E1−B`, `F−B`, `N60-B−B`, and `I−E1`, `51.1%–66.2%` of newly localized true pairs simultaneously trigger `3r` local false splitting on the matched wide single pore. Under `N15`, physics projection `C` improves pair localization (`+3.09 pp`) over ordinary paste `B` but increases wide-single splitting (`+4.41 pp`), leaving true resolving power `PairCorrect` unimproved (`−0.37 pp`).
2. **Training background diversity (`N15 → N60`) is the primary driver of detection gains**: Quadrupling training backgrounds with fixed donors and update steps (`N60-B`) alleviates `N15` background memorization, boosting overall recall by `+7.94 pp` (to `48.33%`), pair localization by `+10.99 pp` (to `28.83%`), and strict joint success by `+2.22 pp`, while retaining statistically significant `+5.32 pp` overall recall gains at equal-FP FROC (`0.50` and `1.00 FP/img`), at the cost of higher unseen-blank FPs.
3. **Shallow local contrast enhancement (`MLCE`) and training-only shallow auxiliary heads (`PCAS / PPDS`) exhibit negative interactions or conservative suppression**: `MLCE` interacts negatively with physics projection on precision/F1 and with `N60` backgrounds on overall recall, F1, and pair localization; `PCAS` lowers blank FPs but contributes only a `0.109%` median shallow gradient ratio; `PPDS` overfits training pairs (`99.49%`) while conservatively suppressing both true-pair and wide-single detections.
4. **Structural resolution funnels and physical degeneracy jointly bound performance**: `D-FINE-N`'s stride-16/32 encoder input (`5.33` native px/cell) and the pixel-identical limit (`29/120` pairs at `0.55D, σ = 1.6`) prevent shallow stride-4 modifications from solving close-pair discrimination. Future progress should prioritize background diversity, higher-resolution neck pathways, and blind real-weld radiograph validation.

---

## References

[1] Zhao, X., Wu, J., Zhang, B., Wen, H., Wang, X., Li, Y., & Yu, X. (2025). SWRD: A Dataset of Radiographic Image of Seam Weld for Defect Detection. *Journal of Nondestructive Evaluation*, 44, 50. https://doi.org/10.1007/s10921-025-01186-w

[2] Lindgren, E., & Wirdelius, H. (2012). X-ray modeling of realistic synthetic radiographs of thin titanium welds. *NDT & E International*, 51, 111–119. https://doi.org/10.1016/j.ndteint.2012.06.007

[3] Yang, X., Yang, F., Wu, J., Rong, R., Hu, W., Shen, Y., & Hu, J. (2026). A Boundary-Guided Feature Modulation Network for Weld Radiographic Defect Segmentation. *Applied Sciences*, 16(13), 6579. https://doi.org/10.3390/app16136579

[4] Tyystjärvi, T., Virkkunen, I., Fridolf, P., Rosell, A., & Barsoum, Z. (2022). Automated defect detection in digital radiography of aerospace welds using deep learning. *Welding in the World*, 66, 643–671. https://doi.org/10.1007/s40194-022-01257-w

[5] Palma-Ramírez, D., Ross-Veitía, B. D., Font-Ariosa, P., Espinel-Hernández, A., Sanchez-Roca, A., Carvajal-Fals, H., Nuñez-Alvarez, J. R., & Hernández-Herrera, H. (2024). Deep convolutional neural network for weld defect classification in radiographic images. *Heliyon*, 10(9), e30590. https://doi.org/10.1016/j.heliyon.2024.e30590

[6] Li, L., Wang, P., Ren, J., Lü, Z., Li, X., Gao, H., & Di, R. (2024). Synthetic data augmentation for high-resolution X-ray welding defect detection and classification based on a small number of real samples. *Engineering Applications of Artificial Intelligence*, 133, 108379. https://doi.org/10.1016/j.engappai.2024.108379

[7] Bosse, S., Lehmhus, D., & Kumar, S. (2024). Automated Porosity Characterization for Aluminum Die Casting Materials Using X-ray Radiography, Synthetic X-ray Data Augmentation by Simulation, and Machine Learning. *Sensors*, 24(9), 2933. https://doi.org/10.3390/s24092933

[8] Shen, M., Yang, J., Jiang, W., & Wang, Y. (2026). A physics-guided memory-enhanced semi-supervised approach for detecting weld defects in radiographic images. *NDT & E International*, 157, 103521. https://doi.org/10.1016/j.ndteint.2025.103521

[9] Xue, S., Xu, W., Xiong, Z., Zhang, J., & Liang, Y. (2025). MADet: A Multi-Dimensional Feature Fusion Model for Detecting Typical Defects in Weld Radiographs. *Materials*, 18(15), 3646. https://doi.org/10.3390/ma18153646

[10] Wang, X., He, F., & Huang, X. (2024). A new method for deep learning detection of defects in X-ray images of pressure vessel welds. *Scientific Reports*, 14, 6312. https://doi.org/10.1038/s41598-024-56794-9

[11] Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., & Wu, F. (2025). D-FINE: Redefine regression task in DETRs as fine-grained distribution refinement. *International Conference on Learning Representations (ICLR 2025)*.
