# Experimental Design and Results

This directory organizes controlled experiments for physics-constrained pore generation and detection in weld radiographic images.

## 1. Research Hypotheses

- H1: Physics-constrained synthetic data may improve weak pore recall.
- H2: Physics-constrained synthetic data may reduce the merging of adjacent pore instances.

Both hypotheses require independent real radiographic validation.

## 2. Experimental Groups

- Group A: Original training data with conventional augmentation.
- Group B: Original training data with conventional pore pasting.
- Group C: Original training data with physics-constrained pore generation.

All groups should use comparable training budgets, detector settings, and evaluation procedures.

## 3. Evaluation Metrics

- Weak pore recall.
- Overall pore recall.
- False positives per radiograph.
- Cluster merging rate.
- Mean pore undercount per cluster.
- Absolute counting error.

## 4. Planned Experiments

1. Verify pore geometry and radiographic projection calculations.
2. Analyze weak pore contrast and point spread function (PSF).
3. Investigate adjacent pore signal overlap and separation.
4. Generate paired paste-based and physics-based datasets.
5. Train and evaluate three controlled detection groups.
6. Perform independent testing on verified real radiographs.

## 5. Reproducibility

Every experiment should record:

- Dataset and workpiece split.
- Random seed.
- Generation parameters.
- Model configuration and training budget.
- Evaluation thresholds.
- Software version and output paths.

## 6. Current Status

The initial study package contains synthetic demonstrations and baseline evaluation results.

Real radiographic experiments have not yet been completed.

Do not interpret demonstration results as verified improvements on real data.
