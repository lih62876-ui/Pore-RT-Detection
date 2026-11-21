# AGENTS.md

## 1. Research Objective

Project: Pore-RT-Detection

Research topic: Physics-constrained data generation for weak and clustered pore detection in weld radiographic images.

The project investigates two research questions:

- H1: Can physics-constrained synthetic training data improve weak pore detection on independent real radiographs?
- H2: Can physics-constrained synthetic training data reduce the merging of adjacent pore instances?

The core research contribution is physics-constrained data generation and its controlled evaluation, rather than an assumed improvement in detector architecture.

## 2. Current Research Status

- The initial research protocol is available.
- A Python demonstration package provides synthetic radiographic images and generation code.
- Paired paste-based and physics-based samples are available.
- Existing demonstration results are not real experimental conclusions.
- Real radiographic data and independently reviewed annotations still require confirmation and integration.

Do not report simulated demonstration results as validated experimental findings.

## 3. Data Organization

Planned directory structure:

- `data/`: Real and synthetic data references.
- `src/`: Research implementation.
- `configs/`: Experimental configurations.
- `experiments/`: Experiment records and evaluation results.
- `docs/`: Research protocol and documentation.
- `paper/`: LaTeX manuscript and bibliography.
- `tests/`: Unit and regression tests.

Preserve existing working code and its relative imports during migration.

Do not commit restricted radiographic images, private datasets, model checkpoints, or large generated outputs to GitHub.

## 4. Code Entry Points

The existing demonstration package contains:

- `projection.py`: Physics-based pore projection.
- `dataset.py`: Dataset construction and augmentation.
- `paired_study.py`: Pore projection and signal comparison.
- `measure_annotations.py`: Local CNR measurement.
- `benchmark.py`: Baseline evaluation and experimental comparison.

These files must be reviewed and tested before restructuring.

## 5. Experimental Design

Use three controlled groups:

- A: Original training data with conventional augmentation.
- B: Original training data with conventional pore pasting.
- C: Original training data with physics-constrained pore generation.

Keep training budgets, data partition rules, detector configurations, and evaluation procedures comparable.

Split datasets by physical workpiece before augmentation to prevent data leakage.

## 6. Evaluation Metrics

Primary metrics:

- Weak pore recall.
- False positives per radiograph.
- Cluster merging rate.
- Pore undercount per cluster.
- Absolute counting error.

The final claims must be supported by independently reviewed real radiographic test data.

## 7. Paper Writing

The manuscript will be written in LaTeX under `paper/`.

Do not invent experimental results, numerical improvements, references, or novelty claims.

Clearly distinguish:

- Implemented methods.
- Demonstration results.
- Planned experiments.
- Verified experimental findings.

## 8. Development Rules

Before modifying code:

1. Inspect existing implementations and dependencies.
2. Explain the intended changes.
3. Preserve reproducibility and data provenance.
4. Run available tests.
5. Record configuration changes and random seeds.
6. Never overwrite original research data without explicit approval.
