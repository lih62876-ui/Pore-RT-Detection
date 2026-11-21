# RT Pore Detection Data

This directory documents datasets used for physics-constrained pore generation and weld radiographic defect detection.

## Data Categories

- `raw/`: Original real radiographic images, when available.
- `annotations/`: Pore instance annotations, bounding boxes, and cluster information.
- `synthetic/`: Physics-based and paste-based generated images.
- `splits/`: Train, validation, and test partition records.

## Data Management Rules

1. Keep original radiographic images unchanged.
2. Separate datasets by physical workpiece before augmentation.
3. Prevent data leakage between training, validation, and test sets.
4. Record image provenance and annotation versions.
5. Store restricted real datasets locally or in approved storage, not in GitHub.

## Current Status

Synthetic demonstration data and generation code are available in the initial study package.

Real industrial radiographs, verified weak pore annotations, and independently countable clustered pore annotations still require confirmation.

All demonstration data must be distinguished from real experimental data.
