# Paper 2 — Spatial Coverage Reconstruction

## Overview

This experiment benchmarks multiple spatial methods for reconstructing
mobile network coverage boundaries from crowdsourced observations. It
extends the Paper 1 workflow with additional geometric and machine
learning models and reports both classification and spatial-efficiency
metrics.

The configured models are:

- Convex hull
- Concave hull
- Alpha shape
- One-Class Support Vector Machine (OC-SVM)
- Kernel density estimation (KDE)
- Isolation Forest

## Experiment Structure

```text
paper_02_spatial_reconstruction/
├── notebooks/
│   └── single_cell.ipynb
├── config.toml
├── run.py
└── README.md
```

Reusable implementations are provided by the `mobile_coverage` package at
the repository root.

## Configuration

`config.toml` controls the dataset, temporal period, eligible-cell
threshold, model grids, legacy evaluation protocol, efficiency weights,
parallel execution and excluded cells.

The active data configuration is:

```toml
[data]
dataset_id = "joefee/cell-service-data"
split = "train"
start_date = "2025-03-01"
end_date = "2025-06-30"
min_points = 30
```

The script creates `data/coverage.duckdb` automatically if it does not
exist.

### Model Search Grids

The main configured search spaces are:

| Model | Parameters |
|---|---|
| Convex hull | quantile |
| Concave hull | ratio, allow_holes |
| Alpha shape | max_circumradius |
| OC-SVM | kernel, nu, gamma |
| KDE | bandwidth, quantile, kernel, resolution, padding |
| Isolation Forest | contamination, n_estimators, max_samples, random_state, resolution, padding |

F1 is the default model-selection metric.

## Methodology

For each eligible cell and consecutive training/evaluation month pair,
the script:

1. Retrieves at least the configured minimum number of training observations.
2. Defines an expanded spatial evaluation bounding box from the training points.
3. Retrieves the following month's observations in that domain.
4. Optionally samples a fraction of the evaluation observations using the configured seed.
5. Builds cumulative boundaries for signal levels 1 through 5.
6. Evaluates every configured model and parameter combination.
7. Retains the highest-scoring candidate for each model and signal level.

Ground-truth labels require both:

- An observation from the target cell.
- A signal-level category that satisfies the cumulative threshold.

Evaluation metrics include classification measures, polygon area and
perimeter, effective polygon count, compactness and recall/area
efficiency measures. Candidate scoring uses F1 by default.

The current protocol uses a fixed legacy spatial bounding box and does
not yet provide independent training, validation and test partitions.

## Running the Experiment

Run all commands from the repository root.

### Install Dependencies

```bash
uv sync --locked
```

### Prepare the Dataset

The script initialises the DuckDB observations database from the
configured Hugging Face dataset:

```bash
uv run python experiments/paper_02_spatial_reconstruction/run.py
```

No separate dataset-preparation step is required unless data already
exists at `data/coverage.duckdb` and is to be replaced.

Optional Hugging Face login:

```bash
uv run hf auth login
```

### Single-Cell Notebook

Open:

```text
experiments/paper_02_spatial_reconstruction/notebooks/single_cell.ipynb
```

and select the project Python environment as the notebook kernel.

## Results

The script stores selected results in:

```text
data/paper_02_results.db
```

The `paper_02_results` table contains model parameters, classification
metrics, spatial metrics, efficiency metrics, geometries and runtime
information.

The run resumes cells that are not already represented as selected
results for the configured experiment ID. Configured exclusions and
cells with insufficient eligible observations are skipped.

## Limitations

- The legacy evaluation domain is derived from training observations.
- Negative observations are measurements associated with other cells or
  outside the cumulative target categories.
- Model selection and reported scores use the same temporal validation
  observations.
- Evaluation sampling is stochastic and depends on the configured seed.
- Synthetic data may not reproduce the spatial and statistical properties
  of proprietary network measurements.
- The current workflow does not yet implement an independent test set,
  nested geometry post-processing, or environmental covariates.

## Related Experiment

The original two-model baseline is documented in:

[`experiments/paper_01_coverage_analysis`](../paper_01_coverage_analysis)
