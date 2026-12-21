# Paper 1 — Mobile Coverage Analysis using Crowdsourced Geolocation Data

## Publication

**Mobile Coverage Analysis using Crowdsourced Geolocation Data**

Timothy Wong, Tom Freeman and Joseph Feehily
Vodafone UK

- **Paper:** [arXiv:2510.13459](https://arxiv.org/abs/2510.13459)
- **Dataset:** [joefee/cell-service-data](https://huggingface.co/datasets/joefee/cell-service-data)
- **Status:** Original study — reproduction implementation

## Overview

This experiment reproduces the cell-level coverage reconstruction methodology presented in *Mobile Coverage Analysis using Crowdsourced Geolocation Data*.

The original study investigates the use of crowdsourced mobile network measurements to estimate empirical coverage boundaries and identify geographically localised service deficiencies.

Two approaches are compared:

1. **Convex Hull** — a computational geometry approach that constructs a convex boundary around observed coverage points.
2. **One-Class Support Vector Machine (OC-SVM)** — a machine learning approach that estimates the spatial support of observed coverage measurements using a Radial Basis Function (RBF) kernel.

The objective is to investigate whether OC-SVM can better represent irregular and non-convex coverage regions than a traditional geometric baseline.

This experiment focuses on the cell-level coverage reconstruction and model comparison components of the original publication.

## Experiment Structure

```text
paper_01_coverage_analysis/
├── notebooks/
│   └── single_cell.ipynb
├── config.toml
├── run.py
├── evaluate.py
└── README.md
```

| File | Description |
|---|---|
| `config.toml` | Experimental parameters, model configurations and hyperparameter search space. |
| `run.py` | Executes coverage reconstruction across eligible cells and temporal partitions. |
| `evaluate.py` | Aggregates and evaluates experimental results. |
| `notebooks/single_cell.ipynb` | Interactive demonstration of coverage reconstruction for an individual cell. |

Reusable boundary generation and data processing implementations are provided by the `mobile_coverage` Python package at the repository root.

## Dataset

The publicly available dataset is a synthetic mobile network performance dataset based on Vodafone's NetPerform crowdsourced measurement system.

The dataset is available through Hugging Face:

[https://huggingface.co/datasets/joefee/cell-service-data](https://huggingface.co/datasets/joefee/cell-service-data)

The experimental methodology uses the following measurement attributes:

| Attribute | Description |
|---|---|
| `unique_cell` | Unique identifier associated with a mobile network cell. |
| `timestamp` | Timestamp of the measurement. |
| `longitude` | Longitude of the observed device location. |
| `latitude` | Latitude of the observed device location. |
| `signal_level_category` | Categorised signal strength of the observation. |

Data acquisition and preparation utilities are located in `mobile_coverage/data/`.

Prepared measurements are stored locally in a DuckDB database:

```text
data/coverage.duckdb
```

The configured Hugging Face dataset and split are:

```toml
[data]
dataset_id = "joefee/cell-service-data"
split = "train"
```

The script creates or updates this database automatically when it is missing.

The synthetic dataset enables investigation of the original methodology without requiring access to proprietary mobile network measurement data.

Results obtained from the synthetic dataset should not necessarily be expected to reproduce the exact numerical results reported in the original publication.

## Methodology

### 1. Signal Strength Categorisation

Mobile network measurements are partitioned into five signal strength categories.

| Level | Category | Signal Strength (dBm) |
|---|---|---|
| 1 | Very Weak | < -105 |
| 2 | Weak | -105 to < -95 |
| 3 | Moderate | -95 to < -82 |
| 4 | Strong | -82 to < -74 |
| 5 | Very Strong | ≥ -74 |

The category names follow the implementation used in this repository. The original publication uses descriptive labels relating to expected indoor and outdoor coverage quality.

Coverage boundaries are constructed using cumulative signal strength categories.

| Boundary | Included Signal Categories |
|---|---|
| Level 5 | Very Strong |
| Level 4 | Strong, Very Strong |
| Level 3 | Moderate, Strong, Very Strong |
| Level 2 | Weak, Moderate, Strong, Very Strong |
| Level 1 | All signal categories |

This produces a layered representation of coverage, where each boundary represents the estimated geographical region associated with a minimum signal strength category.

### 2. Temporal Validation

The original methodology uses temporal partitioning to evaluate coverage boundaries against observations collected after the training period.

The reproduction experiment uses consecutive monthly training and evaluation partitions.

| Training Period | Evaluation Period |
|---|---|
| March 2025 | April 2025 |
| April 2025 | May 2025 |
| May 2025 | June 2025 |

For each temporal partition:

1. Select observations belonging to the target cell during the training month.
2. Construct a spatial evaluation domain using the training observations.
3. Retrieve observations from the following month within the evaluation domain.
4. Generate coverage boundaries for each cumulative signal strength category.
5. Evaluate candidate boundaries against the subsequent month's observations.
6. Retain the highest-scoring boundary for each method and signal strength level.

The active implementation expands the training bounding box by 20% in each coordinate direction and randomly samples 50% of the resulting evaluation observations.

A minimum of 30 training observations is required for a cell and signal strength combination to be eligible for modelling.

These settings are read from `config.toml`. The sampling seed is also taken from the experiment configuration.

Configured exclusions are removed before processing. A cell with selected
results already present for the configured experiment ID is skipped.

### 3. Convex Hull

The convex hull provides a geometric baseline for empirical coverage reconstruction.

Given a collection of geolocated observations, the convex hull constructs the smallest convex region enclosing the retained observations.

The implementation supports quantile-based filtering to reduce the influence of spatial outliers.

The active experiment uses a quantile of:

```text
quantile = 0.98
```

The implementation is available in:

```text
mobile_coverage/boundaries/convex_hull.py
```

Although computationally efficient, convex hulls cannot represent concave coverage boundaries, internal coverage holes or disconnected coverage regions.

### 4. One-Class Support Vector Machine

The OC-SVM formulates coverage reconstruction as a one-class classification problem.

Given a collection of geolocated observations representing positive evidence of coverage, the model estimates a decision function describing the spatial support of those observations.

The decision boundary is extracted as a geographical geometry representing the estimated coverage region.

The model uses an RBF kernel, defined as:

$$
K(x,x') = \exp(-\gamma \lVert x-x' \rVert^2)
$$

The principal hyperparameters are:

| Parameter | Description |
|---|---|
| `kernel` | Kernel function used to estimate the decision boundary. |
| `nu` | Upper bound on the fraction of training errors and lower bound on the fraction of support vectors. |
| `gamma` | Controls the spatial influence of individual training observations. |

The implementation is available in:

```text
mobile_coverage/boundaries/svm.py
```

Unlike the convex hull, OC-SVM can represent non-convex boundaries, internal holes and disconnected spatial regions.

### 5. Hyperparameter Optimisation

Experimental parameters are defined in `config.toml`.

The active script evaluates the following parameter space:

```toml
[convex_hull]
quantile = [0.98]

[svm]
kernel = ["rbf"]
nu = [0.02, 0.04, 0.06]
gamma = [3.0e4, 2.0e4, 1.0e4]
```

This produces nine OC-SVM hyperparameter combinations.

Candidate combinations are generated programmatically and evaluated against the corresponding temporal evaluation partition.

The F1 score is used as the default model selection criterion.

The parameter grid used in the reproduction script differs from the larger grid described in Section 3 of the original publication. The publication additionally describes `nu = 0.08` and `gamma = 4.0e4`.

The active `config.toml` should therefore be treated as the authoritative record of the parameter space used for a particular reproduction run.

Hyperparameter values are dependent on the coordinate representation used by the model and should not be transferred directly between geographical and projected coordinate systems.

### 6. Nested Coverage Boundaries

The repository includes a geometry-union helper for enforcing nested coverage boundaries, but the active `run.py` workflow currently persists the independently selected geometries. It does not recalculate metrics after any geometry post-processing.

Let $G_l$ represent the independently estimated coverage geometry for signal level $l$.

The nested geometry is constructed as:

$$
\widetilde{G}_l = \bigcup_{k=l}^{5} G_k
$$

This ensures that, where the corresponding boundaries exist:

$$
\widetilde{G}_5 \subseteq
\widetilde{G}_4 \subseteq
\widetilde{G}_3 \subseteq
\widetilde{G}_2 \subseteq
\widetilde{G}_1
$$

The resulting geometries provide a consistent hierarchical representation of estimated signal strength.

## Evaluation

### Classification Protocol

Coverage boundaries are evaluated using observations from the subsequent temporal partition.

Under the legacy evaluation protocol, an observation is assigned a positive label if:

- The observation belongs to the target cell.
- The observed signal strength satisfies the cumulative signal strength threshold being evaluated.

All other observations within the evaluation sample are assigned negative labels.

Predicted labels are generated by testing whether each observation falls within the estimated coverage geometry.

| Outcome | Definition |
|---|---|
| True Positive | A positively labelled observation inside the boundary. |
| False Positive | A negatively labelled observation inside the boundary. |
| True Negative | A negatively labelled observation outside the boundary. |
| False Negative | A positively labelled observation outside the boundary. |

### Classification Metrics

The evaluation framework supports the following classification metrics.

#### Accuracy

$$
\mathrm{Accuracy} =
\frac{TP + TN}{TP + TN + FP + FN}
$$

#### Precision

$$
\mathrm{Precision} =
\frac{TP}{TP + FP}
$$

#### Recall

$$
\mathrm{Recall} =
\frac{TP}{TP + FN}
$$

#### F1 Score

$$
F_1 =
2 \cdot
\frac{\mathrm{Precision} \cdot \mathrm{Recall}}
{\mathrm{Precision} + \mathrm{Recall}}
$$

The F1 score is the primary metric used in the original publication to compare convex hull and OC-SVM coverage reconstruction.

## Running the Experiment

All commands should be executed from the repository root.

### 1. Install Dependencies

Create the Python environment and install the project dependencies:

```bash
uv sync --locked
```

Refer to the [root README](../../README.md) for installation requirements and environment setup.

### 2. Prepare the Dataset

Ensure the Hugging Face dataset has been acquired and prepared using the utilities in:

```text
mobile_coverage/data/
```

The prepared DuckDB database should be available at:

```text
data/coverage.duckdb
```

Hugging Face authentication can optionally be configured using:

```bash
uv run hf auth login
```

### 3. Single Cell Demonstration

For an interactive demonstration, open:

```text
experiments/paper_01_coverage_analysis/notebooks/single_cell.ipynb
```

Select the project Python environment as the notebook kernel.

The notebook provides an interactive entry point for exploring individual cells, generating coverage boundaries and visualising the results.

### 4. Full Experiment

Execute the batch coverage reconstruction experiment:

```bash
uv run python experiments/paper_01_coverage_analysis/run.py
```

The experiment iterates over eligible cells, temporal partitions, signal strength categories and model configurations.

### 5. Evaluate Results

Once the experiment has completed, execute:

```bash
uv run python experiments/paper_01_coverage_analysis/evaluate.py
```

The evaluation script reads `data/paper_01_results.db` by default and
aggregates selected results by cell and signal strength category. Use
`--input-db` to read another results database or `--output-dir` to choose
a figure destination.

## Experimental Outputs

The active workflow stores results in SQLite:

```text
data/paper_01_results.db
```

The `paper_01_results` table contains selected convex-hull and OC-SVM
results, including parameters, classification and spatial metrics,
training and validation dates, reference geometry, and runtime.

The table stores geometries as encoded blobs; the legacy workflow's
standalone CSV and GeoJSON cell artefacts are not produced by `run.py`.

Generated datasets and large experimental artefacts should not be committed to version control.

## Published Results

The original publication evaluates more than 4,000 cell towers across England, representing a mixture of urban and rural environments.

Table 1 of the publication reports the following average F1 scores:

| Signal Level | Convex Hull | OC-SVM | Relative Improvement |
|---|---:|---:|---:|
| 1 — Very Weak | 0.140299 | 0.220113 | 56.9% |
| 2 — Weak | 0.090324 | 0.138441 | 53.3% |
| 3 — Moderate | 0.050785 | 0.073423 | 44.6% |
| 4 — Strong | 0.021470 | 0.027420 | 27.7% |
| 5 — Very Strong | 0.011422 | 0.013407 | 17.4% |

Relative improvement is calculated as:

$$
\mathrm{Improvement} =
\frac{F_{1,\mathrm{SVM}} - F_{1,\mathrm{CH}}}
{F_{1,\mathrm{CH}}}
\times 100
$$

The original results demonstrate that OC-SVM achieves a higher average F1 score than the convex hull baseline across all five evaluated signal strength categories.

The largest relative improvements are observed in the weaker signal strength categories.

These values are reference results from the original publication, not newly generated results from this reproduction implementation.

## Reproducibility

This experiment is intended to preserve the original experimental methodology and provide a reference point for subsequent research.

For each reproduction run, the following information should be recorded:

- Git commit or publication-specific release tag.
- Hugging Face dataset revision.
- Python version and dependency lockfile.
- Complete experiment configuration.
- Random seed, where applicable.
- Training and evaluation periods.
- Number of eligible and successfully processed cells.
- Coordinate reference system and coordinate representation.
- Generated experimental metrics and geometries.

The original script contains stochastic evaluation sampling. Exact numerical reproducibility therefore depends on the availability of the original data, sampling state, model implementations and experimental configuration.

## Methodological Limitations

This experiment intentionally retains the legacy evaluation methodology as a reference for subsequent research.

Several limitations should be considered when interpreting the results.

### Serving-Cell Association

The legacy evaluation protocol treats observations associated with other cells as negative observations.

However, mobile network cells may have overlapping physical coverage regions. An observation connected to a neighbouring cell does not necessarily indicate that the target cell provides no coverage at that location.

The resulting classification metrics therefore measure agreement with observed serving-cell association and signal strength categories rather than independently verified physical radio coverage.

### Spatial Sampling Bias

Crowdsourced observations are not uniformly distributed across geographical space.

Areas with higher population density, transport activity or device usage may be overrepresented, while rural or inaccessible locations may contain relatively few observations.

An absence of measurements should not be interpreted as definitive evidence of coverage absence.

### Spatial Evaluation Domain

The evaluation domain is derived from the spatial extent of the training observations.

Target-cell observations outside this domain may be excluded from evaluation, potentially omitting false negatives.

Classification metrics are also sensitive to the number and distribution of negative observations within the evaluation domain.

### Model Selection

The legacy methodology selects the highest-scoring candidate boundaries across temporal partitions and hyperparameter combinations.

The observations used for model selection are not separated from those used to report the selected scores.

Consequently, these scores should be interpreted as validation and model selection results rather than independent estimates of generalisation performance.

### Geometry Post-Processing

The legacy script calculates classification metrics before enforcing nested coverage boundaries.

Cumulative union operations may subsequently modify the exported geometries without recalculating the associated classification metrics.

The reported metrics may therefore describe the independently estimated boundaries rather than the final exported nested geometries.

### Synthetic Data

The publicly available dataset is synthetic.

Although it enables investigation of the original methodology, its statistical and geographical characteristics may differ from those of the proprietary measurements used in the original study.

## Subsequent Research

The limitations identified in this experiment motivate the development of a more comprehensive spatial coverage reconstruction and evaluation framework.

Subsequent research will investigate:

- Independent training, validation and test partitions.
- Alternative definitions of positive and negative observations.
- Spatially consistent evaluation domains.
- Spatial efficacy and coverage area metrics.
- Recall–area trade-offs.
- Alternative geometric, machine learning and geostatistical models.
- Evaluation of final post-processed geometries.
- Robustness to spatial sampling bias and measurement noise.

These methodological extensions are maintained separately in:

[`experiments/paper_02_spatial_reconstruction`](../paper_02_spatial_reconstruction)

This separation ensures that improvements to the methodology can be evaluated against the original experimental protocol.

## Citation

If you use this experiment or its associated methodology in your research, please cite the original publication:

```bibtex
@article{wong2026mobile,
    title   = {Mobile Coverage Analysis using Crowdsourced Geolocation Data},
    author  = {Wong, Timothy and Freeman, Tom and Feehily, Joseph},
    journal = {arXiv preprint arXiv:2510.13459},
    year    = {2026},
    url     = {https://arxiv.org/abs/2510.13459}
}
```
