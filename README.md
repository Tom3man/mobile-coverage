# Mobile Coverage

A Python research framework for empirical mobile network coverage reconstruction, spatial machine learning and geospatial analysis using crowdsourced mobile network measurements.

The project investigates how computational geometry, machine learning and environmental context can be used to reconstruct mobile network coverage boundaries, identify service deficiencies and improve our understanding of radio coverage.

## Overview

Traditional mobile network coverage assessment relies heavily on theoretical radio propagation models and controlled drive-test measurements. Crowdsourced geolocation data provides an alternative approach, enabling coverage to be estimated directly from observed mobile network measurements.

This repository provides a modular and reproducible framework for investigating:

- Empirical mobile network coverage reconstruction.
- Geometric and machine learning-based boundary estimation.
- Spatial and temporal evaluation of coverage models.
- Signal strength-specific coverage boundaries.
- Coverage reconstruction under sparse and spatially biased observations.
- Integration of environmental and geographical information into coverage models.

The repository contains reusable Python implementations alongside publication-specific experiments, allowing the underlying methodology to evolve while maintaining reproducibility.

## Publications

### Paper 1 — Mobile Coverage Analysis using Crowdsourced Geolocation Data

**Timothy Wong, Tom Freeman and Joseph Feehily**

[arXiv:2510.13459](https://arxiv.org/abs/2510.13459)

This study introduces a framework for reconstructing mobile network coverage boundaries using crowdsourced geolocation measurements. A traditional convex hull approach is compared against a One-Class Support Vector Machine (OC-SVM), which enables the reconstruction of non-convex and potentially disconnected coverage regions.

The methodology includes:

- Cell-level coverage reconstruction.
- Quantile-based convex hull estimation.
- One-Class SVM with an RBF kernel.
- Hyperparameter optimisation using temporal validation.
- Cumulative signal strength coverage boundaries.
- Classification-based evaluation.

The published results demonstrate that OC-SVM outperforms the convex hull baseline across all five evaluated signal strength categories.

**Experiment:** [`experiments/paper_01_coverage_analysis`](experiments/paper_01_coverage_analysis)

**Status:** Published research; reproduction implementation available.

### Paper 2 — Spatial Coverage Reconstruction

*Working title: Benchmarking Spatial Machine Learning Methods for Mobile Network Coverage Reconstruction from Crowdsourced Data.*

This research extends the original methodology by investigating alternative spatial modelling approaches and developing a more comprehensive evaluation framework.

Planned research includes:

- Comparison of geometric, machine learning and geostatistical approaches.
- Spatial efficacy and coverage area evaluation.
- Recall–area trade-offs and Pareto-optimal boundary selection.
- Improved temporal and spatial validation.
- Robustness to sparse observations, sampling bias and measurement noise.
- Computational performance and scalability.

**Experiment:** [`experiments/paper_02_spatial_reconstruction`](experiments/paper_02_spatial_reconstruction)

**Status:** In development.

### Future Research — Environment-Aware Coverage Modelling

Future work will investigate whether external geographical information can improve empirical mobile network coverage reconstruction.

Potential contextual features include:

- Building footprints, density and height.
- Vegetation, woodland and land cover.
- Terrain elevation, slope and surface characteristics.
- Transport infrastructure.
- Antenna characteristics and propagation path obstructions.

The objective is to investigate whether environmental context improves spatial generalisation and coverage prediction in locations with limited empirical observations.

## Repository Structure

```text
mobile-coverage/
├── data/
│   ├── cells/
│   └── coverage.duckdb
├── experiments/
│   ├── paper_01_coverage_analysis/
│   │   ├── notebooks/
│   │   │   └── single_cell.ipynb
│   │   ├── config.toml
│   │   ├── evaluate.py
│   │   ├── run.py
│   │   └── README.md
│   └── paper_02_spatial_reconstruction/
├── mobile_coverage/
│   ├── boundaries/
│   │   ├── convex_hull.py
│   │   └── svm.py
│   ├── data/
│   │   ├── build.py
│   │   └── get.py
│   ├── evaluation/
│   └── __init__.py
├── pyproject.toml
├── uv.lock
└── README.md
```

The repository separates reusable functionality from publication-specific experimental workflows.

| Directory | Description |
|---|---|
| `mobile_coverage/` | Core Python package containing reusable modelling, data processing and evaluation functionality. |
| `mobile_coverage/boundaries/` | Algorithms for generating empirical coverage boundaries. |
| `mobile_coverage/data/` | Dataset acquisition, preparation and access utilities. |
| `mobile_coverage/evaluation/` | Evaluation metrics and validation utilities. |
| `experiments/` | Publication-specific configurations, scripts and notebooks. |
| `data/` | Local datasets, DuckDB databases and generated coverage artefacts. |

## Installation

### Prerequisites

- Python 3.11 or later.
- [uv](https://docs.astral.sh/uv/) for Python environment and dependency management.

### Environment Setup

Clone the repository and navigate to the project directory.

```bash
git clone <repository-url>
cd mobile-coverage
```

Install the project and its dependencies:

```bash
uv sync --locked
```

The `mobile_coverage` package is installed into the project environment, allowing its functionality to be imported directly from scripts and notebooks.

```python
from mobile_coverage.boundaries.convex_hull import (
    generate_convex_hull_geom,
)
from mobile_coverage.boundaries.svm import (
    generate_svm_boundary_geom,
)
```

## Dataset

The original research uses a synthetically generated mobile network performance dataset based on Vodafone's NetPerform crowdsourced measurement system.

The dataset is publicly available through Hugging Face:

- **Dataset:** [Synthetic Mobile Network Performance Dataset](https://huggingface.co/datasets/joefee/cell-service-data)
- **DOI:** [10.57967/hf/6654](https://doi.org/10.57967/hf/6654)

The dataset contains geolocated mobile network measurements spanning multiple months, including temporal information, geographical coordinates, cell identifiers and signal strength information.

The project uses DuckDB for local analytical storage and efficient access to measurement data.

### Hugging Face Authentication

Authentication is optional for accessing public datasets but is recommended to obtain higher request limits.

```bash
uv run hf auth login
```

Credentials are managed locally by Hugging Face and should not be committed to the repository.

### Dataset Preparation

Dataset acquisition and preparation utilities are located in:

```text
mobile_coverage/data/
```

Prepared data is stored locally under `data/`, including the DuckDB database used by the experimental workflows.

Refer to the relevant experiment README for dataset preparation and reproduction instructions.

## Coverage Reconstruction Methods

### Convex Hull

The convex hull provides a computationally efficient geometric baseline for coverage reconstruction.

A quantile-based filtering approach can be applied to reduce the influence of spatial outliers before constructing the coverage polygon.

Although straightforward and interpretable, convex hulls cannot represent concave boundaries, internal coverage holes or disconnected coverage regions.

### One-Class Support Vector Machine

The One-Class SVM treats coverage reconstruction as a support estimation problem.

Using geolocated observations as positive evidence of coverage, the model learns a non-linear decision boundary representing the spatial support of the observed measurements.

An RBF kernel enables the construction of irregular and non-convex coverage boundaries.

The principal hyperparameters are:

| Parameter | Description |
|---|---|
| `kernel` | Kernel function used to construct the decision boundary. |
| `nu` | Controls the permitted fraction of training errors and the fraction of support vectors. |
| `gamma` | Controls the spatial influence of individual training observations. |

Hyperparameter selection is performed using the validation methodology defined by each experiment.

### Signal Strength Boundaries

Coverage boundaries can be generated for cumulative signal strength categories, providing a layered representation of mobile network coverage quality.

Stronger signal categories represent more restrictive coverage regions, while weaker signal categories include a broader range of observed signal strengths.

## Running Experiments

Each publication has a dedicated directory within `experiments/`, containing the configuration, execution scripts, evaluation scripts and supporting notebooks required to reproduce its methodology.

### Paper 1

Run the coverage reconstruction experiment:

```bash
uv run python experiments/paper_01_coverage_analysis/run.py
```

Evaluate the generated experimental results:

```bash
uv run python experiments/paper_01_coverage_analysis/evaluate.py
```

For an interactive demonstration of coverage reconstruction for an individual cell, open:

```text
experiments/paper_01_coverage_analysis/notebooks/single_cell.ipynb
```

Select the project's Python environment as the notebook kernel.

### Experiment Configuration

Experimental parameters are defined in publication-specific TOML configuration files.

For example:

```toml
[convex_hull]
quantile = [0.98]

[svm]
kernel = ["rbf"]
nu = [0.02, 0.04, 0.06]
gamma = [3.0e4, 2.0e4, 1.0e4]
```

This separates experimental design from implementation and allows parameter combinations to be generated programmatically.

## Evaluation

The original research evaluates coverage boundaries using binary classification metrics:

- Accuracy.
- Precision.
- Recall.
- F1 score.

Subsequent research will extend the evaluation framework to account for the geographical characteristics of predicted coverage boundaries.

Planned evaluation metrics include:

| Metric | Description |
|---|---|
| Coverage area | Total geographical area of the predicted boundary. |
| Spatial efficacy | Proportion of positive validation observations captured per unit area. |
| Relative spatial efficacy | Spatial efficacy relative to a reference model. |
| Recall–area trade-off | Relationship between captured observations and predicted coverage area. |
| Fragmentation | Number of disconnected coverage regions. |
| Intersection over Union | Spatial agreement between coverage boundaries. |
| Computational performance | Model training and inference costs. |

Evaluation protocols will distinguish between observed serving-cell association, signal strength threshold performance and positive spatial support.

An absence of crowdsourced observations does not necessarily indicate an absence of mobile network coverage.

## Reproducibility

Reproducibility is a core objective of this project.

Publication-specific experiments are separated from the reusable Python package to provide a clear record of the methodology associated with each study.

The project aims to support reproducibility through:

- Version-controlled source code.
- Locked Python dependencies.
- Explicit experimental configurations.
- Versioned datasets.
- Documented validation strategies.
- Publication-specific Git releases.
- Reproducible generation of experimental results, figures and tables.

Where subsequent research modifies the original methodology, these changes are maintained within separate experiments rather than silently altering the original experimental protocol.

## Limitations

Crowdsourced mobile network measurements are subject to several limitations, including:

- Uneven geographical sampling.
- Variation in device characteristics.
- GPS measurement inaccuracies.
- Temporal changes in network behaviour.
- Limited information about indoor and outdoor measurement conditions.
- Incomplete evidence of coverage absence.

Consequently, reconstructed coverage boundaries should be interpreted as empirical estimates derived from available observations rather than definitive representations of physical radio coverage.

The synthetic nature of the publicly available dataset must also be considered when interpreting results, particularly when investigating relationships between signal strength and real-world environmental features.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core research and modelling framework. |
| scikit-learn | Machine learning and evaluation. |
| Shapely | Spatial geometry operations. |
| GeoPandas | Geospatial data processing. |
| Pandas | Tabular data processing. |
| DuckDB | Local analytical database. |
| Hugging Face | Dataset distribution and acquisition. |
| Matplotlib | Scientific visualisation. |
| Contextily | Geographical basemap visualisation. |
| uv | Dependency and environment management. |
| Jupyter | Interactive research and experimentation. |

## Citation

If you use this repository or the associated methodology in your research, please cite the original publication:

```bibtex
@article{wong2026mobile,
    title   = {Mobile Coverage Analysis using Crowdsourced Geolocation Data},
    author  = {Wong, Timothy and Freeman, Tom and Feehily, Joseph},
    journal = {arXiv preprint arXiv:2510.13459},
    year    = {2026},
    url     = {https://arxiv.org/abs/2510.13459}
}
```

## Acknowledgements

This project builds upon research into empirical mobile network coverage analysis using crowdsourced measurements originating from Vodafone's NetPerform measurement system.

The publicly available synthetic dataset enables further investigation and reproducibility of the original research methodology.

## Licence

The source code in this repository is released under the [MIT License](LICENSE).

The associated research datasets are distributed separately and are subject to their respective licensing and usage conditions.
