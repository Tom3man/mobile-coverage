# Paper 02 — Beyond Classification Accuracy: A Multi-Objective Evaluation of Mobile Network Coverage Reconstruction Methods

## Overview

This dataset contains experimental results comparing six approaches to mobile network coverage reconstruction using crowdsourced geolocation observations.

The study investigates trade-offs between classification performance, reconstructed spatial extent and geometric complexity, extending conventional classification-based evaluation through spatial efficiency metrics and multi-objective analysis.

## Dataset Summary

| Property | Value |
|---|---|
| Experiment ID | 2 |
| Experimental records | 159,720 |
| Unique radio cells | 9,149 |
| Reconstruction methods | 6 |
| Signal thresholds | 5 |
| Observation period | March–June 2025 |
| Geometry CRS | EPSG:4326 |
| Selection metric | F1 score |
| SQLite table | `paper_02_results` |

## Reconstruction Methods

| Model identifier | Method | Category |
|---|---|---|
| `convex_hull` | Convex Hull | Geometric |
| `concave_hull` | Concave Hull | Geometric |
| `alpha_shape` | Alpha Shape | Geometric |
| `svm` | One-Class Support Vector Machine | Machine learning |
| `kde` | Kernel Density Estimation | Statistical |
| `isolation_forest` | Isolation Forest | Machine learning |

## Evaluation Metrics

### Classification Performance

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix counts

### Spatial Characteristics

- Reconstructed area
- Reconstructed perimeter
- Reference area
- Normalised area
- Polygon count
- Effective polygon count
- Geometric compactness

### Spatial Efficiency

- Recall efficiency
- F1 efficiency
- Spatial Coverage Efficiency Score (SCES)

### Computational Performance

- Individual reconstruction runtime

## Spatial Coverage Efficiency Score

The Spatial Coverage Efficiency Score (SCES) combines classification performance with penalties for reconstructed spatial extent and geometric fragmentation.

The score is defined as:

$$
\mathrm{SCES} =
\frac{F_1}
{(1 + R_A)^\alpha N_{\mathrm{eff}}^\beta}
$$

where:

- $F_1$ is the classification F1 score.
- $R_A$ is the reconstructed area relative to the reference area.
- $N_{\mathrm{eff}}$ is the effective polygon count.
- $\alpha$ controls the spatial extent penalty.
- $\beta$ controls the geometric fragmentation penalty.

The reference configuration uses $\alpha = 0.8$ and $\beta = 0.2$.

## Loading the Results

Using Python and Pandas:

```python
import pandas as pd

df = pd.read_parquet("results.parquet")
```

Using SQLite:

```sql
SELECT *
FROM paper_02_results
WHERE experiment_id = 2;
```

Coverage geometries are stored in the SQLite database as WKB in EPSG:4326.

## Experimental Status

This dataset represents the F1-selected reconstruction benchmark.

It contains the selected reconstruction for each available combination of radio cell, signal threshold and reconstruction method. SCES and other spatial metrics are recorded for these selected configurations.

The dataset does not contain the complete hyperparameter candidate population and therefore does not represent the full candidate-level Pareto front or an independently SCES-optimised experiment.

## Limitations

- Results are derived from synthetic geolocation observations.
- Observed cell association is used as a proxy for mobile network coverage.
- Selected configurations are evaluated using validation-based performance.
- Model availability varies slightly across cell and signal threshold combinations.
- Spatial efficiency scores depend on the selected penalty parameters.

## Related Resources

- [Research software](https://github.com/Tom3man/mobile-coverage)
- [Source observation dataset](https://huggingface.co/datasets/joefee/cell-service-data)
- [Preceding research paper](https://arxiv.org/abs/2510.13459)
