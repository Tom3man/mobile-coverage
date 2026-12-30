# Paper 01 — Mobile Coverage Analysis using Crowdsourced Geolocation Data

## Overview

This dataset contains experimental results comparing Convex Hull and One-Class Support Vector Machine (OC-SVM) methods for reconstructing mobile network coverage boundaries from crowdsourced geolocation observations.

The study investigates whether non-convex machine learning approaches can improve classification performance and spatial precision relative to traditional convex geometric methods.

## Dataset Summary

| Property | Value |
|---|---|
| Published experiment ID | 1 |
| Source experiment ID | 2 |
| Experimental records | 53,201 |
| Reconstruction methods | 2 |
| Signal thresholds | 5 |
| Observation period | March–June 2025 |
| Geometry CRS | EPSG:4326 |
| Selection metric | F1 score |
| SQLite table | `paper_01_results` |

## Reconstruction Methods

- Convex Hull
- One-Class Support Vector Machine (OC-SVM)

## Signal Thresholds

Reconstruction is performed using five cumulative signal strength categories.

| Level | Category |
|---|---|
| 1 | Very Weak |
| 2 | Weak |
| 3 | Moderate |
| 4 | Strong |
| 5 | Very Strong |

Each threshold includes observations at the specified signal level and above.

## Evaluation Metrics

The dataset includes:

- Classification accuracy, precision, recall and F1 score.
- Confusion matrix counts.
- Reconstructed area and perimeter.
- Normalised area.
- Polygon count and effective polygon count.
- Geometric compactness.
- Spatial efficiency metrics.
- Reconstruction runtime.

## Loading the Results

Using Python and Pandas:

```python
import pandas as pd

df = pd.read_parquet("results.parquet")
```

Using SQLite:

```sql
SELECT *
FROM paper_01_results
WHERE experiment_id = 1;
```

Coverage geometries are stored in the SQLite database as WKB in EPSG:4326.

## Experimental Provenance

These results were extracted from the Paper 02 reconstruction benchmark and restricted to Convex Hull and OC-SVM.

The experiment identifier and SQLite table name have been updated for compatibility with the Paper 01 analysis workflow. The original execution identifier is retained in `metadata.json`, and the source experimental configuration is preserved in `config.toml`.

## Limitations

The results are derived from synthetic geolocation observations and evaluate spatial agreement with observed cell association rather than physical radio propagation.

Reported configurations were selected using validation F1 scores. These results should therefore be interpreted as validation-selected reconstruction performance rather than independent test performance.

## Related Resources

- [Research paper](https://arxiv.org/abs/2510.13459)
- [Research software](https://github.com/Tom3man/mobile-coverage)
- [Source observation dataset](https://huggingface.co/datasets/joefee/cell-service-data)
