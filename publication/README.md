---
pretty_name: Mobile Network Coverage Reconstruction Results
license: cc-by-4.0
tags:
- geospatial
- telecommunications
- mobile-networks
- machine-learning
- spatial-analysis
- research

configs:
- config_name: paper_01
  data_files:
  - split: results
    path: paper_01_coverage_analysis/results.parquet
- config_name: paper_02
  data_files:
  - split: results
    path: paper_02_spatial_reconstruction/results.parquet
---

# Mobile Network Coverage Reconstruction Results

This repository contains experimental results from a series of research studies investigating the reconstruction, evaluation and spatial modelling of mobile network coverage using crowdsourced geolocation observations.

The datasets support reproducible research by providing precomputed coverage geometries, evaluation metrics, model parameters and experimental configurations.

## Research Studies

### Paper 01 — Mobile Coverage Analysis using Crowdsourced Geolocation Data

This study investigates the reconstruction of mobile network coverage boundaries using Convex Hull and One-Class Support Vector Machine (OC-SVM) approaches across multiple signal strength thresholds.

The accompanying dataset contains 53,201 experimental records.

[Explore Paper 01 results](./paper_01_coverage_analysis/README.md)

### Paper 02 — Beyond Classification Accuracy: A Multi-Objective Evaluation of Mobile Network Coverage Reconstruction Methods

This study extends the original analysis to six geometric, statistical and machine learning reconstruction methods, investigating trade-offs between classification performance, spatial extent and geometric complexity.

The current benchmark dataset contains 159,720 experimental records across 9,149 unique radio cells.

[Explore Paper 02 results](./paper_02_spatial_reconstruction/README.md)

## Data Formats

| File | Description |
|---|---|
| `results.db` | SQLite database containing experimental results and coverage geometries encoded as Well-Known Binary (WKB). |
| `results.parquet` | Apache Parquet representation of experimental metrics and metadata, excluding geometries. |
| `config.toml` | Source experimental configuration and model hyperparameters. |
| `metadata.json` | Dataset metadata and experimental provenance. |
| `README.md` | Study-specific documentation and methodological information. |

## Data Provenance

The experimental results are derived from the publicly available synthetic mobile network observation dataset.

The Paper 01 results represent a subset of the Paper 02 reconstruction benchmark, restricted to Convex Hull and OC-SVM. The datasets therefore contain overlapping experimental records and should not be treated as independent experiments.

## Related Resources

- [Research software](https://github.com/Tom3man/mobile-coverage)
- [Original research paper](https://arxiv.org/abs/2510.13459)
- [Original synthetic observation dataset](https://huggingface.co/datasets/joefee/cell-service-data)
- [Archived research software](https://zenodo.org/records/25202635)

## Intended Use

These results are intended for academic research, reproducibility studies, geospatial analysis and the comparative evaluation of mobile network coverage reconstruction methods.

The reconstructed geometries represent model-derived spatial estimates of observed mobile network association and should not be interpreted as authoritative measurements of operational radio coverage.

## Licence

The experimental results in this repository are licensed under the [Creative Commons Attribution 4.0 International Licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Users are free to share, reproduce and adapt these results, provided appropriate attribution is given and any modifications are indicated.

The original observation dataset and associated research software remain subject to their respective licences.

## Citation

When using these results, please cite the associated research paper, original observation dataset and relevant version of the research software.
