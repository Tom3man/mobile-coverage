import json
import logging
import re
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import shapely
from dateutil import rrule
from dateutil.relativedelta import relativedelta
from joblib import Parallel, delayed, parallel_config
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid

from mobile_coverage.boundaries.convex_hull import generate_convex_hull_geom
from mobile_coverage.boundaries.svm import generate_svm_boundary_geom
from mobile_coverage.data.build_local import initialise_database
from mobile_coverage.data.get import ObservationRepository

log = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.toml"

SIGNAL_CATEGORIES = (
    "1. Very Weak",
    "2. Weak",
    "3. Moderate",
    "4. Strong",
    "5. Very Strong",
)

SIGNAL_LEVELS = {level: SIGNAL_CATEGORIES[level - 1 :] for level in range(5, 0, -1)}


def is_valid_geometry(
    geometry: BaseGeometry | None,
) -> bool:
    """
    Determine whether a geometry is suitable for coverage evaluation.
    """
    return (
        geometry is not None
        and not geometry.is_empty
        and geometry.is_valid
        and geometry.geom_type in {"Polygon", "MultiPolygon"}
    )


def get_classification_metric(y_true, y_pred, metric: str):
    """
    Compute a specific classification metric based on the provided metric name.
    Handles zero division by returning 0 for precision, recall, and F1 score in such
    cases.

    Args:
        y_true (list): True binary labels.
        y_pred (list): Predicted binary labels.
        metric (str):
            Metric to compute - one of 'accuracy', 'precision', 'recall', 'f1'.

    Returns:
        float: The computed metric score.
    """
    metric = metric.lower()
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    elif metric == "precision":
        return precision_score(y_true, y_pred, zero_division=0)
    elif metric == "recall":
        return recall_score(y_true, y_pred, zero_division=0)
    elif metric == "f1":
        return f1_score(y_true, y_pred, zero_division=0)
    else:
        raise ValueError(
            f"Unsupported metric: {metric}. Choose from 'accuracy', \
                         'precision', 'recall', 'f1'."
        )


def replace_if_better(
    metric_model: tuple[float, BaseGeometry] | None,
    current_metric_value: float,
    geometry: BaseGeometry,
    metric: str,
    model_name: str,
) -> tuple[float, BaseGeometry]:
    """
    Replace the metric model if the current metric value is better.
    """

    if metric_model is None:
        log.info(
            f"Best {model_name} model found for metric '{metric}': \
                {current_metric_value}"
        )
        return (current_metric_value, geometry)
    else:
        if current_metric_value > metric_model[0]:
            log.info(
                f"Better {model_name} model found for metric '{metric}': \
                    {metric_model[0]} -> {current_metric_value}"
            )
            return (current_metric_value, geometry)

        return metric_model


def ensure_overlapping_polygons(
    data: dict[Any, tuple[float, BaseGeometry]],
) -> dict[Any, tuple[float, BaseGeometry]]:
    """
    Ensure that successive geometries in the input dictionary are fully overlapping.
    For example, level 5 should be fully within level 4, and level 4 within
    level 3, etc. This means level 4 is the union of level 4 and level 5,
    level 3 is the union of level 3, level 4 and level 5, etc.

    Args:
        data (dict[Any, tuple[float, BaseGeometry]]):
            Dictionary with keys and (metric, geometry) tuples.
    Returns:
        dict[Any, tuple[float, BaseGeometry]]:
            Filtered dictionary with only overlapping polygons.
    """

    sorted_keys = sorted(data.keys(), reverse=True)  # Start from highest level
    accumulated_geom = None
    filtered_data = {}

    for key in sorted_keys:
        metric, geom = data[key]
        if geom is None or not geom.is_valid:
            log.info(f"Warning: Skipping invalid or None geometry for level {key}.")
            continue

        if accumulated_geom is None:
            accumulated_geom = geom
        else:
            try:
                accumulated_geom = accumulated_geom.union(geom)
            except Exception as e:
                log.info(f"Warning: Union operation failed for level {key}: {e}")
                continue

        filtered_data[key] = (metric, accumulated_geom)

    # Reverse back to original order
    return dict(sorted(filtered_data.items()))


def process_cell(
    output_dir: Path,
    database_path: str | Path,
    all_months: list[datetime],
    cell_id: str,
    svm_args: list[dict[str, Any]],
    convex_hull_args: dict[str, Any],
    metric: str = "f1",
    min_points_required: int = 30,
    test_sample_fraction: float = 0.5,
    random_seed: int = 42,
    bounding_box_margin: float = 0.2,
    minimum_margin: float = 0.01,
    buffer: float = 0.0,
) -> None:
    """
    Generate and evaluate coverage boundaries for a single cell.

    Convex Hull and One-Class SVM boundaries are generated for each
    cumulative signal level and training month.

    Candidate models are evaluated against observations from the
    following month, retaining the highest-scoring geometry for
    each model and signal level.

    Args:
        output_dir: Directory for CSV and GeoJSON results.
        database_path: Path to the DuckDB observations database.
        all_months: Chronologically ordered monthly dates.
        cell_id: Unique identifier of the target cell.
        svm_args: SVM hyperparameter combinations.
        convex_hull_args: Convex hull generation parameters.
        metric: Classification metric used for model selection.
        min_points_required: Minimum training observations.
        test_sample_fraction: Fraction of test observations to retain.
        random_seed: Random seed for test data sampling.
        bounding_box_margin: Relative spatial search margin.
        minimum_margin: Fallback margin for degenerate bounds.
        buffer: Optional SVM geometry buffer in degrees.
    """

    if not 0 < test_sample_fraction <= 1:
        raise ValueError("test_sample_fraction must be between 0 and 1.")

    if min_points_required < 1:
        raise ValueError("min_points_required must be positive.")

    if len(all_months) < 2:
        raise ValueError("At least two months are required.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Store the best geometry and metric for each signal level.
    my_best_convex_hull: dict[int, tuple[float, BaseGeometry]] = {}

    my_best_svm_hyperplanes: dict[int, tuple[float, BaseGeometry]] = {}

    log.info("Processing cell %s", cell_id)

    # Monthly training and evaluation
    with ObservationRepository(str(database_path)) as repo:
        for month in all_months[:-1]:
            # Retrieve training observations
            df_train = repo.get_training_data(
                cell_id=cell_id,
                month=month,
            )

            if len(df_train) < min_points_required:
                log.debug(
                    "Skipping cell %s for %s: insufficient training observations (%d)",
                    cell_id,
                    month.strftime("%Y-%m"),
                    len(df_train),
                )
                continue

            test_month = month + relativedelta(months=1)

            # Calculate spatial evaluation bounds
            lon_min = df_train["longitude"].min()
            lon_max = df_train["longitude"].max()

            lat_min = df_train["latitude"].min()
            lat_max = df_train["latitude"].max()

            lon_range = lon_max - lon_min
            lat_range = lat_max - lat_min

            lon_margin = (
                lon_range * bounding_box_margin if lon_range > 1e-9 else minimum_margin
            )

            lat_margin = (
                lat_range * bounding_box_margin if lat_range > 1e-9 else minimum_margin
            )

            bounds = (
                lon_min - lon_margin,
                lat_min - lat_margin,
                lon_max + lon_margin,
                lat_max + lat_margin,
            )

            # Retrieve test observations
            df_test = repo.get_test_data(
                month=test_month,
                bounds=bounds,
            )

            if df_test.empty:
                log.debug(
                    "Skipping cell %s for %s: no test observations",
                    cell_id,
                    test_month.strftime("%Y-%m"),
                )
                continue

            # Sample the test observations.
            if test_sample_fraction < 1.0:
                sample_size = max(
                    1,
                    int(len(df_test) * test_sample_fraction),
                )

                df_test = df_test.sample(
                    n=sample_size,
                    random_state=random_seed,
                ).reset_index(drop=True)

            log.info(
                "Cell: %s | Train: %s (%s observations) | Test: %s (%s observations)",
                cell_id,
                month.strftime("%Y-%m"),
                f"{len(df_train):,}",
                test_month.strftime("%Y-%m"),
                f"{len(df_test):,}",
            )

            # Prepare vectorised test data

            # Reused across every model and signal level.
            test_lon = df_test["longitude"].to_numpy()
            test_lat = df_test["latitude"].to_numpy()

            same_cell = df_test["unique_cell"].eq(cell_id)

            # Generate boundaries for each signal level
            for level_key, categories in SIGNAL_LEVELS.items():
                df_subset_level_train = df_train.loc[
                    df_train["signal_level_category"].isin(categories)
                ]

                if len(df_subset_level_train) < min_points_required:
                    log.debug(
                        "Skipping cell %s, level %d: insufficient observations (%d)",
                        cell_id,
                        level_key,
                        len(df_subset_level_train),
                    )
                    continue

                # Vectorised ground-truth labels.
                y_true = (
                    same_cell & df_test["signal_level_category"].isin(categories)
                ).to_numpy(dtype=bool)

                # A test set without positive observations
                # cannot meaningfully evaluate target coverage.
                if not y_true.any():
                    log.debug(
                        "Skipping cell %s, level %d, month %s: "
                        "no positive test observations",
                        cell_id,
                        level_key,
                        test_month.strftime("%Y-%m"),
                    )
                    continue

                log.info(
                    "Cell: %s | Level: %d | "
                    "Training points: %d | "
                    "Positive test points: %d",
                    cell_id,
                    level_key,
                    len(df_subset_level_train),
                    y_true.sum(),
                )

                # Convex Hull
                convex_hull = generate_convex_hull_geom(
                    df_subset_level_train,
                    **convex_hull_args,
                )

                if is_valid_geometry(convex_hull):
                    y_pred_chull = shapely.contains_xy(
                        convex_hull,
                        test_lon,
                        test_lat,
                    )

                    metric_chull = get_classification_metric(
                        y_true,
                        y_pred_chull,
                        metric,
                    )

                    my_best_convex_hull[level_key] = replace_if_better(
                        my_best_convex_hull.get(level_key),
                        metric_chull,
                        convex_hull,
                        metric,
                        "convex hull",
                    )

                else:
                    log.warning(
                        "Invalid convex hull for cell %s, level %d",
                        cell_id,
                        level_key,
                    )

                # One-Class SVM hyperparameter grid search
                for args in svm_args:
                    log.debug(
                        "Cell %s | Level %d | SVM parameters: %s",
                        cell_id,
                        level_key,
                        args,
                    )

                    svm_hyperplane = generate_svm_boundary_geom(
                        df_subset_level_train,
                        **args,
                    )

                    if not is_valid_geometry(svm_hyperplane):
                        log.debug(
                            "Invalid SVM geometry for cell %s, level %d, parameters %s",
                            cell_id,
                            level_key,
                            args,
                        )
                        continue

                    # Apply optional geometry buffer.
                    if buffer > 0:
                        try:
                            svm_hyperplane = svm_hyperplane.buffer(buffer)
                        except Exception:
                            log.exception(
                                "Buffer operation failed for cell %s, level %d",
                                cell_id,
                                level_key,
                            )
                            continue

                    # Validate again following buffering.
                    if not is_valid_geometry(svm_hyperplane):
                        continue

                    # Vectorised spatial classification.
                    y_pred_svm = shapely.contains_xy(
                        svm_hyperplane,
                        test_lon,
                        test_lat,
                    )

                    metric_svm = get_classification_metric(
                        y_true,
                        y_pred_svm,
                        metric,
                    )

                    my_best_svm_hyperplanes[level_key] = replace_if_better(
                        my_best_svm_hyperplanes.get(level_key),
                        metric_svm,
                        svm_hyperplane,
                        metric,
                        "svm",
                    )

    # Validate results
    if not my_best_convex_hull and not my_best_svm_hyperplanes:
        log.warning(
            "Skipping cell %s: no valid models generated",
            cell_id,
        )
        return

    # Ensure nested signal coverage boundaries
    my_best_convex_hull = ensure_overlapping_polygons(my_best_convex_hull)

    my_best_svm_hyperplanes = ensure_overlapping_polygons(my_best_svm_hyperplanes)

    if not my_best_convex_hull and not my_best_svm_hyperplanes:
        log.warning(
            "Skipping cell %s: no valid geometries after union",
            cell_id,
        )
        return

    # Generate metrics DataFrame
    metrics_chull = [
        (level, score) for level, (score, _) in my_best_convex_hull.items()
    ]

    metrics_svm = [
        (level, score) for level, (score, _) in my_best_svm_hyperplanes.items()
    ]

    metrics_df = pd.DataFrame(
        metrics_chull,
        columns=["level", "chull"],
    ).merge(
        pd.DataFrame(
            metrics_svm,
            columns=["level", "svm"],
        ),
        on="level",
        how="outer",
    )

    metrics_df["unique_cell"] = cell_id

    metrics_df = metrics_df.sort_values("level").reset_index(drop=True)

    # Generate GeoJSON features
    my_geojson = {
        "type": "FeatureCollection",
        "features": [],
    }

    model_results = {
        "convex_hull": my_best_convex_hull,
        "svm": my_best_svm_hyperplanes,
    }

    model_colours = {
        "convex_hull": "#1100FF",
        "svm": "#FF0000",
    }

    for model_name, results in model_results.items():
        for level, (score, geometry) in results.items():
            my_geojson["features"].append(
                {
                    "type": "Feature",
                    "properties": {
                        "cell_id": cell_id,
                        "levels": level,
                        "model": model_name,
                        "fill": model_colours[model_name],
                        "selection_metric": metric,
                        "selection_score": float(score),
                    },
                    "geometry": mapping(geometry),
                }
            )

    # Export results
    metrics_path = output_dir / f"cell_{cell_id}_metrics.csv"

    geojson_path = output_dir / f"cell_{cell_id}.geojson"

    # Write temporary files first to reduce the risk of
    # incomplete results being treated as completed.
    metrics_tmp = metrics_path.with_suffix(".csv.tmp")
    geojson_tmp = geojson_path.with_suffix(".geojson.tmp")

    metrics_df.to_csv(
        metrics_tmp,
        index=False,
    )

    with geojson_tmp.open("w", encoding="utf-8") as f:
        json.dump(
            my_geojson,
            f,
            indent=2,
            allow_nan=False,
        )

    geojson_tmp.replace(geojson_path)
    metrics_tmp.replace(metrics_path)

    log.info(
        "Completed cell %s | Convex Hull levels: %d | SVM levels: %d",
        cell_id,
        len(my_best_convex_hull),
        len(my_best_svm_hyperplanes),
    )


def main():

    # Path of the current script
    dir_path = Path(__file__).parent

    # Data directory
    data_path = dir_path.parent.parent / "data"
    data_path.mkdir(parents=True, exist_ok=True)

    # Define the path for the DuckDB database
    database_path = data_path / "coverage.duckdb"

    # Output directory for cell metrics and geojson files
    output_dir = data_path / "cells"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config file
    with CONFIG_PATH.open("rb") as f:
        config = tomllib.load(f)

    svm_args = list(
        ParameterGrid(
            {
                "kernel": [config["svm"]["kernel"]],
                "nu": config["svm"]["nu"],
                "gamma": config["svm"]["gamma"],
            }
        )
    )
    convex_hull_args = config["convex_hull"]

    # Define experiment period
    start_date = datetime.strptime(config["data"]["start_date"], "%Y-%m-%d")
    end_date = datetime.strptime(config["data"]["end_date"], "%Y-%m-%d")

    # Initialise persistent database
    dataset_id = config["data"]["dataset"]

    initialise_database(
        database_path=database_path,
        parquet_path=data_path / "cell_netperform.parquet",
    )

    all_months = list(
        rrule.rrule(
            rrule.MONTHLY,
            dtstart=start_date,
            until=end_date,
        )
    )

    # Retrieve cell identifiers without loading observations
    with ObservationRepository(database_path) as repo:
        all_cells = set(repo.get_cells(min_points=1))

    # Exclude known outliers
    outlier_cells = {
        "4dc7c9ec434ed06502767136789763ec11d2c4b7",
        "f117748b1c42637547c239987a174cfc31af8f61",
    }

    eligible_cells = all_cells - outlier_cells

    # Identify previously processed cells
    pattern = re.compile(r"cell_([a-zA-Z0-9]+)_metrics\.csv")

    processed_cells = {
        match.group(1)
        for path in output_dir.glob("cell_*_metrics.csv")
        if (match := pattern.fullmatch(path.name))
        and (output_dir / f"cell_{match.group(1)}.geojson").exists()
    }

    # Determine remaining cells
    remaining_cells = sorted(eligible_cells - processed_cells)

    # TEMP: Limit to 100 cells for testing
    allowed_cells = remaining_cells[101:112]

    log.info(f"Total cells: {len(all_cells):,}")
    log.info(f"Eligible cells: {len(eligible_cells):,}")
    log.info(f"Previously processed: {len(processed_cells):,}")
    log.info(f"Remaining cells: {len(remaining_cells):,}")
    log.info(f"Cells to process: {len(allowed_cells):,}")

    if not allowed_cells:
        log.info("No remaining cells to process.")
        return

    with parallel_config(
        backend="loky",
        inner_max_num_threads=1,
    ):
        Parallel(
            n_jobs=config["execution"]["n_jobs"],
            verbose=config["execution"]["verbose"],
            batch_size=config["execution"]["batch_size"],
            pre_dispatch="n_jobs",
            max_nbytes=None,
        )(
            delayed(process_cell)(
                output_dir=output_dir,
                database_path=database_path,
                all_months=all_months,
                cell_id=cell_id,
                svm_args=svm_args,
                convex_hull_args=convex_hull_args,
                metric=config["experiment"]["metric"],
                min_points_required=config["data"]["min_points"],
                test_sample_fraction=config["evaluation"]["test_sample_fraction"],
                random_seed=config["experiment"]["random_seed"],
                bounding_box_margin=config["evaluation"]["bounding_box_margin"],
                minimum_margin=config["evaluation"]["minimum_margin"],
                buffer=config["svm"]["buffer"],
            )
            for cell_id in allowed_cells
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )

    main()
