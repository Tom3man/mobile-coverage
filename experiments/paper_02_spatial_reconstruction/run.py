import logging
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import shapely
from dateutil import rrule
from dateutil.relativedelta import relativedelta
from joblib import Parallel, delayed, parallel_config
from shapely.geometry.base import BaseGeometry
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid

from mobile_coverage.boundaries.concave_hull import generate_concave_hull_geom
from mobile_coverage.boundaries.convex_hull import generate_convex_hull_geom
from mobile_coverage.boundaries.svm import generate_svm_boundary_geom
from mobile_coverage.data.build_local import initialise_database
from mobile_coverage.data.get import ObservationRepository
from mobile_coverage.models.schemas import ExperimentResult
from mobile_coverage.models.tables import ResultsDatabase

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


def generate_parameter_grid(
    parameters: dict[str, Any],
) -> list[dict[str, Any]]:
    return list(
        ParameterGrid(
            {
                key: value if isinstance(value, list) else [value]
                for key, value in parameters.items()
            }
        )
    )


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
    best: ExperimentResult | None,
    candidate: ExperimentResult,
) -> ExperimentResult:
    """
    Replace the metric model if the current metric value is better.
    """

    if best is None or candidate.result > best.result:
        return candidate

    return best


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
    output_path: Path,
    experiment_id: int,
    database_path: str | Path,
    all_months: list[datetime],
    cell_id: str,
    svm_args: list[dict[str, Any]],
    convex_hull_args: list[dict[str, Any]],
    concave_hull_args: list[dict[str, Any]],
    alpha_shape_args: list[dict[str, Any]],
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
        results_path: Path to the results database.
        experiment_id: Unique identifier for the experiment.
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

    # Store the best geometry and metric for each signal level.
    my_best_convex_hull: dict[int, ExperimentResult] = {}
    my_best_svm_hyperplanes: dict[int, ExperimentResult] = {}
    my_best_concave_hull_hyperplanes: dict[int, ExperimentResult] = {}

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

                for args in convex_hull_args:
                    convex_hull = generate_convex_hull_geom(
                        df_subset_level_train,
                        **args,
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

                        candidate = ExperimentResult(
                            experiment_id=experiment_id,
                            unique_cell=cell_id,
                            signal_level=level_key,
                            model="convex_hull",
                            parameters=args.copy(),
                            evaluation_metric=metric,
                            result=float(metric_chull),
                            train_start_date=month,
                            train_end_date=test_month,
                            validation_start_date=test_month,
                            validation_end_date=test_month + relativedelta(months=1),
                            training_points=len(df_subset_level_train),
                            validation_points=len(df_test),
                            geometry=convex_hull,
                        )

                        my_best_convex_hull[level_key] = replace_if_better(
                            my_best_convex_hull.get(level_key),
                            candidate,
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

                    candidate = ExperimentResult(
                        experiment_id=experiment_id,
                        unique_cell=cell_id,
                        signal_level=level_key,
                        model="svm",
                        parameters={**args, "buffer": buffer},
                        evaluation_metric=metric,
                        result=float(metric_svm),
                        train_start_date=month,
                        train_end_date=test_month,
                        validation_start_date=test_month,
                        validation_end_date=test_month + relativedelta(months=1),
                        training_points=len(df_subset_level_train),
                        validation_points=len(df_test),
                        geometry=svm_hyperplane,
                    )

                    my_best_svm_hyperplanes[level_key] = replace_if_better(
                        my_best_svm_hyperplanes.get(level_key),
                        candidate,
                    )

                # Concave hull hyperparameter grid search
                for args in concave_hull_args:
                    log.debug(
                        "Cell %s | Level %d | SVM parameters: %s",
                        cell_id,
                        level_key,
                        args,
                    )

                    concave_hull_hyperplane = generate_concave_hull_geom(
                        df_subset_level_train,
                        **args,
                    )

                    if not is_valid_geometry(concave_hull_hyperplane):
                        log.debug(
                            "Invalid concave hull geometry for cell %s, level %d, \
                                parameters %s",
                            cell_id,
                            level_key,
                            args,
                        )
                        continue

                    # Apply optional geometry buffer.
                    if buffer > 0:
                        try:
                            concave_hull_hyperplane = concave_hull_hyperplane.buffer(
                                buffer
                            )
                        except Exception:
                            log.exception(
                                "Buffer operation failed for cell %s, level %d",
                                cell_id,
                                level_key,
                            )
                            continue

                    # Validate again following buffering.
                    if not is_valid_geometry(concave_hull_hyperplane):
                        continue

                    # Vectorised spatial classification.
                    y_pred_concave_hull = shapely.contains_xy(
                        concave_hull_hyperplane,
                        test_lon,
                        test_lat,
                    )

                    metric_concave_hull = get_classification_metric(
                        y_true,
                        y_pred_concave_hull,
                        metric,
                    )

                    candidate = ExperimentResult(
                        experiment_id=experiment_id,
                        unique_cell=cell_id,
                        signal_level=level_key,
                        model="concave_hull",
                        parameters={**args, "buffer": buffer},
                        evaluation_metric=metric,
                        result=float(metric_concave_hull),
                        train_start_date=month,
                        train_end_date=test_month,
                        validation_start_date=test_month,
                        validation_end_date=test_month + relativedelta(months=1),
                        training_points=len(df_subset_level_train),
                        validation_points=len(df_test),
                        geometry=concave_hull_hyperplane,
                    )

                    my_best_concave_hull_hyperplanes[level_key] = replace_if_better(
                        my_best_concave_hull_hyperplanes.get(level_key),
                        candidate,
                    )

    # Collect selected experiments.
    experiments = [
        *my_best_convex_hull.values(),
        *my_best_svm_hyperplanes.values(),
        *my_best_concave_hull_hyperplanes.values(),
    ]

    if not experiments:
        log.warning(
            "Skipping cell %s: no valid models generated",
            cell_id,
        )
        return

    for experiment in experiments:
        experiment.is_selected = True

    # Persist results.
    results_db = ResultsDatabase(output_path)
    results_db.ingest_dataframe(
        pd.DataFrame([experiment.to_record() for experiment in experiments]),
        overwrite=False,
    )

    log.info(
        "Completed cell %s | Convex Hull levels: %d | SVM levels: %d",
        cell_id,
        len(my_best_convex_hull),
        len(my_best_svm_hyperplanes),
        len(my_best_concave_hull_hyperplanes),
    )


def main():

    # Data directory
    dir_path = Path(__file__).parent
    data_path = dir_path.parent.parent / "data"
    data_path.mkdir(parents=True, exist_ok=True)

    # Initialise the results database
    results_db = ResultsDatabase(data_path)
    results_db.create_table(overwrite=False)

    # Define the path for the DuckDB database (input data)
    database_path = data_path / "coverage.duckdb"

    # Load config file
    with CONFIG_PATH.open("rb") as f:
        config = tomllib.load(f)

    experiment_id = int(config["experiment"]["id"])

    convex_hull_args = generate_parameter_grid(config["convex_hull"])
    concave_hull_args = generate_parameter_grid(config["concave_hull"])
    alpha_shape_args = generate_parameter_grid(config["alpha_shape"])
    svm_args = generate_parameter_grid(config["svm"])

    # Define experiment period
    start_date = datetime.strptime(config["data"]["start_date"], "%Y-%m-%d")
    end_date = datetime.strptime(config["data"]["end_date"], "%Y-%m-%d")

    # Initialise persistent database
    # If Local paqrquet files exist, use them instead of downloading from Hugging Face.
    initialise_database(
        database_path=database_path,
        parquet_path=data_path / "cell_netperform.parquet",
    )
    # initialise_database(
    #     database_path=database_path,
    #     dataset_id=config["data"]["dataset_id"],
    #     split=config["data"]["split"],
    # )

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

    outlier_cells = set(config["exclusions"]["cells"])
    eligible_cells = all_cells - outlier_cells

    processed_cells = set(
        results_db.execute_query(
            f"""
        SELECT DISTINCT unique_cell
        FROM results
        WHERE experiment_id = {experiment_id}
            AND is_selected = 1
    """
        )["unique_cell"].to_list()
    )

    # Determine remaining cells
    remaining_cells = sorted(eligible_cells - processed_cells)

    allowed_cells = remaining_cells

    allowed_cells = allowed_cells[:20]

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
                output_path=data_path,
                experiment_id=experiment_id,
                database_path=database_path,
                all_months=all_months,
                cell_id=cell_id,
                svm_args=svm_args,
                convex_hull_args=convex_hull_args,
                concave_hull_args=concave_hull_args,
                alpha_shape_args=alpha_shape_args,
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
