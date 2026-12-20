import logging
import tomllib
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TypeGuard

import numpy as np
import pandas as pd
import shapely
from dateutil import rrule
from dateutil.relativedelta import relativedelta
from joblib import Parallel, delayed, parallel_config
from shapely.geometry import MultiPoint, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from sklearn.model_selection import ParameterGrid

from mobile_coverage.boundaries.alpha_shape import generate_alpha_shape_geom
from mobile_coverage.boundaries.concave_hull import generate_concave_hull_geom
from mobile_coverage.boundaries.convex_hull import generate_convex_hull_geom
from mobile_coverage.boundaries.isolation_forest import generate_isolation_forest_geom
from mobile_coverage.boundaries.kde import generate_kde_geom
from mobile_coverage.boundaries.svm import generate_svm_boundary_geom
from mobile_coverage.data.build_local import initialise_database
from mobile_coverage.data.get import ObservationRepository
from mobile_coverage.evaluation.evaluate import evaluate_geometry
from mobile_coverage.evaluation.spatial import get_spatial_metrics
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


RESULTS_TABLE_NAME = "paper_02_results"


class PaperO2Results(ResultsDatabase):
    DEFAULT_PATH = RESULTS_TABLE_NAME


def is_valid_geometry(
    geometry: BaseGeometry | None,
) -> TypeGuard[Polygon | MultiPolygon]:
    return (
        isinstance(geometry, (Polygon, MultiPolygon))
        and not geometry.is_empty
        and geometry.is_valid
    )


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


def replace_if_better(
    best: ExperimentResult | None,
    candidate: ExperimentResult,
    metric: str = "f1",
) -> ExperimentResult:

    if best is None or candidate.metrics[metric] > best.metrics[metric]:
        return candidate

    return best


def build_best_model(
    model_name: str,
    model_function: Callable[..., BaseGeometry | None],
    params: list[dict[str, Any]],
    df_train: pd.DataFrame,
    test_lat: np.ndarray,
    test_lon: np.ndarray,
    y_true: np.ndarray,
    metric: str,
    experiment_id: int,
    cell_id: str,
    level_key: int,
    month: datetime,
    test_month: datetime,
    reference_area_km2: float,
    buffer: float = 0.0,
    alpha: float = 0.8,
    beta: float = 0.2,
) -> ExperimentResult | None:
    """
    Evaluate a model across a hyperparameter grid and return
    the best-performing coverage boundary.
    """
    best_output: ExperimentResult | None = None

    for args in params:
        start = perf_counter()
        geometry = model_function(df_train, **args)
        runtime_seconds = perf_counter() - start
        if not is_valid_geometry(geometry):
            log.debug(
                "Invalid %s geometry for cell %s, level %d, params %s",
                model_name,
                cell_id,
                level_key,
                args,
            )
            continue

        if buffer > 0:
            geometry = geometry.buffer(buffer)
            if not is_valid_geometry(geometry):
                continue

        y_pred = shapely.contains_xy(geometry, test_lon, test_lat)

        metrics = evaluate_geometry(
            geometry=geometry,
            y_true=y_true,
            y_pred=y_pred,
            reference_area_km2=reference_area_km2,
            alpha=alpha,
            beta=beta,
        )

        candidate = ExperimentResult(
            experiment_id=experiment_id,
            unique_cell=cell_id,
            signal_level=level_key,
            model=model_name,
            parameters={**args, "buffer": buffer}
            if model_name == "svm"
            else args.copy(),
            metrics=metrics,
            reference_area_km2=reference_area_km2,
            train_start_date=month,
            train_end_date=test_month,
            validation_start_date=test_month,
            validation_end_date=test_month + relativedelta(months=1),
            training_points=len(df_train),
            validation_points=len(y_true),
            geometry=geometry,
            runtime_seconds=runtime_seconds,
        )

        best_output = replace_if_better(best_output, candidate, metric=metric)

    return best_output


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
    kde_args: list[dict[str, Any]],
    isolation_forest_args: list[dict[str, Any]],
    metric: str = "f1",
    min_points_required: int = 30,
    test_sample_fraction: float = 0.5,
    random_seed: int = 42,
    bounding_box_margin: float = 0.2,
    minimum_margin: float = 0.01,
    buffer: float = 0.0,
    alpha: float = 0.8,
    beta: float = 0.2,
) -> None:
    """
    Generate and evaluate mobile coverage boundaries for a single cell.

    Each configured algorithm is evaluated across its hyperparameter
    grid for every eligible training month and cumulative signal level.

    Candidate geometries are evaluated against observations from the
    following month using a shared classification and spatial
    evaluation framework.

    The highest-scoring candidate for each algorithm and signal level
    is retained according to the configured selection metric.

    Selected results are persisted to the Paper 2 results database.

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
    best_results: dict[tuple[str, int], ExperimentResult] = {}

    models = {
        "convex_hull": {
            "function": generate_convex_hull_geom,
            "params": convex_hull_args,
        },
        "concave_hull": {
            "function": generate_concave_hull_geom,
            "params": concave_hull_args,
        },
        "alpha_shape": {
            "function": generate_alpha_shape_geom,
            "params": alpha_shape_args,
        },
        "svm": {
            "function": generate_svm_boundary_geom,
            "params": svm_args,
            "buffer": buffer,
        },
        "kde": {
            "function": generate_kde_geom,
            "params": kde_args,
        },
        "isolation_forest": {
            "function": generate_isolation_forest_geom,
            "params": isolation_forest_args,
        },
    }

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

                reference_geometry = MultiPoint(
                    df_subset_level_train[["longitude", "latitude"]].to_numpy()
                ).convex_hull
                if not is_valid_geometry(reference_geometry):
                    continue
                reference_area_km2 = get_spatial_metrics(reference_geometry)["area_km2"]
                if reference_area_km2 <= 0:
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

                for model_name, model in models.items():
                    candidate = build_best_model(
                        model_name=model_name,
                        model_function=model["function"],
                        params=model["params"],
                        df_train=df_subset_level_train,
                        test_lat=test_lat,
                        test_lon=test_lon,
                        y_true=y_true,
                        metric=metric,
                        experiment_id=experiment_id,
                        cell_id=cell_id,
                        level_key=level_key,
                        month=month,
                        test_month=test_month,
                        reference_area_km2=reference_area_km2,
                        buffer=model.get("buffer", 0.0),
                        alpha=alpha,
                        beta=beta,
                    )
                    if candidate is None:
                        continue
                    result_key = (model_name, level_key)
                    best_results[result_key] = replace_if_better(
                        best_results.get(result_key), candidate, metric=metric
                    )

    if not best_results:
        log.warning("Skipping cell %s: no valid models generated", cell_id)
        return
    experiments = list(best_results.values())

    for experiment in experiments:
        experiment.is_selected = True

    df_results = pd.DataFrame([experiment.to_record() for experiment in experiments])

    expected_columns = set(PaperO2Results.DEFAULT_SCHEMA)
    actual_columns = set(df_results.columns)

    missing = expected_columns - actual_columns
    unexpected = actual_columns - expected_columns
    if missing or unexpected:
        raise ValueError(
            f"Results schema mismatch: missing={missing}, unexpected={unexpected}"
        )

    results_db = PaperO2Results(output_path)
    results_db.ingest_dataframe(df_results, overwrite=False)
    log.info("Completed cell %s | Selected results: %d", cell_id, len(experiments))


def main():

    # Data directory
    dir_path = Path(__file__).parent
    data_path = dir_path.parent.parent / "data"
    data_path.mkdir(parents=True, exist_ok=True)

    # Initialise the results database
    results_db = PaperO2Results(data_path)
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
    kde_args = generate_parameter_grid(config["kde"])
    isolation_forest_args = generate_parameter_grid(config["isolation_forest"])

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
    if len(all_months) < 2:
        raise ValueError("At least two months are required.")

    # Retrieve cell identifiers without loading observations
    with ObservationRepository(database_path) as repo:
        all_cells = set(repo.get_cells(min_points=1))
        eligible_cells = set(
            repo.get_eligible_cells(
                start_date=all_months[0],
                end_date=all_months[-1],
                min_points=config["data"]["min_points"],
            )
        )

    outlier_cells = set(config["exclusions"]["cells"])
    eligible_cells = eligible_cells - outlier_cells

    processed_cells = set(
        results_db.execute_query(
            f"""
        SELECT DISTINCT unique_cell
        FROM {RESULTS_TABLE_NAME}
        WHERE experiment_id = {experiment_id}
            AND is_selected = 1
    """
        )["unique_cell"].to_list()
    )

    # Determine remaining cells
    remaining_cells = sorted(eligible_cells - processed_cells)

    allowed_cells = remaining_cells

    allowed_cells = allowed_cells[-20:]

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
                kde_args=kde_args,
                isolation_forest_args=isolation_forest_args,
                metric=config["experiment"]["metric"],
                min_points_required=config["data"]["min_points"],
                test_sample_fraction=config["evaluation"]["test_sample_fraction"],
                random_seed=config["experiment"]["random_seed"],
                bounding_box_margin=config["evaluation"]["bounding_box_margin"],
                minimum_margin=config["evaluation"]["minimum_margin"],
                alpha=config["evaluation"]["efficiency"]["alpha"],
                beta=config["evaluation"]["efficiency"]["beta"],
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
