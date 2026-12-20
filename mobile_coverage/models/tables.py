from sqlite_forge.database import SqliteDatabase


class ResultsDatabase(SqliteDatabase):
    DEFAULT_PATH = "results"

    PRIMARY_KEY = [
        "experiment_id",
        "unique_cell",
        "model",
        "signal_level",
    ]

    DEFAULT_SCHEMA = {
        "experiment_id": "INTEGER",
        "unique_cell": "TEXT",
        "signal_level": "INTEGER",
        "model": "TEXT",
        "parameters": "TEXT",
        "train_start_date": "TEXT",
        "train_end_date": "TEXT",
        "validation_start_date": "TEXT",
        "validation_end_date": "TEXT",
        "training_points": "INTEGER",
        "validation_points": "INTEGER",
        "geometry": "BLOB",
        "geometry_crs": "TEXT",
        "no_geometries": "INTEGER",
        "is_selected": "INTEGER",
        # Classification
        "accuracy": "REAL",
        "precision": "REAL",
        "recall": "REAL",
        "f1": "REAL",
        "true_positives": "INTEGER",
        "false_positives": "INTEGER",
        "true_negatives": "INTEGER",
        "false_negatives": "INTEGER",
        # Spatial
        "area_km2": "REAL",
        "perimeter_km": "REAL",
        "effective_polygon_count": "REAL",
        "compactness": "REAL",
        # Efficiency
        "reference_area_km2": "REAL",
        "area_ratio": "REAL",
        "recall_efficiency": "REAL",
        "f1_efficiency": "REAL",
        "spatial_coverage_efficiency": "REAL",
        "runtime_seconds": "REAL",
    }
