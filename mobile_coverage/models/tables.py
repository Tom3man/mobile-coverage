from sqlite_forge.database import SqliteDatabase


class ResultsDatabase(SqliteDatabase):
    DEFAULT_PATH = "results"

    PRIMARY_KEY = [
        "experiment_id",
        "unique_cell",
        "model",
        "signal_level",
        "evaluation_metric",
    ]

    DEFAULT_SCHEMA = {
        "experiment_id": "INTEGER",
        "unique_cell": "TEXT",
        "signal_level": "INTEGER",
        "model": "TEXT",
        "parameters": "TEXT",
        "evaluation_metric": "TEXT",
        "result": "REAL",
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
    }
