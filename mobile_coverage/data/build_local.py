import logging
from pathlib import Path

import duckdb

log = logging.getLogger(__name__)


def initialise_database(
    database_path: str | Path,
    parquet_path: str | Path,
) -> None:
    """
    Initialise the observations database from a local Parquet file.

    If the observations table already exists, reuse the existing
    database without rebuilding it.
    """

    database_path = Path(database_path).resolve()
    parquet_path = Path(parquet_path).resolve()

    database_path.parent.mkdir(parents=True, exist_ok=True)

    temp_directory = database_path.parent / ".duckdb_tmp"
    temp_directory.mkdir(parents=True, exist_ok=True)

    log.info("Initialising database: %s", database_path)

    with duckdb.connect(str(database_path)) as con:
        # Resource configuration
        con.execute("SET memory_limit = '1GB'")
        con.execute("SET threads = 1")
        con.execute("SET preserve_insertion_order = false")
        con.execute("SET enable_progress_bar = true")
        con.execute("SET progress_bar_time = 1000")
        con.execute(
            "SET temp_directory = ?",
            [str(temp_directory)],
        )

        # Check whether the database is already populated.
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}

        if "observations" in tables:
            log.info("Observations table already exists")
            return

        # Validate source file.
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        log.info("Reading local Parquet: %s", parquet_path)
        log.info(
            "Source file size: %.2f GB",
            parquet_path.stat().st_size / 1024**3,
        )

        log.info("Creating observations table...")

        con.execute(
            """
            CREATE TABLE observations AS
            SELECT
                CAST(timestamp AS TIMESTAMP) AS timestamp,
                unique_cell,
                longitude,
                latitude,
                signal_level,
                signal_level_category
            FROM read_parquet(?)
            WHERE unique_cell IS NOT NULL
                AND longitude IS NOT NULL
                AND latitude IS NOT NULL
            ORDER BY
                unique_cell,
                timestamp
            """,
            [str(parquet_path)],
        )

        log.info("Database created successfully")

        summary = con.execute(
            """
            SELECT
                COUNT(*) AS observations,
                COUNT(DISTINCT unique_cell) AS cells,
                MIN(timestamp) AS start_date,
                MAX(timestamp) AS end_date
            FROM observations
            """
        ).df()

        log.info("\n%s", summary.to_string(index=False))
