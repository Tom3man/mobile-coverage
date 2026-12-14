import logging
from pathlib import Path

import duckdb
import requests

log = logging.getLogger(__name__)


def get_parquet_urls(
    dataset_id: str,
    split: str = "train",
) -> list[str]:
    """
    Retrieve Parquet file URLs for a Hugging Face dataset.
    """

    response = requests.get(
        "https://datasets-server.huggingface.co/parquet",
        params={"dataset": dataset_id},
        timeout=60,
    )

    response.raise_for_status()

    urls = [
        file["url"]
        for file in response.json()["parquet_files"]
        if file["split"] == split
    ]

    if not urls:
        raise ValueError(f"No Parquet files found for {dataset_id}, split={split}")

    return urls


def initialise_database(
    database_path: str | Path,
    dataset_id: str,
    split: str = "train",
) -> None:
    """
    Initialise the observations database from Hugging Face.
    """

    database_path = Path(database_path)
    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    database_path = Path(database_path).resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("Initialising database: %s", database_path)

    temp_directory = database_path.parent / ".duckdb_tmp"

    with duckdb.connect(str(database_path)) as con:
        con.execute("SET memory_limit = '2GB'")
        con.execute("SET threads = 2")
        con.execute("SET preserve_insertion_order = false")
        con.execute(
            "SET temp_directory = ?",
            [str(temp_directory)],
        )

        con.execute("SET memory_limit = '1GB'")
        con.execute("SET threads = 1")
        con.execute("SET preserve_insertion_order = false")
        con.execute("SET enable_progress_bar = true")
        con.execute("SET progress_bar_time = 1000")

        result = con.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_catalog = current_database()
                    AND table_schema = 'main'
                    AND table_name = 'observations'
            )
            """
        ).fetchone()

        exists = result is not None and bool(result[0])

        if exists:
            log.info("Observations table already exists")
            return

        con.execute("INSTALL httpfs")
        con.execute("LOAD httpfs")

        # Discover the actual Parquet files.
        parquet_urls = get_parquet_urls(
            dataset_id=dataset_id,
            split=split,
        )

        log.info(
            "Found %d Parquet files for %s",
            len(parquet_urls),
            dataset_id,
        )

        for url in parquet_urls:
            log.debug("Parquet source: %s", url)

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
                CASE
                    WHEN signal_level IS NULL THEN NULL
                    WHEN signal_level >= -80 THEN '5. Very Strong'
                    WHEN signal_level >= -90 THEN '4. Strong'
                    WHEN signal_level >= -100 THEN '3. Moderate'
                    WHEN signal_level >= -110 THEN '2. Weak'
                    ELSE '1. Very Weak'
                END AS signal_level_category
            FROM read_parquet(?)
            WHERE unique_cell IS NOT NULL
                AND longitude IS NOT NULL
                AND latitude IS NOT NULL
            ORDER BY
                unique_cell,
                timestamp
            """,
            [parquet_urls],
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
