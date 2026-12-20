import logging
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
from dateutil.relativedelta import relativedelta

log = logging.getLogger(__name__)


class ObservationRepository:
    def __init__(
        self,
        database_path: str | Path,
        memory_limit: str = "512MB",
        threads: int = 1,
    ):
        self.database_path = Path(database_path).resolve()

        if not self.database_path.is_file():
            raise FileNotFoundError(f"Database not found: {self.database_path}")

        log.info(
            "Opening database: %s",
            self.database_path,
        )

        self.con = duckdb.connect(
            str(self.database_path),
            read_only=True,
            config={
                "memory_limit": memory_limit,
                "threads": threads,
            },
        )

        try:
            tables = self.con.execute("SHOW TABLES").fetchall()

            if ("observations",) not in tables:
                raise RuntimeError(
                    f"Observations table missing from "
                    f"{self.database_path}. "
                    f"Available tables: {tables}"
                )

        except Exception:
            self.con.close()
            raise

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def get_eligible_cells(
        self,
        start_date: datetime,
        end_date: datetime,
        min_points: int = 30,
    ) -> list[str]:
        """
        Retrieve cells with sufficient observations in at least
        one training month.

        The end date is exclusive.
        """
        return [
            row[0]
            for row in self.con.execute(
                """
                SELECT DISTINCT unique_cell
                FROM observations
                WHERE "timestamp" >= $start_date
                    AND "timestamp" < $end_date
                GROUP BY
                    unique_cell,
                    DATE_TRUNC('month', "timestamp")
                HAVING COUNT(*) >= $min_points
                ORDER BY unique_cell
                """,
                {
                    "start_date": start_date,
                    "end_date": end_date,
                    "min_points": min_points,
                },
            ).fetchall()
        ]

    def get_cells(
        self,
        min_points: int = 30,
    ) -> list[str]:
        """
        Retrieve cells with sufficient observations.
        """

        return [
            row[0]
            for row in self.con.execute(
                """
                SELECT unique_cell
                FROM observations
                GROUP BY unique_cell
                HAVING COUNT(*) >= ?
                ORDER BY unique_cell
                """,
                [min_points],
            ).fetchall()
        ]

    def get_training_data(
        self,
        cell_id: str,
        month: datetime,
    ) -> pd.DataFrame:
        """
        Retrieve monthly observations for a target cell.
        """

        next_month = month + relativedelta(months=1)

        return self.con.execute(
            """
            SELECT *
            FROM observations
            WHERE unique_cell = ?
                AND timestamp >= ?
                AND timestamp < ?
            """,
            [cell_id, month, next_month],
        ).df()

    def get_test_data(
        self,
        month: datetime,
        bounds: tuple[float, float, float, float],
    ) -> pd.DataFrame:
        """Retrieve monthly observations within a bounding box."""

        next_month = month + relativedelta(months=1)

        min_lon, min_lat, max_lon, max_lat = bounds

        return self.con.execute(
            """
            SELECT *
            FROM observations
            WHERE timestamp >= ?
                AND timestamp < ?
                AND longitude BETWEEN ? AND ?
                AND latitude BETWEEN ? AND ?
            """,
            [
                month,
                next_month,
                min_lon,
                max_lon,
                min_lat,
                max_lat,
            ],
        ).df()
