import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import shapely
from shapely.geometry.base import BaseGeometry


@dataclass
class ExperimentResult:
    experiment_id: int
    unique_cell: str
    signal_level: int
    model: str
    parameters: dict[str, Any]
    metrics: dict[str, float | int]

    train_start_date: datetime
    train_end_date: datetime
    validation_start_date: datetime
    validation_end_date: datetime

    training_points: int
    validation_points: int

    geometry: BaseGeometry | None

    geometry_crs: str = "EPSG:4326"
    is_selected: bool = False
    reference_area_km2: float | None = None
    runtime_seconds: float | None = None

    @property
    def no_geometries(self) -> int:
        if self.geometry is None or self.geometry.is_empty:
            return 0

        return int(shapely.get_num_geometries(self.geometry))

    def to_record(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "unique_cell": self.unique_cell,
            "signal_level": self.signal_level,
            "model": self.model,
            "parameters": json.dumps(
                self.parameters,
                sort_keys=True,
            ),
            "train_start_date": self.train_start_date.isoformat(),
            "train_end_date": self.train_end_date.isoformat(),
            "validation_start_date": self.validation_start_date.isoformat(),
            "validation_end_date": self.validation_end_date.isoformat(),
            "training_points": self.training_points,
            "validation_points": self.validation_points,
            "geometry": shapely.to_wkb(self.geometry),
            "geometry_crs": self.geometry_crs,
            "no_geometries": self.no_geometries,
            "is_selected": int(self.is_selected),
            "reference_area_km2": self.reference_area_km2,
            "runtime_seconds": self.runtime_seconds,
            **self.metrics,
        }
