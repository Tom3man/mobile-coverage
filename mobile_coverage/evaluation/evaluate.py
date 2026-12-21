from shapely.geometry.base import BaseGeometry

from mobile_coverage.evaluation.classification import (
    get_classification_metrics,
)
from mobile_coverage.evaluation.efficiency import (
    get_efficiency_metrics,
)
from mobile_coverage.evaluation.spatial import (
    get_spatial_metrics,
)


def evaluate_geometry(
    geometry: BaseGeometry,
    y_true,
    y_pred,
    reference_area_km2: float | None = None,
    alpha: float = 0.8,
    beta: float = 0.25,
) -> dict[str, float | int]:

    metrics = {
        **get_classification_metrics(y_true, y_pred),
        **get_spatial_metrics(geometry),
    }

    if reference_area_km2 is not None:
        metrics.update(
            get_efficiency_metrics(
                f1=metrics["f1"],
                recall=metrics["recall"],
                area_km2=metrics["area_km2"],
                reference_area_km2=reference_area_km2,
                effective_polygon_count=metrics["effective_polygon_count"],
                alpha=alpha,
                beta=beta,
            )
        )

    return metrics
