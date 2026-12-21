import math

from pyproj import Transformer
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform

PROJECTOR = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:27700",
    always_xy=True,
)


def get_spatial_metrics(
    geometry: BaseGeometry,
) -> dict[str, float]:

    projected = transform(
        PROJECTOR.transform,
        geometry,
    )

    polygons = (
        list(projected.geoms) if projected.geom_type == "MultiPolygon" else [projected]
    )

    area = projected.area
    perimeter = projected.length

    effective_polygon_count = (
        1 / sum((polygon.area / area) ** 2 for polygon in polygons) if area > 0 else 0.0
    )

    return {
        "area_km2": area / 1e6,
        "perimeter_km": perimeter / 1000,
        "effective_polygon_count": effective_polygon_count,
        "compactness": (4 * math.pi * area / perimeter**2 if perimeter > 0 else 0.0),
    }
