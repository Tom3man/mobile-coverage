from typing import cast

import geopandas as gpd
import numpy as np
from shapely.geometry.base import BaseGeometry


def get_spatial_metrics(
    geometry: BaseGeometry,
    crs: str = "EPSG:4326",
    projected_crs: str = "EPSG:27700",
) -> dict[str, float | int]:
    """
    Calculate spatial characteristics of a coverage geometry.
    """
    if (
        geometry is None
        or geometry.is_empty
        or not geometry.is_valid
        or geometry.geom_type not in {"Polygon", "MultiPolygon"}
    ):
        raise ValueError("A valid polygonal geometry is required.")

    projected = cast(
        BaseGeometry,
        gpd.GeoSeries([geometry], crs=crs).to_crs(projected_crs).iloc[0],
    )

    area = projected.area
    perimeter = projected.length

    polygons = (
        list(projected.geoms) if projected.geom_type == "MultiPolygon" else [projected]
    )

    polygon_areas = np.array([polygon.area for polygon in polygons])

    proportions = polygon_areas / area

    effective_polygons = 1 / np.sum(proportions**2)

    compactness = 4 * np.pi * area / perimeter**2 if perimeter > 0 else 0.0

    return {
        "area_km2": float(area / 1e6),
        "perimeter_km": float(perimeter / 1000),
        "no_geometries": len(polygons),
        "effective_polygons": float(effective_polygons),
        "compactness": float(compactness),
        "largest_polygon_ratio": float(proportions.max()),
    }
