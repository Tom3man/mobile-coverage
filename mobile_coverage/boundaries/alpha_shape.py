import numpy as np
import pandas as pd
import shapely
from scipy.spatial import Delaunay, QhullError
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry


def generate_alpha_shape_geom(
    df: pd.DataFrame,
    max_circumradius: float,
) -> BaseGeometry:
    """
    Generate an alpha shape from spatial observations using
    Delaunay triangulation and circumradius filtering.

    Args:
        df (pd.DataFrame): DataFrame with 'longitude' and 'latitude' columns.
        max_circumradius (float):
            Maximum permitted circumradius of retained triangles, in coordinate units.

    Returns:
        Reconstructed Polygon or MultiPolygon, or an empty
        Polygon if no valid triangles are retained.
    """
    if not np.isfinite(max_circumradius) or max_circumradius <= 0:
        raise ValueError("max_circumradius must be finite and positive.")

    points = df[["longitude", "latitude"]].to_numpy(dtype=float)

    # Remove invalid and duplicate coordinates.
    points = points[np.isfinite(points).all(axis=1)]
    points = np.unique(points, axis=0)

    if len(points) < 3:
        return Polygon()

    # Construct Delaunay triangulation.
    try:
        triangulation = Delaunay(points)
    except QhullError:
        return Polygon()

    triangles = points[triangulation.simplices]

    # Calculate triangle side lengths.
    a = np.linalg.norm(
        triangles[:, 0] - triangles[:, 1],
        axis=1,
    )

    b = np.linalg.norm(
        triangles[:, 1] - triangles[:, 2],
        axis=1,
    )

    c = np.linalg.norm(
        triangles[:, 2] - triangles[:, 0],
        axis=1,
    )

    # Calculate triangle areas using the cross product.
    u = triangles[:, 1] - triangles[:, 0]
    v = triangles[:, 2] - triangles[:, 0]

    areas = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])

    # Calculate circumradii, excluding degenerate triangles.
    circumradii = np.full(len(triangles), np.inf)

    np.divide(
        a * b * c,
        4.0 * areas,
        out=circumradii,
        where=areas > 0,
    )

    # Retain triangles satisfying the alpha shape criterion.
    retained = triangles[circumradii <= max_circumradius]

    if len(retained) == 0:
        return Polygon()

    # Combine retained triangles into coverage geometry.
    polygons = shapely.polygons(retained)

    return shapely.union_all(polygons)
