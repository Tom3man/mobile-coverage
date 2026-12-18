import pandas as pd
import shapely
from shapely.geometry import MultiPoint
from shapely.geometry.base import BaseGeometry


def generate_concave_hull_geom(
    df: pd.DataFrame,
    ratio: float = 0.5,
    allow_holes: bool = False,
) -> BaseGeometry:
    """
    Generate a concave hull from spatial observations.

    Args:
        df (pd.DataFrame): DataFrame with 'longitude' and 'latitude' columns.
        ratio (float): Concavity ratio between 0 and 1.
            Lower values produce more concave boundaries.
            A value of 1 produces a convex hull.
        allow_holes (bool): Whether internal holes are permitted.

    Returns:
        BaseGeometry | None:
            Shapely geometry object representing the convex hull,
            or None if unsuccessful.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("Ratio must be between 0 and 1.")

    points = MultiPoint(df[["longitude", "latitude"]].to_numpy())

    return shapely.concave_hull(
        points,
        ratio=ratio,
        allow_holes=allow_holes,
    )
