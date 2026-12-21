import numpy as np
import pandas as pd
import shapely
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import Polygon, shape
from shapely.geometry.base import BaseGeometry


def get_coordinates(df: pd.DataFrame) -> np.ndarray:
    """
    Extract finite spatial coordinates from observations.
    """

    coordinates = df[["longitude", "latitude"]].to_numpy(dtype=float)

    return coordinates[np.isfinite(coordinates).all(axis=1)]


def generate_spatial_grid(
    coordinates: np.ndarray,
    resolution: int = 200,
    padding: float = 0.2,
) -> tuple[np.ndarray, tuple[int, int], object]:
    """
    Generate a regular spatial grid using observation bounds.

    Args:
        coordinates: Array of spatial coordinates.
        resolution: Number of grid cells along the longest axis.
        padding: Fractional padding applied to observation bounds.

    Returns:
        Grid coordinates, raster shape and affine transform.
    """
    if resolution < 2:
        raise ValueError("Resolution must be at least 2.")

    if padding < 0:
        raise ValueError("Padding must be non-negative.")

    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)

    extent = maximum - minimum
    longest_extent = extent.max()

    if longest_extent <= 0:
        raise ValueError("Coordinates have no spatial extent.")

    margin = longest_extent * padding

    minimum = minimum - margin
    maximum = maximum + margin

    extent = maximum - minimum
    pixel_size = extent.max() / resolution

    width = max(1, int(np.ceil(extent[0] / pixel_size)))
    height = max(1, int(np.ceil(extent[1] / pixel_size)))

    x = minimum[0] + (np.arange(width) + 0.5) * pixel_size

    y = maximum[1] - (np.arange(height) + 0.5) * pixel_size

    xx, yy = np.meshgrid(x, y)

    grid = np.column_stack(
        [
            xx.ravel(),
            yy.ravel(),
        ]
    )

    transform = from_origin(
        minimum[0],
        maximum[1],
        pixel_size,
        pixel_size,
    )

    return grid, (height, width), transform


def polygonise_mask(
    mask: np.ndarray,
    transform,
) -> BaseGeometry:
    """
    Convert a binary spatial mask into polygonal geometry.
    """
    mask = mask.astype(np.uint8)

    if not mask.any():
        return Polygon()

    polygons = [
        shape(geometry)
        for geometry, value in shapes(
            mask,
            mask=mask.astype(bool),
            transform=transform,
            connectivity=4,
        )
        if value == 1
    ]

    if not polygons:
        return Polygon()

    return shapely.union_all(polygons)
