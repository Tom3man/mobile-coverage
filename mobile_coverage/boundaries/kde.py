import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from sklearn.neighbors import KernelDensity

from mobile_coverage.boundaries.utils import (
    generate_spatial_grid,
    get_coordinates,
    polygonise_mask,
)


def generate_kde_geom(
    df: pd.DataFrame,
    bandwidth: float = 0.001,
    quantile: float = 0.05,
    kernel: str = "gaussian",
    resolution: int = 200,
    padding: float = 0.2,
) -> BaseGeometry:
    """
    Generate a coverage boundary using Kernel Density
    Estimation.

    Args:
        df: Observations containing longitude and latitude.
        bandwidth: Kernel bandwidth in coordinate units.
        quantile: Quantile of training log-density scores
            used as the inclusion threshold.
        kernel: Kernel used for density estimation.
        resolution: Spatial grid resolution.
        padding: Fractional padding around observation bounds.

    Returns:
        Reconstructed coverage geometry.
    """
    if bandwidth <= 0:
        raise ValueError("Bandwidth must be positive.")

    if not 0 <= quantile < 1:
        raise ValueError("Quantile must be between 0 and 1.")

    coordinates = get_coordinates(df)

    if len(coordinates) < 3:
        return Polygon()

    if np.unique(coordinates, axis=0).shape[0] < 3:
        return Polygon()

    model = KernelDensity(
        bandwidth=bandwidth,
        kernel=kernel,
    )

    model.fit(coordinates)

    # Determine the density threshold from training data.
    training_scores = model.score_samples(coordinates)

    threshold = np.quantile(
        training_scores,
        quantile,
    )

    # Evaluate the model across the spatial grid.
    grid, grid_shape, transform = generate_spatial_grid(
        coordinates,
        resolution=resolution,
        padding=padding,
    )

    grid_scores = model.score_samples(grid)

    mask = (grid_scores >= threshold).reshape(grid_shape)

    return polygonise_mask(
        mask,
        transform,
    )
