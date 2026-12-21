import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from sklearn.ensemble import IsolationForest

from mobile_coverage.boundaries.utils import (
    generate_spatial_grid,
    get_coordinates,
    polygonise_mask,
)


def generate_isolation_forest_geom(
    df: pd.DataFrame,
    contamination: float = 0.05,
    n_estimators: int = 100,
    max_samples: int | float | str = "auto",
    random_state: int = 42,
    resolution: int = 200,
    padding: float = 0.2,
) -> BaseGeometry:
    """
    Generate a coverage boundary using Isolation Forest.

    Args:
        df: Observations containing longitude and latitude.
        contamination: Expected proportion of anomalous
            training observations.
        n_estimators: Number of isolation trees.
        max_samples: Number or fraction of observations
            sampled when constructing each tree.
        random_state: Random seed for reproducibility.
        resolution: Spatial grid resolution.
        padding: Fractional padding around observation bounds.

    Returns:
        Reconstructed coverage geometry.
    """
    coordinates = get_coordinates(df)

    if len(coordinates) < 3:
        return Polygon()

    if np.unique(coordinates, axis=0).shape[0] < 3:
        return Polygon()

    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=1,
    )

    model.fit(coordinates)

    grid, grid_shape, transform = generate_spatial_grid(
        coordinates,
        resolution=resolution,
        padding=padding,
    )

    # Positive decision scores indicate inliers.
    grid_scores = model.decision_function(grid)

    mask = (grid_scores >= 0).reshape(grid_shape)

    return polygonise_mask(
        mask,
        transform,
    )
