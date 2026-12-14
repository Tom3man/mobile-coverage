from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import contextily as ctx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from xyzservices import TileProvider

from .spatial import (
    Bounds,
    GeometryStyle,
    GridConfig,
    PointStyle,
    coerce_geometry,
    get_basemap,
    get_extent,
    iter_polygons,
    plot_basemap,
    plot_geometry,
    plot_points,
    prepare_points,
    project_geometry,
)

WEB_MERCATOR = "EPSG:3857"


def plot_geometry_grid(
    results: pd.DataFrame,
    geometry_col: str = "geometry",
    points: pd.DataFrame | None = None,
    title_cols: list[str] | None = None,
    title_formatter: Callable[[pd.Series], str] | None = None,
    longitude_col: str = "longitude",
    latitude_col: str = "latitude",
    source_crs: str = "EPSG:4326",
    points_crs: str = "EPSG:4326",
    bounds: Bounds | None = None,
    provider: TileProvider | None = None,
    config: GridConfig | None = None,
    geometry_style: GeometryStyle | None = None,
    point_style: PointStyle | None = None,
    figure_title: str | None = None,
    cols: int | None = None,
) -> tuple[Figure, np.ndarray]:
    """Plot multiple geometries using a shared geographic extent.

    Parameters
    ----------
    results
        DataFrame containing one geometry per subplot.
    geometry_col
        Column containing Shapely, WKT or GeoJSON geometries.
    points
        Optional observations shared across all subplots.
    title_cols
        Columns used to construct subplot titles.
    title_formatter
        Optional callable overriding the default title formatting.
    source_crs
        Coordinate reference system of the input geometries.
    points_crs
        Coordinate reference system of the observations.
    bounds
        Optional explicit extent in EPSG:3857, ordered as
        west, south, east, north.
    provider
        Contextily-compatible basemap provider.
    config
        Grid layout and display configuration.
    geometry_style
        Styling applied to all polygons.
    point_style
        Styling applied to observations.
    figure_title
        Optional title for the complete figure.
    cols
        Optional override for the number of grid columns.

    Returns
    -------
    Figure, ndarray
        Matplotlib figure and two-dimensional array of axes.
    """

    config = config or GridConfig()
    geometry_style = geometry_style or GeometryStyle()
    point_style = point_style or PointStyle()

    if provider is None:
        provider = ctx.providers.CartoDB.Positron

    results = results.reset_index(drop=True)

    if results.empty:
        raise ValueError("Results DataFrame is empty")

    if geometry_col not in results.columns:
        raise KeyError(f"Geometry column '{geometry_col}' not found")

    n = len(results)
    ncols = cols if cols is not None else config.cols

    if ncols < 1:
        raise ValueError("Number of columns must be positive")

    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)

    # Prepare geometries
    geometries = []
    for idx, obj in enumerate(results[geometry_col]):
        geom = coerce_geometry(obj)

        if geom is not None and not geom.is_empty:
            try:
                geom = project_geometry(
                    geom,
                    source_crs=source_crs,
                )

            except Exception as exc:
                warnings.warn(
                    f"Projection failed for row {idx}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

                geom = None

        geometries.append(geom)

    # Shared extent
    if bounds is None:
        bounds = get_extent(
            (poly for geom in geometries for poly in iter_polygons(geom)),
            margin_ratio=config.margin_ratio,
        )

    west, south, east, north = bounds

    if not (np.isfinite(bounds).all() and west < east and south < north):
        raise ValueError("Invalid spatial bounds")

    # Shared basemap
    basemap = None
    if config.show_basemap:
        basemap = get_basemap(
            bounds=bounds,
            provider=provider,
            zoom=config.basemap_zoom,
        )

    # Shared observations
    point_coords = None

    if points is not None:
        point_coords = prepare_points(
            points=points,
            longitude_col=longitude_col,
            latitude_col=latitude_col,
            source_crs=points_crs,
            bounds=bounds,
        )

    # Create figure
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(
            ncols * config.subplot_size,
            nrows * config.subplot_size,
        ),
        squeeze=False,
        sharex=True,
        sharey=True,
    )

    # Render subplots
    for idx, row in results.iterrows():
        ax = axes.flat[idx]
        geom = geometries[idx]

        plot_basemap(ax, basemap)

        if any(iter_polygons(geom)):
            plot_geometry(
                ax=ax,
                geometry=geom,
                style=geometry_style,
            )

        else:
            ax.text(
                0.5,
                0.5,
                "No valid geometry",
                ha="center",
                va="center",
                transform=ax.transAxes,
                zorder=10,
            )

        if point_coords is not None:
            plot_points(
                ax,
                *point_coords,
                style=point_style,
            )

        # Consistent spatial extent
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_aspect("equal", adjustable="box")

        # Subplot title
        if title_formatter is not None:
            title = title_formatter(row)

        elif title_cols:
            title = ", ".join(
                f"{col}={row[col]}" for col in title_cols if col in row.index
            )

        else:
            title = f"Geometry {idx + 1}"

        ax.set_title(
            title,
            fontsize=config.title_fontsize,
            pad=8,
        )

        if config.hide_axes:
            ax.set_axis_off()

    # Hide unused axes
    for idx in range(n, nrows * ncols):
        axes.flat[idx].set_visible(False)

    # Shared legend
    if config.show_legend:
        handles: list[Patch | Line2D] = [
            Patch(
                facecolor=geometry_style.facecolor,
                edgecolor=geometry_style.edgecolor,
                alpha=geometry_style.alpha,
                label=geometry_style.label,
            )
        ]

        if points is not None:
            handles += [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markerfacecolor=point_style.color,
                    markeredgecolor="none",
                    markersize=6,
                    label=point_style.label,
                )
            ]

        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.025),
            ncol=len(handles),
            frameon=False,
        )

    # Attribution
    if basemap is not None:
        fig.text(
            0.99,
            0.005,
            provider.get("attribution", ""),
            ha="right",
            va="bottom",
            fontsize=8,
            color="#666666",
        )

    # Final layout
    if figure_title:
        fig.suptitle(figure_title, fontsize=16)

    fig.tight_layout(
        rect=(
            0,
            0.065 if config.show_legend else 0.025,
            1,
            0.95 if figure_title else 1,
        ),
    )

    return fig, axes
