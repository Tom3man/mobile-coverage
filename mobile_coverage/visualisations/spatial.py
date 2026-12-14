from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache

import contextily as ctx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import transform
from xyzservices import TileProvider

Bounds = tuple[float, float, float, float]

WEB_MERCATOR = "EPSG:3857"


@dataclass(frozen=True)
class GeometryStyle:
    facecolor: str = "#d73027"
    edgecolor: str = "#7f0000"
    alpha: float = 0.35
    linewidth: float = 0.8
    zorder: int = 3
    label: str = "Predicted coverage"


@dataclass(frozen=True)
class PointStyle:
    color: str = "#2b83ba"
    size: float = 6
    alpha: float = 0.6
    zorder: int = 6
    label: str = "Observations"


@dataclass(frozen=True)
class GridConfig:
    cols: int = 4
    subplot_size: float = 4
    margin_ratio: float = 0.12
    title_fontsize: int = 11
    show_legend: bool = True
    show_basemap: bool = True
    basemap_zoom: int | str = "auto"
    hide_axes: bool = True


def coerce_geometry(
    obj: BaseGeometry | str | dict | None,
) -> BaseGeometry | None:
    """Convert Shapely, WKT or GeoJSON to a geometry."""

    if obj is None:
        return None

    if isinstance(obj, BaseGeometry):
        return obj

    if isinstance(obj, str):
        try:
            return wkt.loads(obj)
        except Exception:
            try:
                return shape(json.loads(obj))
            except Exception:
                return None

    if isinstance(obj, dict):
        try:
            return shape(obj)
        except Exception:
            return None

    return None


@lru_cache(maxsize=16)
def get_transformer(
    source_crs: str,
    target_crs: str,
) -> Transformer:
    """Return a cached coordinate transformer."""

    return Transformer.from_crs(
        source_crs,
        target_crs,
        always_xy=True,
    )


def project_geometry(
    geometry: BaseGeometry,
    source_crs: str = "EPSG:4326",
    target_crs: str = WEB_MERCATOR,
) -> BaseGeometry:
    """Reproject a Shapely geometry."""

    if source_crs == target_crs:
        return geometry

    transformer = get_transformer(
        source_crs,
        target_crs,
    )

    return transform(transformer.transform, geometry)


def iter_polygons(
    geometry: BaseGeometry | None,
) -> Iterator[Polygon]:
    """Recursively yield polygons from a geometry."""

    if geometry is None or geometry.is_empty:
        return

    if isinstance(geometry, Polygon):
        if geometry.area > 0:
            yield geometry

    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from iter_polygons(child)


def get_extent(
    geometries: Iterable[BaseGeometry | None],
    margin_ratio: float = 0.12,
    minimum_margin: float = 200,
) -> Bounds:
    """Calculate a common extent without performing a union."""

    bounds = np.asarray(
        [geom.bounds for geom in geometries if geom is not None and not geom.is_empty]
    )

    if bounds.size == 0:
        raise ValueError("No valid geometries supplied")

    bounds = bounds[np.isfinite(bounds).all(axis=1)]

    if len(bounds) == 0:
        raise ValueError("No finite geometry bounds")

    west = bounds[:, 0].min()
    south = bounds[:, 1].min()
    east = bounds[:, 2].max()
    north = bounds[:, 3].max()

    margin = (
        max(
            east - west,
            north - south,
        )
        * margin_ratio
    )

    if margin <= 0:
        margin = minimum_margin

    return (
        float(west - margin),
        float(south - margin),
        float(east + margin),
        float(north + margin),
    )


def get_basemap(
    bounds: Bounds,
    provider: TileProvider | None = None,
    zoom: int | str = "auto",
) -> tuple[np.ndarray, Bounds] | None:
    """Retrieve a basemap for Web Mercator bounds."""

    if provider is None:
        provider = ctx.providers.CartoDB.Positron

    try:
        return ctx.bounds2img(
            *bounds,
            zoom=zoom,
            source=provider,
            ll=False,
            use_cache=True,
            n_connections=1,
        )

    except Exception as exc:
        warnings.warn(
            f"Basemap retrieval failed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

        return None


def plot_basemap(
    ax: Axes,
    basemap: tuple[np.ndarray, Bounds] | None,
) -> None:
    """Draw a previously retrieved basemap."""

    if basemap is None:
        return

    image, extent = basemap

    ax.imshow(
        image,
        extent=extent,
        interpolation="bilinear",
        zorder=0,
    )


def polygon_to_path(poly: Polygon) -> Path:
    """Convert a polygon and its interior rings to a Path."""

    poly = orient(poly, sign=1.0)

    vertices = []
    codes = []

    for ring in [poly.exterior, *poly.interiors]:
        coords = np.asarray(ring.coords)[:, :2]

        if len(coords) < 4:
            continue

        ring_codes = (
            [Path.MOVETO] + [Path.LINETO] * (len(coords) - 2) + [Path.CLOSEPOLY]
        )

        vertices.extend(coords)
        codes.extend(ring_codes)

    return Path(vertices, codes)


def plot_geometry(
    ax: Axes,
    geometry: BaseGeometry | None,
    style: GeometryStyle | None = None,
) -> Axes:
    """Plot polygonal geometry on an existing axis.

    The geometry must already use the axis coordinate system.
    """

    style = style or GeometryStyle()

    for poly in iter_polygons(geometry):
        path = polygon_to_path(poly)

        patch = PathPatch(
            path,
            facecolor=style.facecolor,
            edgecolor="none",
            alpha=style.alpha,
            zorder=style.zorder,
        )

        ax.add_patch(patch)

        # Opaque exterior and interior boundaries
        for ring in [poly.exterior, *poly.interiors]:
            x, y = ring.xy

            ax.plot(
                x,
                y,
                color=style.edgecolor,
                linewidth=style.linewidth,
                zorder=style.zorder + 1,
            )

    return ax


def prepare_points(
    points: pd.DataFrame,
    longitude_col: str = "longitude",
    latitude_col: str = "latitude",
    source_crs: str = "EPSG:4326",
    bounds: Bounds | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project observations and optionally filter by extent."""

    transformer = get_transformer(
        source_crs,
        WEB_MERCATOR,
    )

    x, y = transformer.transform(
        points[longitude_col].to_numpy(dtype=float),
        points[latitude_col].to_numpy(dtype=float),
    )

    mask = np.isfinite(x) & np.isfinite(y)

    if bounds is not None:
        west, south, east, north = bounds

        mask &= (x >= west) & (x <= east) & (y >= south) & (y <= north)

    return x[mask], y[mask]


def plot_points(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    style: PointStyle | None = None,
) -> Axes:
    """Plot projected observations."""

    style = style or PointStyle()

    ax.scatter(
        x,
        y,
        s=style.size,
        c=style.color,
        alpha=style.alpha,
        linewidths=0,
        zorder=style.zorder,
    )

    return ax
