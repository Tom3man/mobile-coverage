def get_efficiency_metrics(
    f1: float,
    recall: float,
    area_km2: float,
    reference_area_km2: float,
    effective_polygon_count: float,
    alpha: float = 0.8,
    beta: float = 0.25,
) -> dict[str, float]:

    if area_km2 <= 0 or reference_area_km2 <= 0 or effective_polygon_count < 1:
        raise ValueError("Invalid spatial metrics")

    area_ratio = area_km2 / reference_area_km2

    return {
        "area_ratio": area_ratio,
        "recall_efficiency": recall / area_km2,
        "f1_efficiency": f1 / area_km2,
        "spatial_coverage_efficiency": (
            f1 / ((1 + area_ratio) ** alpha * effective_polygon_count**beta)
        ),
    }
