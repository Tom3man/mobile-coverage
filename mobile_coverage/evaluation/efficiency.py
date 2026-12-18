def spatial_coverage_efficiency(
    f1: float,
    area_km2: float,
    reference_area_km2: float,
    no_geometries: int,
    alpha: float = 1.0,
    beta: float = 0.25,
) -> float:
    """
    Calculate a penalised spatial coverage efficiency score.
    """
    if reference_area_km2 <= 0:
        raise ValueError("Reference area must be positive.")

    if alpha < 0 or beta < 0:
        raise ValueError("Penalty weights must be non-negative.")

    if not 0 <= f1 <= 1:
        raise ValueError("F1 must be between 0 and 1.")

    if area_km2 <= 0 or no_geometries < 1:
        return 0.0

    relative_area = area_km2 / reference_area_km2

    area_penalty = (1 + relative_area) ** alpha
    fragmentation_penalty = no_geometries**beta

    return f1 / (area_penalty * fragmentation_penalty)
