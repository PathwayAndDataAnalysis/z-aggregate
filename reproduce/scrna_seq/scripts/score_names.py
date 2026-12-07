"""Score identifiers shared by the single-cell scripts and checkout CLI."""

SCORE_IDENTIFIERS = {
    ("z-aggregate", "SCENIC", "EXISTING"): "SCENIC_modif-1",
    ("z-aggregate", "SCENIC-ALL-MODULES", "EXISTING"): "SCENIC_modif-2",
}


def method_identifier(method: str, prior: str, weight: str) -> str:
    """Name the specified configuration without changing its scoring semantics."""
    return SCORE_IDENTIFIERS.get(
        (method, prior, weight),
        f"{method}_{prior}_{weight}",
    )
