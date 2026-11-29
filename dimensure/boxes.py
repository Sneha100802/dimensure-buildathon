"""Fit declared products into standard boxes and estimate courier savings."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isclose, isfinite, prod
from pathlib import Path

import pandas as pd
import yaml

from .config import RateCard
from .engine import DECLARED_DIMENSIONS, expected_weight_and_cost


Dimensions = tuple[float, float, float]


@dataclass(frozen=True)
class BoxCatalogue:
    """Illustrative box dimensions and the default clearance on each side."""

    sizes: tuple[Dimensions, ...]
    padding_cm_per_side: float


@dataclass(frozen=True)
class BoxRecommendation:
    """Estimated charges and savings for replacing a SKU's oversized parcels."""

    dimensions: Dimensions
    expected_charge_rs: float
    saving_per_parcel_rs: float
    monthly_saving_rs: float | None


def load_box_catalogue(path: str | Path) -> BoxCatalogue:
    """Load and validate the illustrative dimensions and default padding."""
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError("Invalid box catalogue YAML.") from error
    sizes = document.get("boxes_cm") if isinstance(document, dict) else None
    padding = document.get("padding_cm_per_side") if isinstance(document, dict) else None
    if type(padding) not in (int, float) or not isfinite(padding) or padding < 0:
        raise ValueError("The default box padding must be finite and non-negative.")
    if not isinstance(sizes, list) or not sizes:
        raise ValueError("The box catalogue must contain a non-empty boxes_cm list.")
    boxes: list[Dimensions] = []
    for size in sizes:
        if not isinstance(size, list) or len(size) != 3 or not all(
            type(edge) in (int, float) and isfinite(edge) and edge > 0 for edge in size
        ):
            raise ValueError("Each example box needs three positive dimensions in cm.")
        boxes.append((float(size[0]), float(size[1]), float(size[2])))
    return BoxCatalogue(tuple(boxes), float(padding))


def smallest_fitting_box(
    product: Dimensions, boxes: Iterable[Dimensions], padding_cm: float,
) -> Dimensions | None:
    """Find the lowest-volume box after adding padding on both sides of each axis."""
    if not isfinite(padding_cm) or padding_cm < 0:
        raise ValueError("Box padding must be finite and non-negative.")
    if not all(isfinite(edge) and edge > 0 for edge in product):
        return None
    # Comparing sorted edges accepts any axis-aligned rotation.
    required = [edge + 2 * padding_cm for edge in sorted(product)]
    fits = (
        box for box in boxes if all(
            edge >= need or isclose(edge, need, rel_tol=1e-12)
            for edge, need in zip(sorted(box), required, strict=True)
        )
    )
    return min(fits, key=lambda box: (prod(box), sorted(box)), default=None)


def recommend_boxes(
    results: pd.DataFrame, catalogue: BoxCatalogue, padding_cm: float,
    rates: RateCard, period_days: int | None,
) -> dict[str, BoxRecommendation | None]:
    """Compare recorded charges on oversized rows with the fitted box under the current rate."""
    oversized = results.loc[results["category"].eq("OVERSIZED_BOX")]
    recommendations: dict[str, BoxRecommendation | None] = {}
    for sku, shipments in oversized.groupby("sku", sort=False):
        length, width, height = (float(shipments[axis].iat[0]) for axis in DECLARED_DIMENSIONS)
        box = smallest_fitting_box((length, width, height), catalogue.sizes, padding_cm)
        if box is None:
            recommendations[sku] = None
            continue
        _, expected = expected_weight_and_cost(*box, float(shipments["weight_kg"].iat[0]), rates)
        expected = round(expected, 2)
        net = float(shipments["charged_amount"].round(2).sum()) - expected * len(shipments)
        recommendations[sku] = BoxRecommendation(
            box, expected, round(net / len(shipments), 2),
            round(net * 30 / period_days, 2) if period_days else None,
        )
    return recommendations
