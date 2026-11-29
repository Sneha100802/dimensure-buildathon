"""Test standard-box fit and the savings estimates built from audit results."""

from pathlib import Path

import pandas as pd
import pytest

from dimensure.boxes import BoxCatalogue, BoxRecommendation, load_box_catalogue, recommend_boxes, smallest_fitting_box
from dimensure.config import RateCard


def test_shipped_box_catalogue() -> None:
    catalogue = load_box_catalogue(Path(__file__).resolve().parents[1] / "config" / "boxes.yaml")
    assert len(catalogue.sizes) == 10
    assert catalogue.padding_cm_per_side == 2


def test_chooses_smallest_volume_that_fits() -> None:
    boxes = [(20, 20, 20), (11, 9, 4), (12, 10, 6), (10, 10, 5)]
    assert smallest_fitting_box((10, 9, 5), boxes, 0) == (10, 10, 5)


def test_box_fits_with_rotation() -> None:
    assert smallest_fitting_box((5, 10, 7), [(10, 7, 5)], 0) == (10, 7, 5)


def test_padding_applies_to_both_sides_of_every_axis() -> None:
    product = (12, 10, 3)
    snug = (16, 14, 7)
    assert smallest_fitting_box(product, [snug], 2) == snug
    assert smallest_fitting_box(product, [snug], 2.1) is None


@pytest.mark.parametrize("padding", [-1, float("inf"), float("nan")])
def test_invalid_padding(padding: float) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        smallest_fitting_box((12, 10, 3), [(18, 15, 10)], padding)


@pytest.fixture
def shipment_results() -> pd.DataFrame:
    return pd.DataFrame({
        "category": ["OVERSIZED_BOX", "OVERSIZED_BOX", "OK"],
        "sku": "SKU-A",
        "length_cm": 12,
        "width_cm": 10,
        "height_cm": 3,
        "weight_kg": 0.07,
        "charged_amount": [120, 160, 999],
    })


@pytest.mark.parametrize(("divisor", "expected", "per_parcel", "monthly"), [
    (5000, 80, 60, 240),
    (6000, 40, 100, 400),
])
def test_box_savings_use_current_rate_and_only_oversized_parcels(
    shipment_results: pd.DataFrame, divisor: float, expected: float, per_parcel: float, monthly: float,
) -> None:
    box = (18, 15, 10)
    result = recommend_boxes(shipment_results, BoxCatalogue((box,), 2), 2, RateCard(divisor, 0.5, 40, "INR"), 15)
    assert result == {"SKU-A": BoxRecommendation(box, expected, per_parcel, monthly)}


def test_no_fitting_box_has_no_savings_estimate(shipment_results: pd.DataFrame) -> None:
    catalogue = BoxCatalogue(((18, 15, 10),), 2)
    assert recommend_boxes(shipment_results, catalogue, 5, RateCard(5000, 0.5, 40, "INR"), 15) == {"SKU-A": None}
