"""Unit tests and row-level checks against the planted billing errors."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dimensure.classify import classify_shipments, sku_main_causes, summarise, summarise_findings
from dimensure.config import RateCard, load_rate_card
from dimensure.engine import add_expected_charges, expected_weight_and_cost


ROOT = Path(__file__).resolve().parents[1]


def test_sku_main_cause_uses_total_loss_and_counts_other_causes() -> None:
    results = pd.DataFrame([
        ("A", "OVERSIZED_BOX", "PREVENTABLE", 40),
        ("A", "OVERSIZED_BOX", "PREVENTABLE", 40),
        ("A", "CARRIER_ERROR", "RECOVERABLE", 60),
        ("A", "DUPLICATE", "RECOVERABLE", 10),
        ("A", "OK", "NONE", 0),
        ("B", "CATALOGUE_WRONG", "PREVENTABLE", 10),
        ("C", "DUPLICATE", "RECOVERABLE", 10),
        ("C", "CARRIER_ERROR", "RECOVERABLE", 10),
    ], columns=["sku", "category", "bucket", "loss_rs"])
    assert sku_main_causes(results, ["A", "B", "C", "missing"]) == {
        "A": ("OVERSIZED_BOX", 2), "B": ("CATALOGUE_WRONG", 0), "C": ("CARRIER_ERROR", 1),
    }


@pytest.fixture
def rate_card() -> RateCard:
    """Use the same rate card as the fixture generator."""
    return load_rate_card(ROOT / "config" / "rate_card.yaml")


def shipment(
    awb: str, *, sku: str = "T1", carrier_height: float = 10, amount: float = 40
) -> dict[str, str | float]:
    """Make a joined shipment whose declared volume lands on a slab boundary."""
    return {
        "awb": awb,
        "sku": sku,
        "length_cm": 25,
        "width_cm": 10,
        "height_cm": 10,
        "weight_kg": 0.2,
        "carrier_length_cm": 25,
        "carrier_width_cm": 10,
        "carrier_height_cm": carrier_height,
        "charged_amount": amount,
    }


@pytest.mark.parametrize(
    ("dimensions", "actual_kg", "expected"),
    [
        ((0, 0, 0), 0, (0, 0)),
        ((1, 1, 1), 0, (0.5, 40)),
        ((25, 10, 10), 0, (0.5, 40)),
        ((25, 10, 10.000001), 0, (1, 80)),
        ((25, 10, 9.999999), 0, (0.5, 40)),
        ((1, 1, 1), 0.5, (0.5, 40)),
        ((1, 1, 1), 0.500000001, (1, 80)),
        ((25, 10, 20), 0.3, (1, 80)),
        ((1, 1, 1), 1.6, (2, 160)),
    ],
)
def test_expected_weight_and_cost(
    rate_card: RateCard,
    dimensions: tuple[float, float, float],
    actual_kg: float,
    expected: tuple[float, float],
) -> None:
    assert expected_weight_and_cost(*dimensions, actual_kg, rate_card) == expected


@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf")])
def test_scalar_rejects_invalid_measurements(rate_card: RateCard, invalid: float) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        expected_weight_and_cost(25, 10, 10, invalid, rate_card)


def test_decimal_slab_boundary_and_custom_rates() -> None:
    rates = RateCard(volumetric_divisor=100, slab_kg=0.01, rate_per_slab=1.25, currency="INR")
    assert expected_weight_and_cost(1, 1, 1, 0.14, rates) == pytest.approx((0.14, 17.5))
    assert expected_weight_and_cost(1, 1, 1, 0.14000001, rates) == pytest.approx((0.15, 18.75))
    assert expected_weight_and_cost(3, 2, 1, 0, rates) == pytest.approx((0.06, 7.5))
    rates = RateCard(volumetric_divisor=100, slab_kg=0.5, rate_per_slab=0.125, currency="INR")
    assert expected_weight_and_cost(1, 1, 1, 0, rates) == (0.5, 0.125)


def test_vectorised_charges_preserve_rows_and_propagate_missing_inputs(rate_card: RateCard) -> None:
    source = pd.DataFrame(
        [shipment("A", carrier_height=20), shipment("B"), shipment("C")],
        index=[8, 3, 3],
    )
    source.loc[3, "weight_kg"] = [0, float("nan")]
    source.iloc[1, source.columns.get_loc("carrier_height_cm")] = float("nan")
    original = source.copy()
    result = add_expected_charges(source, rate_card)

    assert result.index.tolist() == [8, 3, 3]
    pd.testing.assert_frame_equal(source, original)
    assert result.loc[8, ["expected_declared_kg", "expected_declared_cost"]].tolist() == [0.5, 40]
    assert result.loc[8, ["expected_carrier_kg", "expected_carrier_cost"]].tolist() == [1, 80]
    assert result.iloc[1]["expected_declared_cost"] == 40
    assert pd.isna(result.iloc[1]["expected_carrier_cost"])
    assert result.iloc[2][result.columns.str.startswith("expected_")].isna().all()


def test_missing_catalogue_sku_requires_no_inferred_loss_but_still_finds_duplicate(
    rate_card: RateCard,
) -> None:
    catalogue_columns = ["length_cm", "width_cm", "height_cm", "weight_kg"]
    billing = pd.DataFrame([shipment("A", sku="missing", amount=160)] * 2)
    catalogue = pd.DataFrame([shipment("A")])[["sku", *catalogue_columns]]
    catalogue[catalogue_columns] = catalogue[catalogue_columns].astype("Float64")
    source = billing.drop(columns=catalogue_columns).merge(
        catalogue, how="left", on="sku", validate="many_to_one"
    )
    source.index = [9, 9]
    result = classify_shipments(source, rate_card)

    assert result.index.tolist() == [9, 9]
    assert result["category"].tolist() == ["OK", "DUPLICATE"]
    assert result["bucket"].tolist() == ["NONE", "RECOVERABLE"]
    assert result["loss_rs"].tolist() == [0, 160]
    assert result["expected_carrier_cost"].isna().all()
    first, duplicate = result["evidence"]
    assert first["catalogue_missing"] and not first["audit_complete"]
    assert first["implied_divisor"] is None
    assert first["dimension_differences_cm"] == dict.fromkeys(catalogue_columns[:3])
    assert duplicate["duplicate_awb"] and duplicate["audit_complete"]
    json.dumps(result["evidence"].tolist(), allow_nan=False)


def test_duplicate_takes_precedence_and_is_excluded_from_sku_variation(rate_card: RateCard) -> None:
    source = pd.DataFrame(
        [
            shipment("A", amount=80, carrier_height=11),
            shipment(" A ", amount=240, carrier_height=40),
            shipment("B", amount=80, carrier_height=11.2),
            shipment("C", sku="T2", amount=80, carrier_height=15),
            shipment("D", sku="T2", amount=120, carrier_height=26),
            shipment(" ", sku="T3"),
            shipment(" ", sku="T3"),
        ]
    )
    result = classify_shipments(source, rate_card)

    assert result["category"].tolist() == [
        "CATALOGUE_WRONG", "DUPLICATE", "CATALOGUE_WRONG",
        "OVERSIZED_BOX", "OVERSIZED_BOX", "OK", "OK",
    ]
    assert result["loss_rs"].tolist() == [40, 240, 40, 40, 80, 0, 0]
    evidence = result.loc[0, "evidence"]
    assert evidence["sku_dimension_observations"] == 2
    assert evidence["sku_dimension_variation"]["height_cm"] == pytest.approx(0.2 / 11.2)
    assert evidence["dimension_differences_cm"] == {"length_cm": 0, "width_cm": 0, "height_cm": 1}


def test_carrier_loss_uses_carrier_expectation_and_reports_divisor_bounds(rate_card: RateCard) -> None:
    source = pd.DataFrame(
        [
            shipment("A", amount=120, carrier_height=15),
            shipment("B", amount=40, carrier_height=15),
            shipment("C", amount=160, carrier_height=15),
            shipment("D", amount=80, carrier_height=0),
        ]
    )
    result = classify_shipments(source, rate_card)

    assert result["category"].tolist() == ["CARRIER_ERROR", "OK", "CARRIER_ERROR", "CARRIER_ERROR"]
    assert result["loss_rs"].tolist() == [40, 0, 80, 40]
    first, undercharge, multi_slab, zero_volume = result["evidence"]
    assert first["implied_divisor"] == 2500
    assert first["implied_divisor_upper_exclusive"] == 3750
    assert first["carrier_error_sub_cause"] == "AMBIGUOUS"
    assert first["extra_slab"] is True
    assert undercharge["implied_divisor"] is None
    assert multi_slab["carrier_error_sub_cause"] == "WRONG_DIVISOR"
    assert multi_slab["extra_slab"] is False
    assert zero_volume["implied_divisor"] is None
    assert zero_volume["carrier_error_sub_cause"] == "SLAB_ROUNDING"
    assert zero_volume["extra_slab"] is True


def test_findings_summary_keeps_unavailable_evidence_json_safe(rate_card: RateCard) -> None:
    source = pd.DataFrame([
        shipment("A", sku="NO-VOLUME", amount=80, carrier_height=0),
        {**shipment("B", sku="ZERO-HEIGHT", amount=80, carrier_height=15), "height_cm": 0},
    ])
    grouped = summarise_findings(classify_shipments(source, rate_card))["by_cause"]
    assert grouped["CARRIER_ERROR"]["most_common_implied_divisor"] is None
    assert grouped["CARRIER_ERROR"]["extra_slab_count"] == 1
    assert grouped["CATALOGUE_WRONG"]["skus"][0]["dimension_difference_pct"]["height_cm"] is None
    json.dumps(grouped, allow_nan=False)


def test_summary_counts_buckets_and_ranks_skus(rate_card: RateCard) -> None:
    source = pd.DataFrame(
        [
            shipment("A", sku="B", amount=80),
            shipment("B", sku="C", amount=80, carrier_height=15),
            shipment("C", sku="A", amount=120),
            shipment("D", sku="C"),
        ]
    )
    assert summarise(classify_shipments(source, rate_card)) == {
        "shipments_audited": 4,
        "flagged_count": 3,
        "total_loss_rs": 160.0,
        "recoverable_total_rs": 120.0,
        "preventable_total_rs": 40.0,
        "top_offending_skus": [
            {"sku": "A", "flagged_count": 1, "loss_rs": 80.0},
            {"sku": "B", "flagged_count": 1, "loss_rs": 40.0},
            {"sku": "C", "flagged_count": 1, "loss_rs": 40.0},
        ],
    }
    assert summarise(classify_shipments(source.iloc[:0], rate_card)) == {
        "shipments_audited": 0,
        "flagged_count": 0,
        "total_loss_rs": 0,
        "recoverable_total_rs": 0,
        "preventable_total_rs": 0,
        "top_offending_skus": [],
    }


def test_synthetic_billing_against_ground_truth(rate_card: RateCard) -> None:
    data = ROOT / "data"
    billing = pd.read_csv(data / "billing.csv")
    catalogue = pd.read_csv(data / "catalogue.csv")
    truth = pd.read_csv(data / "ground_truth.csv").set_index("billing_row")
    assert truth.index.is_unique
    joined = billing.merge(catalogue, how="left", on="sku", validate="many_to_one")
    joined.index = pd.RangeIndex(1, len(billing) + 1, name="billing_row")
    results = classify_shipments(joined, rate_card)

    predicted_rows = set(results.index[results["bucket"].ne("NONE")])
    actual_rows = set(truth.index)
    true_positive = predicted_rows & actual_rows
    precision = len(true_positive) / len(predicted_rows) if predicted_rows else 0.0
    recall = len(true_positive) / len(actual_rows)
    predicted_loss = summarise(results)["total_loss_rs"]
    true_loss = truth["true_loss_rs"].sum()
    loss_delta = predicted_loss - true_loss
    relative_error = abs(loss_delta) / true_loss
    print(
        f"Detection precision {precision:.2%} ({len(true_positive)}/{len(predicted_rows)}); "
        f"recall {recall:.2%} ({len(true_positive)}/{len(actual_rows)}). "
        f"Predicted loss Rs. {predicted_loss:,.2f}; ground truth Rs. {true_loss:,.2f}; "
        f"difference Rs. {loss_delta:,.2f} ({relative_error:.2%})."
    )

    assert recall > 0.95
    assert relative_error <= 0.02
    matched = sorted(true_positive)
    assert results.loc[matched, "awb"].tolist() == truth.loc[matched, "awb"].tolist()
    assert results.loc[matched, "category"].tolist() == truth.loc[matched, "true_cause"].tolist()
    assert results.loc[matched, "loss_rs"].tolist() == pytest.approx(truth.loc[matched, "true_loss_rs"])

    causes = summarise_findings(results)["by_cause"]
    assert causes["CARRIER_ERROR"] == {
        "flagged_count": 30, "loss_rs": 1360.0, "most_common_implied_divisor": 2880.0, "extra_slab_count": 26,
    }
    assert causes["DUPLICATE"] == {"flagged_count": 5, "loss_rs": 520.0}
    catalogue_issue = causes["CATALOGUE_WRONG"]["skus"][0]
    assert catalogue_issue == {
        "sku": "APP-01", "flagged_count": 20, "loss_rs": 800.0, "average_loss_rs": 40.0,
        "declared_dimensions_cm": {"length_cm": 28, "width_cm": 22, "height_cm": 2},
        "carrier_dimensions_cm": {"length_cm": 32, "width_cm": 25, "height_cm": 6},
        "dimension_difference_pct": {"length_cm": 14.29, "width_cm": 13.64, "height_cm": 200},
    }
    oversized = causes["OVERSIZED_BOX"]["skus"][1]
    assert oversized == {
        "sku": "ELE-01", "flagged_count": 20, "loss_rs": 2040.0, "average_loss_rs": 102.0,
        "declared_dimensions_cm": {"length_cm": 12, "width_cm": 10, "height_cm": 3},
        "carrier_dimensions_cm": {"length_cm": 29.05, "width_cm": 20.85, "height_cm": 12.2},
    }
