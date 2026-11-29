"""Verify monthly grouping and the synthetic fixture's row-level ground truth."""

from pathlib import Path
from random import Random

import pandas as pd

from dimensure.classify import classify_shipments, monthly_loss_totals, summarise
from dimensure.config import load_rate_card
from scripts.make_data import SEED, generate_billing
from scripts.make_multimonth import generate_multimonth


ROOT = Path(__file__).resolve().parents[1]


def test_monthly_groups_are_sorted_and_keep_year_and_zero_loss() -> None:
    results = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-31", "2025-12-12", "2026-01-01", "2025-01-10", "2026-01-02"]),
        "bucket": ["RECOVERABLE", "NONE", "PREVENTABLE", "PREVENTABLE", "RECOVERABLE"],
        "loss_rs": [40.25, 0, 79.75, 99.25, 19.99],
    })
    totals = monthly_loss_totals(results)
    assert totals["month"].astype(str).tolist() == ["2025-01", "2025-12", "2026-01"]
    assert totals[["recoverable_rs", "preventable_rs", "total_loss_rs"]].values.tolist() == [
        [0, 99.25, 99.25], [0, 0, 0], [60.24, 79.75, 139.99],
    ]


def test_multimonth_generator_and_audit_match_planted_totals() -> None:
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    catalogue, billing, truth = generate_multimonth(rates)
    assert len(catalogue) == 25
    months = billing["date"].dt.to_period("M")
    assert months.astype(str).value_counts(sort=False).to_dict() == {"2026-08": 500, "2026-09": 500, "2026-10": 500}
    assert billing.assign(month=months).groupby("awb")["month"].nunique().eq(1).all()
    assert truth["billing_row"].is_unique
    assert billing.iloc[truth["billing_row"] - 1]["awb"].tolist() == truth["awb"].tolist()

    truth = truth.set_index("billing_row").assign(month=months.set_axis(billing.index + 1))
    counts = truth.groupby(["month", "true_cause"]).size().unstack()
    assert counts["CARRIER_ERROR"].tolist() == [14, 30, 45]
    assert counts["DUPLICATE"].tolist() == [2, 5, 8]
    recoverable = truth["true_cause"].isin(["CARRIER_ERROR", "DUPLICATE"])
    expected = truth.assign(
        recoverable_rs=truth["true_loss_rs"].where(recoverable, 0),
        preventable_rs=truth["true_loss_rs"].where(~recoverable, 0),
        total_loss_rs=truth["true_loss_rs"],
    ).groupby("month")[["recoverable_rs", "preventable_rs", "total_loss_rs"]].sum().reset_index()

    results = classify_shipments(billing.merge(catalogue, on="sku", how="left"), rates)
    actual = monthly_loss_totals(results)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["total_loss_rs"].sum() == summarise(results)["total_loss_rs"]


def test_single_month_generator_preserves_billing_and_truth() -> None:
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    catalogue = pd.read_csv(ROOT / "data" / "catalogue.csv")
    billing, truth = generate_billing(catalogue, rates, Random(SEED))
    original_billing = pd.read_csv(ROOT / "data" / "billing.csv", parse_dates=["date"])
    original_truth = pd.read_csv(ROOT / "data" / "ground_truth.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(billing, original_billing, check_dtype=False)
    pd.testing.assert_frame_equal(truth.reset_index(drop=True), original_truth, check_dtype=False)
