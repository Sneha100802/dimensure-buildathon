"""Test savings projections independently of the Streamlit widgets."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from dimensure.classify import CauseFinding, classify_shipments, summarise_findings
from dimensure.config import load_rate_card
from dimensure.simulator import BillingPeriod, LossEstimate, billing_period, simulate_savings


ROOT = Path(__file__).resolve().parents[1]
FINDINGS: dict[str, CauseFinding] = {
    "CARRIER_ERROR": {"flagged_count": 2, "loss_rs": 20},
    "DUPLICATE": {"flagged_count": 1, "loss_rs": 5},
    "OVERSIZED_BOX": {"flagged_count": 3, "loss_rs": 40},
    "CATALOGUE_WRONG": {"flagged_count": 1, "loss_rs": 10},
}


def test_billing_period_counts_calendar_days_including_both_endpoints() -> None:
    dates = pd.Series(pd.to_datetime(["2026-02-03 09:00", None, "2026-01-31 22:00"]))
    period = billing_period(dates)
    assert period == BillingPeriod(date(2026, 1, 31), date(2026, 2, 3))
    assert period.days == 4
    one_day = billing_period(dates.iloc[:1])
    assert one_day is not None and one_day.days == 1
    assert billing_period(dates.iloc[1:2]) is None


def test_annual_estimate_uses_the_unrounded_monthly_amount() -> None:
    findings = {"DUPLICATE": {"flagged_count": 1, "loss_rs": 1}}
    estimate = simulate_savings(findings, 7)
    assert estimate.by_cause["DUPLICATE"] == LossEstimate(Decimal("1.00"), Decimal("4.29"), Decimal("51.43"))
    with pytest.raises(ValueError, match="at least one day"):
        simulate_savings(findings, 0)


@pytest.mark.parametrize(
    ("claim", "boxes", "catalogue", "reclaimable", "exposure"),
    [
        (False, False, False, 0, 0),
        (False, False, True, 0, 10),
        (False, True, False, 40, 0),
        (False, True, True, 40, 10),
        (True, False, False, 25, 0),
        (True, False, True, 25, 10),
        (True, True, False, 65, 0),
        (True, True, True, 65, 10),
    ],
)
def test_every_fix_combination_keeps_exposure_separate(
    claim: bool, boxes: bool, catalogue: bool, reclaimable: int, exposure: int,
) -> None:
    estimate = simulate_savings(
        FINDINGS, 15, claim_courier_errors=claim,
        use_right_sized_boxes=boxes, fix_catalogue_dimensions=catalogue,
    )
    assert estimate.reclaimable_or_avoidable == LossEstimate(
        Decimal(reclaimable), Decimal(reclaimable * 2), Decimal(reclaimable * 24),
    )
    assert estimate.exposure == LossEstimate(Decimal(exposure), Decimal(exposure * 2), Decimal(exposure * 24))
    assert estimate.period_loss_rs == 75
    assert estimate.recoverable_period_rs == 25
    assert estimate.by_cause["CATALOGUE_WRONG"].period_rs == 10


def test_default_sample_keeps_original_losses_and_splits_the_simulator_totals() -> None:
    billing = pd.read_csv(ROOT / "data" / "billing.csv", parse_dates=["date"])
    catalogue = pd.read_csv(ROOT / "data" / "catalogue.csv")
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    classified = classify_shipments(billing.merge(catalogue, on="sku", validate="many_to_one"), rates)
    period = billing_period(billing["date"])
    assert period is not None and period.days == 31
    estimate = simulate_savings(summarise_findings(classified)["by_cause"], period.days)
    assert estimate.period_loss_rs == 7560
    assert estimate.recoverable_period_rs == 1880
    assert estimate.reclaimable_or_avoidable == LossEstimate(
        Decimal("5960.00"), Decimal("5767.74"), Decimal("69212.90"),
    )
    assert estimate.exposure == LossEstimate(Decimal("1600.00"), Decimal("1548.39"), Decimal("18580.65"))
