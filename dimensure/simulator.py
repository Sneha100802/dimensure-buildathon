"""Project losses and potential savings from audited billing data."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP, localcontext

import pandas as pd

from .classify import CauseFinding


@dataclass(frozen=True)
class BillingPeriod:
    """Inclusive calendar span covered by the uploaded bill."""

    start: date
    end: date

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1


@dataclass(frozen=True)
class LossEstimate:
    """Observed amount and its monthly and annual extrapolations in rupees."""

    period_rs: Decimal
    monthly_rs: Decimal
    annual_rs: Decimal


@dataclass(frozen=True)
class SavingsSimulation:
    """The no-change baseline and the impact of the selected fixes."""

    by_cause: dict[str, LossEstimate]
    period_loss_rs: Decimal
    recoverable_period_rs: Decimal
    reclaimable_or_avoidable: LossEstimate
    exposure: LossEstimate


def billing_period(dates: pd.Series) -> BillingPeriod | None:
    """Find the first and last dated billing rows, including both endpoints."""
    dated = dates.dropna()
    if dated.empty:
        return None
    return BillingPeriod(pd.Timestamp(dated.min()).date(), pd.Timestamp(dated.max()).date())


def _extrapolate(loss: Decimal, days: int) -> LossEstimate:
    """Round at display precision after calculating the annual estimate."""
    with localcontext() as context:
        context.prec = max(context.prec, loss.adjusted() + 16)
        monthly = loss * 30 / days
        paise = Decimal("0.01")
        return LossEstimate(
            loss.quantize(paise, rounding=ROUND_HALF_UP),
            monthly.quantize(paise, rounding=ROUND_HALF_UP),
            (monthly * 12).quantize(paise, rounding=ROUND_HALF_UP),
        )


def simulate_savings(
    findings: Mapping[str, CauseFinding],
    period_days: int,
    *,
    claim_courier_errors: bool = True,
    use_right_sized_boxes: bool = True,
    fix_catalogue_dimensions: bool = True,
) -> SavingsSimulation:
    """Group selected losses into potential savings and catalogue cost exposure."""
    if period_days < 1:
        raise ValueError("The billing period must cover at least one day.")
    losses = {cause: Decimal(str(finding["loss_rs"])) for cause, finding in findings.items()}
    zero = Decimal(0)
    carrier_loss = losses.get("CARRIER_ERROR", zero) + losses.get("DUPLICATE", zero)
    reclaimable = (carrier_loss if claim_courier_errors else zero) + (
        losses.get("OVERSIZED_BOX", zero) if use_right_sized_boxes else zero
    )
    exposure = losses.get("CATALOGUE_WRONG", zero) if fix_catalogue_dimensions else zero
    return SavingsSimulation(
        by_cause={cause: _extrapolate(loss, period_days) for cause, loss in losses.items()},
        period_loss_rs=sum(losses.values(), zero),
        recoverable_period_rs=carrier_loss,
        reclaimable_or_avoidable=_extrapolate(reclaimable, period_days),
        exposure=_extrapolate(exposure, period_days),
    )
