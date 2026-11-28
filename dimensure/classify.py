"""Classify shipment losses and aggregate them for the billing audit."""

from typing import TypedDict

import numpy as np
import pandas as pd

from .config import RateCard
from .engine import CARRIER_DIMENSIONS, DECLARED_DIMENSIONS, add_expected_charges


# Carrier dimensions within a 5% relative range on every axis are consistent.
DIMENSION_VARIATION_LIMIT = 0.05


class SkuLoss(TypedDict):
    """Loss and flagged shipment count for one SKU."""

    sku: str
    flagged_count: int
    loss_rs: float


class AuditSummary(TypedDict):
    """Counts, losses by bucket, and the five SKUs with the highest losses."""

    shipments_audited: int
    flagged_count: int
    total_loss_rs: float
    recoverable_total_rs: float
    preventable_total_rs: float
    top_offending_skus: list[SkuLoss]


def _sku_variation(
    carrier: pd.DataFrame, skus: pd.Series, duplicate: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Return relative ranges by axis and the number of distinct shipments used."""
    usable = carrier.notna().all(axis=1) & ~duplicate
    grouped = carrier.where(usable, axis=0).groupby(skus, dropna=True)
    maximum = grouped.transform("max")
    spread = maximum - grouped.transform("min")
    variation = spread.div(maximum.mask(maximum.eq(0), 1))
    count = grouped[DECLARED_DIMENSIONS[0]].transform("count").fillna(0).astype(int)
    return variation, count


def _divisor_evidence(
    volume: pd.Series, actual: pd.Series, amount: pd.Series, rate_card: RateCard
) -> tuple[pd.Series, pd.Series]:
    """Infer divisor bounds when the amount implies a volumetric billing slab.

    The lower bound is inclusive and the upper bound is exclusive. A missing
    upper bound with a known lower bound means there is no finite upper bound.
    A charge at the actual-weight slab alone gives no volumetric inference.
    """
    slabs = (amount / rate_card.rate_per_slab).round()
    billed_kg = slabs * rate_card.slab_kg
    previous_kg = (slabs - 1) * rate_card.slab_kg
    whole_slab = amount.eq((slabs * rate_card.rate_per_slab).round(2))
    informative = whole_slab & volume.gt(0) & slabs.gt(0) & actual.le(previous_kg)
    lower = volume.div(billed_kg.where(informative))
    upper = volume.div(previous_kg.where(informative & previous_kg.gt(0)))
    return lower, upper


def _evidence_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert evidence columns to Python values, representing missing data as None."""
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def classify_shipments(df: pd.DataFrame, rate_card: RateCard) -> pd.DataFrame:
    """Audit a left-joined billing/catalogue frame in original billing order.

    Later appearances of a non-blank AWB are duplicates. Rows with insufficient
    data for a rate comparison have no inferred loss and carry an audit_complete
    flag in their evidence. A duplicate charge only needs the billed amount.
    """
    result = add_expected_charges(df, rate_card)
    awb = result["awb"].astype("string").str.strip()
    duplicate = awb.notna() & awb.ne("").fillna(False) & awb.duplicated()
    carrier = result[list(CARRIER_DIMENSIONS)].set_axis(DECLARED_DIMENSIONS, axis=1)
    declared = result[list(DECLARED_DIMENSIONS)]
    variation, observations = _sku_variation(carrier, result["sku"], duplicate)
    consistent = variation.max(axis=1).le(DIMENSION_VARIATION_LIMIT)

    amount = result["charged_amount"].astype(float).round(2)
    declared_cost = result["expected_declared_cost"].round(2)
    carrier_cost = result["expected_carrier_cost"].round(2)
    carrier_loss = (amount - carrier_cost).round(2)
    declared_loss = (amount - declared_cost).round(2)
    carrier_error = ~duplicate & carrier_loss.gt(0)
    preventable = ~duplicate & carrier_loss.eq(0) & declared_loss.gt(0)

    result["category"] = "OK"
    result.loc[duplicate, "category"] = "DUPLICATE"
    result.loc[carrier_error, "category"] = "CARRIER_ERROR"
    result.loc[preventable & consistent, "category"] = "CATALOGUE_WRONG"
    result.loc[preventable & ~consistent, "category"] = "OVERSIZED_BOX"
    result["bucket"] = "NONE"
    result.loc[duplicate | carrier_error, "bucket"] = "RECOVERABLE"
    result.loc[preventable, "bucket"] = "PREVENTABLE"
    result["loss_rs"] = 0.0
    result.loc[duplicate, "loss_rs"] = amount[duplicate]
    result.loc[carrier_error, "loss_rs"] = carrier_loss[carrier_error]
    result.loc[preventable, "loss_rs"] = declared_loss[preventable]

    volume = carrier.prod(axis=1, min_count=len(CARRIER_DIMENSIONS))
    actual = result["weight_kg"].astype(float)
    lower, upper = _divisor_evidence(volume, actual, amount, rate_card)
    next_slab = result["expected_carrier_kg"].div(rate_card.slab_kg).round() + 1
    one_extra = amount.eq((next_slab * rate_card.rate_per_slab).round(2))
    # One extra slab with an implied divisor is compatible with either sub-cause.
    sub_cause = pd.Series(None, index=result.index, dtype=object)
    sub_cause.loc[carrier_error & lower.notna()] = "WRONG_DIVISOR"
    sub_cause.loc[carrier_error & one_extra & lower.isna()] = "SLAB_ROUNDING"
    sub_cause.loc[carrier_error & one_extra & lower.notna()] = "AMBIGUOUS"
    audit_complete = amount.notna() & (duplicate | (carrier_cost.notna() & declared_cost.notna()))
    metrics = pd.DataFrame(
        {
            "implied_divisor": lower,
            "implied_divisor_upper_exclusive": upper,
            "duplicate_awb": duplicate,
            "sku_dimension_observations": observations,
            "catalogue_missing": actual.isna() & declared.isna().all(axis=1),
            "audit_complete": audit_complete,
            "carrier_error_sub_cause": sub_cause,
        }
    )
    result["evidence"] = [
        {**row, "dimension_differences_cm": differences, "sku_dimension_variation": ranges}
        for row, differences, ranges in zip(
            _evidence_records(metrics),
            _evidence_records(carrier - declared),
            _evidence_records(variation),
            strict=True,
        )
    ]
    return result


def summarise(results: pd.DataFrame) -> AuditSummary:
    """Summarise billing rows and rank SKUs by total flagged loss."""
    flagged = results.loc[results["bucket"].ne("NONE")]
    totals = flagged.groupby("bucket")["loss_rs"].sum()
    top = (
        flagged.groupby("sku", as_index=False)
        .agg(flagged_count=("loss_rs", "size"), loss_rs=("loss_rs", "sum"))
        .sort_values(["loss_rs", "sku"], ascending=[False, True])
        .head(5)
    )
    top["loss_rs"] = top["loss_rs"].round(2)
    return {
        "shipments_audited": len(results),
        "flagged_count": len(flagged),
        "total_loss_rs": round(float(totals.sum()), 2),
        "recoverable_total_rs": round(float(totals.get("RECOVERABLE", 0.0)), 2),
        "preventable_total_rs": round(float(totals.get("PREVENTABLE", 0.0)), 2),
        "top_offending_skus": top.to_dict("records"),
    }


def summarise_findings(results: pd.DataFrame) -> dict[str, object]:
    """Supply cause totals and top SKU aggregates to the findings explainer."""
    flagged = results.loc[results["bucket"].ne("NONE")]
    causes = flagged.groupby("category")["loss_rs"].agg(flagged_count="size", loss_rs="sum")
    causes["loss_rs"] = causes["loss_rs"].round(2)
    return {
        "by_cause": causes.to_dict("index"),
        "top_offending_skus": summarise(results)["top_offending_skus"],
    }
