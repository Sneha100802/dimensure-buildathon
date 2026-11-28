"""Deterministic weight and cost calculations for joined shipment data."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .config import RateCard


DECLARED_DIMENSIONS = ("length_cm", "width_cm", "height_cm")
CARRIER_DIMENSIONS = tuple(f"carrier_{name}" for name in DECLARED_DIMENSIONS)


def _charge(
    dimensions: NDArray[np.float64],
    actual_kg: NDArray[np.float64],
    rate_card: RateCard,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply the rate card to one set of dimensions or an array of rows."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        volumetric_kg = np.prod(dimensions, axis=-1) / rate_card.volumetric_divisor
        chargeable_kg = np.maximum(actual_kg, volumetric_kg)
        ratio = chargeable_kg / rate_card.slab_kg
        nearest = np.rint(ratio)
        # Absorb arithmetic noise at positive slab boundaries, never at zero.
        spacing = np.spacing(np.where(np.isfinite(ratio), ratio, 0.0))
        at_boundary = (nearest > 0) & (np.abs(ratio - nearest) <= 2 * spacing)
        slabs = np.ceil(np.where(at_boundary, nearest, ratio))
        weight, cost = slabs * rate_card.slab_kg, slabs * rate_card.rate_per_slab
    known = np.isfinite(actual_kg) & np.isfinite(dimensions).all(axis=-1)
    if np.any(known & ~(np.isfinite(weight) & np.isfinite(cost))):
        raise ValueError("The rate or measurements exceed the supported calculation range.")
    return weight, cost


def expected_weight_and_cost(
    l: float, w: float, h: float, actual_kg: float, rate_card: RateCard
) -> tuple[float, float]:
    """Return billed kilograms after slab rounding and the expected cost in rupees."""
    inputs = np.asarray([l, w, h, actual_kg], dtype=float)
    if not np.isfinite(inputs).all() or (inputs < 0).any():
        raise ValueError("Dimensions and actual weight must be finite and non-negative.")
    billed_kg, cost = _charge(inputs[np.newaxis, :3], inputs[3:], rate_card)
    return float(billed_kg[0]), float(cost[0])


def add_expected_charges(df: pd.DataFrame, rate_card: RateCard) -> pd.DataFrame:
    """Add declared and carrier weight/cost columns to a copy of a left-joined frame.

    A missing actual weight leaves both expectations unknown. A missing dimension
    leaves only the corresponding expectation unknown.
    """
    result = df.copy()
    actual_kg = df["weight_kg"].to_numpy(dtype=float, na_value=np.nan)
    for source, columns in (("declared", DECLARED_DIMENSIONS), ("carrier", CARRIER_DIMENSIONS)):
        dimensions = df[list(columns)].to_numpy(dtype=float, na_value=np.nan)
        weight, cost = _charge(dimensions, actual_kg, rate_card)
        result[f"expected_{source}_kg"] = weight
        result[f"expected_{source}_cost"] = cost
    return result
