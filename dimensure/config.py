"""Load and validate the illustrative carrier rate card."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RateCard:
    """Rate inputs for calculating shipment weight and charges."""

    volumetric_divisor: float
    slab_kg: float
    rate_per_slab: float
    currency: str


def load_rate_card(path: str | Path) -> RateCard:
    """Read a YAML rate card or raise an error identifying the bad input."""
    path = Path(path)
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeError) as error:
        raise ValueError(f"Invalid rate card YAML in {path}: {error}") from error

    if not isinstance(values, dict):
        raise ValueError(f"Rate card {path} must contain a YAML mapping.")

    required = ("volumetric_divisor", "slab_kg", "rate_per_slab", "currency")
    missing = [field for field in required if field not in values]
    if missing:
        raise ValueError(f"Rate card {path} is missing: {', '.join(missing)}.")

    for field in required[:-1]:
        value = values[field]
        try:
            valid = type(value) in (int, float) and isfinite(value) and value > 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Rate card {path}: {field} must be a positive finite number.")

    if values["currency"] != "INR":
        raise ValueError(f"Rate card {path}: currency must be INR.")

    return RateCard(
        volumetric_divisor=float(values["volumetric_divisor"]),
        slab_kg=float(values["slab_kg"]),
        rate_per_slab=float(values["rate_per_slab"]),
        currency=values["currency"],
    )
