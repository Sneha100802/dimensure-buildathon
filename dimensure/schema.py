"""Standard input columns and validation for catalogue and billing data."""

from dataclasses import dataclass
from typing import Literal, Mapping

import pandas as pd


@dataclass(frozen=True)
class Field:
    """A standard column's type and whether it must contain a value."""

    dtype: Literal["string", "number", "date"]
    required: bool = True


STANDARD_CATALOGUE_SCHEMA = {
    "sku": Field("string"),
    "name": Field("string"),
    "length_cm": Field("number"),
    "width_cm": Field("number"),
    "height_cm": Field("number"),
    "weight_kg": Field("number"),
}

STANDARD_BILLING_SCHEMA = {
    "awb": Field("string"),
    "order_id": Field("string"),
    "sku": Field("string"),
    "date": Field("date"),
    "charged_weight_kg": Field("number"),
    "charged_amount": Field("number"),
    "carrier_length_cm": Field("number"),
    "carrier_width_cm": Field("number"),
    "carrier_height_cm": Field("number"),
}


def validate_dataframe(
    df: pd.DataFrame, schema: Mapping[str, Field]
) -> tuple[list[str], pd.DataFrame]:
    """Return validation problems and a typed copy, preserving row labels and extra columns."""
    problems: list[str] = []
    cleaned = df.copy()

    for name, field in schema.items():
        if name not in df.columns:
            if field.required:
                problems.append(f"Missing required column: {name}.")
            continue

        values = df[name].astype("string").str.strip()
        blank = values.isna() | values.eq("").fillna(False)
        if field.required and blank.any():
            problems.append(f"Blank {name} at index {df.index[blank].tolist()}.")
        values = values.mask(blank)

        if field.dtype == "number":
            numbers = pd.to_numeric(values, errors="coerce").astype("Float64")
            invalid = ~blank & (numbers.isna() | numbers.isin([float("inf"), float("-inf")]))
            negative = numbers.lt(0).fillna(False) & ~invalid
            if invalid.any():
                problems.append(f"Non-numeric values in {name} at index {df.index[invalid].tolist()}.")
            if negative.any():
                problems.append(f"Negative values in {name} at index {df.index[negative].tolist()}.")
            cleaned[name] = numbers.mask(invalid | negative)
        elif field.dtype == "date":
            dates = pd.to_datetime(values, format="mixed", errors="coerce")
            invalid = ~blank & dates.isna()
            if invalid.any():
                problems.append(f"Invalid dates in {name} at index {df.index[invalid].tolist()}.")
            cleaned[name] = dates
        else:
            cleaned[name] = values

    return problems, cleaned
