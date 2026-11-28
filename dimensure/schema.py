"""Standard input columns and validation for catalogue and billing data."""

from dataclasses import dataclass
from typing import Literal, Mapping

import pandas as pd


@dataclass(frozen=True)
class Field:
    """A standard column's type and whether it must contain a value."""

    dtype: Literal["string", "number", "date"]
    required: bool = True
    single_line: bool = False


STANDARD_CATALOGUE_SCHEMA = {
    "sku": Field("string", single_line=True),
    "name": Field("string"),
    "length_cm": Field("number"),
    "width_cm": Field("number"),
    "height_cm": Field("number"),
    "weight_kg": Field("number"),
}

STANDARD_BILLING_SCHEMA = {
    "awb": Field("string", single_line=True),
    "order_id": Field("string", single_line=True),
    "sku": Field("string", single_line=True),
    "date": Field("date"),
    "charged_weight_kg": Field("number"),
    "charged_amount": Field("number"),
    "carrier_length_cm": Field("number"),
    "carrier_width_cm": Field("number"),
    "carrier_height_cm": Field("number"),
}


def _affected_rows(index: pd.Index, mask: pd.Series) -> str:
    """Keep diagnostics readable even if a whole uploaded column is invalid."""
    rows = index[mask]
    if len(rows) <= 8:
        return str(rows.tolist())
    return f"{rows[:8].tolist()} and {len(rows) - 8:,} more"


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
            problems.append(f"Blank {name} at index {_affected_rows(df.index, blank)}.")
        values = values.mask(blank)

        if field.dtype == "number":
            numbers = pd.to_numeric(values, errors="coerce").astype("Float64")
            invalid = ~blank & (numbers.isna() | numbers.isin([float("inf"), float("-inf")]))
            negative = numbers.lt(0).fillna(False) & ~invalid
            if invalid.any():
                problems.append(f"Non-numeric values in {name} at index {_affected_rows(df.index, invalid)}.")
            if negative.any():
                problems.append(f"Negative values in {name} at index {_affected_rows(df.index, negative)}.")
            cleaned[name] = numbers.mask(invalid | negative)
        elif field.dtype == "date":
            dates = pd.to_datetime(values, format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
            invalid = ~blank & dates.isna()
            if invalid.any():
                problems.append(f"Invalid dates in {name} at index {_affected_rows(df.index, invalid)}.")
            cleaned[name] = dates
        else:
            if field.single_line:
                printable = values.map(str.isprintable, na_action="ignore").astype("boolean").fillna(False)
                invalid = ~blank & ~printable
                if invalid.any():
                    problems.append(f"Use printable, single-line values in {name} at index "
                                    f"{_affected_rows(df.index, invalid)}.")
                    values = values.mask(invalid)
            cleaned[name] = values

    return problems, cleaned
