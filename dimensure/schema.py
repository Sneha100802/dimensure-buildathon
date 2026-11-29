"""Standard input columns and validation for catalogue and billing data."""

from dataclasses import dataclass
import re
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

COMBINED_DIMENSIONS = "carrier_dimensions_cm"
COMBINED_DIMENSIONS_ALIASES = ("LxWxH", "LxWxH cm", "Box Dimensions", "Box Dimensions (cm)", "Dimensions (cm)")
_AXES = ("carrier_length_cm", "carrier_width_cm", "carrier_height_cm")


def billing_mapping_fields(combined: bool) -> tuple[str, ...]:
    """Expose one input field for packed dimensions while keeping the audit schema unchanged."""
    if not combined:
        return tuple(STANDARD_BILLING_SCHEMA)
    return tuple(field for field in STANDARD_BILLING_SCHEMA if field not in _AXES) + (COMBINED_DIMENSIONS,)


def suggest_combined_dimensions(columns: list[str]) -> bool:
    """Recognise common combined-dimension headers before building the mapping form."""
    def key(header: str) -> str:
        return re.sub(r"[^a-z0-9]", "", header.casefold().replace("×", "x"))

    choices = {key(alias) for alias in (COMBINED_DIMENSIONS, *COMBINED_DIMENSIONS_ALIASES)}
    return any(key(column) in choices for column in columns)


def expand_billing_dimensions(values: pd.Series) -> tuple[list[str], pd.DataFrame]:
    """Split length, width and height in centimetres and flag malformed source rows."""
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
    pattern = r"(?i)^\s*" + r"\s*[x×]\s*".join(rf"({number})(?:\s*cm)?" for _ in _AXES) + r"\s*$"
    dimensions = values.astype("string").str.extract(pattern)
    dimensions.columns = list(_AXES)
    invalid = dimensions.isna().any(axis=1)
    problems = [f"Use length × width × height in cm at index {_affected_rows(values.index, invalid)}."] if invalid.any() else []
    return problems, dimensions


def split_weight_units(values: pd.Series, header: str) -> tuple[pd.Series, pd.Series]:
    """Remove unit suffixes and identify values that need conversion from grams."""
    units = r"kg|kilograms?|g|grams?"
    suffix = values.str.extract(rf"(?i)({units})$", expand=False).str.lower()
    header_in_grams = re.search(r"(?i)(?:^|[^a-z0-9])(?:g|grams?)(?:[^a-z0-9]*)$", header) is not None
    grams = suffix.isin(["g", "gram", "grams"]) | (suffix.isna() & header_in_grams)
    return values.str.replace(rf"(?i)\s*(?:{units})$", "", regex=True).str.strip(), grams


def normalize_number_text(values: pd.Series, field: str, header: str) -> tuple[pd.Series, pd.Series | None]:
    """Strip known units and Indian or Western digit grouping before numeric validation."""
    values = values.astype("string").str.strip()
    grams = None
    if field.endswith("_kg"):
        values, grams = split_weight_units(values, header)
    else:
        pattern = r"(?i)^(?:rs\.?|inr|₹)\s*" if field == "charged_amount" else r"(?i)\s*cm$"
        values = values.str.replace(pattern, "", regex=True).str.strip()
    grouped = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d+)?"
    return values.mask(values.str.fullmatch(grouped).fillna(False), values.str.replace(",", "")), grams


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
