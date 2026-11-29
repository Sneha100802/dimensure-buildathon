"""Validate, total, and serialize the user's dispute batches."""

from decimal import Decimal

import pandas as pd

from .inputs import UploadError, read_upload


STATUSES = ("Draft", "Sent", "Accepted", "Refunded")
COLUMNS = ("date", "awb_count", "amount_claimed", "status", "amount_refunded")
AMOUNTS = ("amount_claimed", "amount_refunded")


def validate_claims(rows: pd.DataFrame) -> pd.DataFrame:
    """Return typed batches or report the first invalid field with its row number."""
    if len(rows.columns) != len(COLUMNS) or set(rows.columns) != set(COLUMNS):
        raise UploadError("Use the claim tracker CSV columns: " + ", ".join(COLUMNS) + ".")
    clean = rows.loc[:, list(COLUMNS)].copy()

    def check(valid: pd.Series, message: str) -> None:
        invalid = ~valid.fillna(False)
        if invalid.any():
            position = invalid.to_numpy().nonzero()[0][0] + 1
            raise UploadError(f"Batch {position}: {message}")

    dates = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="coerce")
    check(dates.notna(), "Enter a valid date in YYYY-MM-DD format.")
    clean["date"] = dates.dt.normalize().astype("datetime64[us]")

    counts = pd.to_numeric(clean["awb_count"], errors="coerce")
    check(counts.between(1, 2**53 - 1) & counts.eq(counts.round()), "Enter a positive whole number of AWBs.")
    clean["awb_count"] = counts.astype("int64")

    statuses = clean["status"].astype("string").str.strip()
    check(statuses.isin(STATUSES), "Choose Draft, Sent, Accepted or Refunded.")
    clean["status"] = statuses

    for column, label in zip(AMOUNTS, ("claimed", "refunded"), strict=True):
        values = clean[column]
        if column == "amount_refunded":
            values = values.replace(r"^\s*$", pd.NA, regex=True).fillna(0)
        amounts = pd.to_numeric(values, errors="coerce").astype("float64")
        check(amounts.ge(0) & amounts.lt(float("inf")) & amounts.eq(amounts.round(2)),
              f"Enter the amount {label} in Rs. with up to two decimal places.")
        clean[column] = amounts

    return clean.reset_index(drop=True)


def recovered_total(claims: pd.DataFrame) -> Decimal:
    """Sum actual refunds entered for validated batches, including partial refunds."""
    return sum((Decimal(str(amount)) for amount in claims["amount_refunded"]), Decimal("0.00"))


def export_claims_csv(claims: pd.DataFrame) -> bytes:
    """Serialize the tracker in a format it can load again."""
    return validate_claims(claims).to_csv(index=False, date_format="%Y-%m-%d", float_format="%.2f").encode("utf-8")


def load_claims_csv(content: bytes) -> pd.DataFrame:
    """Load a tracker CSV, including a header-only backup of an empty tracker."""
    return validate_claims(read_upload(content, ".csv", allow_empty_rows=True))
