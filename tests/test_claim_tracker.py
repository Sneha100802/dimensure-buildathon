"""Test recovery totals and CSV backups for the dispute tracker."""

from decimal import Decimal

import pandas as pd
import pytest

from dimensure.claim_tracker import COLUMNS, export_claims_csv, load_claims_csv, recovered_total, validate_claims
from dimensure.inputs import UploadError


@pytest.fixture
def claims() -> pd.DataFrame:
    return validate_claims(pd.DataFrame([
        ["2026-10-01", 2, 500, "Draft", None],
        ["2026-10-02", 1, 40, "Sent", 0],
        ["2026-10-03", 3, 200.14, "Accepted", 0.10],
        ["2026-10-04", 2, 125.20, "Refunded", 125.20],
    ], columns=COLUMNS))


def test_recovered_total_sums_refunds_including_partial_payments(claims: pd.DataFrame) -> None:
    assert recovered_total(claims) == Decimal("125.30")
    assert recovered_total(claims.iloc[:2]) == Decimal("0.00")


@pytest.mark.parametrize("empty", [False, True])
def test_claim_tracker_csv_round_trip(claims: pd.DataFrame, empty: bool) -> None:
    original = claims.iloc[:0] if empty else claims
    restored = load_claims_csv(export_claims_csv(original))
    pd.testing.assert_frame_equal(restored, original)
    assert recovered_total(restored) == recovered_total(original)


@pytest.mark.parametrize(("invalid_row", "message"), [
    ("bad-date,2,50,Draft,0", "valid date"),
    ("2026-10-01,2.5,50,Sent,0", "whole number"),
    ("2026-10-01,2,50,Unknown,0", "Choose Draft"),
    ("2026-10-01,2,-50,Draft,0", "amount claimed"),
    ("2026-10-01,2,50,Refunded,0.005", "amount refunded"),
])
def test_invalid_batches_cannot_be_restored(invalid_row: str, message: str) -> None:
    data = f"{','.join(COLUMNS)}\n{invalid_row}\n".encode()
    with pytest.raises(UploadError, match=message):
        load_claims_csv(data)
