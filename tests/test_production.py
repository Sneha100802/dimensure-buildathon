"""Regression checks for the bounded offline audit path."""

from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import MagicMock

from openpyxl import Workbook, load_workbook
import pandas as pd
import pytest

from app import audit_shipments, clean_input
from dimensure import ai, inputs
from dimensure.config import load_rate_card
from dimensure.dispute import export_findings_csv, export_findings_excel
from dimensure.schema import STANDARD_BILLING_SCHEMA, STANDARD_CATALOGUE_SCHEMA


ROOT = Path(__file__).resolve().parents[1]
CATALOGUE_MAP = dict(zip(STANDARD_CATALOGUE_SCHEMA, STANDARD_CATALOGUE_SCHEMA, strict=True))
BILLING_MAP = dict(zip(STANDARD_BILLING_SCHEMA, STANDARD_BILLING_SCHEMA, strict=True))
CATALOGUE = b"sku,name,length_cm,width_cm,height_cm,weight_kg\n001,Product,25,10,10,0\n"
BILLING_HEADER = ",".join(STANDARD_BILLING_SCHEMA).encode() + b"\n"


@pytest.mark.parametrize(("content", "suffix", "message"), [
    (b"", ".csv", "empty"),
    (b"sku,name\n", ".csv", "no data rows"),
    (b"sku;name\nA;B\n", ".csv", "comma-separated"),
    (b"sku\tname\nA\tB\n", ".csv", "comma-separated"),
    (b"sku,name\nA\n", ".csv", "Row 2 has 1 fields"),
    (b"sku,name\nA,B,C\n", ".csv", "Row 2 has 3 fields"),
    (b'sku,name\nA,"incomplete\n', ".csv", "malformed"),
    (b"SKU, sku\nA,B\n", ".csv", "unique"),
    (b"sku,\nA,B\n", ".csv", "non-blank"),
    (b"sku,name\nA,\xff\n", ".csv", "UTF-8"),
    (b"not a spreadsheet", ".xlsx", "Could not open"),
    (b"sku,name\nA,B\n", ".txt", "Upload a comma-separated"),
])
def test_invalid_uploads_have_actionable_errors(content: bytes, suffix: str, message: str) -> None:
    with pytest.raises(inputs.UploadError, match=message):
        inputs.read_upload(content, suffix)


def test_upload_size_and_row_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inputs, "MAX_UPLOAD_MB", 1)
    with pytest.raises(inputs.UploadError, match="1 MB"):
        inputs.read_upload(b"x" * (1024**2 + 1), ".csv")
    monkeypatch.setattr(inputs, "MAX_ROWS", 2)
    with pytest.raises(inputs.UploadError, match="2 data rows"):
        inputs.read_upload(b"sku,name\nA,B\nC,D\nE,F\n", ".csv")


def test_xlsx_limits_and_text_identifiers(monkeypatch: pytest.MonkeyPatch) -> None:
    output = BytesIO()
    workbook = Workbook()
    workbook.active.append(["sku", "name"])
    workbook.active.append(["001", "Example"])
    workbook.save(output)
    workbook.close()
    blob = output.getvalue()
    frame = inputs.read_upload(blob, ".xlsx")
    assert frame.index.tolist() == [2]
    assert frame.loc[2, "sku"] == "001"
    monkeypatch.setattr(inputs, "MAX_XLSX_EXPANDED_BYTES", 1024)
    with pytest.raises(inputs.UploadError, match="too large when opened"):
        inputs.read_upload(blob, ".xlsx")


def test_mapping_and_bad_weights_report_source_row_numbers() -> None:
    missing = inputs.read_upload(b"sku,name\n001,Product\n", ".csv")
    issues, _ = clean_input.__wrapped__(missing, CATALOGUE_MAP, "catalogue")
    assert "Missing required column: weight_kg." in issues
    with_bad_rows = CATALOGUE + b'\n002,"Two\nlines",25,10,10,heavy\n003,Negative,25,10,10,-1\n'
    issues, cleaned = clean_input.__wrapped__(
        inputs.read_upload(with_bad_rows, ".csv"), CATALOGUE_MAP, "catalogue",
    )
    assert issues == ["Non-numeric values in weight_kg at index [4].", "Negative values in weight_kg at index [6]."]
    assert cleaned.loc[2, "weight_kg"] == 0
    assert cleaned.loc[[4, 6], "weight_kg"].isna().all()


def test_unknown_skus_and_duplicate_awbs_remain_separate_in_the_audit() -> None:
    raw = BILLING_HEADER + (
        b"001,order-a,001,2026-10-01,0.5,40,25,10,10\n"
        b"002,order-b,missing,2026-10-01,0.5,40,25,10,10\n"
        b"002,order-b,missing,2026-10-01,0.5,40,25,10,10\n"
        b"003,order-c,001,2026-10-01,0.5,40,25.00000001,10,10\n"
    )
    cat_errors, cat = clean_input.__wrapped__(inputs.read_upload(CATALOGUE, ".csv"), CATALOGUE_MAP, "catalogue")
    bill_errors, bill = clean_input.__wrapped__(inputs.read_upload(raw, ".csv"), BILLING_MAP, "billing")
    assert not cat_errors and not bill_errors
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    rows, totals, _ = audit_shipments.__wrapped__(cat, bill, rates)
    assert rows["category"].tolist() == ["OK", "OK", "DUPLICATE", "OK"]
    assert rows.loc[2, "expected_carrier_kg"] == 0.5
    assert rows.loc[5, "expected_carrier_kg"] == 1.0
    assert rows.loc[3, "evidence"]["catalogue_missing"]
    assert not rows.loc[3, "evidence"]["audit_complete"]
    assert totals["recoverable_total_rs"] == 40
    csv = pd.read_csv(BytesIO(export_findings_csv(rows, rate_card=rates)))
    assert csv.loc[0, "rate_basis"] == "Illustrative rate assumptions"
    assert csv.loc[0, "assumed_volumetric_divisor"] == rates.volumetric_divisor
    book = load_workbook(BytesIO(export_findings_excel(rows, rate_card=rates)), read_only=True)
    try:
        headers, record = list(book["Recoverable"].values)
        assert record[headers.index("assumed_rate_per_slab_rs")] == rates.rate_per_slab
    finally:
        book.close()


@pytest.mark.parametrize("operation", ["mapping", "explanations", "letter"])
def test_every_ai_operation_has_an_offline_result_on_provider_failure(
    operation: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    client = MagicMock()
    request = client.return_value.__enter__.return_value.models.generate_content
    request.side_effect = TimeoutError("connection timed out using fixture-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-token")
    monkeypatch.setattr(ai.genai, "Client", client)
    monkeypatch.setattr(ai, "CACHE_DIR", tmp_path)
    calls = {
        "mapping": lambda: ai.map_columns(inputs.read_upload(CATALOGUE, ".csv"), "catalogue"),
        "explanations": lambda: ai.explain_findings({"by_cause": {"DUPLICATE": {"flagged_count": 1, "loss_rs": 40}}}),
        "letter": lambda: ai.dispute_letter({"rows": [], "total_refund_rs": 0}),
    }
    result = calls[operation]()
    assert result["source"] == "offline"
    content_key = {"mapping": "mapping", "explanations": "findings", "letter": "letter"}[operation]
    assert result[content_key]
    assert request.call_count == 2
    assert "connection timed out" in caplog.text and "fixture-token" not in caplog.text


def test_uncached_50k_csv_audit_under_five_seconds() -> None:
    """Time the real parse, validation, join, classification and summary path."""
    catalog_path = ROOT / "data" / "catalogue.csv"
    fixture = pd.read_csv(ROOT / "data" / "billing_alt_format.csv", dtype=str, keep_default_na=False)
    blocks = []
    for number in range(100):
        block = fixture.copy()
        block["Docket No"] = block["Docket No"].str.strip() + f"-{number:03}"
        blocks.append(block)
    source = pd.concat(blocks, ignore_index=True).to_csv(index=False).encode()
    raw_catalogue = catalog_path.read_bytes()
    mapping = dict(zip(STANDARD_BILLING_SCHEMA, fixture.columns, strict=True))
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")

    start = perf_counter()
    catalogue = inputs.read_upload(raw_catalogue, ".csv")
    billing = inputs.read_upload(source, ".csv")
    cat_errors, catalogue = clean_input.__wrapped__(catalogue, CATALOGUE_MAP, "catalogue")
    bill_errors, billing = clean_input.__wrapped__(billing, mapping, "billing")
    rows, totals, _ = audit_shipments.__wrapped__(catalogue, billing, rates)
    elapsed = perf_counter() - start

    assert not cat_errors and not bill_errors
    assert len(rows) == 50_000 and totals["flagged_count"] == 11_500
    assert totals["total_loss_rs"] == 756_000.0
    print(f"50,000-row uncached CSV audit in {elapsed:.3f} seconds")
    assert elapsed < 5, f"50,000-row audit took {elapsed:.3f}s"
