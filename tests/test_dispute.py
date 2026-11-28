"""Reopen the generated claim PDF, CSV, and Excel files with independent readers."""

import csv
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path

from openpyxl import load_workbook
import pandas as pd
import pytest
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4

from dimensure.ai import dispute_letter
from dimensure.classify import classify_shipments
from dimensure.config import load_rate_card
from dimensure.dispute import (
    SellerDetails,
    export_findings_csv,
    export_findings_excel,
    generate_dispute_pdf,
    summarise_recoverable_rows,
)
from dimensure.formatting import DUPLICATE_CHARGE_NOTE, format_rupees


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    """Generate report inputs from the standard synthetic billing and catalogue files."""
    root = Path(__file__).resolve().parents[1]
    billing = pd.read_csv(root / "data" / "billing.csv")
    catalogue = pd.read_csv(root / "data" / "catalogue.csv")
    return classify_shipments(
        billing.merge(catalogue, on="sku", how="left", validate="many_to_one"),
        load_rate_card(root / "config" / "rate_card.yaml"),
    )


def test_claim_summary_prepares_values_for_offline_letter(
    results: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    claim = summarise_recoverable_rows(results)
    assert len(claim["rows"]) == 35
    assert claim["total_refund_rs"] == 1880
    first = claim["rows"][0]
    assert first == {
        "awb": "AWB000000005", "date": "2026-10-01", "declared_weight_kg": 2.5,
        "expected_weight_kg": 2.5, "charged_weight_kg": 3.5,
        "expected_amount": 200.0, "charged_amount": 280.0, "loss_rs": 80.0,
        "duplicate_charge": False,
    }
    duplicate_result = results.loc[results["category"].eq("DUPLICATE")].iloc[0]
    duplicate = next(row for row in claim["rows"] if row["awb"] == duplicate_result.awb)
    assert duplicate["expected_amount"] == 0
    assert duplicate["expected_weight_kg"] is None
    assert duplicate["loss_rs"] == duplicate["charged_amount"]
    assert duplicate["duplicate_charge"] is True
    letter = dispute_letter(claim)["letter"]
    assert "AWB000000005 (2026-10-01) | Declared 2.5 kg" in letter
    assert "Rs. 1,880.00" in letter
    duplicate_line = next(line for line in letter.splitlines() if duplicate["awb"] in line)
    assert DUPLICATE_CHARGE_NOTE in duplicate_line
    assert "Expected Unavailable" not in duplicate_line
    assert duplicate_line.endswith(f"Refund {format_rupees(duplicate['charged_amount'])}")


def test_pdf_labels_duplicate_without_repeating_the_draft_row(
    results: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    duplicate = results.loc[results["category"].eq("DUPLICATE")].head(1)
    claim = summarise_recoverable_rows(duplicate)
    draft = dispute_letter(claim)["letter"]
    reader = PdfReader(BytesIO(generate_dispute_pdf(duplicate, draft=draft)))
    text = " ".join(reader.pages[0].extract_text().split())
    assert text.count(claim["rows"][0]["awb"]) == 1
    assert DUPLICATE_CHARGE_NOTE in text
    assert "Rs. 0.00" not in text
    assert text.count(format_rupees(claim["total_refund_rs"])) == 4


def test_pdf_is_a4_has_editable_seller_fields_and_claim_text(
    results: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "claim.pdf"
    subset = results.loc[results["bucket"].eq("RECOVERABLE")].head(1)
    fields = SellerDetails("River & Co.", "15 Market Road\nPune", "help@example.test", "+91 10001")
    content = generate_dispute_pdf(
        subset, seller_details=fields, explanation="The weight & charge differ.", destination=path,
    )
    assert path.read_bytes() == content
    reader = PdfReader(path)
    assert len(reader.pages) == 1
    assert tuple(map(float, reader.pages[0].mediabox[2:])) == pytest.approx(A4)
    values = {name: field["/V"] for name, field in reader.get_fields().items()}
    assert values == {
        "seller_name": fields.name, "seller_address": fields.address,
        "seller_email": fields.email, "seller_phone": fields.phone,
    }
    widgets = [reference.get_object() for reference in reader.pages[0]["/Annots"]]
    assert {widget["/T"]: widget["/V"] for widget in widgets} == values
    assert all(widget["/Subtype"] == "/Widget" and widget["/AP"]["/N"].get_data() for widget in widgets)
    text = reader.pages[0].extract_text()
    assert "The weight & charge differ." in text
    assert "Total refund requested" in text
    assert "AWB000000005" in text
    assert "2.5 / 2.5" in text and "3.5" in text
    assert all(amount in text for amount in ("Rs. 80.00", "Rs. 200.00", "Rs. 280.00"))

    updated = BytesIO()
    writer = PdfWriter(clone_from=reader)
    writer.update_page_form_field_values(writer.pages[0], {"seller_name": "New Seller"}, auto_regenerate=False)
    writer.write(updated)
    reread = PdfReader(updated)
    assert reread.get_fields()["seller_name"]["/V"] == "New Seller"
    widget = next(
        reference.get_object() for reference in reread.pages[0]["/Annots"]
        if reference.get_object()["/T"] == "seller_name"
    )
    assert widget["/V"] == "New Seller" and widget["/AP"]["/N"].get_data()


def test_long_pdf_repeats_headers_and_keeps_every_awb(results: pd.DataFrame) -> None:
    recoverable = results.loc[results["bucket"].eq("RECOVERABLE")]
    expanded = pd.concat([recoverable] * 4, ignore_index=True)
    expanded["awb"] = [f"CLAIM-{index:04}" for index in range(len(expanded))]
    reader = PdfReader(BytesIO(generate_dispute_pdf(expanded)))
    texts = [page.extract_text() for page in reader.pages]
    assert len(texts) >= 4
    assert "Rs. 7,520.00" in texts[0]
    assert "CLAIM-0000" in texts[0]
    pages_with_rows = [text for text in texts if "CLAIM-" in text]
    assert all("AWB" in text and "Difference" in text for text in pages_with_rows)
    combined = "\n".join(texts)
    assert all(combined.count(awb) == 1 for awb in expanded["awb"])
    assert all(f"Page {number}" in text for number, text in enumerate(texts, start=1))


def test_empty_claim_pdf_keeps_editable_details_and_shows_zero(results: pd.DataFrame) -> None:
    reader = PdfReader(BytesIO(generate_dispute_pdf(results.iloc[:0])))
    assert reader.get_fields()["seller_name"]["/V"] == ""
    text = reader.pages[0].extract_text()
    assert "The audit identified no recoverable charges." in text
    assert "Rs. 0.00" in text


def test_csv_export_reopens_with_all_flagged_rows_and_json_evidence(
    results: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "findings.csv"
    content = export_findings_csv(results, path)
    assert content == path.read_bytes()
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 115
    assert {row["bucket"] for row in rows} == {"RECOVERABLE", "PREVENTABLE"}
    assert sum(float(row["loss_rs"]) for row in rows) == 7560.0
    assert json.loads(rows[0]["evidence"])["audit_complete"] is True
    empty = pd.read_csv(BytesIO(export_findings_csv(results.iloc[:0])))
    assert empty.empty and empty.columns.tolist() == results.columns.tolist()


def test_excel_export_has_separate_sheets_and_typed_cells(
    results: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "findings.xlsx"
    content = export_findings_excel(results, path)
    assert path.read_bytes() == content
    workbook = load_workbook(path)
    assert workbook.sheetnames == ["Recoverable", "Preventable"]
    for sheet, count, total in [("Recoverable", 35, 1880.0), ("Preventable", 80, 5680.0)]:
        worksheet = workbook[sheet]
        headers = [cell.value for cell in worksheet[1]]
        rows = list(worksheet.values)[1:]
        assert len(rows) == count
        assert all(row[headers.index("bucket")] == sheet.upper() for row in rows)
        assert sum(row[headers.index("loss_rs")] for row in rows) == total
        assert isinstance(rows[0][headers.index("date")], datetime)
        assert json.loads(rows[0][headers.index("evidence")])["audit_complete"] is True
    workbook.close()

    empty = load_workbook(BytesIO(export_findings_excel(results.iloc[:0])))
    assert all(sheet.max_row == 1 for sheet in empty.worksheets)
    empty.close()


def test_export_keeps_untrusted_spreadsheet_values_as_text(results: pd.DataFrame) -> None:
    selected = results.loc[results["bucket"].eq("RECOVERABLE")].head(1).copy()
    selected["awb"] = "=1+2"
    content = export_findings_csv(selected).decode("utf-8-sig")
    assert next(csv.DictReader(content.splitlines()))["awb"] == "'=1+2"
    workbook = load_workbook(BytesIO(export_findings_excel(selected)))
    cell = workbook["Recoverable"]["A2"]
    assert cell.value == "=1+2" and cell.data_type == "s"
    workbook.close()
