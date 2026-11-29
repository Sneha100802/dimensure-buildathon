"""Test local PDF extraction, mocked transcription, and the review gate."""

from io import BytesIO
import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
from PIL import Image
import pytest
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle
from streamlit.testing.v1 import AppTest

from dimensure import ai
from dimensure.extract import MAX_DOCUMENT_MB, extract_billing, extraction_flags
from dimensure.inputs import UploadError


ROOT = Path(__file__).resolve().parents[1]
HEADERS = ["Docket No", "Order Ref", "Item Code", "Ship Date", "Charged Wt (kg)", "Freight", "LxWxH"]
CELLS = ["00021", "ORD-1", "ELE-01", "2026-10-01", "1.00 kg", "Rs. 80.00", "12x10x3"]


@pytest.fixture
def png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (50, 50), "white").save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def text_pdf() -> bytes:
    buffer = BytesIO()
    doc = Canvas(buffer)
    table = Table([HEADERS, CELLS], style=TableStyle([("GRID", (0, 0), (-1, -1), 1, "black")]))
    table.wrapOn(doc, 500, 700)
    table.drawOn(doc, 40, 700)
    doc.save()
    return buffer.getvalue()


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setenv("GEMINI_API_KEY", "mock-billing-key")
    mock = MagicMock()
    monkeypatch.setattr(ai.genai, "Client", mock)
    return mock


def test_pdf_table_extracted_locally(text_pdf: bytes, gemini: MagicMock) -> None:
    bill = extract_billing(text_pdf, ".pdf")
    assert bill.frame.columns.tolist() == HEADERS
    assert bill.frame.iloc[0].tolist() == CELLS
    assert bill.confidence is None
    gemini.assert_not_called()


@pytest.mark.parametrize("suffix", [".png", ".pdf"])
def test_mocked_vision_preserves_printed_strings_and_confidence(png: bytes, suffix: str, gemini: MagicMock) -> None:
    content, mime = png, "image/png"
    if suffix == ".pdf":
        buffer = BytesIO()
        doc = Canvas(buffer)
        doc.drawImage(ImageReader(BytesIO(png)), 30, 500)
        doc.save()
        content, mime = buffer.getvalue(), "application/pdf"
    generate = gemini.return_value.__enter__.return_value.models.generate_content
    generate.return_value.text = json.dumps({"headers": HEADERS, "rows": [{"cells": CELLS, "confidence": 0.72}]})
    bill = extract_billing(content, suffix)
    assert bill.frame.iloc[0].tolist() == CELLS
    assert bill.confidence == (0.72,)
    assert gemini.call_args.kwargs["http_options"].timeout == 15000
    request = generate.call_args.kwargs
    assert request["model"] == ai.GEMINI_MODELS[0]
    assert request["contents"][0].inline_data.mime_type == mime
    assert request["contents"][0].inline_data.data == content
    assert request["config"].response_mime_type == "application/json"
    assert request["config"].response_schema is None


@pytest.mark.parametrize("reply", [
    "not json", '{"headers":["AWB","Freight"],"rows":[{"cells":["1","2"],"confidence":2}]}',
    '{"headers":["AWB","Freight"],"rows":[{"cells":["1","2","3"],"confidence":0.7}]}',
    '{"headers":["AWB","Freight"],"rows":[{"cells":["001",40],"confidence":0.7}]}',
])
def test_invalid_vision_output_uses_friendly_fallback(png: bytes, gemini: MagicMock, reply: str) -> None:
    gemini.return_value.__enter__.return_value.models.generate_content.return_value.text = reply
    with pytest.raises(UploadError, match="CSV or Excel"):
        extract_billing(png, ".png")


def test_api_failure_tries_backup_then_falls_back(png: bytes, gemini: MagicMock) -> None:
    generate = gemini.return_value.__enter__.return_value.models.generate_content
    generate.side_effect = TimeoutError("offline")
    with pytest.raises(UploadError, match="CSV or Excel"):
        extract_billing(png, ".png")
    assert [call.kwargs["model"] for call in generate.call_args_list] == list(ai.GEMINI_MODELS)


def test_no_key_and_document_limits(png: bytes, gemini: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    with pytest.raises(UploadError, match="CSV or Excel"):
        extract_billing(png, ".png")
    with pytest.raises(UploadError, match="8 MB"):
        extract_billing(bytes(MAX_DOCUMENT_MB * 1024**2 + 1), ".png")
    buffer = BytesIO()
    doc = Canvas(buffer)
    for _ in range(6):
        doc.showPage()
    doc.save()
    with pytest.raises(UploadError, match="at most 5 pages"):
        extract_billing(buffer.getvalue(), ".pdf")
    gemini.assert_not_called()


def test_review_flags_invalid_cells_and_low_confidence() -> None:
    frame = pd.DataFrame([
        ["", "bad", "-7", "3x2x-1"], ["0001", "1,250 g", "Rs. 1,200.00", "3x2x1"],
        ["0002", "-1 kg", "oops", "unknown"],
    ], columns=["Docket No", "Charged Wt (kg)", "Freight", "LxWxH"])
    flags = extraction_flags(frame, (0.4, 0.8, 0.95))
    assert flags["Low confidence"].tolist() == [True, False, False]
    assert flags["Missing AWB"].tolist() == [True, False, False]
    for column in ("Charged Wt (kg)", "Freight", "LxWxH"):
        assert flags[f"Invalid {column}"].tolist() == [True, False, True]


def test_extracted_values_require_confirmation_before_mapping(text_pdf: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    from dimensure import extract

    monkeypatch.setenv("GEMINI_API_KEY", " ")
    open_pdf = MagicMock(wraps=extract.pdfplumber.open)
    monkeypatch.setattr(extract.pdfplumber, "open", open_pdf)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=25).run()
    app.file_uploader(key="file_catalogue_0").upload("catalogue.csv", (ROOT / "data" / "catalogue.csv").read_bytes())
    app.file_uploader(key="file_billing_0").upload("bill.pdf", text_pdf)
    app.run()
    assert not any(button.label == "Confirm mapping and audit" for button in app.button)
    app.button(key="extract_billing_document").click().run()
    assert not app.exception
    assert any("Check the numbers" in warning.value for warning in app.warning)
    assert not any(button.label == "Confirm mapping and audit" for button in app.button)
    assert any("Initial review" in table.value for table in app.dataframe)
    app.run()
    open_pdf.assert_called_once()
    app.button(key="confirm_extracted_billing").click().run()
    assert not app.exception
    next(button for button in app.button if button.label == "Confirm mapping and audit").click().run()
    assert not app.error
    assert any("Source: extracted from image/PDF, verified by user" == caption.value for caption in app.caption)


def test_invalid_extracted_cells_must_be_corrected_before_confirmation(png: bytes, gemini: MagicMock) -> None:
    bad_cells = ["", *CELLS[1:4], "oops", "-40", CELLS[-1]]
    generate = gemini.return_value.__enter__.return_value.models.generate_content
    generate.return_value.text = json.dumps({"headers": HEADERS, "rows": [{"cells": bad_cells, "confidence": 0.5}]})
    app = AppTest.from_file(ROOT / "app.py", default_timeout=25).run()
    app.file_uploader(key="file_catalogue_0").upload("catalogue.csv", (ROOT / "data" / "catalogue.csv").read_bytes())
    app.file_uploader(key="file_billing_0").upload("bill.png", png)
    app.run().button(key="extract_billing_document").click().run()
    assert not app.exception
    assert app.button(key="confirm_extracted_billing").disabled
    editor = next(table for table in app.dataframe if "Initial review" in table.value)
    assert editor.value.loc[0, "Initial review"] == "Low confidence · Missing AWB · Invalid Charged Wt (kg) · Invalid Freight"
    editor_key = editor.proto.id.split("-", 2)[2]
    app.session_state[editor_key] = {
        "edited_rows": {"0": {"Docket No": CELLS[0], "Charged Wt (kg)": CELLS[4], "Freight": CELLS[5]}},
        "deleted_rows": [], "added_rows": [],
    }
    app.run()
    assert not app.button(key="confirm_extracted_billing").disabled
    generate.assert_called_once()
