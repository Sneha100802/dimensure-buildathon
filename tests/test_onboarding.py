"""Check the first-use guidance and downloadable example files."""

import csv
from io import StringIO
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import template_csv
from dimensure.schema import STANDARD_BILLING_SCHEMA, STANDARD_CATALOGUE_SCHEMA


@pytest.mark.parametrize("kind,headers", [
    ("catalogue", STANDARD_CATALOGUE_SCHEMA),
    ("billing", STANDARD_BILLING_SCHEMA),
])
def test_template_csv_has_standard_headers_and_one_example(kind: str, headers: dict) -> None:
    rows = list(csv.reader(StringIO(template_csv(kind).decode("utf-8"))))
    assert rows[0] == list(headers)
    assert len(rows) == 2
    assert len(rows[1]) == len(headers)
    assert all(rows[1])


def test_first_use_guidance_and_missing_file_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    assert not app.exception
    assert [item.label for item in app.get("download_button")] == [
        "Download catalogue template CSV", "Download billing template CSV",
    ]
    assert any("How it works" in item.value for item in app.subheader)
    assert any("Upload files" in item.value for item in app.markdown)
    assert any("New here? Load the sample data" in item.value for item in app.info)
    assert any("product catalogue and courier bill" in item.value for item in app.info)
    help_text = " ".join(item.value for item in app.expander[0].markdown)
    assert "sample rows" in help_text and "scanned PDF" in help_text

    app.run()
    assert not app.exception
    assert not any("New here?" in item.value for item in app.info)

    app.file_uploader(key="file_catalogue_0").upload("catalogue.csv", template_csv("catalogue"))
    app.run()
    assert not app.exception
    assert any("Upload your courier bill" in item.value for item in app.info)
