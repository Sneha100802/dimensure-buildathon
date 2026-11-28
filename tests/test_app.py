"""Exercise the Streamlit sample workflow without a Gemini key."""

from io import BytesIO
import json
from pathlib import Path

from pypdf import PdfReader
import pytest
from streamlit.testing.v1 import AppTest


def test_sample_audit_generates_offline_claim_and_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=25).run()
    assert not app.exception
    assert not app.get("plotly_chart")

    app.button(key="load_sample").click().run()
    assert not app.exception
    mapping_html = [element.proto.body for element in app.get("html")]
    assert sum('>Offline mode</span>' in body for body in mapping_html) == 2
    next(button for button in app.button if button.label == "Confirm mapping and audit").click().run()

    assert not app.exception
    assert not app.error
    metrics = next(element.proto.body for element in app.get("html") if '<div class="metric-grid">' in element.proto.body)
    assert all(value in metrics for value in ("500", "115", "Rs. 7,560.00", "Rs. 1,880.00", "Rs. 5,680.00"))
    assert len(app.get("plotly_chart")) == 2
    chart = json.loads(app.get("plotly_chart")[1].proto.spec)
    assert chart["layout"]["xaxis"]["range"] == [0, 4896.0]
    assert chart["data"][0]["text"] == ["Rs. 520.00", "Rs. 1,360.00", "Rs. 1,600.00", "Rs. 4,080.00"]
    advice = next(element.value for element in app.dataframe if "Recommended action" in element.value).set_index("SKU")
    assert advice.loc["ELE-01"].to_dict() == {
        "Issue": "Oversized packaging", "Recommended action": "Use a 12 × 10 × 3 cm right-sized box.",
        "Saving per parcel": 102.0, "Estimated saving per month": 2040.0,
    }
    assert advice.loc["APP-01", "Recommended action"] == "Update catalogue dimensions to 32 × 25 × 6 cm."
    assert any("SKU ELE-01 had 20 affected parcels" in element.proto.body for element in app.get("html"))

    app.text_input(key="shipment_search").set_value("AWB000000019").run()
    findings_table = next(element for element in app.dataframe if "Bucket" in element.value)
    table_key = findings_table.proto.id.rsplit("-", 1)[-1]
    app.session_state[table_key] = {"selection": {"rows": [0], "columns": [], "cells": []}}
    app.run()
    assert not app.exception
    figures = app.get("plotly_chart")
    assert len(figures) == 3
    box_spec = json.loads(figures[-1].proto.spec)
    assert box_spec["layout"]["xaxis"]["scaleanchor"] == "y"
    assert [item["text"] for item in box_spec["layout"]["annotations"]] == [
        "<b>Billed box</b><br>29 × 21 × 12 cm",
        "<b>Right-sized box</b><br>12 × 10 × 3 cm",
    ]
    assert any("to just under 7,308. The audit rate card uses 5,000." in item.value for item in app.caption)

    app.text_input(key="shipment_search").set_value("AWB000000005").run()
    findings_table = next(element for element in app.dataframe if "Bucket" in element.value)
    app.session_state[findings_table.proto.id.rsplit("-", 1)[-1]] = {
        "selection": {"rows": [0], "columns": [], "cells": []}
    }
    app.run()
    assert any("volumetric divisor were about 4,060 or lower. The audit rate card uses 5,000." in item.value
               for item in app.caption)

    app.button(key="generate_dispute").click().run()
    assert not app.exception
    preview = next(element.proto.body for element in app.get("html") if 'class="letter-preview"' in element.proto.body)
    assert "Please issue a credit of Rs. 1,880.00" in preview
    pdf = PdfReader(BytesIO(app.session_state["claim_pdf"][1]))
    first_page = pdf.pages[0].extract_text()
    assert "Please issue a credit of Rs. 1,880.00" in first_page
    assert sum('>Offline mode</span>' in element.proto.body for element in app.get("html")) == 4
    assert {element.proto.label for element in app.get("download_button")} == {
        "Download dispute PDF", "Export findings CSV", "Export findings Excel",
    }
