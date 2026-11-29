"""Exercise the Streamlit sample workflow without a Gemini key."""

from io import BytesIO
import json
from pathlib import Path

from pypdf import PdfReader
import pytest
from streamlit.testing.v1 import AppTest

from dimensure.config import load_rate_card
from scripts.make_multimonth import generate_multimonth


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
    assert not any("Monthly trend" in element.proto.body for element in app.get("html"))
    top = next(element.value for element in app.dataframe if "Main cause" in element.value).set_index("SKU")
    assert top.loc["ELE-01", "Main cause"] == "Oversized packaging"
    assert top.loc["APP-01", "Loss"] == 800.0
    assert top.loc["KIT-04", "Main cause"] == "Carrier billing error +1 more"
    chart = json.loads(app.get("plotly_chart")[1].proto.spec)
    assert chart["layout"]["xaxis"]["range"] == [0, 4896.0]
    assert chart["data"][0]["text"] == ["Rs. 520.00", "Rs. 1,360.00", "Rs. 1,600.00", "Rs. 4,080.00"]
    advice = next(element.value for element in app.dataframe if "Recommended action" in element.value).set_index("SKU")
    assert advice.loc["ELE-01"].to_dict() == {
        "Issue": "Oversized packaging", "Recommended action": "Use the 18 × 15 × 10 cm standard box.",
        "Expected box charge per parcel": 80.0, "Saving per parcel": 62.0, "Estimated saving per month": 1200.0,
    }
    assert advice.loc["APP-01", "Recommended action"] == "Update catalogue dimensions to 32 × 25 × 6 cm."
    assert any("SKU ELE-01 had 20 affected parcels" in element.proto.body for element in app.get("html"))
    assert any("ELE-01" in item.value and "Rs. 80.00 expected charge, Rs. 62.00 saving per parcel, "
               "Rs. 1,200.00 estimated saving per month" in item.value for item in app.caption)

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
        "<b>Right-sized box</b><br>18 × 15 × 10 cm",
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
        "Download dispute PDF", "Export findings CSV", "Export findings Excel", "Download tracker CSV",
    }
    assert next(metric for metric in app.metric if metric.label == "Recovered so far").value == "Rs. 0.00"
    app.session_state["claim_tracker_editor_0"] = {
        "edited_rows": {}, "deleted_rows": [],
        "added_rows": [{"date": "2026-10-01", "awb_count": 1, "amount_claimed": 40.0,
                        "status": "Refunded", "amount_refunded": 20.0}],
    }
    app.run()
    assert next(metric for metric in app.metric if metric.label == "Recovered so far").value == "Rs. 20.00"
    tracker = app.file_uploader(key="claim_tracker_upload")
    tracker.upload("claims.csv", b"date,awb_count,amount_claimed,status,amount_refunded\n2026-10-01,2,80.00,Accepted,40.25\n")
    app.run()
    app.button(key="restore_claim_tracker").click().run()
    assert not app.error
    assert next(metric for metric in app.metric if metric.label == "Recovered so far").value == "Rs. 40.25"
    app.session_state["claim_tracker_editor_1"] = {
        "edited_rows": {"0": {"amount_refunded": 80.0, "status": "Refunded"}},
        "deleted_rows": [], "added_rows": [],
    }
    app.run()
    assert next(metric for metric in app.metric if metric.label == "Recovered so far").value == "Rs. 80.00"
    tracker = app.file_uploader(key="claim_tracker_upload")
    tracker.clear().upload("invalid.csv", b"not_a_tracker\ninvalid\n")
    app.run()
    app.button(key="restore_claim_tracker").click().run()
    assert any("Could not restore the claim tracker" in message.value for message in app.error)
    assert next(metric for metric in app.metric if metric.label == "Recovered so far").value == "Rs. 80.00"

    for key in ("savings_claim_courier_errors", "savings_use_right_sized_boxes", "savings_fix_catalogue_dimensions"):
        assert app.checkbox(key=key).value is True
    impact = next(element.value for element in app.dataframe if "Impact" in element.value).set_index("Impact")
    assert impact["Audited period"].to_dict() == {"Reclaimable or avoidable": 5960, "Exposure": 1600}
    app.checkbox(key="savings_claim_courier_errors").uncheck().run()
    impact = next(element.value for element in app.dataframe if "Impact" in element.value).set_index("Impact")
    assert impact["Audited period"].to_dict() == {"Reclaimable or avoidable": 4080, "Exposure": 1600}

    app.number_input(key="box_padding_cm").set_value(100.0).run()
    assert not app.exception
    advice = next(element.value for element in app.dataframe if "Recommended action" in element.value).set_index("SKU")
    assert advice.loc["ELE-01", "Recommended action"] == "No standard box fits with the selected padding."
    assert advice.loc[["ELE-01"], ["Expected box charge per parcel", "Saving per parcel",
                                 "Estimated saving per month"]].isna().all(axis=None)
    updated_metrics = next(element.proto.body for element in app.get("html")
                           if '<div class="metric-grid">' in element.proto.body)
    assert updated_metrics == metrics


def test_multimonth_upload_shows_stacked_losses_and_monthly_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    root = Path(__file__).resolve().parents[1]
    catalogue, billing, _ = generate_multimonth(load_rate_card(root / "config" / "rate_card.yaml"))
    app = AppTest.from_file(root / "app.py", default_timeout=25).run()
    app.file_uploader(key="file_catalogue_0").upload("catalogue.csv", catalogue.to_csv(index=False).encode())
    app.file_uploader(key="file_billing_0").upload("billing.csv", billing.to_csv(index=False).encode())
    app.run()
    next(button for button in app.button if button.label == "Confirm mapping and audit").click().run()

    assert not app.exception
    assert not app.error
    assert any("Monthly trend" in element.proto.body for element in app.get("html"))
    monthly = next(element.value for element in app.dataframe if "Month" in element.value)
    assert monthly["Month"].tolist() == ["Aug 2026", "Sep 2026", "Oct 2026"]
    chart = json.loads(app.get("plotly_chart")[2].proto.spec)
    assert chart["layout"]["barmode"] == "stack"
    assert [series["name"] for series in chart["data"]] == ["Recoverable", "Preventable"]
    for series in chart["data"]:
        assert series["x"] == monthly["Month"].tolist()
        assert series["y"] == monthly[series["name"]].tolist()
    assert monthly["Total loss"].equals(monthly["Recoverable"] + monthly["Preventable"])
