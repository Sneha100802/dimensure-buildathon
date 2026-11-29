"""Exercise courier presets and equivalent sample uploads."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import audit_shipments, clean_input
from dimensure.ai import map_columns
from dimensure.config import load_courier_presets, load_rate_card
from dimensure.inputs import read_upload
from dimensure.schema import COMBINED_DIMENSIONS, STANDARD_BILLING_SCHEMA


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["billing_alt_format.csv", "billing_alt_format_2.csv"])
def test_both_sample_formats_produce_the_same_audit(filename: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    catalogue = read_upload((ROOT / "data" / "catalogue.csv").read_bytes(), ".csv")
    billing = read_upload((ROOT / "data" / filename).read_bytes(), ".csv")
    mapped = map_columns(billing.head(3), "billing")
    if filename.endswith("_2.csv"):
        assert mapped["mapping"][COMBINED_DIMENSIONS] == "LxWxH"
        assert mapped["mapping"]["charged_weight_kg"] == "Billed Weight (g)"
    cat_problems, catalogue = clean_input.__wrapped__(catalogue, {field: field for field in catalogue}, "catalogue")
    bill_problems, billing = clean_input.__wrapped__(billing, mapped["mapping"], "billing")
    assert not cat_problems and not bill_problems
    assert list(billing) == list(STANDARD_BILLING_SCHEMA)
    assert billing.loc[2, "charged_weight_kg"] == 0.5
    results, summary, _ = audit_shipments.__wrapped__(catalogue, billing, rates)
    assert len(results) == 500
    assert summary["flagged_count"] == 115
    assert summary["total_loss_rs"] == 7560


def test_combined_dimensions_validation_and_mixed_weight_units(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    billing = read_upload((ROOT / "data" / "billing_alt_format_2.csv").read_bytes(), ".csv").iloc[:3].copy()
    mapped = map_columns(billing, "billing")["mapping"]
    billing["LxWxH"] = ["24 × 19 × 3 cm", "17 CM X 7 CM X 6 CM", "31x24x5"]
    billing["Billed Weight (g)"] = ["500", "0.75 kg", "1,500 grams"]
    problems, cleaned = clean_input.__wrapped__(billing, mapped, "billing")
    assert not problems
    assert cleaned["charged_weight_kg"].tolist() == [0.5, 0.75, 1.5]
    assert cleaned["carrier_height_cm"].tolist() == [3.0, 6.0, 5.0]
    billing.loc[3, "LxWxH"] = "17x7"
    errors, _ = clean_input.__wrapped__(billing, mapped, "billing")
    assert errors == ["Use length × width × height in cm at index [3]."]
    billing.loc[3, "LxWxH"] = "17x7x-6"
    errors, _ = clean_input.__wrapped__(billing, mapped, "billing")
    assert errors == ["Negative values in carrier_height_cm at index [3]."]


def test_streamlit_preset_edits_and_second_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    presets = load_courier_presets(ROOT / "config" / "couriers.yaml")
    assert len(presets) == 3
    preset = presets["Large parcel example"]
    app = AppTest.from_file(ROOT / "app.py", default_timeout=25).run()
    app.selectbox(key="courier_preset").select("Large parcel example").run()
    assert [app.number_input(key=key).value for key in ("rate_divisor", "rate_slab", "rate_amount")] == [
        preset.volumetric_divisor, preset.slab_kg, preset.rate_per_slab,
    ]
    app.number_input(key="rate_amount").set_value(71.0).run()
    app.button(key="load_second_sample").click().run()
    assert not app.exception
    assert app.number_input(key="rate_amount").value == 71.0
    assert next(widget.value for widget in app.selectbox if widget.label == "Billing box dimensions") == (
        "Combined L × W × H column"
    )
    assert not app.get("plotly_chart")
    app.selectbox(key="courier_preset").select("Default audit rates").run()
    next(button for button in app.button if button.label == "Confirm mapping and audit").click().run()
    assert not app.exception and not app.error
    metrics = next(el.proto.body for el in app.get("html") if '<div class="metric-grid">' in el.proto.body)
    assert "Rs. 7,560.00" in metrics and ">115<" in metrics
