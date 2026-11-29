"""Exercise confirmed mappings across uploads and damaged cache files."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dimensure import ai, mapping_memory
from dimensure.schema import STANDARD_BILLING_SCHEMA, STANDARD_CATALOGUE_SCHEMA


CATALOGUE_MAPPING = {field: field for field in STANDARD_CATALOGUE_SCHEMA}


def test_save_and_load_stores_only_the_confirmed_column_names() -> None:
    headers = list(CATALOGUE_MAPPING)
    billing = {field: field for field in STANDARD_BILLING_SCHEMA}
    assert mapping_memory.load_mapping(headers, "catalogue") is None
    assert mapping_memory.save_mapping(headers, "catalogue", CATALOGUE_MAPPING)
    assert mapping_memory.save_mapping(list(billing), "billing", billing)
    assert mapping_memory.load_mapping(headers, "catalogue") == CATALOGUE_MAPPING
    assert mapping_memory.load_mapping(list(billing), "billing") == billing
    assert json.loads(mapping_memory.MAPPINGS_PATH.read_text(encoding="utf-8")) == {
        mapping_memory.mapping_key(headers, "catalogue"): CATALOGUE_MAPPING,
        mapping_memory.mapping_key(list(billing), "billing"): billing,
    }


def test_key_uses_sorted_headers_file_kind_and_billing_dimension_mode() -> None:
    headers = ["Billing Weight", "LxWxH", "Tracking Number"]
    separate = mapping_memory.mapping_key(headers, "billing", False)
    assert mapping_memory.mapping_key(list(reversed(headers)), "billing", False) == separate
    assert mapping_memory.mapping_key(headers, "billing", True) != separate
    assert mapping_memory.mapping_key(headers, "catalogue", False) != separate
    assert mapping_memory.mapping_key(headers, "catalogue", False) == mapping_memory.mapping_key(
        headers, "catalogue", True,
    )


def test_corrupt_json_uses_offline_fallback_and_allows_a_fresh_save(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    headers = list(CATALOGUE_MAPPING)
    path = mapping_memory.MAPPINGS_PATH
    path.parent.mkdir()
    path.write_text("{invalid json", encoding="utf-8")
    assert mapping_memory.load_mapping(headers, "catalogue") is None
    assert ai.map_columns(pd.DataFrame(columns=headers), "catalogue")["source"] == "offline"
    assert mapping_memory.save_mapping(headers, "catalogue", CATALOGUE_MAPPING)
    assert mapping_memory.load_mapping(headers, "catalogue") == CATALOGUE_MAPPING


def test_remembered_mapping_skips_gemini_even_when_the_rows_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = MagicMock()
    monkeypatch.setattr(ai.genai, "Client", client)
    changed = {**CATALOGUE_MAPPING, "name": "size name", "sku": "seller code"}
    headers = list(changed.values())
    assert mapping_memory.save_mapping(headers, "catalogue", changed)
    frame = pd.DataFrame([["ROW CONTENT"] * len(headers)], columns=list(reversed(headers)))
    assert ai.map_columns(frame, "catalogue") == {"mapping": changed, "confidence": {}, "source": "remembered"}
    assert "ROW CONTENT" not in mapping_memory.MAPPINGS_PATH.read_text(encoding="utf-8")
    client.assert_not_called()


def test_confirm_mapping_persists_and_marks_a_repeat_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=25).run()
    app.button(key="load_second_sample").click().run()
    assert not mapping_memory.MAPPINGS_PATH.exists()
    next(button for button in app.button if button.label == "Confirm mapping and audit").click().run()
    assert not app.exception and not app.error
    assert mapping_memory.MAPPINGS_PATH.is_file()

    client = MagicMock()
    monkeypatch.setattr(ai.genai, "Client", client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app.button(key="load_second_sample").click().run()
    assert not app.exception
    assert sum(">Remembered mapping</span>" in element.proto.body for element in app.get("html")) == 2
    assert not app.get("plotly_chart")
    client.assert_not_called()
