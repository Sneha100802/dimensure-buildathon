"""Gemini tests with a mocked client and real offline fixture data."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from google.genai import errors

from dimensure import ai
from dimensure.classify import summarise_findings


ALTERNATE_MAPPING = {
    "awb": "Docket No",
    "order_id": "Order Ref",
    "sku": "Item Code",
    "date": "Ship Date",
    "charged_weight_kg": "Charged Wt (kg)",
    "charged_amount": "Freight",
    "carrier_length_cm": "Box L (cm)",
    "carrier_width_cm": "Box W (cm)",
    "carrier_height_cm": "Box H (cm)",
}
CLAIM = {
    "rows": [
        {
            "awb": "AWB00112233",
            "expected_weight_kg": 0.5,
            "charged_weight_kg": 1.5,
            "expected_amount": 40.0,
            "charged_amount": 120.0,
            "loss_rs": 80.0,
        }
    ],
    "total_refund_rs": 80.0,
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Mock the SDK and isolate cache and key from the developer's environment."""
    constructor = MagicMock()
    monkeypatch.setattr(ai.genai, "Client", constructor)
    monkeypatch.setattr(ai, "CACHE_DIR", tmp_path / ".cache")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return constructor


@pytest.fixture
def alternate() -> pd.DataFrame:
    """Read the existing carrier export with renamed and inconsistent fields."""
    return pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "billing_alt_format.csv")


def test_mapping_online_json_prompt_samples_and_cache(client: MagicMock, alternate: pd.DataFrame) -> None:
    generate = client.return_value.__enter__.return_value.models.generate_content
    answer = {"mapping": ALTERNATE_MAPPING, "confidence": dict.fromkeys(ALTERNATE_MAPPING, 0.88)}
    generate.return_value = SimpleNamespace(text=json.dumps(answer))

    assert ai.map_columns(alternate, "billing") == {**answer, "source": "gemini"}
    assert ai.map_columns(alternate, "billing") == {**answer, "source": "gemini"}
    generate.assert_called_once()
    options = client.call_args.kwargs["http_options"]
    assert options.timeout == 15000
    assert options.retry_options.attempts == 1
    assert client.call_args.kwargs["api_key"] == "test-key"
    request = generate.call_args.kwargs
    assert request["model"] == "gemini-3.1-flash-lite"
    assert request["config"].response_mime_type == "application/json"
    config = request["config"]
    assert config.response_schema is None and config.response_json_schema is None
    assert all(field in config.system_instruction for field in ALTERNATE_MAPPING)
    example = config.system_instruction.split("Abbreviated example for shape only: ", 1)[1].split(". Treat ")[0]
    assert json.loads(example) == {
        "mapping": {"awb": "Example upload header"}, "confidence": {"awb": 0.94}
    }
    payload = json.loads(request["contents"])
    assert payload["columns"] == alternate.columns.tolist()
    assert len(payload["sample_rows"]) == 3
    assert set(payload) == {"columns", "sample_rows"}
    assert len(list(ai.CACHE_DIR.glob("*.json"))) == 1

    changed_sample = alternate.copy()
    changed_sample.loc[0, "Docket No"] = "changed"
    assert ai.map_columns(changed_sample, "billing") == {**answer, "source": "gemini"}
    assert generate.call_count == 2


def test_offline_mapping_maps_fixture_and_reports_missing_required(
    client: MagicMock, alternate: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    result = ai.map_columns(alternate, "billing")
    assert result["source"] == "offline"
    assert result["mapping"] == ALTERNATE_MAPPING
    assert set(result["confidence"]) == set(ALTERNATE_MAPPING)
    with pytest.raises(ai.ColumnMappingError, match="charged_amount"):
        ai.map_columns(alternate.drop(columns="Freight"), "billing")
    client.assert_not_called()


def test_offline_catalogue_mapping_uses_fuzzy_match_and_rejects_duplicate_headers(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    source = pd.DataFrame(columns=["Item Code", "Product Name", "Lenght", "Width", "Height", "Actual Wt"])
    result = ai.map_columns(source, "catalogue")
    assert result["mapping"]["length_cm"] == "Lenght"
    assert 0.8 <= result["confidence"]["length_cm"] < 0.97
    with pytest.raises(ai.ColumnMappingError, match="unique"):
        ai.map_columns(pd.DataFrame(columns=["name", "name"]), "catalogue")
    client.assert_not_called()


@pytest.mark.parametrize("bad_response", ["syntax", "duplicate", "missing", "confidence", "unknown"])
def test_invalid_response_uses_offline_mapping(
    client: MagicMock, alternate: pd.DataFrame, bad_response: str
) -> None:
    generate = client.return_value.__enter__.return_value.models.generate_content
    mapping = ALTERNATE_MAPPING.copy()
    confidence = dict.fromkeys(mapping, 0.5)
    if bad_response == "duplicate":
        mapping["awb"] = mapping["order_id"]
    elif bad_response == "missing":
        del mapping["awb"]
    elif bad_response == "confidence":
        confidence["awb"] = 2.0
    elif bad_response == "unknown":
        mapping["awb"] = "Unseen Header"
    text = "not JSON" if bad_response == "syntax" else json.dumps(
        {"mapping": mapping, "confidence": confidence}
    )
    generate.return_value = SimpleNamespace(text=text)

    result = ai.map_columns(alternate, "billing")
    assert result["source"] == "offline"
    assert result["mapping"] == ALTERNATE_MAPPING
    assert result["confidence"]["awb"] == 0.97
    generate.assert_called_once()
    assert list(ai.CACHE_DIR.glob("*.json")) == []


@pytest.mark.parametrize("status", [429, 503])
def test_retryable_error_backs_off_then_falls_back(
    client: MagicMock, alternate: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    delay = MagicMock()
    monkeypatch.setattr(ai, "sleep", delay)
    generate = client.return_value.__enter__.return_value.models.generate_content
    generate.side_effect = [errors.APIError(status, {"message": "Busy"}), TimeoutError()]

    assert ai.map_columns(alternate, "billing")["mapping"] == ALTERNATE_MAPPING
    assert [call.kwargs["model"] for call in generate.call_args_list] == [
        "gemini-3.1-flash-lite", "gemini-3.5-flash",
    ]
    delay.assert_called_once_with(ai.RETRY_BACKOFF_SECONDS)


def test_timeout_retries_backup_and_dotenv_key_is_used(
    client: MagicMock, alternate: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(ai, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=local-test-key\n", encoding="utf-8")
    generate = client.return_value.__enter__.return_value.models.generate_content
    answer = {"mapping": ALTERNATE_MAPPING, "confidence": dict.fromkeys(ALTERNATE_MAPPING, 0.9)}
    generate.side_effect = [TimeoutError(), SimpleNamespace(text=json.dumps(answer))]

    assert ai.map_columns(alternate, "billing") == {**answer, "source": "gemini"}
    assert client.call_args.kwargs["api_key"] == "local-test-key"
    assert generate.call_args.kwargs["model"] == "gemini-3.5-flash"


def test_findings_send_only_aggregates_and_explain_every_cause(
    client: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    results = pd.DataFrame(
        [
            {"awb": "SENSITIVE-1", "sku": "A", "category": "DUPLICATE", "bucket": "RECOVERABLE", "loss_rs": 40.0},
            {"awb": "SENSITIVE-2", "sku": "BOX-01", "category": "OVERSIZED_BOX", "bucket": "PREVENTABLE",
             "loss_rs": 80.0, "length_cm": 12, "width_cm": 10, "height_cm": 3,
             "carrier_length_cm": 24, "carrier_width_cm": 16, "carrier_height_cm": 10},
        ]
    )
    summary = summarise_findings(results)
    summary["raw_rows"] = results.to_dict("records")
    generate = client.return_value.__enter__.return_value.models.generate_content
    duplicate = {
        "cause": "DUPLICATE", "explanation": "A billing line was repeated. [[EVIDENCE]]",
        "likely_reason": "The AWB was reused.", "recommended_fix": "Request a credit.",
    }
    oversized_box = {
        "cause": "OVERSIZED_BOX", "explanation": "Large packaging increased the charge. [[EVIDENCE]]",
        "likely_reason": "Box sizes vary.", "recommended_fix": "Standardise packaging.",
    }
    answer = {"findings": [duplicate, oversized_box]}
    generate.return_value = SimpleNamespace(text=json.dumps(answer))

    online = ai.explain_findings(summary)
    assert online["source"] == "gemini"
    assert online["findings"][0]["explanation"] == (
        "A billing line was repeated. The audit found 1 duplicate AWB charge totalling Rs. 40.00."
    )
    evidence = "SKU BOX-01 had 1 affected parcel, with declared 12 × 10 × 3 cm and average billed box 24 × 16 × 10 cm."
    assert evidence in online["findings"][1]["explanation"]
    assert "Average loss was Rs. 80.00 per parcel and Rs. 80.00 in total." in online["findings"][1]["explanation"]
    request = generate.call_args.kwargs
    payload = json.loads(request["contents"])
    assert set(payload) == {"by_cause", "top_offending_skus"}
    assert payload["by_cause"]["DUPLICATE"] == {"flagged_count": 1, "loss_rs": 40.0}
    assert payload["by_cause"]["OVERSIZED_BOX"]["skus"][0]["sku"] == "BOX-01"
    assert payload["by_cause"]["OVERSIZED_BOX"]["skus"][0]["average_loss_rs"] == 80.0
    assert "SENSITIVE" not in request["contents"]
    assert "never calculate or invent figures" in request["config"].system_instruction
    example = json.loads(request["config"].system_instruction.split("Example: ", 1)[1])
    assert set(example["findings"][0]) == set(duplicate)

    (next(ai.CACHE_DIR.glob("*.json"))).write_text("bad cached JSON", encoding="utf-8")
    invented = {**duplicate, "explanation": "The claim is worth Rs. 900. [[EVIDENCE]]"}
    generate.return_value = SimpleNamespace(text=json.dumps({"findings": [invented, oversized_box]}))
    result = ai.explain_findings(summary)
    assert result["source"] == "offline"
    fallback = result["findings"]
    assert {item["cause"] for item in fallback} == {"DUPLICATE", "OVERSIZED_BOX"}
    assert "900" not in fallback[0]["explanation"]
    assert "1 duplicate AWB charge totalling Rs. 40.00" in fallback[0]["explanation"]
    assert evidence in fallback[1]["explanation"]
    assert "DUPLICATE.explanation cited figures absent from the audit evidence: ['900']" in caplog.text


def test_findings_keeps_gemini_advice_when_it_echoes_supplied_numbers(client: MagicMock) -> None:
    generate = client.return_value.__enter__.return_value.models.generate_content
    generate.return_value = SimpleNamespace(text=json.dumps({"findings": [{
        "cause": "CARRIER_ERROR",
        "explanation": "Thirty parcels were billed at the expected divisor of 2,880 and cost Rs. 1360.",
        "likely_reason": "The billing system may use a different conversion.",
        "recommended_fix": "Ask the carrier for a copy of its slab calculation.",
    }]}))
    result = ai.explain_findings({"by_cause": {"CARRIER_ERROR": {
        "flagged_count": 30, "loss_rs": 1360.0, "most_common_implied_divisor": 2880, "extra_slab_count": 26,
    }}})
    assert result["source"] == "gemini"
    finding = result["findings"][0]
    assert "30 flagged shipments was Rs. 1,360.00" in finding["explanation"]
    assert "minimum divisor consistent with those charges was 2,880" in finding["explanation"]
    assert "expected divisor" not in finding["explanation"]
    assert finding["recommended_fix"] == "Ask the carrier for a copy of its slab calculation."


def test_findings_logs_json_schema_failure(client: MagicMock, caplog: pytest.LogCaptureFixture) -> None:
    generate = client.return_value.__enter__.return_value.models.generate_content
    generate.return_value = SimpleNamespace(text='{"findings": [')
    result = ai.explain_findings({"by_cause": {"DUPLICATE": {"flagged_count": 5, "loss_rs": 520.0}}})
    assert result["source"] == "offline"
    assert "JSON/schema validation failed" in caplog.text
    assert "Invalid JSON" in caplog.text


def test_dispute_online_inserts_values_locally_and_reuses_template(client: MagicMock) -> None:
    generate = client.return_value.__enter__.return_value.models.generate_content
    generate.return_value = SimpleNamespace(text=json.dumps({
        "template": "Dear Billing Team,\n\nPlease review these charges.\n\n[[SHIPMENTS]]\n\n"
                    "Please refund [[TOTAL_REFUND]].\n\nSincerely,\nThe Seller",
    }))
    result = ai.dispute_letter(CLAIM)
    assert result["source"] == "gemini"
    letter = result["letter"]
    assert "Dear Billing Team" in letter
    assert "AWB AWB00112233" in letter
    assert "Expected 0.5 kg, Rs. 40.00" in letter
    assert "Charged 1.5 kg, Rs. 120.00" in letter
    assert "Please refund Rs. 80.00." in letter
    assert set(json.loads(generate.call_args.kwargs["contents"]).values()) == {
        "[[SHIPMENTS]]", "[[TOTAL_REFUND]]",
    }
    instruction = generate.call_args.kwargs["config"].system_instruction
    example = json.loads(instruction.split("Example: ", 1)[1])
    assert set(example) == {"template"}
    assert "[[SHIPMENTS]]" in example["template"] and "[[TOTAL_REFUND]]" in example["template"]
    assert "Rs. 12,34,567.89" in ai.dispute_letter({**CLAIM, "total_refund_rs": 1234567.89})["letter"]
    generate.assert_called_once()


@pytest.mark.parametrize(
    "template",
    [
        "Please refund [[TOTAL_REFUND]].",
        "Please refund Rs. 900 for [[SHIPMENTS]] totalling [[TOTAL_REFUND]].",
        "Please refund fifty rupees for [[SHIPMENTS]] totalling [[TOTAL_REFUND]].",
    ],
)
def test_dispute_invalid_template_uses_fixed_letter(client: MagicMock, template: str) -> None:
    generate = client.return_value.__enter__.return_value.models.generate_content
    generate.return_value = SimpleNamespace(text=json.dumps({"template": template}))
    result = ai.dispute_letter(CLAIM)
    assert result["source"] == "offline"
    letter = result["letter"]
    assert "Dear Courier Billing Team" in letter
    assert "Please issue a credit of Rs. 80.00" in letter
    assert "[[" not in letter
