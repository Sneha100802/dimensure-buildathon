"""Tests for standard input validation and cleanup."""

import pandas as pd

from dimensure.schema import Field, STANDARD_BILLING_SCHEMA, STANDARD_CATALOGUE_SCHEMA, validate_dataframe


def test_clean_catalogue() -> None:
    source = pd.DataFrame(
        {
            "sku": [" 001 "], "name": [" T-shirt "], "length_cm": [" 28.5 "],
            "width_cm": [22], "height_cm": [2], "weight_kg": ["0.18"], "notes": ["keep"],
        }
    )
    original = source.copy()
    problems, cleaned = validate_dataframe(source, STANDARD_CATALOGUE_SCHEMA)

    assert problems == []
    assert cleaned.loc[0].to_dict() == {
        "sku": "001", "name": "T-shirt", "length_cm": 28.5,
        "width_cm": 22.0, "height_cm": 2.0, "weight_kg": 0.18, "notes": "keep",
    }
    pd.testing.assert_frame_equal(source, original)


def test_billing_validation_flags_bad_values_and_keeps_row_labels() -> None:
    source = pd.DataFrame(
        {
            "awb": ["  ", None, " AWB-3 "], "order_id": ["A", "B", "C"],
            "sku": ["001"] * 3, "date": ["2026-01-01", "yesterday", "2026-01-03"],
            "charged_weight_kg": ["heavy", "-2", "1.5"],
            "charged_amount": ["inf", 40, 120], "carrier_length_cm": [25] * 3,
            "carrier_width_cm": [20] * 3,
        },
        index=[4, 7, 9],
    )
    problems, cleaned = validate_dataframe(source, STANDARD_BILLING_SCHEMA)

    assert problems == [
        "Blank awb at index [4, 7].",
        "Invalid dates in date at index [7].",
        "Non-numeric values in charged_weight_kg at index [4].",
        "Negative values in charged_weight_kg at index [7].",
        "Non-numeric values in charged_amount at index [4].",
        "Missing required column: carrier_height_cm.",
    ]
    assert cleaned.loc[[4, 7], "charged_weight_kg"].isna().all()
    assert cleaned.loc[[4, 7], "awb"].isna().all()
    assert pd.isna(cleaned.loc[4, "charged_amount"])
    assert cleaned.loc[9, "awb"] == "AWB-3"
    assert cleaned.loc[9, "date"] == pd.Timestamp("2026-01-03")
    assert cleaned.loc[9, "charged_weight_kg"] == 1.5


def test_optional_columns_and_blank_values() -> None:
    source = pd.DataFrame({"weight": [" ", "0"]})
    schema = {"weight": Field("number", required=False), "name": Field("string", required=False)}
    problems, cleaned = validate_dataframe(source, schema)

    assert problems == []
    assert pd.isna(cleaned.loc[0, "weight"])
    assert cleaned.loc[1, "weight"] == 0
