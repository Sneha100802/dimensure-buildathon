"""Tests for reading and rejecting rate card files."""

from pathlib import Path

import pytest
import yaml

from dimensure.config import RateCard, load_rate_card


def test_load_project_rate_card() -> None:
    path = Path(__file__).resolve().parents[1] / "config" / "rate_card.yaml"
    assert load_rate_card(path) == RateCard(5000, 0.5, 40, "INR")


def test_missing_rate_card_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_rate_card(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("contents", "message"),
    [("[1, 2]", "YAML mapping"), ("{", "Invalid rate card YAML"), ("{}", "missing: volumetric_divisor")],
)
def test_invalid_rate_card_structure(tmp_path: Path, contents: str, message: str) -> None:
    path = tmp_path / "rates.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_rate_card(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("volumetric_divisor", 0),
        ("slab_kg", -0.5),
        ("slab_kg", float("inf")),
        ("rate_per_slab", True),
        ("rate_per_slab", "forty"),
        ("currency", "USD"),
    ],
)
def test_invalid_rate_card_values(tmp_path: Path, field: str, value: object) -> None:
    rates = {"volumetric_divisor": 5000, "slab_kg": 0.5, "rate_per_slab": 40, "currency": "INR"}
    rates[field] = value
    path = tmp_path / "rates.yaml"
    path.write_text(yaml.safe_dump(rates), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_rate_card(path)
