"""Keep the developer's local mapping history out of the test suite."""

import pytest

from dimensure import mapping_memory


@pytest.fixture(autouse=True)
def isolated_mapping_memory(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(mapping_memory, "MAPPINGS_PATH", tmp_path / ".cache" / "mappings.json")
