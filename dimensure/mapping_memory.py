"""Local storage for confirmed column assignments."""

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .schema import STANDARD_CATALOGUE_SCHEMA, billing_mapping_fields


MAPPINGS_PATH = Path(os.environ.get("DIMENSURE_AI_CACHE_DIR") or Path(__file__).resolve().parents[1] / ".cache") / "mappings.json"
_write_lock = Lock()
logger = logging.getLogger(__name__)


def mapping_key(headers: Sequence[str], kind: str, combined_dimensions: bool = False) -> str:
    """Hash the sorted headers, file kind, and applicable dimension layout."""
    mode = combined_dimensions if kind == "billing" else None
    identity = json.dumps([sorted(headers), kind, mode], ensure_ascii=False)
    return sha256(identity.encode("utf-8")).hexdigest()


def _read_mappings() -> dict[str, dict[str, str]]:
    """Treat a missing or damaged cache file as having no saved mappings."""
    try:
        entries = json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        logger.warning("Column mapping memory could not be read. Using the usual mapping flow.")
        return {}
    if not isinstance(entries, dict):
        return {}
    return {
        key: mapping
        for key, mapping in entries.items()
        if isinstance(mapping, dict) and all(isinstance(value, str) for value in mapping.values())
    }


def _matches_schema(
    mapping: Mapping[str, str], headers: Sequence[str], kind: str, combined_dimensions: bool,
) -> bool:
    """Check that each expected field uses a different header in the upload."""
    fields = billing_mapping_fields(combined_dimensions) if kind == "billing" else STANDARD_CATALOGUE_SCHEMA
    return set(mapping) == set(fields) and set(mapping.values()).issubset(headers) and len(set(mapping.values())) == len(mapping)


def load_mapping(headers: Sequence[str], kind: str, combined_dimensions: bool = False) -> dict[str, str] | None:
    """Return a saved mapping when it still fits the current schema."""
    mapping = _read_mappings().get(mapping_key(headers, kind, combined_dimensions))
    if mapping is not None and _matches_schema(mapping, headers, kind, combined_dimensions):
        return mapping
    return None


def save_mapping(
    headers: Sequence[str], kind: str, mapping: Mapping[str, str], combined_dimensions: bool = False,
) -> bool:
    """Merge a confirmed mapping into the cache and replace the JSON atomically."""
    if not _matches_schema(mapping, headers, kind, combined_dimensions):
        return False
    with _write_lock:
        entries = _read_mappings()
        entries[mapping_key(headers, kind, combined_dimensions)] = dict(mapping)
        temporary: Path | None = None
        try:
            MAPPINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=MAPPINGS_PATH.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump(entries, file, ensure_ascii=False, indent=2)
            temporary.replace(MAPPINGS_PATH)
            return True
        except OSError:
            logger.warning("Column mapping memory could not be saved.")
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
