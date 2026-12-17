"""The four docstyle catalogs (S051): loading, normalization and identity.

Separate from ``docstyle.py`` so the metric configuration loader
(``text_metrics.load_metric_configuration``) can bind the catalog identities
without importing the evaluator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docspectra_capstone.artifacts import sha256_json
from docspectra_capstone.contracts import MetricCatalogIdentity


class DocstyleCatalogError(ValueError):
    """Raised when a docstyle catalog is missing, malformed or mis-counted."""


DOCSTYLE_CATALOG_FILES = {
    "vagueness": "docstyle_vagueness_v1.json",
    "constraint": "docstyle_constraint_v1.json",
    "pronoun": "docstyle_pronouns_v1.json",
    "imperative": "docstyle_imperatives_v1.json",
}
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'"})


@dataclass(frozen=True)
class DocstyleCatalog:
    name: str
    version: str
    entries: tuple[str, ...]
    metadata: dict[str, Any]
    identity: MetricCatalogIdentity


@dataclass(frozen=True)
class DocstyleCatalogs:
    vagueness: DocstyleCatalog
    constraint: DocstyleCatalog
    pronoun: DocstyleCatalog
    imperative: DocstyleCatalog

    @property
    def identities(self) -> dict[str, MetricCatalogIdentity]:
        return {
            "docstyle_vagueness_catalog": self.vagueness.identity,
            "docstyle_constraint_catalog": self.constraint.identity,
            "docstyle_pronoun_catalog": self.pronoun.identity,
            "docstyle_imperative_catalog": self.imperative.identity,
        }


def _catalog_path(name: str) -> Path:
    return Path(__file__).resolve().parent / "catalogs" / name


def _normalize_marker(value: str) -> str:
    return " ".join(value.translate(_APOSTROPHES).casefold().split())


def load_docstyle_catalog(path: Path) -> DocstyleCatalog:
    """Load one docstyle catalog (printed order kept; identity over the normalized entries)."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DocstyleCatalogError(f"invalid docstyle catalog: {path}") from error
    if not isinstance(payload, dict) or set(payload) != {"catalog_name", "catalog_version", "entries", "metadata"}:
        raise DocstyleCatalogError(f"invalid docstyle catalog shape: {path}")
    name, version, raw_entries, metadata = (
        payload["catalog_name"], payload["catalog_version"], payload["entries"], payload["metadata"])
    if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
        raise DocstyleCatalogError(f"invalid docstyle catalog identity: {path}")
    if not isinstance(raw_entries, list) or not raw_entries or not isinstance(metadata, dict):
        raise DocstyleCatalogError(f"invalid docstyle catalog entries: {path}")
    entries = tuple(_normalize_marker(item) for item in raw_entries if isinstance(item, str) and item.strip())
    if len(entries) != len(raw_entries) or len(set(entries)) != len(entries):
        raise DocstyleCatalogError(f"docstyle catalog entries must be distinct non-empty strings: {path}")
    printed = metadata.get("printed_entry_count")
    if printed is not None and printed != len(entries):
        raise DocstyleCatalogError(f"docstyle catalog entry count does not match its transcription: {path}")
    identity = MetricCatalogIdentity(
        catalog_name=name, catalog_version=version,
        content_hash=sha256_json({"catalog_name": name, "catalog_version": version, "entries": sorted(entries)}),
        entry_count=len(entries),
    )
    return DocstyleCatalog(name=name, version=version, entries=entries, metadata=metadata, identity=identity)


def load_docstyle_catalogs() -> DocstyleCatalogs:
    return DocstyleCatalogs(**{
        key: load_docstyle_catalog(_catalog_path(name)) for key, name in DOCSTYLE_CATALOG_FILES.items()
    })
