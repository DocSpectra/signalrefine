"""``pilot.json``: the run's configuration (standard library only; read by host and capsule).

``init`` writes it with the S053 fixed decisions for the pilot repository;
the user fills ``assist_models`` and ``reviewers`` before ``preflight-fetch``.
The experiment record embeds the file verbatim (it is the tracked
reproduction input; the run root itself stays untracked).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker import PILOT_SCHEMA
from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json, write_json

PILOT_FILE = "pilot.json"
DEFAULT_API_VERSION = "2022-11-28"
DEFAULT_MAX_ROUNDS = 3
EXCLUDE_RULE = "dm_discover_exclude_v1"
EXCLUDED_TITLE_PREFIXES = ("[Bot]", "chore(deps)")
CLASSIFY_RULES = "dm_classify_v1"
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

# S053 fixed decisions for argoproj/argo-cd (the twelve months ending at the pin f8707f8).
ARGO_PILOT = {
    "repository": "argoproj/argo-cd",
    "branch": "master",
    "docs_scope": "docs/**/*.md",
    "docs_root": "docs",
    "window_start": "2025-05-01T00:00:00Z",
    "pin_commit": "f8707f822736352ae557a2a3bd6589666b88402b",
    "faq_patterns": ["*faq*"],
    "corpus_root_mapping": {"source": "docs", "export": "docs"},
    # the upstream tip; the derived FAQ-free pin 42d66f7 (exp1-nofaq) is not in the mirror and differs
    # from it by the two FAQ files only, which the adapter drops by rule (faq_support)
    "adapter_target_commit": "f8707f822736352ae557a2a3bd6589666b88402b",
}


def default_pilot(repository: str) -> dict[str, Any]:
    if not _REPO.match(repository):
        raise DatasetMakerError(f"pilot-repository-invalid:{repository}")
    base = dict(ARGO_PILOT) if repository == ARGO_PILOT["repository"] else {
        "repository": repository, "branch": "main", "docs_scope": "docs/**/*.md", "docs_root": "docs",
        "window_start": None, "pin_commit": None, "faq_patterns": ["*faq*"],
        "corpus_root_mapping": {"source": "docs", "export": "docs"}, "adapter_target_commit": None,
    }
    return {
        "schema_version": PILOT_SCHEMA,
        **base,
        "task_language": "en",
        "api_version": DEFAULT_API_VERSION,
        "max_rounds": DEFAULT_MAX_ROUNDS,
        "exclude_rule": EXCLUDE_RULE,
        "excluded_title_prefixes": list(EXCLUDED_TITLE_PREFIXES),
        "classify_rules": CLASSIFY_RULES,
        "discussion_search_window_days": 180,
        "assist_models": [],
        "reviewers": [],
        "limit": None,
    }


def load_pilot(run_root: Path) -> dict[str, Any]:
    path = Path(run_root) / PILOT_FILE
    if not path.is_file():
        raise DatasetMakerError(f"pilot-missing:{path}")
    pilot = read_json(path)
    validate_pilot(pilot)
    return pilot


def validate_pilot(pilot: Any) -> None:
    if not isinstance(pilot, dict) or pilot.get("schema_version") != PILOT_SCHEMA:
        raise DatasetMakerError("pilot-schema")
    for key in ("repository", "branch", "docs_scope", "docs_root", "api_version", "max_rounds", "exclude_rule",
                "excluded_title_prefixes", "classify_rules", "assist_models", "reviewers", "faq_patterns",
                "corpus_root_mapping"):
        if key not in pilot:
            raise DatasetMakerError(f"pilot-field-missing:{key}")
    if not _REPO.match(pilot["repository"]):
        raise DatasetMakerError("pilot-repository-invalid")
    if pilot["window_start"] is not None and not _TS.match(pilot["window_start"]):
        raise DatasetMakerError("pilot-window-start-invalid")
    if pilot["pin_commit"] is not None and not re.match(r"^[0-9a-f]{40}$", pilot["pin_commit"]):
        raise DatasetMakerError("pilot-pin-invalid")
    if type(pilot["max_rounds"]) is not int or pilot["max_rounds"] < 1:
        raise DatasetMakerError("pilot-max-rounds-invalid")
    if pilot["limit"] is not None and (type(pilot["limit"]) is not int or pilot["limit"] < 1):
        raise DatasetMakerError("pilot-limit-invalid")
    if not isinstance(pilot["assist_models"], list) or not isinstance(pilot["reviewers"], list):
        raise DatasetMakerError("pilot-lists-invalid")


def write_pilot(run_root: Path, pilot: dict[str, Any]) -> Path:
    validate_pilot(pilot)
    path = Path(run_root) / PILOT_FILE
    write_json(path, pilot)
    return path


def owner_and_name(pilot: dict[str, Any]) -> tuple[str, str]:
    owner, name = pilot["repository"].split("/", 1)
    return owner, name
