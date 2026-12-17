"""S058b step 1: the ``review_bundle.v1`` envelope and the decision-schema interface.

A bundle is everything a judge (and, on the blind page, the user) sees about one review item:

- ``task``: the task text, its cutoff and its source kind;
- ``evidence[]``: typed evidence items, each with a source label;
- ``snapshots{}``: named snapshots (the PR route's D0 / Dpre / D1; the forum route's D0 / pin);
- ``checks[]``: the results of the checks that need no model (flags, never decisions);
- ``documentation_context``: the documentation the decision touches, under a named context rule;
- ``decision_schema``: the id and sha256 of the decision schema the judges answer.

**The generic context rule:** the pages the decision touches at each snapshot, then the landing
search at the "then" snapshot on the task text, at most ``landing_pages`` pages in rank order.
``documentation_context.items`` are stored in that order, which is also the **truncation priority**:
when a bundle must fit a judge's window (``fit``), the task, evidence and checks are kept whole
(each already capped by the writer) and context items are kept from the head; the first item that
does not fit is trimmed, every later item is dropped, and the cut is recorded on the bundle.

A **decision schema** (``DecisionSchema``) declares the JSON schema handed to Ollama's ``format``,
its binary verdict (``positive`` / ``negative``), its ``agreement_rule`` and the fields hidden on
the blind page. S058b's ``pr_validity_v1`` and S058a's ``forum_adjudication_v1`` implement it; the
registry is ``review.schemas``. The checklist is never part of a bundle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema

from docspectra_capstone.dataset_maker._io import DatasetMakerError, canonical_json, sha256_json

BUNDLE_SCHEMA = "docspectra.review_bundle.v1"
SOURCE_KINDS = ("github_issue", "github_discussion", "stackoverflow_question", "discourse_topic")
CHECK_RESULTS = ("pass", "fail", "flag", "not_applicable")
CONTEXT_KINDS = ("diff_hunks", "page_text", "landing_page", "unmappable_link")
MIN_TRIM_CHARS = 200
TRIM_MARK = "\n[... truncated for the judge's window ...]"


class ReviewError(DatasetMakerError):
    """A fail-closed review-stage error."""


# --- decision schemas -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class DecisionSchema:
    """One decision schema: what a judge answers about a bundle, and how two answers are compared.

    ``json_schema`` is handed verbatim to Ollama's ``format`` and checked on import for every judge.
    ``verdict_of`` maps a valid decision to ``True`` (the positive route: approve / evaluable) or
    ``False``; ``agree`` is the ``agreement_rule`` (two valid decisions agree or not) and
    ``hidden_fields`` never appear on the blind page. ``semantic_check`` adds the rules a JSON
    schema cannot carry (it returns error strings). ``instructions`` is the schema's part of the
    judge prompt.
    """

    schema_id: str
    json_schema: dict[str, Any]
    positive: str
    negative: str
    agreement_rule: str
    hidden_fields: tuple[str, ...]
    instructions: str
    verdict_of: Callable[[dict[str, Any]], bool] = field(compare=False)
    agree: Callable[[dict[str, Any], dict[str, Any]], bool] = field(compare=False)
    semantic_check: Callable[[dict[str, Any]], list[str]] = field(compare=False, default=lambda decision: [])

    def identity(self) -> dict[str, Any]:
        return {"schema_id": self.schema_id, "json_schema": self.json_schema, "positive": self.positive,
                "negative": self.negative, "agreement_rule": self.agreement_rule,
                "hidden_fields": list(self.hidden_fields), "instructions": self.instructions}

    def sha256(self) -> str:
        return sha256_json(self.identity())

    def errors(self, decision: Any) -> list[str]:
        """Schema rejection: every reason the decision is not a valid answer under this schema."""
        if not isinstance(decision, dict):
            return ["decision-not-object"]
        validator = jsonschema.Draft7Validator(self.json_schema)
        found = sorted(f"schema:{'/'.join(str(p) for p in error.path) or '<root>'}:{error.validator}"
                       for error in validator.iter_errors(decision))
        return found or list(self.semantic_check(decision))

    def verdict(self, decision: dict[str, Any]) -> str:
        return self.positive if self.verdict_of(decision) else self.negative


# --- the bundle --------------------------------------------------------------------------------------

def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ReviewError(code)


def context_item(kind: str, text: str, cap: int, **fields: Any) -> dict[str, Any]:
    """One documentation-context item, capped at its declared character limit by the writer."""
    _require(kind in CONTEXT_KINDS, f"context-kind:{kind}")
    return {"kind": kind, **fields, "text": text[:cap], "chars_original": len(text), "capped": len(text) > cap}


def make_bundle(*, item_id: str, stratum_key: str, schema: DecisionSchema, task: dict[str, Any],
                evidence: list[dict[str, Any]], snapshots: dict[str, dict[str, Any]], checks: list[dict[str, Any]],
                context_rule: str, context_items: list[dict[str, Any]], context_notes: dict[str, Any] | None = None) -> dict[str, Any]:
    bundle = {"schema_version": BUNDLE_SCHEMA, "item_id": item_id, "stratum_key": stratum_key,
              "decision_schema": {"id": schema.schema_id, "sha256": schema.sha256()},
              "task": task, "evidence": evidence, "snapshots": snapshots, "checks": checks,
              "documentation_context": {"rule": context_rule, "items": context_items, "notes": context_notes or {}}}
    validate_bundle(bundle, hidden_fields=schema.hidden_fields)
    return bundle


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


def validate_bundle(bundle: dict[str, Any], hidden_fields: tuple[str, ...] = ()) -> None:
    _require(bundle.get("schema_version") == BUNDLE_SCHEMA, "bundle-schema")
    for name in ("item_id", "stratum_key"):
        _require(isinstance(bundle.get(name), str) and bool(bundle[name]), f"bundle-{name}")
    task = bundle.get("task") or {}
    _require(isinstance(task.get("text"), str) and bool(task["text"].strip()), "bundle-task-text")
    _require(task.get("source_kind") in SOURCE_KINDS, "bundle-task-source-kind")
    _require("cutoff" in task, "bundle-task-cutoff")
    for item in bundle.get("evidence") or []:
        _require(isinstance(item.get("label"), str) and isinstance(item.get("text"), str), "bundle-evidence-item")
    _require(isinstance(bundle.get("snapshots"), dict) and bool(bundle["snapshots"]), "bundle-snapshots")
    for name, snapshot in bundle["snapshots"].items():
        _require(isinstance(snapshot.get("revision"), str), f"bundle-snapshot:{name}")
    for check in bundle.get("checks") or []:
        _require(isinstance(check.get("id"), str) and check.get("result") in CHECK_RESULTS, f"bundle-check:{check.get('id')}")
    context = bundle.get("documentation_context") or {}
    _require(isinstance(context.get("rule"), str) and isinstance(context.get("items"), list), "bundle-context")
    for item in context["items"]:
        _require(item.get("kind") in CONTEXT_KINDS and isinstance(item.get("text"), str), "bundle-context-item")
    _require(isinstance((bundle.get("decision_schema") or {}).get("id"), str), "bundle-decision-schema")
    # the checklist is never in a bundle, and no hidden field may leak into what the user sees blind
    leaked = _keys({k: v for k, v in bundle.items() if k != "decision_schema"}) & ({"checklist", *hidden_fields})
    _require(not leaked, f"bundle-hidden-field:{sorted(leaked)}")


def rendered_size(bundle: dict[str, Any]) -> int:
    return len(canonical_json(bundle))


def fit(bundle: dict[str, Any], budget_chars: int) -> dict[str, Any]:
    """The bundle cut to ``budget_chars`` rendered characters under the envelope's priority order.

    Task, evidence and checks are kept whole; context items are kept from the head, the first that
    does not fit is trimmed (dropped when fewer than ``MIN_TRIM_CHARS`` would remain), later ones are
    dropped. ``truncation`` records the budget, whether anything was cut, and which item indexes
    were trimmed or dropped. A bundle whose fixed part alone exceeds the budget keeps no context.
    """
    items = bundle["documentation_context"]["items"]
    base = {**bundle, "documentation_context": {**bundle["documentation_context"], "items": []}}
    kept: list[dict[str, Any]] = []
    trimmed: list[int] = []
    dropped: list[int] = []
    used = rendered_size(base) + 200  # headroom for the truncation record itself
    for index, item in enumerate(items):
        if dropped:
            dropped.append(index)
            continue
        size = len(canonical_json(item)) + 1
        if used + size <= budget_chars:
            kept.append(item)
            used += size
            continue
        room = budget_chars - used - (size - len(canonical_json(item["text"]))) - len(TRIM_MARK) - 1
        if room >= MIN_TRIM_CHARS:
            kept.append({**item, "text": item["text"][:room] + TRIM_MARK, "trimmed_for_window": True})
            trimmed.append(index)
            dropped.append(-1)  # sentinel: everything after the trimmed item is dropped
        else:
            dropped.append(index)
    dropped = [index for index in dropped if index >= 0]
    fitted = {**base, "documentation_context": {**bundle["documentation_context"], "items": kept}}
    fitted["truncation"] = {"budget_chars": budget_chars, "cut": bool(trimmed or dropped),
                            "trimmed": trimmed, "dropped": dropped, "context_items": len(items)}
    return fitted
