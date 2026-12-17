"""The two read-only S051 reach measurements (tooling; ``measure-selector-reach``, ``measure-evidence-reach``).

Both run as a plain ``docker run`` of the bound capsule image from PowerShell
(``scripts/run-s051-measurements.ps1``): the slot's ingestion and pinned
source mounted read-only, no model, no bridge, no network; the reports go to
``validation/s051-measurements/``, never into a slot. They decide what
``S051a`` may build and what ``S051b`` may run:

* Measurement 1 (``measure_selector_reach``): metrics recomputed under
  ``metric_config_s051_full.yaml``, rules under ``rule_catalog_s051.yaml``,
  selection under ``selection_config_s051.yaml``; per rule the candidate
  count, the ranked metric's distribution, the pages, the overlap with the
  evaluator-only support target ids (ids only, labelled ``leakage:
  evaluator_target_ids`` like the S037 oracle -- the report never reaches a
  model) and with the reference link candidates; and the control's object
  rate per rule under both ``seeded_random_lane_v2`` frames. For
  ``STRUCT_BROKEN_LINK_CLUSTER`` only, an applied count is projected at the
  S050b rate among pages with a diagnosable defect (record §4: 5 of 57),
  labelled a projection; no projection is made for a rule whose action has
  not run.
* Measurement 2 (``measure_evidence_reach``): a unit-scoped search for each
  selected ``DOCSTYLE_VAGUE_UNIT`` / ``DOCSTYLE_UNGROUNDED_UNIT`` unit --
  content tokens (identifiers, code spans, numeric literals with a declared
  unit, capitalised terms), every class under a document-frequency cap of
  5 % of corpus pages, matched line by line over every tracked file outside
  the editorial globs and the unit's own page, at most 20 excerpts per unit
  in path order, with the excerpts' path classes. The prespecified floor:
  a family action is authorable only if >= 12 selected units have >= 1
  matching excerpt; >= 80 % documentation excerpts declares the evidence
  class ``documentation_cross_reference``. ``DOCSTYLE_PROSE_PROCEDURE`` is
  content-preserving and exempt.
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from docspectra_capstone.artifacts import read_json, read_jsonl, sha256_file, write_json
from docspectra_capstone.authoring.content_evidence import (
    DF_CAP,
    DOCUMENTATION_CLASSES,
    MAX_EXCERPTS_PER_UNIT,
    NUMERIC_UNITS,
    PATH_CLASSES,
    ContentToken,
    content_tokens,
    matches_glob as _matches_glob,
    path_class,
    token_pattern as _token_pattern,
    tracked_files as _tracked_files,
)
from docspectra_capstone.authoring.refinement_docstyle import DOCSTYLE_RULE_OBJECTS
from docspectra_capstone.contracts import ImprovementCandidate, MetricRecord, SignalFinding, TextUnit, TextUnitType
from docspectra_capstone.contracts.core import SignalFamily, TargetType
from docspectra_capstone.metrics import run_metrics
from docspectra_capstone.metrics.docstyle import DocstyleMatchers, measure_unit
from docspectra_capstone.metrics.docstyle_catalogs import load_docstyle_catalogs
from docspectra_capstone.retrieval.pinned_cikm import stable_doc_id
from docspectra_capstone.rules.engine import load_rule_catalog, run_rules
from docspectra_capstone.selection.engine import run_selection
from docspectra_capstone.selection_control import CONTROL_FRAMES, SelectionControlV2

MEASUREMENT_SCHEMA_V1 = "docspectra.s051_selector_reach.v1"
EVIDENCE_SCHEMA_V1 = "docspectra.s051_evidence_reach.v1"
SUPPORT_LEAKAGE_LABEL = {"leakage": "evaluator_target_ids", "note": "support target ids only; never a model input"}
# S050b record §4, lightweight_only: 5 applied of 57 pages with a diagnosable primary object.
S050B_APPLIED_PER_ELIGIBLE = {"applied": 5, "eligible": 57, "source": "E-EXP2L-refinement-v2-first-run-2026-09-19 §4"}
EVIDENCE_FLOOR = 12
DOCUMENTATION_SHARE = 0.8
# S051a: the token rule (``content_tokens``), the document-frequency cap, the
# excerpt cap and the path classes live in ``authoring.content_evidence`` --
# the preparer runs the same search per candidate; the measurement imports them.
EVIDENCE_RULES = ("DOCSTYLE_VAGUE_UNIT", "DOCSTYLE_UNGROUNDED_UNIT")
EXEMPT_RULES = ("DOCSTYLE_PROSE_PROCEDURE",)
_REEXPORTED = (ContentToken, NUMERIC_UNITS, PATH_CLASSES, path_class, DF_CAP, DOCUMENTATION_CLASSES, MAX_EXCERPTS_PER_UNIT)


class MeasurementError(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    return {"n": len(values), "min": min(values), "median": statistics.median(values),
            "mean": statistics.fmean(values), "max": max(values)}


def path_class(path: str) -> str:
    for prefix, label in PATH_CLASSES:
        if path.startswith(prefix):
            return label
    return "build_ci"


# ---------------------------------------------------------------------------
# Measurement 1
# ---------------------------------------------------------------------------


def _support_ids(path: Path | None) -> tuple[set[str], str | None]:
    if path is None:
        return set(), None
    document = json.loads(Path(path).read_bytes())
    ids: set[str] = set()
    for record in document.get("records", []):
        ids.update(record.get("target_ids", []))
    for target in document.get("targets", []) if isinstance(document.get("targets"), list) else []:
        # the projected support.json lists {"corpus_id", "target_id"} records; a bare id is admitted too
        ids.add(target["target_id"] if isinstance(target, dict) else str(target))
    return ids, sha256_file(path)


def _reference_paths(references: dict[str, Path]) -> dict[str, set[str]]:
    return {label: {item.path for item in read_jsonl(path, ImprovementCandidate)} for label, path in references.items()}


def _object_present(candidate: ImprovementCandidate, *, units_by_id: dict[str, TextUnit],
                    units_by_node: dict[str, list[TextUnit]], matchers: DocstyleMatchers,
                    broken_v2_by_path: dict[str, int]) -> bool:
    rule_id = str(candidate.metadata.get("rule_id", ""))
    if rule_id == "STRUCT_BROKEN_LINK_CLUSTER":
        return broken_v2_by_path.get(candidate.path, 0) >= 1
    kind = DOCSTYLE_RULE_OBJECTS.get(rule_id)
    if kind is None:
        return False
    target_type = str(candidate.metadata.get("target_type", ""))
    units = [units_by_id[candidate.target_id]] if target_type == "text_unit" and candidate.target_id in units_by_id \
        else units_by_node.get(candidate.target_id, []) if target_type == "section" else []
    measures = [measure_unit(u.text, u.unit_type, matchers) for u in units]
    if kind == "vagueness_marker":
        return sum(m.vagueness_count for m in measures) >= 1
    if kind == "pronoun":
        return sum(m.pronoun_count for m in measures) >= 1
    return sum(m.imperative_sentence_count for m in measures) >= 1 and sum(m.list_item_count for m in measures) == 0


def measure_selector_reach(
    *,
    ingestion_dir: Path,
    source_root: Path,
    output_dir: Path,
    metric_config: Path,
    rule_catalog: Path,
    selection_config: Path,
    seed: int,
    support_path: Path | None = None,
    reference_candidates: dict[str, Path] | None = None,
    report_pages: Iterable[str] = (),
    created_at: datetime | None = None,
) -> dict:
    """Measurement 1: selector reach and the control's object rate under both frames."""
    created = created_at or datetime.now(UTC).replace(microsecond=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir, rules_dir, selection_dir = output_dir / "metrics", output_dir / "rules", output_dir / "selection"
    if not (metrics_dir / "metrics.jsonl").is_file():
        run_metrics(input_dir=ingestion_dir, output_dir=metrics_dir, config_path=metric_config, created_at=created,
                    source_root=source_root)
    if not (rules_dir / "signal_findings.jsonl").is_file():
        run_rules(input_dir=metrics_dir, output_dir=rules_dir, catalog_path=rule_catalog, created_at=created)
    selection = run_selection(input_dir=rules_dir, output_dir=selection_dir, config_path=selection_config,
                              created_at=created)
    findings = read_jsonl(rules_dir / "signal_findings.jsonl", SignalFinding)
    catalog = load_rule_catalog(rule_catalog)
    rules = {rule.rule_id: rule for rule in catalog.source.rules}
    quotas = selection.report.metadata.get("rule_quotas", {})
    support_ids, support_sha = _support_ids(support_path)
    references = _reference_paths(reference_candidates or {})
    # the ranked metric's value per finding (from the metrics artifact; streamed, the file is large)
    wanted_metric_ids = {mid for finding in findings for mid in finding.source_metric_ids}
    metric_values: dict[str, tuple[str, float | int]] = {}
    broken_v2_by_path: dict[str, int] = {}
    v1_by_path: dict[str, int] = {}
    site_route_by_path: dict[str, int] = {}
    with (metrics_dir / "metrics.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            name = record["metric_name"]
            if name in ("broken_link_count_v2", "site_route_count", "broken_link_count"):
                path = record["metadata"]["path"]
                {"broken_link_count_v2": broken_v2_by_path, "site_route_count": site_route_by_path,
                 "broken_link_count": v1_by_path}[name][path] = record["value"]
            if record["metric_id"] in wanted_metric_ids:
                metric_values[record["metric_id"]] = (name, record["value"])
    finding_by_id = {finding.finding_id: finding for finding in findings}
    per_rule: dict[str, dict] = {}
    for rule_id, rule in sorted(rules.items()):
        rule_findings = [f for f in findings if f.rule_id == rule_id]
        selected = [c for c in selection.candidates if c.metadata.get("rule_id") == rule_id]
        rank_metric = rule.severity_function.metric
        def value_of(finding: SignalFinding) -> float | None:
            if rank_metric is None:
                return None
            for mid in finding.source_metric_ids:
                name, value = metric_values.get(mid, (None, None))
                if name == rank_metric:
                    return float(value)
            return None
        all_values = [v for v in (value_of(f) for f in rule_findings) if v is not None]
        selected_values = [v for v in (value_of(finding_by_id[c.finding_ids[0]]) for c in selected) if v is not None]
        pages = sorted({c.path for c in selected})
        on_support = sorted(p for p in pages if stable_doc_id(p) in support_ids)
        per_rule[rule_id] = {
            "target_type": rule.target_type.value, "quota": quotas.get(rule_id), "findings": len(rule_findings),
            "candidates_selected": len(selected), "ranked_metric": rank_metric,
            "metric_distribution_all_findings": _distribution(all_values),
            "metric_distribution_selected": _distribution(selected_values),
            "pages_distinct": len(pages), "pages": pages,
            "support_set": ({"pages_on_support": len(on_support), "paths": on_support, **SUPPORT_LEAKAGE_LABEL}
                            if support_path is not None else "not_available"),
            "reference_candidate_overlap": {label: {"reference_pages": len(paths),
                                                    "selected_pages_in_reference": len(set(pages) & paths)}
                                            for label, paths in references.items()},
        }
    # the control's object rate under both frames
    units = read_jsonl(ingestion_dir / "text_units.jsonl", TextUnit)
    units_by_id = {u.text_unit_id: u for u in units if u.unit_type in (TextUnitType.PARAGRAPH, TextUnitType.LIST_ITEM)}
    units_by_node: dict[str, list[TextUnit]] = {}
    for unit in units_by_id.values():
        units_by_node.setdefault(unit.node_id, []).append(unit)
    matchers = DocstyleMatchers.build(load_docstyle_catalogs())
    controls: dict[str, dict] = {}
    for frame in CONTROL_FRAMES:
        controls[frame] = {}
        for lane in (SignalFamily.DOCSTYLE, SignalFamily.STRUCTURAL):
            control = SelectionControlV2(seed=seed, lane=lane, frame=frame).bind(rule_catalog_path=rule_catalog,
                                                                                 frame_source=ingestion_dir)
            result = run_selection(input_dir=rules_dir, output_dir=output_dir / f"control-{frame}-{lane.value}",
                                   config_path=selection_config, created_at=created, selection_control=control)
            record = json.loads((output_dir / f"control-{frame}-{lane.value}" / "selection_control.v2.json").read_bytes())
            for item in record["rules"]:
                rule_id = item["rule_id"]
                sampled = [c for c in result.candidates if c.lane is lane and c.metadata.get("rule_id") == rule_id
                           and c.metadata.get("control_sample")]
                eligible = sum(_object_present(c, units_by_id=units_by_id, units_by_node=units_by_node, matchers=matchers,
                                               broken_v2_by_path=broken_v2_by_path) for c in sampled)
                entry = {"quota": item["quota"], "frame_size": item["frame_size"], "n_sampled": len(sampled),
                         "n_eligible": eligible,
                         "eligible_rate": (eligible / len(sampled)) if sampled else "not_applicable"}
                if rule_id == "STRUCT_BROKEN_LINK_CLUSTER":
                    rate = S050B_APPLIED_PER_ELIGIBLE["applied"] / S050B_APPLIED_PER_ELIGIBLE["eligible"]
                    entry["projected_applied"] = {"value": round(eligible * rate, 2), "rate": rate,
                                                  **S050B_APPLIED_PER_ELIGIBLE, "label": "projection"}
                else:
                    entry["projected_applied"] = "no_projection:action_not_run"
                controls[frame][rule_id] = entry
    page_report = {}
    for path in report_pages:
        page_report[path] = {"broken_link_count_v1": v1_by_path.get(path), "broken_link_count_v2": broken_v2_by_path.get(path),
                             "site_route_count": site_route_by_path.get(path)}
    corpus_pages = len({u.path for u in units})
    report = {
        "schema_version": MEASUREMENT_SCHEMA_V1, "created_at": _now(), "seed": seed,
        "inputs": {"ingestion_dir": str(ingestion_dir), "source_root": str(source_root),
                   "metric_config": metric_config.name, "rule_catalog": rule_catalog.name,
                   "selection_config": selection_config.name, "rule_catalog_content_hash": catalog.identity.content_hash,
                   "selection_policy_content_hash": selection.policy.content_hash,
                   "support_targets_sha256": support_sha, "support_target_count": len(support_ids) or None,
                   "reference_candidates": {k: str(v) for k, v in (reference_candidates or {}).items()}},
        "corpus": {"pages": corpus_pages, "prose_units": len(units_by_id),
                   "pages_with_broken_link_v2": sum(1 for v in broken_v2_by_path.values() if v >= 1),
                   "pages_with_site_route": sum(1 for v in site_route_by_path.values() if v >= 1),
                   "pages_with_broken_link_v1": sum(1 for v in v1_by_path.values() if v >= 1)},
        "selection": {"candidates": len(selection.candidates),
                      "by_lane": {k.value: v for k, v in selection.report.candidate_distribution_by_lane.items()}},
        "rules": per_rule, "control_object_rate": controls, "pages": page_report,
        "frame_rule": "S051b: corpus where n_eligible >= 20 (twice the dose floor), else rule_pool",
    }
    write_json(output_dir / "selector-reach.json", report)
    return report


# ---------------------------------------------------------------------------
# Measurement 2
# ---------------------------------------------------------------------------


def measure_evidence_reach(
    *,
    selection_dir: Path,
    ingestion_dir: Path,
    source_root: Path,
    output_dir: Path,
    editorial_globs: Iterable[str],
    df_cap: float = DF_CAP,
    max_excerpts: int = MAX_EXCERPTS_PER_UNIT,
    floor: int = EVIDENCE_FLOOR,
    tracked_files: list[str] | None = None,
) -> dict:
    """Measurement 2: unit-scoped content-evidence reach for the selected docstyle units."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = read_jsonl(selection_dir / "improvement_candidates.jsonl", ImprovementCandidate)
    units = {u.text_unit_id: u for u in read_jsonl(ingestion_dir / "text_units.jsonl", TextUnit)}
    page_paths = sorted({u.path for u in units.values()})
    selected = [c for c in candidates if c.metadata.get("rule_id") in EVIDENCE_RULES and c.target_id in units]
    tokens_by_unit = {c.candidate_id: content_tokens(units[c.target_id].text) for c in selected}
    all_tokens = {token.text for tokens in tokens_by_unit.values() for token in tokens}
    # document frequency over the corpus pages (the page's whole text), every class alike
    df: dict[str, int] = {token: 0 for token in all_tokens}
    pattern = _token_pattern(all_tokens)
    if pattern is not None:
        for path in page_paths:
            try:
                text = (source_root / path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for token in set(pattern.findall(text)):
                df[token] += 1
    # the cap in pages: 5 % of the corpus pages, never below one page (a token on its own page alone is kept)
    cap = max(1, int(df_cap * len(page_paths)))
    kept_tokens = {token for token, count in df.items() if count <= cap}
    dropped = sorted(token for token in all_tokens if token not in kept_tokens)
    # the search: every tracked file outside the editorial globs; the unit's own page is skipped per unit
    files = tracked_files if tracked_files is not None else _tracked_files(ingestion_dir, source_root)
    globs = tuple(editorial_globs)
    searchable = [path for path in files if not _matches_glob(path, globs)]
    search_pattern = _token_pattern(kept_tokens)
    hits: dict[str, list[tuple[str, int, str]]] = {token: [] for token in kept_tokens}
    if search_pattern is not None:
        for path in searchable:
            try:
                lines = (source_root / path).read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            for number, line in enumerate(lines, start=1):
                for token in set(search_pattern.findall(line)):
                    hits[token].append((path, number, line.strip()[:200]))
    per_unit = []
    per_rule: dict[str, dict] = {rule: {"units_selected": 0, "units_with_excerpt": 0, "excerpts": 0,
                                        "excerpts_by_class": {}} for rule in EVIDENCE_RULES}
    for candidate in selected:
        rule_id = str(candidate.metadata["rule_id"])
        unit_tokens = [t for t in tokens_by_unit[candidate.candidate_id] if t.text in kept_tokens]
        excerpts = sorted({(path, number, line) for t in unit_tokens for (path, number, line) in hits[t.text]
                           if path != candidate.path})[:max_excerpts]
        classes: dict[str, int] = {}
        for path, _number, _line in excerpts:
            classes[path_class(path)] = classes.get(path_class(path), 0) + 1
        per_unit.append({"candidate_id": candidate.candidate_id, "rule_id": rule_id, "path": candidate.path,
                         "target_id": candidate.target_id, "priority": candidate.priority,
                         "content_tokens": [t.text for t in unit_tokens],
                         "tokens_dropped_by_df_cap": [t.text for t in tokens_by_unit[candidate.candidate_id]
                                                      if t.text not in kept_tokens],
                         "excerpt_count": len(excerpts), "excerpts_by_class": classes,
                         "excerpts": [{"path": p, "line": n, "text": l} for p, n, l in excerpts]})
        rule = per_rule[rule_id]
        rule["units_selected"] += 1
        rule["units_with_excerpt"] += 1 if excerpts else 0
        rule["excerpts"] += len(excerpts)
        for label, count in classes.items():
            rule["excerpts_by_class"][label] = rule["excerpts_by_class"].get(label, 0) + count
    for rule_id, rule in per_rule.items():
        documentation = sum(v for k, v in rule["excerpts_by_class"].items() if k in DOCUMENTATION_CLASSES)
        share = (documentation / rule["excerpts"]) if rule["excerpts"] else None
        rule["documentation_share"] = share if share is not None else "not_applicable"
        rule["floor"] = floor
        rule["authorable"] = rule["units_with_excerpt"] >= floor
        rule["decision"] = "authorable" if rule["authorable"] else "not_authorable"
        rule["evidence_class"] = ("documentation_cross_reference" if share is not None and share >= DOCUMENTATION_SHARE
                                  else "product_evidence" if share is not None else "not_applicable")
    report = {
        "schema_version": EVIDENCE_SCHEMA_V1, "created_at": _now(),
        "inputs": {"selection_dir": str(selection_dir), "ingestion_dir": str(ingestion_dir), "source_root": str(source_root),
                   "editorial_globs": list(globs), "df_cap": df_cap, "max_excerpts_per_unit": max_excerpts,
                   "floor": floor, "documentation_share_threshold": DOCUMENTATION_SHARE},
        "corpus": {"pages": len(page_paths), "tracked_files": len(files), "files_searched": len(searchable),
                   "df_cap_pages": cap},
        "tokens": {"distinct": len(all_tokens), "kept": len(kept_tokens), "dropped_by_df_cap": dropped},
        "rules": per_rule, "exempt_rules": list(EXEMPT_RULES), "units": per_unit,
    }
    write_json(output_dir / "evidence-reach.json", report)
    return report
