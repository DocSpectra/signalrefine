"""S058b step 2: the review stage's phases over one stage root (``<run root>/review`` on the PR route).

``plan``  (after judge A with search and judge B have run on every bundle) routes every item, draws
the calibration batch and the rejection audit, writes ``routing.json``, the blind page
``page.<stratum>.html`` and ``calibration_items.json`` (the items the controls judge: judge A
bundle-only and the calibration-only qwen3).
``labels`` imports the user's ``labels.<stratum>.json`` (checked against the page).
``checklist-page`` (routes revealed) writes the unblinded checklist page over the user's approvals.
``finalize`` imports the checklists and writes the files ``exp7-project`` reads --
``episodes.approved.json`` (``docspectra.exp6_validity_pass.v1``: every user label, plus the
unlabelled ``agree_negative`` items as route rejections) and ``fact_checklists.json`` -- and the
stage record ``review_stage.json``: identities and hashes, routes, samples, per-judge statistics,
census precision, the bound, the stop rule, the graduation report, truncation and human cost.

When the stop rule fires, ``plan`` has already been labelled; ``full-review-page`` writes a second
blind page over every unlabelled ``agree_negative`` item, and ``finalize`` refuses to run until
those are labelled too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import read_json, read_jsonl, sha256_file, utc_now, write_json
from docspectra_capstone.dataset_maker.review import REVIEW_STAGE_SCHEMA
from docspectra_capstone.dataset_maker.review.envelope import ReviewError
from docspectra_capstone.dataset_maker.review.judges import judge_file
from docspectra_capstone.dataset_maker.review.page import (
    CHECKLIST_FIELDS, CHECKLISTS_SCHEMA, blind_page, check_labels, checklist_page, page_payload,
)
from docspectra_capstone.dataset_maker.review.routing import (
    bound, calibration_stats, census_precision, graduation, plan_stratum, shuffled, stop_rule,
)
from docspectra_capstone.dataset_maker.review.schemas import schema_for

APPROVAL_SCHEMA = "docspectra.exp6_validity_pass.v1"
CHECKLIST_SCHEMA = "docspectra.exp6_fact_checklists.v1"


STAGE_NOTE = "question_sha256 is filled by exp6_project; written by the S058b review stage"


def _rows(stage_root: Path, role: str, config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """One judge's rows; with ``config``, every row must come from this config and its prompt (gate F4)."""
    rows = {row["item_id"]: row for row in read_jsonl(judge_file(stage_root, role))}
    if config is not None:
        foreign = [item for item, row in rows.items() if row.get("stage_config_sha256") != config["_sha256"]
                   or ("prompt_id" in row and row["prompt_id"] != config["judge_prompt"]["id"])]
        if foreign:
            raise ReviewError(f"judge-rows-from-another-config:{role}:{len(foreign)}")
    return rows


def _bundles(stage_root: Path) -> list[dict[str, Any]]:
    return read_jsonl(stage_root / "bundles.jsonl")


def _schema(bundles: list[dict[str, Any]]):
    ids = {bundle["decision_schema"]["id"] for bundle in bundles}
    if len(ids) != 1:
        raise ReviewError(f"stage-mixed-decision-schemas:{sorted(ids)}")
    return schema_for(ids.pop())


def _stratum(bundles: list[dict[str, Any]]) -> str:
    keys = {bundle["stratum_key"] for bundle in bundles}
    if len(keys) != 1:
        raise ReviewError(f"stage-one-stratum-per-root:{sorted(keys)}")
    return keys.pop()


def plan(config: dict[str, Any], stage_root: Path) -> dict[str, Any]:
    bundles = _bundles(stage_root)
    schema, stratum = _schema(bundles), _stratum(bundles)
    result = plan_stratum(schema, stratum, [b["item_id"] for b in bundles], _rows(stage_root, "a_search", config),
                          _rows(stage_root, "judge_b", config), config)
    order = shuffled(result["page_items"], config["blind_page"]["shuffle_seed"], stratum)
    page_id = f"{stratum}-blind-{sha256_file(stage_root / 'bundles.jsonl')[:12]}"
    result.update({"page_id": page_id, "page_order": order, "planned_at": utc_now(), "stage_config_sha256": config["_sha256"],
                   "bundles_sha256": sha256_file(stage_root / "bundles.jsonl")})
    write_json(stage_root / "routing.json", result)
    (stage_root / f"page.{stratum}.html").write_bytes(
        blind_page(stratum, page_id, page_payload(bundles, order, schema.hidden_fields)).encode("utf-8"))
    write_json(stage_root / "calibration_items.json",
               {"stratum_key": stratum, "items": sorted(result["calibration_positive"] + result["calibration_negative"])})
    return {k: result[k] for k in ("stratum_key", "items", "route_counts", "judge_a_positive", "judge_a_negative")} | {
        "page_items": len(order), "calibration": len(result["calibration_positive"]) + len(result["calibration_negative"]),
        "census": len(result["census"]), "audit": len(result["audit"]), "disagreements": len(result["disagreements"])}


def full_review_page(config: dict[str, Any], stage_root: Path) -> dict[str, Any]:
    routing, labels = read_json(stage_root / "routing.json"), read_json(stage_root / "labels.json")["labels"]
    bundles = _bundles(stage_root)
    schema, stratum = _schema(bundles), routing["stratum_key"]
    rest = sorted(i for i, r in routing["routes"].items() if r == "agree_negative" and i not in labels)
    order = shuffled(rest, config["blind_page"]["shuffle_seed"], stratum + ":full_review")
    page_id = f"{stratum}-full-review-{routing['bundles_sha256'][:12]}"
    (stage_root / f"page.{stratum}.full-review.html").write_bytes(
        blind_page(stratum, page_id, page_payload(bundles, order, schema.hidden_fields)).encode("utf-8"))
    write_json(stage_root / "full_review.json", {"page_id": page_id, "page_order": order})
    return {"full_review_items": len(order)}


def import_labels(stage_root: Path, labels_path: Path) -> dict[str, Any]:
    routing = read_json(stage_root / "routing.json")
    document = read_json(labels_path)
    pages = {routing["page_id"]: routing["page_order"]}
    if (stage_root / "full_review.json").is_file():
        full = read_json(stage_root / "full_review.json")
        pages[full["page_id"]] = full["page_order"]
    if document.get("page_id") not in pages:
        raise ReviewError("labels-not-from-this-stage")
    labels = check_labels(document, pages[document["page_id"]], document["page_id"])
    path = stage_root / "labels.json"
    stored = read_json(path) if path.is_file() else {"schema_version": "docspectra.review_stage_labels.v1", "imports": [], "labels": {}}
    overlap = set(labels) & set(stored["labels"])
    if overlap:
        raise ReviewError(f"labels-already-imported:{sorted(overlap)[:3]}")
    stored["labels"].update(labels)
    stored["imports"].append({"page_id": document["page_id"], "file_sha256": sha256_file(labels_path), "labels": len(labels),
                              "reviewer_id": document["reviewer_id"], "date": document["date"], "imported_at": utc_now()})
    write_json(path, stored)
    missing = [i for i in pages[document["page_id"]] if i not in labels]
    return {"imported": len(labels), "page_items_unlabelled": len(missing)}


def write_checklist_page(stage_root: Path) -> dict[str, Any]:
    routing, labels = read_json(stage_root / "routing.json"), read_json(stage_root / "labels.json")["labels"]
    bundles = {b["item_id"]: b for b in _bundles(stage_root)}
    judge_a = _rows(stage_root, "a_search")
    approved = sorted(i for i, label in labels.items() if label["verdict"] == "approve")
    items = []
    for n, item in enumerate(approved, start=1):
        bundle, row = bundles[item], judge_a.get(item) or {}
        decision = row.get("decision") or {}
        items.append({"n": n, "item_id": item, **{k: bundle[k] for k in ("task", "evidence", "snapshots", "checks", "documentation_context")},
                      "user": {"verdict": labels[item]["verdict"], "applies_to_pair": labels[item]["applies_to_pair"]},
                      "judge_a": {"model": row.get("model"), "verdict": decision.get("verdict"), "reason": decision.get("reason"),
                                  "judgement": decision.get("judgement"), "evidence": decision.get("evidence")} if row.get("valid") else None,
                      "prefill": row.get("checklist_proposal") or {}})
    page_id = f"{routing['stratum_key']}-checklists-{routing['bundles_sha256'][:12]}"
    (stage_root / f"checklists.{routing['stratum_key']}.html").write_bytes(
        checklist_page(routing["stratum_key"], page_id, items).encode("utf-8"))
    write_json(stage_root / "checklist_page.json", {"page_id": page_id, "items": approved})
    return {"checklist_items": len(items)}


def identifier_check(checklist: dict[str, Any], proposal: dict[str, Any]) -> list[str]:
    """The checklist's required identifiers absent from the D1 fix's added lines (case-insensitive)."""
    added = "\n".join(line for lines in proposal["intervention"].get("added_lines", {}).values() for line in lines).lower()
    return [identifier for identifier in checklist.get("required_identifiers") or [] if identifier.lower() not in added]


def finalize(config: dict[str, Any], stage_root: Path, run_root: Path, checklists_path: Path | None, source: str,
             judge_a_identity: dict[str, Any]) -> dict[str, Any]:
    routing = read_json(stage_root / "routing.json")
    labels = read_json(stage_root / "labels.json")["labels"]
    bundles = _bundles(stage_root)
    schema = _schema(bundles)
    judge_a, judge_b = _rows(stage_root, "a_search", config), _rows(stage_root, "judge_b", config)
    precision = census_precision(schema, routing, labels, judge_a, judge_b)
    rule = stop_rule(precision, config["stop_rule"]["approval_precision_threshold"])
    need = set(routing["page_items"])
    if rule["fired"]:
        need |= {i for i, r in routing["routes"].items() if r == "agree_negative"}
    unlabelled = sorted(need - set(labels))
    if unlabelled:
        raise ReviewError(f"finalize-unlabelled:{len(unlabelled)}:{'full_review' if rule['fired'] else 'page'}")
    records = {row["episode_id"]: row for row in read_jsonl(run_root / "episodes.exploratory.jsonl")}
    proposals = {row["candidate_id"]: row for row in read_jsonl(run_root / "proposals.jsonl")}
    checklists: dict[str, dict[str, Any]] = {}
    checklist_meta = None
    if checklists_path is not None:
        document = read_json(checklists_path)
        expected = read_json(stage_root / "checklist_page.json")
        if document.get("schema_version") != CHECKLISTS_SCHEMA or document.get("page_id") != expected["page_id"]:
            raise ReviewError("checklists-not-from-this-page")
        checklists = {row["item_id"]: {**row, "reviewer_id": document["reviewer_id"], "date": document["date"]} for row in document["checklists"]}
        checklist_meta = {"file_sha256": sha256_file(checklists_path), "reviewer_id": document["reviewer_id"], "date": document["date"]}
    approvals, fact_checklists, identifier_gaps = [], [], {}
    for bundle in sorted(bundles, key=lambda b: b["item_id"]):
        item = bundle["item_id"]
        record = records[item]
        proposal = proposals[record["discovery"]["candidate_id"]]
        issue = proposal["task"]["number"]
        if item in labels:
            label = labels[item]
            approvals.append({"episode_id": item, "issue": issue, "pr": proposal["pr_number"],
                              "verdict": "approved" if label["verdict"] == "approve" else "rejected",
                              "reason": "" if label["verdict"] == "approve" else label["reason"],
                              "applies_to_pair": label["applies_to_pair"], "reviewer_id": label["reviewer_id"], "date": label["date"],
                              "question_sha256": None, "route": routing["routes"][item], "labelled_by": "user"})
            if label["verdict"] == "approve" and item in checklists:
                row = checklists[item]
                entry = {"episode_id": item, "issue": issue, **{k: row.get(k) for k in CHECKLIST_FIELDS},
                         "reviewer_id": row["reviewer_id"], "date": row["date"]}
                fact_checklists.append(entry)
                gaps = identifier_check(entry, proposal)
                if gaps:
                    identifier_gaps[item] = gaps
        else:
            decision = judge_a[item]["decision"]
            approvals.append({"episode_id": item, "issue": issue, "pr": proposal["pr_number"], "verdict": "rejected",
                              "reason": decision["reason"], "applies_to_pair": decision["applies_to_pair"],
                              "reviewer_id": config["stage_id"], "date": routing["planned_at"][:10], "question_sha256": None,
                              "route": "agree_negative", "labelled_by": "route"})
    for name in ("episodes.approved.json", "fact_checklists.json"):
        # never replace a validity pass the stage did not write (gate F3: the S053c roots hold the user's labels)
        existing = run_root / name
        if existing.is_file() and read_json(existing).get("written_by") != REVIEW_STAGE_SCHEMA:
            raise ReviewError(f"finalize-would-replace-foreign-file:{name}")
    write_json(run_root / "episodes.approved.json", {"written_by": REVIEW_STAGE_SCHEMA, "schema_version": APPROVAL_SCHEMA, "source": source,
                                                     "note": STAGE_NOTE,
                                                     "approvals": approvals})
    write_json(run_root / "fact_checklists.json", {"schema_version": CHECKLIST_SCHEMA, "written_by": REVIEW_STAGE_SCHEMA,
                                                   "checklists": fact_checklists})
    record = stage_record(config, stage_root, routing, labels, schema, judge_a, judge_b, precision, rule, judge_a_identity)
    record.update({"outputs": {"episodes.approved.json": sha256_file(run_root / "episodes.approved.json"),
                               "fact_checklists.json": sha256_file(run_root / "fact_checklists.json")},
                   "checklists": checklist_meta, "identifier_gaps": identifier_gaps,
                   "human_cost_checklist_items": len(fact_checklists),
                   "approved_without_checklist": sorted(i for i, l in labels.items() if l["verdict"] == "approve" and i not in checklists)})
    write_json(stage_root / "review_stage.json", record)
    return {"approved": sum(1 for a in approvals if a["verdict"] == "approved"), "rejected": sum(1 for a in approvals if a["verdict"] == "rejected"),
            "checklists": len(fact_checklists), "identifier_gaps": len(identifier_gaps), "stop_rule_fired": rule["fired"]}


def stage_record(config: dict[str, Any], stage_root: Path, routing: dict[str, Any], labels: dict[str, Any], schema,
                 judge_a: dict[str, Any], judge_b: dict[str, Any], precision: dict[str, Any], rule: dict[str, Any],
                 judge_a_identity: dict[str, Any]) -> dict[str, Any]:
    controls = {"judge_a_search": judge_a, "judge_b": judge_b}
    for name, role in (("judge_a_bundle_only", "a_bundle_only"), ("calibration_qwen3", "calibration_qwen3")):
        rows = _rows(stage_root, role) if judge_file(stage_root, role).is_file() else {}
        controls[name] = rows
    b_rows = list(judge_b.values())
    agreement_ab = sum(1 for i in routing["routes"] if routing["routes"][i] != "disagree") / max(1, len(routing["routes"]))
    return {"schema_version": REVIEW_STAGE_SCHEMA, "stratum_key": routing["stratum_key"], "recorded_at": utc_now(),
            "stage_config_sha256": config["_sha256"], "judge_prompt": {k: config["judge_prompt"][k] for k in ("id", "sha256")},
            "decision_schema": {"id": schema.schema_id, "sha256": schema.sha256(), "agreement_rule": schema.agreement_rule},
            "bundles_sha256": routing["bundles_sha256"],
            "judges": {"judge_a": judge_a_identity,
                       "judge_b": {k: config["judge_b"][k] for k in ("model", "digest", "seed", "temperature", "num_ctx", "num_predict", "think")},
                       "calibration_judge": {k: config["calibration_judge"][k] for k in ("model", "digest")}},
            "routes": routing["route_counts"], "judge_a_positive": routing["judge_a_positive"], "judge_a_negative": routing["judge_a_negative"],
            "judge_invalid": {"judge_a": routing["judge_a_invalid"], "judge_b": routing["judge_b_invalid"]},
            "agreement_between_judges_descriptive": round(agreement_ab, 4),
            "samples": {k: routing[k] for k in ("calibration_positive", "calibration_negative", "census", "audit", "disagreements", "bound_sample")},
            "calibration": calibration_stats(schema, routing, labels, controls),
            "census_precision": {k: {kk: vv for kk, vv in v.items() if kk != "unlabelled"} for k, v in precision.items()},
            "bound": bound(schema, routing, labels, config["bound"]["confidence"]), "stop_rule": rule,
            "truncation": {"judge_b_bundles": len(b_rows), "judge_b_cut": sum(1 for r in b_rows if (r.get("truncation") or {}).get("cut")),
                           "judge_b_context_overflow": sum(1 for r in b_rows if r.get("context_overflow"))},
            "human_cost": {"blind_page_items": len(routing["page_items"]), "labelled": len(labels),
                           "labelled_with_code_change_confound": sum(
                               1 for b in _bundles(stage_root) if b["item_id"] in labels
                               and any(c["id"] == "code_change_confound" and c["result"] == "flag" for c in b["checks"])),
                           "full_review_items": len(labels) - len([i for i in routing["page_items"] if i in labels]),
                           "episodes": routing["items"]}}


def graduation_report(config: dict[str, Any], records: list[Path]) -> dict[str, Any]:
    """[U-7] reported, not active: which repository-years meet the prespecified criterion (gate F1)."""
    strata = [{"stratum_key": record["stratum_key"], "precision": record["census_precision"]}
              for record in (read_json(path) for path in sorted(records))]
    return {**graduation(strata, config), "records": [str(path) for path in sorted(records)]}
