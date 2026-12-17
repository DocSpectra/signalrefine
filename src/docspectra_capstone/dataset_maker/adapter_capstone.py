"""``export-question-set``: the Capstone adapter (spec §15) to the EXP-2 carrier shape of ``exp2_corpus.py``.

Targets one corpus commit (Argo: ``42d66f7``, the ``exp1-nofaq`` pin).
Writes the four ``CIKM_FILES`` exactly as ``read_cikm_rows`` reads them:
``questions.jsonl`` (``question_id`` = ``argo_cd_dm_<episode_id[3:11]>``,
``question`` = ``task.prompt``), ``answers.jsonl`` (the resolution summary
+ numbered procedure), ``faq_support_audit.jsonl`` (``support_label:
supported``, ``top_docs[].doc_id`` = ``document_id(path relative to the
docs root)`` under ``cikm_flat_path_sha1_lower_v1``; in S053 the support
paths are the intervention's changed pages — no answerability judgment
exists yet — re-verified at the target commit: a blob that differs is
dropped ``support_moved``, an absent path ``support_removed``, a FAQ page
``faq_support``; an episode leaves the set only when no support survives,
``episode_no_support``), ``cikm_manifest.json`` and
``question_set_manifest.json`` (``answer_source``, ``consumable_by_lane``,
target commit, drop counts, the set's sha256). ``--status unreviewed``
selects exploratory records with zero reviews. The set is not consumed by
any lane in S053; ``apply_question_hygiene`` runs as a library call and its
four rule counts are reported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_jsonl, sha256_file, sha256_json, utc_now, write_json, write_jsonl
from docspectra_capstone.dataset_maker.export import EPISODES_FILE
from docspectra_capstone.dataset_maker.git_store import GitStore
from docspectra_capstone.exp2_corpus import apply_question_hygiene, document_id, excluded_by_cikm_pattern_v2, read_cikm_rows

STATUSES = ("unreviewed", "provisional", "core")


def _selected(record: dict[str, Any], status: str) -> bool:
    reviews = record["review"]["reviews"]
    if status == "unreviewed":
        return record["status"] == "exploratory" and not reviews and record["review"]["adjudication"] == "pending"
    if status == "provisional":
        return record["status"] == "exploratory" and len({r["reviewer_id"] for r in reviews}) == 1
    return record["status"] == "core"


def question_prefix(pilot: dict[str, Any]) -> str:
    return pilot["repository"].split("/", 1)[1].replace("-", "_") + "_dm_"


def export_question_set(run_root: Path, mirror: Path, pilot: dict[str, Any], *, status: str, out: Path,
                        target_commit: str | None = None) -> dict[str, Any]:
    if status not in STATUSES:
        raise DatasetMakerError(f"question-set-status:{status}")
    run_root, out = Path(run_root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise DatasetMakerError(f"question-set-out-not-empty:{out}")
    out.mkdir(parents=True, exist_ok=True)
    store = GitStore(mirror)
    target = target_commit or pilot.get("adapter_target_commit")
    if not target:
        raise DatasetMakerError("question-set-target-commit-required")
    target = store.rev_parse(target)
    root = pilot["docs_root"].rstrip("/")
    mapping = pilot["corpus_root_mapping"]
    target_tree = store.ls_tree(target, root)
    records = [r for r in read_jsonl(run_root / EPISODES_FILE) if _selected(r, status)]
    prefix = question_prefix(pilot)
    questions, answers, audit, manifest_rows = [], [], [], []
    counts = {"selected": len(records), "exported": 0, "faq_support": 0, "support_moved": 0, "support_removed": 0, "episode_no_support": 0}
    for record in records:
        d1 = record["snapshots"]["D1"]["revision"]
        d1_tree = store.ls_tree(d1, root)
        supports = record["supports"] or []
        paths = sorted({s["document_path"] for s in supports if s["snapshot"] == "D1"}) if supports else \
            sorted(p for p in record["intervention"]["changed_paths"] if p.startswith(root + "/") and p.endswith(".md"))
        support_source = "d1_supports" if supports else "intervention_changed_paths"
        surviving, drops = [], []
        for path in paths:
            relative = path[len(root) + 1:] if path.startswith(root + "/") else path
            if excluded_by_cikm_pattern_v2(relative, pilot["faq_patterns"]):
                counts["faq_support"] += 1
                drops.append({"path": path, "reason": "faq_support"})
            elif path not in target_tree:
                counts["support_removed"] += 1
                drops.append({"path": path, "reason": "support_removed"})
            elif target_tree[path] != d1_tree.get(path):
                counts["support_moved"] += 1
                drops.append({"path": path, "reason": "support_moved"})
            else:
                export_path = relative if mapping["source"] in (".", root) else relative
                surviving.append({"path": path, "doc_id": document_id(export_path)})
        qid = prefix + record["episode_id"][3:11]
        if not surviving:
            counts["episode_no_support"] += 1
            manifest_rows.append({"episode_id": record["episode_id"], "question_id": qid, "exported": False, "drops": drops})
            continue
        counts["exported"] += 1
        procedure = record["resolution"]["procedure"]
        answer = record["resolution"]["summary"] + ("".join(f"\n{i + 1}. {step}" for i, step in enumerate(procedure)) if procedure else "")
        questions.append({"question_id": qid, "question": record["task"]["prompt"]})
        answers.append({"question_id": qid, "answer": answer})
        audit.append({"question_id": qid, "support_label": "supported", "top_docs": [{"doc_id": s["doc_id"], "path": s["path"]} for s in surviving],
                      "support_source": support_source, "provenance_class": record["provenance"]["strength"]})
        manifest_rows.append({"episode_id": record["episode_id"], "question_id": qid, "exported": True, "provenance_class": record["provenance"]["strength"],
                              "revisions": {k: record["snapshots"][k]["revision"] for k in ("D0", "Dpre", "D1")},
                              "review_status": status, "supports": surviving, "drops": drops})
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "answers.jsonl", answers)
    write_jsonl(out / "faq_support_audit.jsonl", audit)
    write_json(out / "cikm_manifest.json", {"schema_version": "docspectra.dataset_maker_question_set_cikm_manifest.v1", "source_id": pilot["repository"],
                                            "run_root_manifest": "run_manifest.json", "target_commit": target, "docs_root": root,
                                            "import_policy": "cikm_flat_path_sha1_lower_v1", "exclude_policy": "cikm_faq_pattern_v2",
                                            "faq_patterns": pilot["faq_patterns"], "question_count": len(questions)})
    # the four E-S047 hygiene rules as a library call (the CLI admission needs an E-EXP2 config: S053b)
    q_rows, a_map, audit_map = read_cikm_rows(out)
    page_texts: dict[str, str] = {}
    for row in audit:
        for doc in row["top_docs"]:
            content = store.show_file(target, doc["path"])
            if content is not None:
                page_texts[doc["doc_id"]] = content.decode("utf-8", "replace")
    hygiene = apply_question_hygiene(q_rows, a_map, audit_map, page_texts)
    manifest = {"schema_version": "docspectra.dataset_maker_question_set.v1", "status": status, "target_commit": target,
                "answer_source": "resolution_candidate_unreviewed" if status == "unreviewed" else "resolution_reviewed",
                "consumable_by_lane": status != "unreviewed", "counts": counts,
                "hygiene": {"policy": hygiene["policy_id"], "removed": len(hygiene["removed"]), "rule_counts": hygiene["removed_counts"],
                            "retained": hygiene["retained_count"], "removed_ids": hygiene["removed"]},
                "episodes": manifest_rows, "exported_at": utc_now(),
                "files_sha256": {name: sha256_file(out / name) for name in ("questions.jsonl", "answers.jsonl", "faq_support_audit.jsonl", "cikm_manifest.json")}}
    manifest["set_sha256"] = sha256_json(manifest["files_sha256"])
    write_json(out / "question_set_manifest.json", manifest)
    return manifest
