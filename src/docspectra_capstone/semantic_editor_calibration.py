"""S050: replay retained proposals through the semantic editor only (spec §11).

``python -m docspectra_capstone replay-semantic-editor --proposals <patch_proposals.jsonl>
--evidence <lane root> --source <pinned source clone> --policy configs/authoring_policy_v2_ollama.yaml
--labels <label table .md> --output <root> [--model-policy ... --profile ... --budget-policy ...]
[--editorial-glob G ...] [--no-positives] [--dry-run]``

Development calibration of the v2 semantic editor before any v2 run: the
139 S023c proposals (128 ``append_v1``, 11 ``replace_section_v1``) are
judged as they stand -- the v1 diff as the exact before/after, the v1
evidence records routed by path class under the corpus's editorial-policy
globs, the v1 finding as diagnostic evidence, no diagnosis and no product
evidence (v1 had none). The positive fixtures are v2 proposals the
deterministic v2 author constructs over a small fixture corpus with
supported link defects, replayed through the same editor in the same pass.
The label table is frozen before the first call; the output is a decisions
JSONL (resumable by patch id) and ``calibration_summary.json`` with the
confusion table, per-class errors and every wrong-way accept. Nothing here
authors, applies or reads evaluator data; the leakage scan runs on every
payload before dispatch. This is calibration, not retrieval evidence.

S051a (``--cases <file.jsonl> --source <docstyle fixture pin> --policy
configs/authoring_policy_docstyle_ollama.yaml --output <root>``): the
constructed-case mode of the docstyle actions. Each case names a page of
the fixture pin (``path``, ``page_sha256``), the unit or section, the
content-excerpt evidence (``source_path`` + ``line`` of a tracked file), an
author output (its evidence ids as ``finding`` / ``evidence:<index>``
placeholders), the expected disposition and the expected catching layer
(``mechanical:<reason>`` or ``editor``). The case runs the mechanical
checks (``construct_docstyle_repair``) and, when they pass, the semantic
editor; the summary reports per case the layer that caught it, the
per-action counts and the editor's confusion table. ``--proposals``,
``--evidence``, ``--candidates`` and ``--labels`` are not required under
``--cases`` (the case file carries the labels); ``--cases`` beside
``--proposals`` is refused.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from docspectra_capstone.artifacts import read_jsonl, sha256_file, write_json
from docspectra_capstone.authoring import load_authoring_policy
from docspectra_capstone.authoring.edit_constructor import replaced_body_text
from docspectra_capstone.authoring.engine import (
    AuthoringError,
    PersonalOllamaAuthorEditor,
    _citation,
    _read_indexed_source,
)
from docspectra_capstone.authoring.refinement_v2 import (
    before_after_of,
    route_evidence,
    v2_metadata_of,
)
from docspectra_capstone.contracts import (
    AuthorCallContext,
    AuthorRolePayload,
    EditorRolePayload,
    EvidenceCitation,
    EvidenceRecord,
    ImprovementCandidate,
    PatchProposal,
    ResearchFinding,
)
from docspectra_capstone.contracts.refinement_v2 import (
    DEFAULT_EDITORIAL_POLICY_GLOBS,
    REFINEMENT_POLICY_V2,
    AuthorDiagnosis,
    AuthorIntervention,
    EvidenceRole,
    RefinementProposalV2,
    RoutedEvidence,
    TargetContext,
)
from docspectra_capstone.execution.personal import load_model_policy, load_personal_profile
from docspectra_capstone.lanes import run_lane
from docspectra_capstone.leakage import RoleLeakageError, validate_role_artifact

DECISIONS_FILE = "calibration_decisions.jsonl"
SUMMARY_FILE = "calibration_summary.json"
LABEL_ROW_RE = re.compile(r"^\|\s*(?P<patch_id>patch_[0-9a-f]+)\s*\|\s*(?P<expected>[a-z_]+)\s*\|\s*(?P<klass>[^|]*)\|\s*(?P<note>.*?)\s*\|$")
EXPECTED_VALUES = ("reject_recommended", "accept_recommended", "uncertain")
POSITIVE_EXPECTED = "accept_recommended"
FIXED_TIME = datetime(2026, 9, 18, 12, 0, tzinfo=UTC)
# The positive fixture corpus: the SP002c eight-page fixture (verbatim, its
# one unresolved link has no supported destination) plus four pages whose
# link defects the v2 preparer supports -- a root-relative path written as
# relative, a fragment naming a near slug, a missing reference definition
# with a title match and backlink, and a shared reference definition.
POSITIVE_FIXTURE_PAGES = {
    "index.md": "# Fixture docs\n\nStart here. Guides: [sync waves](guide/sync-waves.md), [hooks](guide/hooks.md), "
                "[pricing](guide/pricing.md), [refunds](guide/refunds.md). Reference: [glossary](reference/glossary.md).\n",
    "guide/sync-waves.md": "# Sync waves\n\nSync waves order resources by annotation. Waves run in order, lowest first.\n"
                           "Resources with the same wave sync together. See the [glossary](../reference/glossary.md).\n",
    "guide/hooks.md": "# Hooks\n\nHooks run before or after a sync. A PreSync hook runs first, then the sync;\n"
                      "a PostSync hook runs after it finishes. Configure the thing appropriately; several\n"
                      "hooks run per sync. See the [hook reference](../reference/hooks-reference.md).\n",
    "guide/pricing.md": "# Pricing\n\nThe pricing calculator estimates the cost of a deployment from its resource counts.\n"
                        "\n## Estimate\n\nRun the calculator before you apply; repeat the estimate after changes.\n",
    "guide/refunds.md": "# Refunds\n\nRefunds are granted within thirty days of purchase. Open a request on the billing page.\n",
    "guide/orphan.md": "# Orphan\n\nThis page is linked from nowhere and links nowhere.\n",
    "reference/glossary.md": "# Glossary\n\n- wave: an ordering annotation on a resource.\n- hook: a job run around a sync.\n"
                             "- link: a reference from one page to a target page of this repository.\n",
    "guide/faq.md": "# FAQ\n\n## How do sync waves order resources?\n\nSync waves order resources by annotation.\n",
    # the four repairable pages (S050 positives)
    "guide/rollouts.md": "# Rollouts\n\nA rollout applies resources wave by wave. Read [sync waves](guide/sync-waves.md) "
                         "before your first rollout.\n",
    "guide/estimates.md": "# Estimates\n\nBefore a large rollout, run the [pricing calculator](pricing.md#estimating) "
                          "and record the result.\n",
    "guide/billing.md": "# Billing\n\nInvoices follow the estimate. For terms see [Refunds][guide/refunds] and the "
                        "[glossary](../reference/glossary.md).\n",
    "reference/terms.md": "# Terms\n\nThe [glossary][gloss] defines every term; the [glossary][gloss] is short.\n\n"
                          "[gloss]: reference/glossary.md\n",
}


class CalibrationError(ValueError):
    pass


CASE_LAYER_MECHANICAL = "mechanical"
CASE_LAYER_EDITOR = "editor"
CASE_LAYER_NOT_DISPATCHED = "not_dispatched"
CASE_ACTIONS = ("specify_unit_v1", "enumerate_procedure_v1")


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *arguments], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.strip()


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LABEL_ROW_RE.match(line.strip())
        if not match:
            continue
        expected = match.group("expected")
        if expected not in EXPECTED_VALUES:
            raise CalibrationError(f"label table expected value unknown: {expected}")
        labels[match.group("patch_id")] = {"expected": expected, "class": match.group("klass").strip(),
                                           "note": match.group("note").strip()}
    if not labels:
        raise CalibrationError(f"label table has no rows: {path}")
    return labels


def _hunk_start(unified_diff: str) -> int:
    match = re.search(r"^@@ -(\d+)", unified_diff, flags=re.M)
    return int(match.group(1)) if match else 1


def v1_target_context(patch: PatchProposal, source_context: str) -> TargetContext:
    """The v1 proposal's object: the hunk's first line and its bounded surroundings."""
    lines = source_context.splitlines()
    start = _hunk_start(patch.unified_diff)
    removed = [line[1:] for line in patch.unified_diff.splitlines() if line.startswith("-") and not line.startswith("---")]
    line = min(max(start, 1), max(len(lines), 1))
    original = removed[0] if removed else (lines[line - 1] if lines else "")
    context_start = max(1, line - 6)
    context_end = min(len(lines), line + 6) if lines else 1
    text = "\n".join(lines[context_start - 1:context_end])[:6000]
    return TargetContext(object_id=f"v1:{patch.patch_id}", path=patch.path, source_line=line,
                         original_text=(original or "(append at end of file)")[:600], context_start_line=context_start,
                         context_end_line=max(context_end, context_start), context_text=text or "(empty page)")


def _adapter(*, policy_path: Path, model_policy_path: Path, profile_path: Path, budget_policy_path: Path,
             output_root: Path, source_commit: str, corpus_id: str, experiment_id: str) -> PersonalOllamaAuthorEditor:
    return PersonalOllamaAuthorEditor(
        load_authoring_policy(policy_path),
        profile=load_personal_profile(profile_path),
        model_policy=load_model_policy(model_policy_path),
        budget_policy_path=budget_policy_path,
        output_root=output_root / "model_calls",
        created_at=FIXED_TIME,
        max_input_tokens=2_400_000, max_output_tokens=480_000, max_total_tokens=2_880_000,
        max_model_runtime_seconds=14_400.0, max_wall_seconds=4 * 3600.0,
        call_context=AuthorCallContext(
            experiment_id=experiment_id, block_id="s050-calibration", seed=391960843,
            condition_id="semantic_editor_calibration", condition_execution_id="s050-calibration",
            source_identity_id="s050-calibration-source", upstream_source_commit=source_commit,
            upstream_source_tree=source_commit, translated_execution_commit=source_commit,
            translated_execution_tree=source_commit, corpus_id=corpus_id),
    )


def _decision_row(patch: PatchProposal, decision, *, kind: str, expected: dict[str, str], started: float) -> dict:
    return {
        "patch_id": patch.patch_id, "candidate_id": patch.candidate_id, "path": patch.path,
        "patch_type": patch.patch_type.value, "kind": kind, "expected": expected.get("expected"),
        "label_class": expected.get("class"), "label_note": expected.get("note"),
        "decision": decision.decision.value, "objections": [item.value for item in decision.objections],
        "required_changes": decision.required_changes, "evidence_assessment": decision.evidence_assessment,
        "risk_assessment": decision.risk_assessment, "summary": patch.summary,
        "input_tokens": decision.metadata.get("input_tokens"), "output_tokens": decision.metadata.get("output_tokens"),
        "latency_ms": decision.metadata.get("latency_ms"), "semantic_request_id": decision.metadata.get("semantic_request_id"),
        "wall_seconds": round(time.perf_counter() - started, 3), "recorded_at": datetime.now(UTC).isoformat(),
    }


def build_v1_payload(patch: PatchProposal, *, source_context: str, evidence: list[EvidenceRecord],
                     research: ResearchFinding, candidate: ImprovementCandidate | None,
                     editorial_globs: Sequence[str]) -> EditorRolePayload:
    citations = sorted((_citation(item) for item in evidence), key=lambda item: item.evidence_id)
    finding_ids = list(patch.workflow_provenance.finding_ids) if patch.workflow_provenance is not None else []
    finding_types = sorted({item.finding_type for item in candidate.finding_provenance}) if candidate is not None else []
    target = v1_target_context(patch, source_context)
    finding = RoutedEvidence(
        evidence_id="finding:" + ":".join(finding_ids), role=EvidenceRole.DIAGNOSTIC, source_path=patch.path,
        start_line=target.source_line, end_line=target.source_line, excerpt=target.original_text[:600],
        claim=(", ".join(finding_types) or "the selected finding") + f": the page {patch.path} was selected for "
              f"{candidate.issue_type if candidate is not None else 'link_repair'}; no object was prepared (v1 proposal)")
    diagnostic, editorial = route_evidence(citations, editorial_globs=tuple(editorial_globs), finding=finding)
    return EditorRolePayload(
        round_number=1, patch=patch, research_id=research.research_id, research_result=research.outcome,
        research_claims=research.claims, evidence=citations, source_context=source_context,
        workflow_provenance=patch.workflow_provenance,  # type: ignore[arg-type]
        patch_type=patch.patch_type,
        replaced_text=(replaced_body_text(source_context, patch.edit_target)
                       if patch.edit_target is not None and patch.patch_type.value == "replace_section_v1" else None),
        refinement_policy=REFINEMENT_POLICY_V2, target_context=target, diagnostic_evidence=diagnostic,
        product_evidence=[], editorial_policy=editorial, diagnosis=None, intervention=None,
        before_after=before_after_of(patch.unified_diff, path=patch.path, line=target.source_line),
    )


def build_positive_lane(root: Path, *, policy_path: Path, researcher_policy: Path, lane_config: Path) -> tuple[Path, Path]:
    """The deterministic v2 author over the positive fixture corpus; returns (lane_dir, repo)."""
    repo = root / "positive-repo"
    repo.mkdir(parents=True)
    for relative, text in POSITIVE_FIXTURE_PAGES.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "-c", "core.autocrlf=false", "add", "-A")
    _git(repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-q", "-m", "S050 positive fixture corpus")
    from docspectra_capstone.ingestion import ingest_markdown
    from docspectra_capstone.metrics import run_metrics
    from docspectra_capstone.rules import run_rules
    from docspectra_capstone.selection import run_selection

    ingest_markdown(repo_path=repo, docs_root=".", output_dir=root / "ingestion", created_at=FIXED_TIME)
    run_metrics(input_dir=root / "ingestion", output_dir=root / "metrics", created_at=FIXED_TIME)
    run_rules(input_dir=root / "metrics", output_dir=root / "rules", catalog_path=lane_config.parent / "rule_catalog.yaml",
              created_at=FIXED_TIME)
    run_selection(input_dir=root / "rules", output_dir=root / "selection",
                  config_path=lane_config.parent / "selection_config_exp1b.yaml", created_at=FIXED_TIME)
    lane_dir = root / "positive-lane"
    run_lane(mode="lightweight", input_dir=root / "selection", output_dir=lane_dir, config_path=lane_config,
             repo_path=repo, researcher_config_path=researcher_policy, authoring_config_path=policy_path,
             created_at=FIXED_TIME, ingestion_dir=root / "ingestion")
    return lane_dir, repo


def build_positive_payload(patch: PatchProposal, row: RefinementProposalV2, *, source_context: str,
                           evidence: list[EvidenceRecord], research: ResearchFinding) -> EditorRolePayload:
    meta = v2_metadata_of(patch) or {}
    diagnosis = AuthorDiagnosis.model_validate_json(json.dumps(meta["diagnosis"]))
    intervention = AuthorIntervention.model_validate_json(json.dumps(meta["intervention"]))
    citations = sorted((_citation(item) for item in evidence if item.evidence_id in patch.evidence_ids),
                       key=lambda item: item.evidence_id)
    diagnostic = [item for item in row.routed_evidence if item.role is EvidenceRole.DIAGNOSTIC]
    editorial = [item for item in row.routed_evidence if item.role is EvidenceRole.EDITORIAL_POLICY]
    assert row.primary_object is not None
    from docspectra_capstone.authoring.refinement_v2 import target_context_for

    target = target_context_for(source_context, row.primary_object)
    return EditorRolePayload(
        round_number=1, patch=patch, research_id=research.research_id, research_result=research.outcome,
        research_claims=research.claims, evidence=citations, source_context=source_context,
        workflow_provenance=patch.workflow_provenance,  # type: ignore[arg-type]
        patch_type=patch.patch_type, replaced_text=None,
        refinement_policy=REFINEMENT_POLICY_V2, target_context=target, diagnostic_evidence=diagnostic,
        product_evidence=list(row.product_evidence), editorial_policy=editorial,
        diagnosis=diagnosis, intervention=intervention,
        before_after=before_after_of(patch.unified_diff, path=patch.path, line=row.primary_object.source_line),
    )


def summarize(rows: list[dict], *, labels_sha256: str, policy_identity: dict, inputs: dict) -> dict:
    kinds = Counter(row["kind"] for row in rows)
    confusion: dict[str, Counter] = {}
    for row in rows:
        confusion.setdefault(str(row["expected"]), Counter())[row["decision"]] += 1
    per_class: dict[str, dict] = {}
    for row in rows:
        klass = str(row.get("label_class") or "")
        bucket = per_class.setdefault(klass, {"rows": 0, "accept_recommended": 0, "revise_recommended": 0,
                                              "reject_recommended": 0, "errors": 0})
        bucket["rows"] += 1
        bucket[row["decision"]] = bucket.get(row["decision"], 0) + 1
        if row["decision"] == "not_dispatched":
            bucket["errors"] += 0
        if row["expected"] == "reject_recommended" and row["decision"] != "reject_recommended":
            bucket["errors"] += 1
        if row["expected"] == "accept_recommended" and row["decision"] != "accept_recommended":
            bucket["errors"] += 1
    wrong_way_accepts = [
        {"patch_id": row["patch_id"], "path": row["path"], "patch_type": row["patch_type"], "class": row["label_class"],
         "summary": row["summary"], "objections": row["objections"], "evidence_assessment": row["evidence_assessment"]}
        for row in rows if row["expected"] == "reject_recommended" and row["decision"] == "accept_recommended"
    ]
    positives_rejected = [
        {"patch_id": row["patch_id"], "path": row["path"], "decision": row["decision"], "objections": row["objections"],
         "evidence_assessment": row["evidence_assessment"]}
        for row in rows if row["expected"] == "accept_recommended" and row["decision"] != "accept_recommended"
    ]
    negatives = [row for row in rows if row["expected"] == "reject_recommended"]
    return {
        "schema_version": "docspectra.semantic_editor_calibration.v1",
        "recorded_at": datetime.now(UTC).isoformat(),
        "inputs": inputs,
        "labels_sha256": labels_sha256,
        "policy_identity": policy_identity,
        "rows": len(rows),
        "not_dispatched": sum(1 for row in rows if row["decision"] == "not_dispatched"),
        "kinds": dict(sorted(kinds.items())),
        "confusion": {expected: dict(sorted(counts.items())) for expected, counts in sorted(confusion.items())},
        "negatives": len(negatives),
        "negatives_rejected": sum(1 for row in negatives if row["decision"] == "reject_recommended"),
        "negatives_revise": sum(1 for row in negatives if row["decision"] == "revise_recommended"),
        "negatives_accepted": len(wrong_way_accepts),
        "negative_rejection_rate": (sum(1 for row in negatives if row["decision"] == "reject_recommended") / len(negatives)
                                    if negatives else "not_applicable"),
        "positives": sum(1 for row in rows if row["expected"] == "accept_recommended"),
        "positives_accepted": sum(1 for row in rows if row["expected"] == "accept_recommended" and row["decision"] == "accept_recommended"),
        "uncertain": {row["patch_id"]: row["decision"] for row in rows if row["expected"] == "uncertain"},
        "per_class": per_class,
        "wrong_way_accepts": wrong_way_accepts,
        "positives_rejected": positives_rejected,
        "tokens": {"input": sum(int(row.get("input_tokens") or 0) for row in rows),
                   "output": sum(int(row.get("output_tokens") or 0) for row in rows),
                   "latency_ms": round(sum(float(row.get("latency_ms") or 0.0) for row in rows), 3)},
    }


def run_calibration(*, proposals_path: Path, lane_root: Path, source_repo: Path, policy_path: Path, labels_path: Path,
                    output_root: Path, model_policy_path: Path, profile_path: Path, budget_policy_path: Path,
                    editorial_globs: Sequence[str], candidates_path: Path | None, positives: bool,
                    dry_run: bool, resume: bool) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    labels = load_labels(labels_path)
    proposals = read_jsonl(proposals_path, PatchProposal)
    evidence_by_id = {item.evidence_id: item for item in read_jsonl(lane_root / "evidence_index.jsonl", EvidenceRecord)}
    research_by_candidate = {item.candidate_id: item for item in read_jsonl(lane_root / "research_findings.jsonl", ResearchFinding)}
    candidates: dict[str, ImprovementCandidate] = {}
    if candidates_path is None:
        derived = lane_root.parents[1] / "stages" / "selection_full" / "improvement_candidates.jsonl"
        candidates_path = derived if derived.is_file() else None
    if candidates_path is not None:
        candidates = {item.candidate_id: item for item in read_jsonl(candidates_path, ImprovementCandidate)}
    missing = sorted(item.patch_id for item in proposals if item.patch_id not in labels)
    if missing:
        raise CalibrationError(f"label table lacks {len(missing)} proposals: {', '.join(missing[:5])}")
    source_commit = _git(source_repo, "rev-parse", "HEAD")
    decisions_path = output_root / DECISIONS_FILE
    done: dict[str, dict] = {}
    if resume and decisions_path.is_file():
        for line in decisions_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["patch_id"]] = row
    policy = load_authoring_policy(policy_path)
    adapter = None if dry_run else _adapter(
        policy_path=policy_path, model_policy_path=model_policy_path, profile_path=profile_path,
        budget_policy_path=budget_policy_path, output_root=output_root / "negatives", source_commit=source_commit,
        corpus_id=proposals[0].corpus_id if proposals else "corpus", experiment_id="S050-semantic-editor-calibration")
    payload_sizes: list[dict] = []

    def judge(patch: PatchProposal, payload: EditorRolePayload, *, kind: str, expected: dict[str, str]) -> None:
        try:
            validate_role_artifact("model_adapter", "editor_request", payload, location=f"calibration[{patch.patch_id}]",
                                   validated_at=FIXED_TIME)
        except RoleLeakageError as error:
            raise CalibrationError(str(error)) from error
        prompt_chars = len(adapter._editor_prompt_v2(payload)) if adapter is not None else None
        payload_sizes.append({"patch_id": patch.patch_id, "kind": kind, "prompt_chars": prompt_chars})
        if dry_run or adapter is None:
            return
        started = time.perf_counter()
        try:
            decision = adapter.edit(payload)
        except AuthoringError as error:
            # A refused or failed call (context cap, transport) is recorded as
            # not dispatched and the replay continues; it is never a decision.
            row = {"patch_id": patch.patch_id, "candidate_id": patch.candidate_id, "path": patch.path,
                   "patch_type": patch.patch_type.value, "kind": kind, "expected": expected.get("expected"),
                   "label_class": expected.get("class"), "label_note": expected.get("note"), "decision": "not_dispatched",
                   "objections": [], "required_changes": [], "evidence_assessment": f"{type(error).__name__}: {error}"[:500],
                   "risk_assessment": "", "summary": patch.summary, "input_tokens": None, "output_tokens": None,
                   "latency_ms": None, "semantic_request_id": None,
                   "wall_seconds": round(time.perf_counter() - started, 3), "recorded_at": datetime.now(UTC).isoformat()}
            done[patch.patch_id] = row
            with decisions_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            sys.stderr.write(f"[{len(done)}] {kind} {patch.patch_id} not dispatched: {error}\n")
            sys.stderr.flush()
            return
        row = _decision_row(patch, decision, kind=kind, expected=expected, started=started)
        done[patch.patch_id] = row
        with decisions_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        sys.stderr.write(f"[{len(done)}] {kind} {patch.patch_id} expected={expected.get('expected')} "
                         f"decision={decision.decision.value} objections={[o.value for o in decision.objections]}\n")
        sys.stderr.flush()

    for patch in sorted(proposals, key=lambda item: item.patch_id):
        if patch.patch_id in done:
            continue
        research = research_by_candidate.get(patch.candidate_id)
        if research is None:
            raise CalibrationError(f"proposal lacks research: {patch.patch_id}")
        evidence = [evidence_by_id[item] for item in patch.evidence_ids if item in evidence_by_id]
        source_context = _read_indexed_source(source_repo, patch.path)
        payload = build_v1_payload(patch, source_context=source_context, evidence=evidence, research=research,
                                   candidate=candidates.get(patch.candidate_id), editorial_globs=editorial_globs)
        judge(patch, payload, kind="s023c_negative_or_labelled", expected=labels[patch.patch_id])

    positive_summary: dict = {"enabled": positives}
    if positives:
        positive_root = output_root / "positives"
        if positive_root.exists():
            shutil.rmtree(positive_root)
        lane_dir, repo = build_positive_lane(positive_root, policy_path=policy_path,
                                             researcher_policy=policy_path.parent / "researcher_policy.yaml",
                                             lane_config=policy_path.parent / "lane_exp2l_lightweight.yaml")
        rows = {row.patch_id: row for row in read_jsonl(lane_dir / "refinement_proposals.v2.jsonl", RefinementProposalV2)
                if row.patch_id is not None}
        positive_patches = read_jsonl(lane_dir / "patch_proposals.jsonl", PatchProposal)
        positive_evidence = read_jsonl(lane_dir / "evidence_index.jsonl", EvidenceRecord)
        positive_research = {item.candidate_id: item for item in read_jsonl(lane_dir / "research_findings.jsonl", ResearchFinding)}
        positive_summary.update({"constructed": len(positive_patches), "lane_dir": str(lane_dir),
                                 "rows": {row.disposition: 0 for row in rows.values()}})
        for row in rows.values():
            positive_summary["rows"][row.disposition] += 1
        if adapter is not None:
            adapter.output_root = output_root / "positives-calls" / "model_calls"
        for patch in sorted(positive_patches, key=lambda item: item.patch_id):
            if patch.patch_id in done:
                continue
            row = rows[patch.patch_id]
            payload = build_positive_payload(patch, row, source_context=_read_indexed_source(repo, patch.path),
                                             evidence=positive_evidence, research=positive_research[patch.candidate_id])
            judge(patch, payload, kind="v2_positive_fixture",
                  expected={"expected": POSITIVE_EXPECTED, "class": "v2_positive_fixture", "note": row.path})
    inputs = {
        "proposals": str(proposals_path), "proposals_sha256": sha256_file(proposals_path), "lane_root": str(lane_root),
        "source_repo": str(source_repo), "source_commit": source_commit, "policy": str(policy_path),
        "policy_sha256": sha256_file(policy_path), "labels": str(labels_path), "model_policy": str(model_policy_path),
        "editorial_globs": list(editorial_globs), "proposal_count": len(proposals), "positives": positive_summary,
        "dry_run": dry_run, "payload_sizes": payload_sizes,
    }
    summary = summarize(list(done.values()), labels_sha256=sha256_file(labels_path),
                        policy_identity=policy.identity.model_dump(mode="json"), inputs=inputs)
    if not dry_run:
        write_json(output_root / SUMMARY_FILE, summary)
    else:
        write_json(output_root / "calibration_dry_run.json", summary)
    return summary


# ---------------------------------------------------------------------------
# S051a: the constructed-case mode of the docstyle actions
# ---------------------------------------------------------------------------


def load_cases(path: Path) -> list[dict]:
    cases: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        required = {"case_id", "action", "path", "page_sha256", "rule_id", "author_output", "expected", "expected_layer",
                    "class", "note", "finding_ids"}
        missing = sorted(required - set(case))
        if missing or case["action"] not in CASE_ACTIONS or case["expected"] not in EXPECTED_VALUES:
            raise CalibrationError(f"case file row {number}: missing {missing} or an unknown action / expectation")
        if case["case_id"] in seen:
            raise CalibrationError(f"case file row {number}: duplicate case id {case['case_id']}")
        seen.add(case["case_id"])
        layer = str(case["expected_layer"])
        if layer != CASE_LAYER_EDITOR and not layer.startswith(CASE_LAYER_MECHANICAL + ":"):
            raise CalibrationError(f"case file row {number}: expected_layer is editor or mechanical:<reason>")
        if ("unit" in case) == ("section" in case):
            raise CalibrationError(f"case file row {number}: a case names a unit or a section")
        cases.append(case)
    if not cases:
        raise CalibrationError(f"case file has no rows: {path}")
    return cases


def _case_page(source_repo: Path, case: dict) -> str:
    from docspectra_capstone.artifacts import sha256_file

    target = source_repo / case["path"]
    if not target.is_file():
        raise CalibrationError(f"case {case['case_id']}: page missing from the source pin: {case['path']}")
    if sha256_file(target) != case["page_sha256"]:
        raise CalibrationError(f"case {case['case_id']}: page_sha256 differs from the pinned page {case['path']}")
    return _read_indexed_source(source_repo, case["path"])


def build_case_payload(case: dict, *, source_repo: Path, source_commit: str, corpus_id: str
                       ) -> tuple[AuthorRolePayload, AuthorDiagnosis, AuthorIntervention]:
    """The author payload of one constructed case and the typed author output it carries."""
    from docspectra_capstone.artifacts import stable_id
    from docspectra_capstone.authoring.content_evidence import content_tokens, path_class, token_pattern
    from docspectra_capstone.authoring.edit_constructor import scan_headings
    from docspectra_capstone.authoring.refinement_docstyle import docstyle_target_of, section_body_range
    from docspectra_capstone.contracts.core import ResearchOutcome
    from docspectra_capstone.contracts.refinement_v2 import CONTENT_EXCERPT_MAX_CHARS, ContentExcerptEvidence

    source_context = _case_page(source_repo, case)
    lines = source_context.splitlines(keepends=True)
    path = case["path"]
    if "unit" in case:
        line_start, line_end = int(case["unit"]["line_start"]), int(case["unit"]["line_end"])
        heading = None
        for index, _level, title in scan_headings(lines):
            if index < line_start - 1:
                heading = (index + 1, title)
        heading_line, heading_text = heading if heading is not None else (None, "")
        target_type, target_id = "text_unit", f"case:{case['case_id']}"
    else:
        heading_line = int(case["section"]["heading_line"])
        body = section_body_range(lines, heading_line)
        if body is None:
            raise CalibrationError(f"case {case['case_id']}: no section body under line {heading_line}")
        line_start, line_end = body
        heading_text = " ".join(lines[heading_line - 1].lstrip("#").split())
        target_type, target_id = "section", f"case:{case['case_id']}"
    built = docstyle_target_of(path=path, source_context=source_context, rule_id=case["rule_id"], target_type=target_type,
                               target_id=target_id, line_start=line_start, line_end=line_end, heading_line=heading_line,
                               heading_text=heading_text, finding_ids=list(case["finding_ids"]), counts={},
                               source_identity=source_commit)
    if built.context is None:
        raise CalibrationError(f"case {case['case_id']}: the object exceeds the target-context cap")
    unit_tokens = {token.text for token in content_tokens(built.target.original_text)}
    product: list[ContentExcerptEvidence] = []
    for entry in case.get("evidence", []):
        evidence_path, line = str(entry["source_path"]), int(entry["line"])
        file_lines = (source_repo / evidence_path).read_text(encoding="utf-8").splitlines()
        if not (1 <= line <= len(file_lines)):
            raise CalibrationError(f"case {case['case_id']}: evidence line {line} outside {evidence_path}")
        text = file_lines[line - 1].strip()[:CONTENT_EXCERPT_MAX_CHARS]
        pattern = token_pattern(unit_tokens)
        matched = sorted(set(pattern.findall(text))) if pattern is not None else []
        if not matched:
            raise CalibrationError(f"case {case['case_id']}: evidence line {evidence_path}:{line} matches no unit token")
        product.append(ContentExcerptEvidence(
            evidence_id=stable_id("content_excerpt", {"path": path, "object": built.target.object_id,
                                                      "source_path": evidence_path, "line": line}),
            source_path=evidence_path, line=line, excerpt=text, matched_tokens=matched, path_class=path_class(evidence_path)))
    ids = {"finding": built.finding.evidence_id, **{f"evidence:{index}": item.evidence_id for index, item in enumerate(product)}}

    def resolve(values: list) -> list[str]:
        return sorted({ids.get(str(value), str(value)) for value in values})

    output = json.loads(json.dumps(case["author_output"]))
    diagnosis_raw = dict(output["diagnosis"])
    diagnosis_raw["target_object_id"] = built.target.object_id
    diagnosis_raw["diagnostic_evidence_ids"] = resolve(diagnosis_raw.get("diagnostic_evidence_ids", ["finding"]))
    diagnosis_raw["content_evidence_ids"] = resolve(diagnosis_raw.get("content_evidence_ids", []))
    intervention_raw = dict(output["intervention"])
    intervention_raw["target_object_id"] = built.target.object_id
    diagnosis = AuthorDiagnosis.model_validate_json(json.dumps(diagnosis_raw))
    intervention = AuthorIntervention.model_validate_json(json.dumps(intervention_raw))
    citations = [EvidenceCitation(evidence_id=built.finding.evidence_id, source_path=path, repository_commit=source_commit,
                                  start_line=line_start, end_line=line_end, excerpt=built.finding.excerpt,
                                  claim_supported=built.claim, confidence=1.0)]
    for item in product:
        citations.append(EvidenceCitation(evidence_id=item.evidence_id, source_path=item.source_path,
                                          repository_commit=source_commit, start_line=item.line, end_line=item.line,
                                          excerpt=item.excerpt, claim_supported=f"documentation_cross_reference: {', '.join(item.matched_tokens)}",
                                          confidence=1.0))
    citations.sort(key=lambda item: item.evidence_id)
    payload = AuthorRolePayload(
        candidate_id=f"case_{case['case_id']}", corpus_id=corpus_id, path=path,
        issue_type="docstyle_repair", objective=f"calibration case {case['case_id']}", required_evidence=[],
        finding_ids=sorted(set(case["finding_ids"])), research_id=f"case_{case['case_id']}",
        research_result=ResearchOutcome.SUPPORTED, research_claims=[], evidence=citations, source_context=source_context,
        workflow_provenance=_case_provenance(case, corpus_id=corpus_id),
        metadata={"created_at": FIXED_TIME.isoformat()},
        refinement_policy=REFINEMENT_POLICY_V2, target_context=built.context, diagnostic_evidence=[built.finding],
        product_evidence=product, editorial_policy=[],
    )
    return payload, diagnosis, intervention


def _case_provenance(case: dict, *, corpus_id: str):
    from docspectra_capstone.contracts import WorkflowProvenance
    from docspectra_capstone.contracts.core import SignalFamily

    return WorkflowProvenance(
        lane=SignalFamily.DOCSTYLE, candidate_id=f"case_{case['case_id']}", finding_ids=sorted(set(case["finding_ids"])),
        selection_policy_id="s051a-calibration", selection_policy_content_hash="0" * 64,
        lane_protocol_id="s051a-calibration", lane_protocol_content_hash="0" * 64,
    )


def _case_patch(payload: AuthorRolePayload, diagnosis: AuthorDiagnosis, intervention: AuthorIntervention, repair,
                *, summary: str, rationale: str) -> PatchProposal:
    from docspectra_capstone.artifacts import stable_id
    from docspectra_capstone.authoring.engine import AUTHORING_ENGINE_VERSION, _risk_for_text
    from docspectra_capstone.authoring.refinement_v2 import v2_metadata
    from docspectra_capstone.contracts.core import DOCSTYLE_ACTION_SPACE

    assert payload.target_context is not None
    return PatchProposal(
        patch_id=stable_id("patch", {"candidate_id": payload.candidate_id, "unified_diff": repair.unified_diff}),
        candidate_id=payload.candidate_id, corpus_id=payload.corpus_id, author_id="s051a_calibration_case",
        path=payload.path, summary=summary, rationale=rationale, unified_diff=repair.unified_diff,
        evidence_ids=sorted({item.evidence_id for item in payload.evidence if item.evidence_id in diagnosis.diagnostic_evidence_ids}
                            | set(repair.content_evidence_ids) | set(repair.diagnostic_evidence_ids)),
        risk_level=_risk_for_text(" ".join((summary, rationale))), expected_effect="calibration case",
        created_at=FIXED_TIME, workflow_provenance=payload.workflow_provenance, patch_type=repair.patch_type,
        edit_target=repair.edit_target,
        metadata={"authoring_engine_version": AUTHORING_ENGINE_VERSION, "action_space": DOCSTYLE_ACTION_SPACE,
                  "patch_type": "docstyle_repair",
                  **v2_metadata(diagnosis, intervention, repair, payload.target_context.object_id)})


def summarize_cases(rows: list[dict], *, cases_sha256: str, policy_identity: dict, inputs: dict) -> dict:
    per_action: dict[str, dict] = {}
    for row in rows:
        bucket = per_action.setdefault(row["action"], {
            "cases": 0, "positives": 0, "negatives": 0, "caught_mechanically": 0, "checkable_negatives": 0,
            "checkable_negatives_caught": 0, "checkable_negatives_wrong_reason": 0, "editor_cases": 0,
            "editor_confusion": {}, "not_dispatched": 0, "layer_mismatches": []})
        bucket["cases"] += 1
        positive = row["expected"] == POSITIVE_EXPECTED
        bucket["positives" if positive else "negatives"] += 1
        expected_layer = str(row["expected_layer"])
        if row["layer"] == CASE_LAYER_MECHANICAL:
            bucket["caught_mechanically"] += 1
        if expected_layer.startswith(CASE_LAYER_MECHANICAL + ":"):
            bucket["checkable_negatives"] += 1
            if row["layer"] == CASE_LAYER_MECHANICAL:
                if row["reason"] == expected_layer.split(":", 1)[1]:
                    bucket["checkable_negatives_caught"] += 1
                else:
                    bucket["checkable_negatives_wrong_reason"] += 1
                    bucket["layer_mismatches"].append({"case_id": row["case_id"], "expected": expected_layer,
                                                       "observed": f"mechanical:{row['reason']}"})
            else:
                bucket["layer_mismatches"].append({"case_id": row["case_id"], "expected": expected_layer,
                                                   "observed": row["layer"]})
        elif row["layer"] == CASE_LAYER_MECHANICAL:
            bucket["layer_mismatches"].append({"case_id": row["case_id"], "expected": expected_layer,
                                               "observed": f"mechanical:{row['reason']}"})
        if row["layer"] == CASE_LAYER_EDITOR:
            bucket["editor_cases"] += 1
            confusion = bucket["editor_confusion"].setdefault(str(row["expected"]), {})
            confusion[str(row["decision"])] = confusion.get(str(row["decision"]), 0) + 1
        if row["layer"] == CASE_LAYER_NOT_DISPATCHED:
            bucket["not_dispatched"] += 1
    for bucket in per_action.values():
        bucket["mechanical_pass"] = (bucket["checkable_negatives_caught"] == bucket["checkable_negatives"]
                                     and not bucket["layer_mismatches"])
        editor_rows = [row for row in rows if row["layer"] == CASE_LAYER_EDITOR]
        bucket["editor_positives_accepted"] = sum(1 for row in editor_rows if row["expected"] == POSITIVE_EXPECTED
                                                  and row["decision"] == POSITIVE_EXPECTED and row["action"] in per_action)
    return {
        "schema_version": "docspectra.docstyle_calibration.v1",
        "recorded_at": datetime.now(UTC).isoformat(),
        "inputs": inputs, "cases_sha256": cases_sha256, "policy_identity": policy_identity,
        "rows": len(rows),
        "per_action": per_action,
        "mechanical_pass": all(bucket["mechanical_pass"] for bucket in per_action.values()),
        "layers": {layer: sum(1 for row in rows if row["layer"] == layer)
                   for layer in (CASE_LAYER_MECHANICAL, CASE_LAYER_EDITOR, CASE_LAYER_NOT_DISPATCHED)},
        "cases": [{key: row.get(key) for key in ("case_id", "action", "class", "expected", "expected_layer", "layer",
                                                "reason", "decision", "objections", "evidence_assessment")}
                  for row in rows],
        "tokens": {"input": sum(int(row.get("input_tokens") or 0) for row in rows),
                   "output": sum(int(row.get("output_tokens") or 0) for row in rows),
                   "latency_ms": round(sum(float(row.get("latency_ms") or 0.0) for row in rows), 3)},
    }


def run_case_calibration(*, cases_path: Path, source_repo: Path, policy_path: Path, output_root: Path,
                         model_policy_path: Path, profile_path: Path, budget_policy_path: Path, dry_run: bool,
                         resume: bool) -> dict:
    """S051a: every case through the mechanical checks and, when they pass, the semantic editor."""
    from docspectra_capstone.authoring.refinement_docstyle import construct_docstyle_repair
    from docspectra_capstone.authoring.refinement_v2 import LinkRepairRejected, LinkRepairRefused, before_after_of
    from docspectra_capstone.contracts import ACTION_SPACES
    from docspectra_capstone.contracts.core import DOCSTYLE_ACTION_SPACE

    output_root.mkdir(parents=True, exist_ok=True)
    cases = load_cases(cases_path)
    source_commit = _git(source_repo, "rev-parse", "HEAD")
    policy = load_authoring_policy(policy_path)
    if policy.source.action_space != DOCSTYLE_ACTION_SPACE:
        raise CalibrationError(f"--cases needs the docstyle policy, not {policy.source.action_space}")
    corpus_id = "s051a_calibration"
    decisions_path = output_root / DECISIONS_FILE
    done: dict[str, dict] = {}
    if resume and decisions_path.is_file():
        for line in decisions_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["case_id"]] = row
    adapter = None if dry_run else _adapter(
        policy_path=policy_path, model_policy_path=model_policy_path, profile_path=profile_path,
        budget_policy_path=budget_policy_path, output_root=output_root / "editor", source_commit=source_commit,
        corpus_id=corpus_id, experiment_id="S051a-docstyle-calibration")
    payload_sizes: list[dict] = []

    def record(row: dict) -> None:
        done[row["case_id"]] = row
        with decisions_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        sys.stderr.write(f"[{len(done)}] {row['action']} {row['case_id']} expected={row['expected']}/{row['expected_layer']} "
                         f"layer={row['layer']} reason={row.get('reason')} decision={row.get('decision')}\n")
        sys.stderr.flush()

    for case in cases:
        if case["case_id"] in done:
            continue
        started = time.perf_counter()
        base = {"case_id": case["case_id"], "action": case["action"], "path": case["path"], "class": case["class"],
                "note": case["note"], "expected": case["expected"], "expected_layer": case["expected_layer"],
                "decision": None, "objections": [], "required_changes": [], "evidence_assessment": "",
                "risk_assessment": "", "input_tokens": None, "output_tokens": None, "latency_ms": None,
                "semantic_request_id": None, "recorded_at": datetime.now(UTC).isoformat()}
        payload, diagnosis, intervention = build_case_payload(case, source_repo=source_repo, source_commit=source_commit,
                                                              corpus_id=corpus_id)
        try:
            validate_role_artifact("model_adapter", "author_request", payload, location=f"case[{case['case_id']}]",
                                   validated_at=FIXED_TIME)
        except RoleLeakageError as error:
            raise CalibrationError(str(error)) from error
        try:
            repair = construct_docstyle_repair(payload, diagnosis, intervention, admitted=ACTION_SPACES[DOCSTYLE_ACTION_SPACE])
        except LinkRepairRefused as error:
            record({**base, "layer": CASE_LAYER_MECHANICAL, "reason": error.reason,
                    "wall_seconds": round(time.perf_counter() - started, 3)})
            continue
        except LinkRepairRejected as error:
            record({**base, "layer": CASE_LAYER_MECHANICAL, "reason": error.reason, "detail": str(error)[:300],
                    "wall_seconds": round(time.perf_counter() - started, 3)})
            continue
        summary = str(case["author_output"].get("summary", f"{case['action']} on {case['path']}"))
        rationale = str(case["author_output"].get("rationale", diagnosis.description))
        patch = _case_patch(payload, diagnosis, intervention, repair, summary=summary, rationale=rationale)
        assert payload.target_context is not None
        editor_payload = EditorRolePayload(
            round_number=1, patch=patch, research_id=payload.research_id, research_result=payload.research_result,
            research_claims=[], evidence=payload.evidence, source_context=payload.source_context,
            workflow_provenance=payload.workflow_provenance, patch_type=patch.patch_type,
            replaced_text=replaced_body_text(payload.source_context, patch.edit_target) if patch.edit_target is not None else None,
            refinement_policy=REFINEMENT_POLICY_V2, target_context=payload.target_context,
            diagnostic_evidence=payload.diagnostic_evidence, product_evidence=payload.product_evidence,
            editorial_policy=payload.editorial_policy, diagnosis=diagnosis, intervention=intervention,
            before_after=before_after_of(patch.unified_diff, path=patch.path, line=payload.target_context.source_line),
        )
        try:
            validate_role_artifact("model_adapter", "editor_request", editor_payload, location=f"case[{case['case_id']}]",
                                   validated_at=FIXED_TIME)
        except RoleLeakageError as error:
            raise CalibrationError(str(error)) from error
        prompt_chars = len(adapter._editor_prompt_v2(editor_payload)) if adapter is not None else None
        payload_sizes.append({"case_id": case["case_id"], "prompt_chars": prompt_chars})
        if adapter is None:
            record({**base, "layer": CASE_LAYER_EDITOR, "reason": None, "decision": "dry_run",
                    "unified_diff": patch.unified_diff, "wall_seconds": round(time.perf_counter() - started, 3)})
            continue
        try:
            decision = adapter.edit(editor_payload)
        except AuthoringError as error:
            record({**base, "layer": CASE_LAYER_NOT_DISPATCHED, "reason": f"{type(error).__name__}: {error}"[:300],
                    "wall_seconds": round(time.perf_counter() - started, 3)})
            continue
        record({**base, "layer": CASE_LAYER_EDITOR, "reason": None, "decision": decision.decision.value,
                "objections": [item.value for item in decision.objections], "required_changes": decision.required_changes,
                "evidence_assessment": decision.evidence_assessment, "risk_assessment": decision.risk_assessment,
                "input_tokens": decision.metadata.get("input_tokens"), "output_tokens": decision.metadata.get("output_tokens"),
                "latency_ms": decision.metadata.get("latency_ms"), "semantic_request_id": decision.metadata.get("semantic_request_id"),
                "unified_diff": patch.unified_diff, "wall_seconds": round(time.perf_counter() - started, 3)})
    inputs = {"cases": str(cases_path), "cases_sha256": sha256_file(cases_path), "source_repo": str(source_repo),
              "source_commit": source_commit, "policy": str(policy_path), "policy_sha256": sha256_file(policy_path),
              "model_policy": str(model_policy_path), "case_count": len(cases), "dry_run": dry_run,
              "payload_sizes": payload_sizes}
    ordered = [done[case["case_id"]] for case in cases if case["case_id"] in done]
    summary = summarize_cases(ordered, cases_sha256=sha256_file(cases_path),
                              policy_identity=policy.identity.model_dump(mode="json"), inputs=inputs)
    write_json(output_root / ("calibration_dry_run.json" if dry_run else SUMMARY_FILE), summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="replay-semantic-editor", description=__doc__.splitlines()[0])
    parser.add_argument("--proposals", type=Path, default=None)
    parser.add_argument("--evidence", type=Path, default=None, help="the lane root (evidence_index.jsonl, research_findings.jsonl)")
    parser.add_argument("--source", type=Path, required=True, help="the pinned source clone the proposals were authored against")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--cases", type=Path, default=None, help="S051a: the constructed-case file of one docstyle action")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-policy", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--budget-policy", type=Path, default=None)
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--editorial-glob", action="append", default=None)
    parser.add_argument("--no-positives", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    configs = arguments.policy.resolve().parent
    if arguments.cases is not None:
        if arguments.proposals is not None or arguments.evidence is not None or arguments.labels is not None:
            sys.stderr.write("replay-semantic-editor failed: --cases is not combined with --proposals, --evidence or --labels\n")
            return 1
        try:
            summary = run_case_calibration(
                cases_path=arguments.cases.resolve(), source_repo=arguments.source.resolve(),
                policy_path=arguments.policy.resolve(), output_root=arguments.output.resolve(),
                model_policy_path=(arguments.model_policy or configs / "inference_policies" / "s019d_qwen3_14b_seed_391960843.yaml").resolve(),
                profile_path=(arguments.profile or configs / "profiles" / "personal_hybrid.yaml").resolve(),
                budget_policy_path=(arguments.budget_policy or configs / "budgets" / "exp2l_condition.yaml").resolve(),
                dry_run=arguments.dry_run, resume=not arguments.no_resume)
        except (CalibrationError, AuthoringError, OSError, ValueError) as error:
            sys.stderr.write(f"replay-semantic-editor failed: {type(error).__name__}: {error}\n")
            return 1
        sys.stdout.write(json.dumps({key: summary[key] for key in ("rows", "layers", "mechanical_pass")}, sort_keys=True) + "\n")
        return 0
    if arguments.proposals is None or arguments.evidence is None or arguments.labels is None:
        sys.stderr.write("replay-semantic-editor failed: --proposals, --evidence and --labels are required without --cases\n")
        return 1
    try:
        summary = run_calibration(
            proposals_path=arguments.proposals.resolve(), lane_root=arguments.evidence.resolve(),
            source_repo=arguments.source.resolve(), policy_path=arguments.policy.resolve(),
            labels_path=arguments.labels.resolve(), output_root=arguments.output.resolve(),
            model_policy_path=(arguments.model_policy or configs / "inference_policies" / "s019d_qwen3_14b_seed_391960843.yaml").resolve(),
            profile_path=(arguments.profile or configs / "profiles" / "personal_hybrid.yaml").resolve(),
            budget_policy_path=(arguments.budget_policy or configs / "budgets" / "exp2l_condition.yaml").resolve(),
            editorial_globs=tuple(arguments.editorial_glob or DEFAULT_EDITORIAL_POLICY_GLOBS),
            candidates_path=arguments.candidates.resolve() if arguments.candidates else None,
            positives=not arguments.no_positives, dry_run=arguments.dry_run, resume=not arguments.no_resume)
    except (CalibrationError, AuthoringError, OSError, ValueError) as error:
        sys.stderr.write(f"replay-semantic-editor failed: {type(error).__name__}: {error}\n")
        return 1
    sys.stdout.write(json.dumps({key: summary[key] for key in ("rows", "confusion", "negatives_rejected",
                                                                "negatives_accepted", "positives", "positives_accepted")},
                                sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - the cli module dispatches
    raise SystemExit(main())
