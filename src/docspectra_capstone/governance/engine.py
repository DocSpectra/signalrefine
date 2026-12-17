"""Deterministic merge, supervisor, and isolated patch application."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from pydantic import TypeAdapter

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    write_json,
    write_jsonl,
    write_text,
)
from docspectra_capstone.contracts import (
    AuditEvent,
    EditorDecision,
    EvidenceRecord,
    FrontierDirectCandidate,
    ImprovementCandidate,
    LaneRevisionPlan,
    NegotiationOutcome,
    PatchProposal,
    ResearchFinding,
    RunStatus,
    TraceEvent,
)
from docspectra_capstone.contracts.authoring import NegotiationStatus
from docspectra_capstone.contracts.governance import (
    CandidateBranchManifest,
    IndexedPatchApplicationReceipt,
    MergeDecisionArtifact,
    MergeDisposition,
    PatchMergeResolution,
    PatchProvenanceArtifact,
    RevisionPlanArtifact,
    SupervisorDecisionArtifact,
)
from docspectra_capstone.contracts.ingestion import SourceSnapshotIdentity
from docspectra_capstone.contracts.core import (
    EditorDecisionType,
    RiskLevel,
    SignalFamily,
    SupervisorDecisionType,
)
from docspectra_capstone.leakage import (
    RoleLeakageError,
    default_policy_identity,
    validate_no_evaluation_leakage,
    validate_role_artifact,
)
from docspectra_capstone.source_git import (
    compile_candidate_source_dag,
    validate_candidate_source_bindings,
    validate_prepared_source,
)

_HUNK = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_LANE_RANK = {lane: index for index, lane in enumerate(SignalFamily)}
_CANDIDATE_ADAPTER = TypeAdapter(ImprovementCandidate | FrontierDirectCandidate)


class GovernanceError(RuntimeError):
    """Raised when governance cannot safely produce a candidate branch."""


@dataclass(frozen=True)
class _PatchShape:
    target: str
    ranges: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class GovernanceResult:
    merge_decision: MergeDecisionArtifact
    supervisor_decisions: list[SupervisorDecisionArtifact]
    revision_plan: RevisionPlanArtifact
    provenance: list[PatchProvenanceArtifact]
    manifest: CandidateBranchManifest
    output_dir: Path
    candidate_worktree: Path


def _validate_governance_payload(value: Any, *, location: str) -> None:
    try:
        validate_no_evaluation_leakage(value, location=location)
    except RoleLeakageError as error:
        raise GovernanceError(str(error)) from error


def _git(
    repo: Path,
    *arguments: str,
    check: bool = True,
    input_text: str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    raw = subprocess.run(
        [verification_git_executable(), *arguments],
        cwd=repo,
        input=input_text.encode("utf-8") if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env=env,
    )
    completed = subprocess.CompletedProcess(
        raw.args,
        raw.returncode,
        raw.stdout.decode("utf-8", errors="replace"),
        raw.stderr.decode("utf-8", errors="replace"),
    )
    if check and completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise GovernanceError(f"git {' '.join(arguments)} failed: {detail}")
    return completed


def _safe_target(repo: Path, value: str) -> Path:
    normalized = value.replace("\\", "/")
    if (
        not normalized
        or normalized.startswith("/")
        or re.match(r"^[A-Za-z]:", normalized)
        or ".." in Path(normalized).parts
    ):
        raise GovernanceError(f"unsafe patch target: {value}")
    if Path(normalized).suffix.casefold() not in {".md", ".markdown"}:
        raise GovernanceError(f"patch target is not Markdown: {value}")
    target = (repo / normalized).resolve()
    if repo != target and repo not in target.parents:
        raise GovernanceError(f"patch target escapes repository: {value}")
    if not target.is_file():
        raise GovernanceError(f"patch target does not exist: {value}")
    return target


def _index_entry(repo: Path, path: str) -> tuple[str, str]:
    line = _git(repo, "ls-files", "--stage", "--", path).stdout.strip()
    if not line or "\n" in line:
        raise GovernanceError(f"index lacks one exact stage-0 entry: {path}")
    try:
        prefix, observed_path = line.split("\t", 1)
        mode, blob, stage = prefix.split(" ", 2)
    except ValueError as error:
        raise GovernanceError(f"malformed index entry: {path}") from error
    if observed_path != path or stage != "0":
        raise GovernanceError(f"index entry is not exact stage 0: {path}")
    return mode, blob


def _commit_input_hash(repo: Path, commit: str) -> str:
    raw = subprocess.run(
        [verification_git_executable(), "cat-file", "commit", commit],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if raw.returncode:
        raise GovernanceError("candidate commit object is unavailable")
    return hashlib.sha256(raw.stdout).hexdigest()


def _parse_patch(patch: PatchProposal, repo: Path) -> _PatchShape:
    lines = patch.unified_diff.splitlines()
    if (
        len(lines) < 2
        or not lines[0].startswith("--- a/")
        or not lines[1].startswith("+++ b/")
        or lines[0][6:] != lines[1][6:]
    ):
        raise GovernanceError(
            f"patch {patch.patch_id} must modify exactly one existing file"
        )
    target = lines[0][6:].replace("\\", "/")
    if target != patch.path.replace("\\", "/"):
        raise GovernanceError(
            f"patch {patch.patch_id} target does not match proposal path"
        )
    _safe_target(repo, target)
    ranges: list[tuple[int, int]] = []
    old_line: int | None = None
    old_remaining: int | None = None
    new_remaining: int | None = None
    saw_body_line = False
    for line in lines[2:]:
        match = _HUNK.match(line)
        if match is not None:
            if old_remaining not in (None, 0) or new_remaining not in (None, 0):
                raise GovernanceError(
                    f"patch {patch.patch_id} hunk line counts do not match its header"
                )
            old_line = int(match.group("old_start"))
            old_remaining = int(match.group("old_count") or "1")
            new_remaining = int(match.group("new_count") or "1")
            saw_body_line = False
            continue
        if old_line is None:
            raise GovernanceError(
                f"patch {patch.patch_id} contains content outside a unified-diff hunk"
            )
        if line == "\\ No newline at end of file":
            if not saw_body_line:
                raise GovernanceError(
                    f"patch {patch.patch_id} has a misplaced no-newline marker"
                )
            continue
        if line.startswith(" "):
            old_remaining -= 1
            new_remaining -= 1
            old_line += 1
        elif line.startswith("-"):
            old_remaining -= 1
            ranges.append((old_line, old_line))
            old_line += 1
        elif line.startswith("+"):
            new_remaining -= 1
            ranges.append((old_line, old_line))
        else:
            raise GovernanceError(
                f"patch {patch.patch_id} contains an unmarked hunk line"
            )
        saw_body_line = True
        if old_remaining < 0 or new_remaining < 0:
            raise GovernanceError(
                f"patch {patch.patch_id} hunk exceeds its declared line counts"
            )
    if old_remaining not in (None, 0) or new_remaining not in (None, 0):
        raise GovernanceError(
            f"patch {patch.patch_id} hunk line counts do not match its header"
        )
    if not ranges:
        raise GovernanceError(f"patch {patch.patch_id} contains no unified-diff hunk")
    return _PatchShape(target=target, ranges=tuple(ranges))


INAPPLICABLE_PATCH_RATIONALE = (
    "Rejected because the patch does not apply cleanly to the pinned source "
    "(pre-supervisor applicability check: git apply --check --index "
    "--whitespace=error-all)."
)


def _check_patch_applicability(patch: PatchProposal, repo: Path) -> str | None:
    """Return the applicability failure for one patch, or None when it applies.

    Since S024 an inapplicable patch (for example a model-authored addition
    carrying CR line endings or trailing whitespace that survived
    normalization) is rejected by the supervisor instead of failing the
    whole condition; the git diagnostic is kept out of scanned artifacts.
    """
    try:
        _git(
            repo,
            "apply",
            "--check",
            "--index",
            "--whitespace=error-all",
            "-",
            input_text=patch.unified_diff,
        )
    except GovernanceError as error:
        return str(error)
    return None


def _overlaps(left: _PatchShape, right: _PatchShape) -> bool:
    if left.target != right.target:
        return False
    return any(
        left_start <= right_end and right_start <= left_end
        for left_start, left_end in left.ranges
        for right_start, right_end in right.ranges
    )


def _priority(
    patch: PatchProposal,
    candidates: dict[str, ImprovementCandidate | FrontierDirectCandidate],
) -> tuple[int, int, str, str]:
    candidate = candidates[patch.candidate_id]
    lane = patch.workflow_provenance.lane if patch.workflow_provenance else candidate.lane
    lane_rank = _LANE_RANK[lane] if lane is not None else len(_LANE_RANK)
    return (-candidate.priority, lane_rank, patch.path, patch.patch_id)


def _read_candidates(path: Path) -> list[ImprovementCandidate | FrontierDirectCandidate]:
    records: list[ImprovementCandidate | FrontierDirectCandidate] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            records.append(_CANDIDATE_ADAPTER.validate_json(line))
        except ValueError as error:
            raise GovernanceError(
                f"invalid candidate artifact at line {line_number}: {error}"
            ) from error
    return records


def _load_inputs(
    lane_dir: Path,
    candidate_file: Path,
) -> tuple[
    LaneRevisionPlan,
    list[ImprovementCandidate | FrontierDirectCandidate],
    list[PatchProposal],
    list[EditorDecision],
    list[NegotiationOutcome],
    list[ResearchFinding],
    list[EvidenceRecord],
]:
    required = {
        "lane_revision_plan.json": None,
        "patch_proposals.jsonl": PatchProposal,
        "editor_decisions.jsonl": EditorDecision,
        "negotiation_outcomes.jsonl": NegotiationOutcome,
        "research_findings.jsonl": ResearchFinding,
        "evidence_index.jsonl": EvidenceRecord,
    }
    for name in required:
        if not (lane_dir / name).is_file():
            raise GovernanceError(f"required lane artifact is missing: {name}")
    if not candidate_file.is_file():
        raise GovernanceError(f"candidate artifact is missing: {candidate_file}")
    return (
        read_json(lane_dir / "lane_revision_plan.json", LaneRevisionPlan),
        _read_candidates(candidate_file),
        read_jsonl(lane_dir / "patch_proposals.jsonl", PatchProposal),
        read_jsonl(lane_dir / "editor_decisions.jsonl", EditorDecision),
        read_jsonl(lane_dir / "negotiation_outcomes.jsonl", NegotiationOutcome),
        read_jsonl(lane_dir / "research_findings.jsonl", ResearchFinding),
        read_jsonl(lane_dir / "evidence_index.jsonl", EvidenceRecord),
    )


def _unique_by(records: list[Any], field: str, label: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for record in records:
        key = getattr(record, field)
        if key in result:
            raise GovernanceError(f"duplicate {label} ID: {key}")
        result[key] = record
    return result


def _validate_inputs(
    *,
    source_repo: Path,
    source_commit: str,
    lane_plan: LaneRevisionPlan,
    candidates: list[ImprovementCandidate | FrontierDirectCandidate],
    patches: list[PatchProposal],
    decisions: list[EditorDecision],
    outcomes: list[NegotiationOutcome],
    research: list[ResearchFinding],
    evidence: list[EvidenceRecord],
) -> tuple[
    dict[str, ImprovementCandidate | FrontierDirectCandidate],
    dict[str, list[EditorDecision]],
    dict[str, NegotiationOutcome],
    dict[str, ResearchFinding],
    dict[str, EvidenceRecord],
    dict[str, _PatchShape],
    dict[str, str],
]:
    for location, payload in (
        ("merge.lane_plan", lane_plan),
        ("merge.candidates", candidates),
        ("merge.patches", patches),
        ("merge.editor_decisions", decisions),
        ("merge.negotiation_outcomes", outcomes),
        ("merge.research_findings", research),
        ("merge.evidence", evidence),
    ):
        _validate_governance_payload(payload, location=location)
    try:
        for role, artifact_class, payload, location in (
            ("merge", "lane_revision_plan", lane_plan, "merge.lane_plan"),
            ("merge", "patch_proposal", patches, "merge.patches"),
            ("merge", "editor_decision", decisions, "merge.editor_decisions"),
            ("merge", "negotiation_outcome", outcomes, "merge.negotiation_outcomes"),
            ("merge", "research_finding", research, "merge.research_findings"),
            ("merge", "evidence_record", evidence, "merge.evidence"),
        ):
            validate_role_artifact(
                role, artifact_class, payload, location=location
            )
        for candidate in candidates:
            validate_role_artifact(
                "merge",
                (
                    "frontier_direct_candidate"
                    if isinstance(candidate, FrontierDirectCandidate)
                    else "improvement_candidate"
                ),
                candidate,
                location="merge.candidates",
            )
    except RoleLeakageError as error:
        raise GovernanceError(str(error)) from error
    candidate_by_id = _unique_by(candidates, "candidate_id", "candidate")
    patch_by_id = _unique_by(patches, "patch_id", "patch")
    outcome_by_patch = {
        item.patch_id: item for item in outcomes if item.patch_id is not None
    }
    if len(outcome_by_patch) != len([item for item in outcomes if item.patch_id]):
        raise GovernanceError("duplicate negotiation outcome patch linkage")
    research_by_candidate = _unique_by(research, "candidate_id", "research candidate")
    evidence_by_id = _unique_by(evidence, "evidence_id", "evidence")
    decisions_by_patch: dict[str, list[EditorDecision]] = {}
    for item in decisions:
        decisions_by_patch.setdefault(item.patch_id, []).append(item)
    for values in decisions_by_patch.values():
        values.sort(key=lambda item: (item.round_number, item.editor_decision_id))
    if lane_plan.patch_proposal_ids != sorted(patch_by_id):
        raise GovernanceError("lane revision plan does not match patch proposals")
    if any(item.corpus_id != lane_plan.corpus_id for item in candidates):
        raise GovernanceError("candidate corpus does not match lane revision plan")
    shapes: dict[str, _PatchShape] = {}
    inapplicable: dict[str, str] = {}
    for patch in patches:
        candidate = candidate_by_id.get(patch.candidate_id)
        if candidate is None:
            raise GovernanceError(f"patch has unknown candidate: {patch.patch_id}")
        provenance = patch.workflow_provenance
        if (
            provenance is None
            or provenance.candidate_id != candidate.candidate_id
            or provenance.finding_ids != candidate.finding_ids
            or provenance.lane != candidate.lane
        ):
            raise GovernanceError(f"patch loses candidate provenance: {patch.patch_id}")
        packet = research_by_candidate.get(candidate.candidate_id)
        if packet is None or packet.research_id not in {
            item.research_id for item in research
        }:
            raise GovernanceError(f"patch lacks linked research: {patch.patch_id}")
        if packet.repository_commit != source_commit:
            raise GovernanceError(
                f"stale research source for patch {patch.patch_id}: "
                f"{packet.repository_commit} != {source_commit}"
            )
        if not set(patch.evidence_ids).issubset(evidence_by_id):
            raise GovernanceError(f"patch has unknown evidence: {patch.patch_id}")
        for evidence_id in patch.evidence_ids:
            record = evidence_by_id[evidence_id]
            if record.repository_commit != source_commit:
                raise GovernanceError(
                    f"stale evidence source for patch {patch.patch_id}"
                )
        outcome = outcome_by_patch.get(patch.patch_id)
        if outcome is None:
            raise GovernanceError(f"patch lacks negotiation outcome: {patch.patch_id}")
        patch_decisions = decisions_by_patch.get(patch.patch_id, [])
        if (
            not patch_decisions
            or outcome.final_editor_decision_id
            != patch_decisions[-1].editor_decision_id
        ):
            raise GovernanceError(
                f"patch lacks its final editor decision: {patch.patch_id}"
            )
        shapes[patch.patch_id] = _parse_patch(patch, source_repo)
        failure = _check_patch_applicability(patch, source_repo)
        if failure is not None:
            inapplicable[patch.patch_id] = failure
    return (
        candidate_by_id,
        decisions_by_patch,
        outcome_by_patch,
        research_by_candidate,
        evidence_by_id,
        shapes,
        inapplicable,
    )


def _merge(
    *,
    corpus_id: str,
    source_commit: str,
    patches: list[PatchProposal],
    candidates: dict[str, ImprovementCandidate | FrontierDirectCandidate],
    shapes: dict[str, _PatchShape],
    created_at: datetime,
) -> MergeDecisionArtifact:
    patch_by_id = {item.patch_id: item for item in patches}
    priority_order = [
        item.patch_id for item in sorted(patches, key=lambda item: _priority(item, candidates))
    ]
    rank = {patch_id: index + 1 for index, patch_id in enumerate(priority_order)}
    patch_hashes = {
        item.patch_id: item.patch_hash or sha256_json(item)
        for item in patches
    }
    diff_hashes = {
        item.patch_id: hashlib.sha256(item.unified_diff.encode("utf-8")).hexdigest()
        for item in patches
    }
    representatives: dict[str, str] = {}
    duplicate_of: dict[str, str] = {}
    for patch_id in priority_order:
        digest = diff_hashes[patch_id]
        if digest in representatives:
            duplicate_of[patch_id] = representatives[digest]
        else:
            representatives[digest] = patch_id
    canonical = [item for item in priority_order if item not in duplicate_of]
    conflicts: dict[str, set[str]] = {item: set() for item in canonical}
    compatible: dict[str, set[str]] = {item: set() for item in canonical}
    for index, left in enumerate(canonical):
        for right in canonical[index + 1 :]:
            if shapes[left].target != shapes[right].target:
                continue
            if _overlaps(shapes[left], shapes[right]):
                conflicts[left].add(right)
                conflicts[right].add(left)
            else:
                compatible[left].add(right)
                compatible[right].add(left)
    resolutions: list[PatchMergeResolution] = []
    for patch_id in sorted(patch_by_id):
        if patch_id in duplicate_of:
            disposition = MergeDisposition.DUPLICATE
            rationale = (
                f"Exact duplicate of higher-priority patch {duplicate_of[patch_id]}."
            )
        elif conflicts[patch_id]:
            disposition = MergeDisposition.CONFLICT
            rationale = "Overlapping hunks require human reconciliation."
        else:
            disposition = MergeDisposition.FORWARD
            rationale = "Patch is unique and has no overlapping hunk."
        resolutions.append(
            PatchMergeResolution(
                patch_id=patch_id,
                priority_rank=rank[patch_id],
                patch_hash=patch_hashes[patch_id],
                disposition=disposition,
                duplicate_of=duplicate_of.get(patch_id),
                conflicts_with=sorted(conflicts.get(patch_id, set())),
                compatible_with=sorted(compatible.get(patch_id, set())),
                rationale=rationale,
            )
        )
    merge_input = {
        "corpus_id": corpus_id,
        "source_commit": source_commit,
        "priority_order": priority_order,
        "patch_hashes": patch_hashes,
        "resolutions": [item.model_dump(mode="json") for item in resolutions],
    }
    return MergeDecisionArtifact(
        merge_decision_id=stable_id("merge_decision", merge_input),
        corpus_id=corpus_id,
        source_commit=source_commit,
        input_patch_ids=sorted(patch_by_id),
        priority_order=priority_order,
        resolutions=resolutions,
        merge_input_hash=sha256_json(merge_input),
        requires_human_review=any(
            item.disposition == MergeDisposition.CONFLICT for item in resolutions
        ),
        rationale=(
            "Deterministic priority, exact-diff duplication, and hunk-overlap "
            "checks completed; merge recommendations do not approve patches."
        ),
        created_at=created_at,
    )


def _supervise(
    *,
    merge: MergeDecisionArtifact,
    patches: list[PatchProposal],
    decisions_by_patch: dict[str, list[EditorDecision]],
    outcomes_by_patch: dict[str, NegotiationOutcome],
    research_by_candidate: dict[str, ResearchFinding],
    max_approved_patches: int,
    created_at: datetime,
    inapplicable: dict[str, str] | None = None,
) -> list[SupervisorDecisionArtifact]:
    patch_by_id = {item.patch_id: item for item in patches}
    resolution_by_id = {item.patch_id: item for item in merge.resolutions}
    inapplicable = inapplicable or {}
    accepted = 0
    result: list[SupervisorDecisionArtifact] = []
    for patch_id in merge.priority_order:
        patch = patch_by_id[patch_id]
        resolution = resolution_by_id[patch_id]
        outcome = outcomes_by_patch[patch_id]
        final_editor = decisions_by_patch[patch_id][-1]
        budget_rank: int | None = None
        if patch_id in inapplicable:
            decision = SupervisorDecisionType.REJECT
            rationale = INAPPLICABLE_PATCH_RATIONALE
        elif resolution.disposition == MergeDisposition.DUPLICATE:
            decision = SupervisorDecisionType.REJECT
            rationale = "Rejected because the merge stage identified an exact duplicate."
        elif resolution.disposition == MergeDisposition.CONFLICT:
            decision = SupervisorDecisionType.ESCALATE_TO_HUMAN
            rationale = "Escalated because overlapping patch hunks require reconciliation."
        elif outcome.status == NegotiationStatus.MORE_RESEARCH_REQUIRED:
            decision = SupervisorDecisionType.REQUEST_RESEARCH
            rationale = "Deferred until the typed request for repository research is resolved."
        elif outcome.status in {
            NegotiationStatus.REJECT_RECOMMENDED,
            NegotiationStatus.WITHDRAWN,
        }:
            decision = SupervisorDecisionType.REJECT
            rationale = "Rejected in agreement with the terminal negotiation outcome."
        elif outcome.status == NegotiationStatus.ESCALATED:
            decision = SupervisorDecisionType.ESCALATE_TO_HUMAN
            rationale = "Escalated in agreement with the bounded negotiation outcome."
        elif final_editor.decision != EditorDecisionType.ACCEPT_RECOMMENDED:
            decision = SupervisorDecisionType.REQUEST_REVISION
            rationale = "A final editor acceptance is required before approval."
        elif patch.risk_level == RiskLevel.HIGH:
            decision = SupervisorDecisionType.ESCALATE_TO_HUMAN
            rationale = "High-risk documentation changes require human approval."
        elif accepted >= max_approved_patches:
            decision = SupervisorDecisionType.DEFER
            rationale = "Deferred because the approved-patch budget is exhausted."
        else:
            accepted += 1
            budget_rank = accepted
            decision = SupervisorDecisionType.ACCEPT
            rationale = (
                "Accepted after evidence, editor, merge, risk, source, and budget checks."
            )
        packet = research_by_candidate[patch.candidate_id]
        identity = {
            "patch_id": patch_id,
            "patch_hash": resolution.patch_hash,
            "decision": decision.value,
            "merge_decision_id": merge.merge_decision_id,
            "final_editor_decision_id": final_editor.editor_decision_id,
            "negotiation_id": outcome.negotiation_id,
            "source_commit": merge.source_commit,
            "budget_rank": budget_rank,
        }
        result.append(
            SupervisorDecisionArtifact(
                supervisor_decision_id=stable_id("supervisor_decision", identity),
                patch_id=patch_id,
                patch_hash=resolution.patch_hash,
                decision=decision,
                rationale=rationale,
                merge_decision_id=merge.merge_decision_id,
                final_editor_decision_id=final_editor.editor_decision_id,
                negotiation_id=outcome.negotiation_id,
                research_ids=[packet.research_id],
                evidence_ids=patch.evidence_ids,
                source_commit=merge.source_commit,
                budget_rank=budget_rank,
                created_at=created_at,
            )
        )
    return sorted(result, key=lambda item: item.patch_id)


def _plan(
    *,
    run_id: str,
    lane_plan: LaneRevisionPlan,
    merge: MergeDecisionArtifact,
    decisions: list[SupervisorDecisionArtifact],
    outcomes: list[NegotiationOutcome],
    max_approved_patches: int,
    created_at: datetime,
) -> RevisionPlanArtifact:
    accepted = sorted(
        item.patch_id
        for item in decisions
        if item.decision == SupervisorDecisionType.ACCEPT
    )
    rejected = sorted(
        item.patch_id
        for item in decisions
        if item.decision == SupervisorDecisionType.REJECT
    )
    escalated = sorted(
        item.patch_id
        for item in decisions
        if item.decision == SupervisorDecisionType.ESCALATE_TO_HUMAN
    )
    deferred = sorted(
        item.patch_id
        for item in decisions
        if item.decision
        in {
            SupervisorDecisionType.DEFER,
            SupervisorDecisionType.REQUEST_RESEARCH,
            SupervisorDecisionType.REQUEST_REVISION,
        }
    )
    branch = f"candidate/docs-refinement-{run_id}"
    payload = {
        "corpus_id": lane_plan.corpus_id,
        "source_commit": merge.source_commit,
        "candidate_branch": branch,
        "merge_decision_id": merge.merge_decision_id,
        "supervisor_decision_ids": sorted(
            item.supervisor_decision_id for item in decisions
        ),
        "accepted_patch_ids": accepted,
        "deferred_patch_ids": deferred,
        "rejected_patch_ids": rejected,
        "escalated_patch_ids": escalated,
        "non_authorable_negotiation_ids": sorted(
            item.negotiation_id for item in outcomes if item.patch_id is None
        ),
        "max_approved_patches": max_approved_patches,
    }
    plan_hash = sha256_json(payload)
    return RevisionPlanArtifact(
        revision_plan_id=stable_id("revision_plan", payload),
        **payload,
        plan_hash=plan_hash,
        summary=(
            f"Supervisor accepted {len(accepted)}, rejected {len(rejected)}, "
            f"deferred {len(deferred)}, and escalated {len(escalated)} patches."
        ),
        created_at=created_at,
    )


def _report(
    *,
    plan: RevisionPlanArtifact,
    patches: dict[str, PatchProposal],
    candidates: dict[str, ImprovementCandidate | FrontierDirectCandidate],
    decisions: dict[str, SupervisorDecisionArtifact],
) -> str:
    distribution = Counter(
        (
            candidates[item.candidate_id].lane.value
            if candidates[item.candidate_id].lane is not None
            else "frontier_direct"
        )
        for item in patches.values()
    )

    def rows(ids: list[str]) -> str:
        if not ids:
            return "- None.\n"
        return "".join(
            f"- `{patch_id}` — {patches[patch_id].summary} "
            f"({decisions[patch_id].rationale})\n"
            for patch_id in ids
        )

    evidence_count = len(
        {evidence for patch in patches.values() for evidence in patch.evidence_ids}
    )
    return (
        "# Revision Report\n\n"
        "## Summary\n\n"
        f"{plan.summary}\n\n"
        "## Accepted Patches\n\n"
        f"{rows(plan.accepted_patch_ids)}\n"
        "## Rejected Patches\n\n"
        f"{rows(plan.rejected_patch_ids)}\n"
        "## Deferred Patches\n\n"
        f"{rows(plan.deferred_patch_ids)}\n"
        "## Escalated Patches\n\n"
        f"{rows(plan.escalated_patch_ids)}\n"
        "## Signal Distribution\n\n"
        + "".join(
            f"- {lane}: {distribution.get(lane, 0)}\n"
            for lane in [*(item.value for item in SignalFamily), "frontier_direct"]
        )
        + "\n## Evidence Summary\n\n"
        f"- Unique evidence records cited: {evidence_count}\n"
        f"- Patches with evidence: {len(patches)}\n\n"
        "## Budget Summary\n\n"
        f"- Maximum approved patches: {plan.max_approved_patches}\n"
        f"- Approved patches: {len(plan.accepted_patch_ids)}\n"
        f"- Budget-deferred patches: "
        f"{sum(decisions[item].decision == SupervisorDecisionType.DEFER for item in decisions)}\n"
    )


def _rollback(source_repo: Path, worktree: Path, branch: str, output: Path) -> None:
    if worktree.exists():
        _git(source_repo, "worktree", "remove", "--force", str(worktree), check=False)
    _git(source_repo, "worktree", "prune", check=False)
    exists = _git(
        source_repo,
        "show-ref",
        "--verify",
        "--quiet",
        f"refs/heads/{branch}",
        check=False,
    )
    if exists.returncode == 0:
        _git(source_repo, "branch", "-D", branch, check=False)
    if output.exists():
        shutil.rmtree(output)


def _observability(
    *,
    run_id: str,
    plan: RevisionPlanArtifact,
    decisions: list[SupervisorDecisionArtifact],
    created_at: datetime,
) -> tuple[list[AuditEvent], list[TraceEvent]]:
    trace_id = stable_id("trace", {"run_id": run_id, "plan": plan.revision_plan_id})
    audits = [
        AuditEvent(
            audit_event_id=stable_id(
                "audit_event",
                {"trace_id": trace_id, "patch_id": item.patch_id, "decision": item.decision.value},
            ),
            session_id=run_id,
            trace_id=trace_id,
            actor="deterministic_supervisor_v1",
            action="supervise_patch",
            resource=item.patch_id,
            result=item.decision.value,
            timestamp=created_at,
        )
        for item in decisions
    ]
    names = (
        "merge",
        "supervisor_decision",
        "patch_validation",
        "branch_creation",
        "patch_application",
        "report_generation",
    )
    traces = [
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event", {"trace_id": trace_id, "name": name}
            ),
            trace_id=trace_id,
            span_id=stable_id("span", {"trace_id": trace_id, "name": name}),
            name=name,
            event_type="span",
            started_at=created_at,
            ended_at=created_at,
            status=RunStatus.COMPLETED,
            attributes={
                "revision_plan_id": plan.revision_plan_id,
                "accepted_patch_count": len(plan.accepted_patch_ids),
            },
        )
        for name in names
    ]
    return audits, traces


def apply_revision(
    *,
    input_dir: str | Path,
    candidate_file: str | Path,
    output_dir: str | Path,
    repo_path: str | Path,
    candidate_worktree: str | Path,
    run_id: str,
    max_approved_patches: int,
    source_identity: SourceSnapshotIdentity | None = None,
    created_at: datetime | None = None,
    failure_injector: Callable[[str], None] | None = None,
) -> GovernanceResult:
    """Govern lane proposals and apply approvals in an isolated worktree."""

    if not _RUN_ID.fullmatch(run_id):
        raise GovernanceError("run_id must be a safe 1-64 character identifier")
    if max_approved_patches < 0:
        raise GovernanceError("max_approved_patches must be non-negative")
    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None:
        raise GovernanceError("created_at must include a timezone")
    lane_dir = Path(input_dir).resolve()
    candidate_path = Path(candidate_file).resolve()
    output = Path(output_dir).resolve()
    source_repo = Path(repo_path).resolve()
    worktree = Path(candidate_worktree).resolve()
    if not source_repo.is_dir():
        raise GovernanceError(f"source repository is missing: {source_repo}")
    repository_root = Path(
        _git(source_repo, "rev-parse", "--show-toplevel").stdout.strip()
    ).resolve()
    if repository_root != source_repo:
        raise GovernanceError("repo_path must be the Git worktree root")
    if _git(source_repo, "status", "--porcelain").stdout.strip():
        raise GovernanceError("source worktree must be clean")
    if source_repo == worktree or source_repo in worktree.parents:
        raise GovernanceError("candidate worktree must be outside the source worktree")
    if source_repo == output or source_repo in output.parents:
        raise GovernanceError("governance artifacts must be outside the source worktree")
    if worktree.exists():
        raise GovernanceError("candidate worktree path already exists")
    if output.exists():
        raise GovernanceError("output directory already exists")
    source_commit = _git(source_repo, "rev-parse", "HEAD").stdout.strip()
    source_tree = _git(source_repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    if source_identity is not None:
        try:
            validate_prepared_source(source_repo, source_identity)
        except Exception as error:
            raise GovernanceError(
                f"prepared source/Git proof is invalid: {error}"
            ) from error
    source_branch_result = _git(
        source_repo, "symbolic-ref", "--short", "-q", "HEAD", check=False
    )
    source_branch = (
        source_branch_result.stdout.strip()
        if source_branch_result.returncode == 0
        else "DETACHED"
    )
    from docspectra_capstone.derivation import (
        DerivationValidationError,
        SELECTION_SET_FILE,
        validate_selection_set,
    )

    selection_proof_claimed = (
        candidate_path.parent / SELECTION_SET_FILE
    ).is_file() or '"finding_set_id":"' in candidate_path.read_text(
        encoding="utf-8"
    )
    if selection_proof_claimed:
        try:
            validate_selection_set(candidate_path.parent)
        except DerivationValidationError as error:
            raise GovernanceError(
                f"selection derivation rejected before governance: {error}"
            ) from error
    lane_plan, candidates, patches, editors, outcomes, research, evidence = (
        _load_inputs(lane_dir, candidate_path)
    )
    (
        candidate_by_id,
        editors_by_patch,
        outcomes_by_patch,
        research_by_candidate,
        evidence_by_id,
        shapes,
        inapplicable,
    ) = _validate_inputs(
        source_repo=source_repo,
        source_commit=source_commit,
        lane_plan=lane_plan,
        candidates=candidates,
        patches=patches,
        decisions=editors,
        outcomes=outcomes,
        research=research,
        evidence=evidence,
    )
    merge = _merge(
        corpus_id=lane_plan.corpus_id,
        source_commit=source_commit,
        patches=patches,
        candidates=candidate_by_id,
        shapes=shapes,
        created_at=observation_time,
    )
    supervisors = _supervise(
        merge=merge,
        patches=patches,
        inapplicable=inapplicable,
        decisions_by_patch=editors_by_patch,
        outcomes_by_patch=outcomes_by_patch,
        research_by_candidate=research_by_candidate,
        max_approved_patches=max_approved_patches,
        created_at=observation_time,
    )
    plan = _plan(
        run_id=run_id,
        lane_plan=lane_plan,
        merge=merge,
        decisions=supervisors,
        outcomes=outcomes,
        max_approved_patches=max_approved_patches,
        created_at=observation_time,
    )
    branch = plan.candidate_branch
    if _git(
        source_repo,
        "show-ref",
        "--verify",
        "--quiet",
        f"refs/heads/{branch}",
        check=False,
    ).returncode == 0:
        raise GovernanceError(f"candidate branch already exists: {branch}")
    patch_by_id = {item.patch_id: item for item in patches}
    supervisor_by_patch = {item.patch_id: item for item in supervisors}
    editor_by_id = {item.editor_decision_id: item for item in editors}
    merge_hash = sha256_json(merge)
    candidate_commit = source_commit
    apply_order = sorted(
        plan.accepted_patch_ids,
        key=lambda item: merge.priority_order.index(item),
    )
    application_receipts: list[IndexedPatchApplicationReceipt] = []
    receipt_chain_hash = sha256_json(
        {
            "schema_version": "docspectra.indexed_application_chain.v1",
            "translated_execution_commit": source_commit,
            "translated_execution_tree": source_tree,
        }
    )
    inject = failure_injector or (lambda _point: None)
    try:
        inject("governance.before_worktree_creation")
        _git(
            source_repo,
            "-c",
            "core.autocrlf=false",
            "worktree",
            "add",
            "-b",
            branch,
            str(worktree),
            source_commit,
        )
        inject("governance.after_worktree_creation")
        for ordinal, patch_id in enumerate(apply_order, start=1):
            inject(f"governance.before_patch_apply:{patch_id}")
            patch = patch_by_id[patch_id]
            diff = patch.unified_diff
            target_path = patch.path.replace("\\", "/")
            stage0_mode, stage0_blob = _index_entry(worktree, target_path)
            _git(worktree, "apply", "--check", "--whitespace=error-all", "-", input_text=diff)
            _git(worktree, "apply", "--index", "--whitespace=error-all", "-", input_text=diff)
            post_mode, post_blob = _index_entry(worktree, target_path)
            index_tree = _git(worktree, "write-tree").stdout.strip()
            receipt_payload = {
                "schema_version": (
                    "docspectra.indexed_patch_application_receipt.v1"
                ),
                "patch_id": patch_id,
                "patch_hash": patch.patch_hash or sha256_json(patch),
                "normalized_diff_hash": hashlib.sha256(
                    diff.encode("utf-8")
                ).hexdigest(),
                "apply_ordinal": ordinal,
                "target_path": target_path,
                "stage0_blob": stage0_blob,
                "stage0_mode": stage0_mode,
                "post_apply_blob": post_blob,
                "post_apply_mode": post_mode,
                "index_tree": index_tree,
                "previous_receipt_hash": receipt_chain_hash,
                "metadata": {},
            }
            receipt = IndexedPatchApplicationReceipt(
                **receipt_payload,
                receipt_hash=sha256_json(receipt_payload),
            )
            application_receipts.append(receipt)
            receipt_chain_hash = receipt.receipt_hash
            inject(f"governance.after_patch_apply:{patch_id}")
        if plan.accepted_patch_ids:
            commit_env = os.environ.copy()
            timestamp = observation_time.isoformat()
            commit_env.update(
                {
                    "GIT_AUTHOR_NAME": "DocSpectra Supervisor",
                    "GIT_AUTHOR_EMAIL": "docspectra-supervisor@example.invalid",
                    "GIT_COMMITTER_NAME": "DocSpectra Supervisor",
                    "GIT_COMMITTER_EMAIL": "docspectra-supervisor@example.invalid",
                    "GIT_AUTHOR_DATE": timestamp,
                    "GIT_COMMITTER_DATE": timestamp,
                }
            )
            inject("governance.before_commit")
            _git(
                worktree,
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-m",
                f"Apply governed documentation revision {run_id}",
                env=commit_env,
            )
            inject("governance.after_commit")
            candidate_commit = _git(worktree, "rev-parse", "HEAD").stdout.strip()
        candidate_tree = _git(worktree, "rev-parse", "HEAD^{tree}").stdout.strip()
        candidate_ref = f"refs/heads/{branch}"
        if (
            _git(source_repo, "rev-parse", candidate_ref).stdout.strip()
            != candidate_commit
        ):
            raise GovernanceError("candidate ref does not resolve to candidate commit")
        if _git(worktree, "status", "--porcelain").stdout.strip():
            raise GovernanceError("candidate index or worktree is dirty after commit")
        if _git(worktree, "write-tree").stdout.strip() != candidate_tree:
            raise GovernanceError("candidate index tree differs from candidate commit")
        if application_receipts and (
            application_receipts[-1].index_tree != candidate_tree
        ):
            raise GovernanceError("final indexed application tree differs from candidate")
        deterministic_commit_input_hash = _commit_input_hash(
            worktree, candidate_commit
        )
        if _git(source_repo, "status", "--porcelain").stdout.strip():
            raise GovernanceError("source worktree changed during patch application")
        provenance: list[PatchProvenanceArtifact] = []
        for patch in sorted(patches, key=lambda item: item.patch_id):
            supervisor = supervisor_by_patch[patch.patch_id]
            packet = research_by_candidate[patch.candidate_id]
            patch_editors = editors_by_patch[patch.patch_id]
            source_hash = sha256_file(_safe_target(source_repo, patch.path))
            base = {
                "patch_id": patch.patch_id,
                "patch_hash": patch.patch_hash or sha256_json(patch),
                "candidate_id": patch.candidate_id,
                "finding_ids": patch.workflow_provenance.finding_ids,
                "research_ids": [packet.research_id],
                "evidence_ids": patch.evidence_ids,
                "evidence_hashes": {
                    item: sha256_json(evidence_by_id[item])
                    for item in patch.evidence_ids
                },
                "editor_decision_ids": sorted(
                    item.editor_decision_id for item in patch_editors
                ),
                "editor_decision_hashes": {
                    item.editor_decision_id: sha256_json(item)
                    for item in patch_editors
                },
                "merge_decision_id": merge.merge_decision_id,
                "merge_decision_hash": merge_hash,
                "supervisor_decision_id": supervisor.supervisor_decision_id,
                "supervisor_decision_hash": sha256_json(supervisor),
                "source_commit": source_commit,
                "source_file_hash": source_hash,
                "target_files": [patch.path.replace("\\", "/")],
                "applied": patch.patch_id in plan.accepted_patch_ids,
                "applied_commit": (
                    candidate_commit
                    if patch.patch_id in plan.accepted_patch_ids
                    else None
                ),
            }
            provenance.append(
                PatchProvenanceArtifact(
                    provenance_id=stable_id("patch_provenance", base),
                    **base,
                    provenance_hash=sha256_json(base),
                    created_at=observation_time,
                )
            )
        source_proof: dict[str, Any] = {}
        if source_identity is not None:
            candidate_identity = stable_id(
                "candidate",
                {
                    "run_id": run_id,
                    "source_identity_id": source_identity.source_identity_id,
                    "candidate_commit": candidate_commit,
                    "candidate_tree": candidate_tree,
                },
            )
            candidate_dag = compile_candidate_source_dag(
                source_identity,
                condition_execution_id=run_id,
                candidate_identity=candidate_identity,
                candidate_commit=candidate_commit,
                candidate_tree=candidate_tree,
                candidate_parent_commit=source_commit,
            )
            source_proof = {
                "source_identity_id": source_identity.source_identity_id,
                "source_identity_manifest_hash": source_identity.manifest_hash,
                "source_git_dag_manifest_hash": (
                    source_identity.source_git_dag_manifest_hash
                ),
                "prepared_baseline_commit": source_commit,
                "prepared_baseline_tree": source_tree,
                "candidate_parent_commit": source_commit,
                "candidate_identity": candidate_identity,
                "candidate_identity_dag": candidate_dag.model_dump(mode="json"),
                "candidate_identity_dag_manifest_hash": candidate_dag.manifest_hash,
                "upstream_source_commit": source_identity.upstream_commit,
                "upstream_source_tree": source_identity.upstream_tree,
                "translated_execution_commit": source_commit,
                "translated_execution_tree": source_tree,
                "candidate_parent_tree": source_tree,
                "candidate_ref": candidate_ref,
                "merge_decision_hash": merge_hash,
                "supervisor_decision_hashes": {
                    patch_id: sha256_json(supervisor_by_patch[patch_id])
                    for patch_id in plan.accepted_patch_ids
                },
                "application_receipts": [
                    item.model_dump(mode="json")
                    for item in application_receipts
                ],
                "applied_patch_order": apply_order,
                "application_receipt_chain_hash": receipt_chain_hash,
                "deterministic_commit_input_hash": (
                    deterministic_commit_input_hash
                ),
                "index_clean": True,
                "worktree_clean": True,
            }
        manifest_dict = finalize_manifest(
            {
                "schema_version": (
                    "docspectra.candidate_branch_manifest.v3"
                    if source_identity is not None
                    else "docspectra.candidate_branch_manifest.v1"
                ),
                "run_id": run_id,
                "corpus_id": lane_plan.corpus_id,
                "source_commit": source_commit,
                **source_proof,
                "source_branch": source_branch,
                "candidate_branch": branch,
                "candidate_commit": candidate_commit,
                "candidate_tree": candidate_tree,
                "revision_plan_id": plan.revision_plan_id,
                "revision_plan_hash": plan.plan_hash,
                "applied_patch_ids": plan.accepted_patch_ids,
                "condition_lanes": lane_plan.lanes,
                "created_at": observation_time,
                "metadata": {},
            }
        )
        manifest = CandidateBranchManifest.model_validate(manifest_dict)
        if source_identity is not None:
            assert manifest.candidate_identity is not None
            assert manifest.prepared_baseline_commit is not None
            assert manifest.prepared_baseline_tree is not None
            assert manifest.candidate_parent_commit is not None
            assert manifest.source_git_dag_manifest_hash is not None
            assert manifest.candidate_identity_dag is not None
            assert manifest.candidate_identity_dag_manifest_hash is not None
            try:
                validate_candidate_source_bindings(
                    source_identity,
                    repository=worktree,
                    condition_execution_id=run_id,
                    candidate_identity=manifest.candidate_identity,
                    prepared_baseline_commit=manifest.prepared_baseline_commit,
                    prepared_baseline_tree=manifest.prepared_baseline_tree,
                    candidate_parent_commit=manifest.candidate_parent_commit,
                    candidate_commit=manifest.candidate_commit,
                    candidate_tree=manifest.candidate_tree,
                    source_git_dag_manifest_hash=(
                        manifest.source_git_dag_manifest_hash
                    ),
                    candidate_identity_dag=manifest.candidate_identity_dag,
                    candidate_identity_dag_manifest_hash=(
                        manifest.candidate_identity_dag_manifest_hash
                    ),
                )
            except Exception as error:
                raise GovernanceError(
                    f"candidate source/Git proof is invalid: {error}"
                ) from error
        for artifact, location in (
            (merge, "merge_output"),
            (supervisors, "supervisor_output"),
            (plan, "revision_plan"),
            (provenance, "patch_provenance"),
            (manifest, "candidate_branch_manifest"),
        ):
            _validate_governance_payload(artifact, location=location)
        audits, traces = _observability(
            run_id=run_id,
            plan=plan,
            decisions=supervisors,
            created_at=observation_time,
        )
        existing_audits = (
            read_jsonl(lane_dir / "audit_log.jsonl", AuditEvent)
            if (lane_dir / "audit_log.jsonl").is_file()
            else []
        )
        existing_traces = (
            read_jsonl(lane_dir / "trace_events.jsonl", TraceEvent)
            if (lane_dir / "trace_events.jsonl").is_file()
            else []
        )
        try:
            for role, artifact_class, artifact, location in (
                ("merge", "merge_decision", merge, "merge_output"),
                ("supervisor", "supervisor_decision", supervisors, "supervisor_output"),
                ("supervisor", "revision_plan", plan, "revision_plan"),
                ("supervisor", "patch_provenance", provenance, "patch_provenance"),
                (
                    "supervisor",
                    "candidate_branch_manifest",
                    manifest,
                    "candidate_branch_manifest",
                ),
                ("logging", "audit_event", [*existing_audits, *audits], "governance.audit"),
                ("logging", "trace_event", [*existing_traces, *traces], "governance.trace"),
            ):
                validate_role_artifact(
                    role,
                    artifact_class,
                    artifact,
                    location=location,
                    validated_at=observation_time,
                )
        except RoleLeakageError as error:
            raise GovernanceError(str(error)) from error
        inject("governance.before_artifact_publication")
        output.mkdir(parents=True)
        write_json(
            output / "role_leakage_policy_identity.json",
            default_policy_identity(),
        )
        write_jsonl(output / "merge_decisions.jsonl", [merge])
        write_jsonl(output / "supervisor_decisions.jsonl", supervisors)
        write_json(output / "revision_plan.json", plan)
        write_jsonl(output / "patch_provenance.jsonl", provenance)
        write_jsonl(
            output / "indexed_application_receipts.jsonl",
            application_receipts,
        )
        write_json(output / "candidate_branch_manifest.json", manifest)
        write_jsonl(output / "audit_log.jsonl", [*existing_audits, *audits])
        write_jsonl(output / "trace_events.jsonl", [*existing_traces, *traces])
        write_text(
            output / "revision_report.md",
            _report(
                plan=plan,
                patches=patch_by_id,
                candidates=candidate_by_id,
                decisions=supervisor_by_patch,
            ),
        )
        inject("governance.after_summary")
    except (RuntimeError, OSError, ValueError) as error:
        _rollback(source_repo, worktree, branch, output)
        if isinstance(error, GovernanceError):
            raise
        raise GovernanceError(str(error)) from error
    return GovernanceResult(
        merge_decision=merge,
        supervisor_decisions=supervisors,
        revision_plan=plan,
        provenance=provenance,
        manifest=manifest,
        output_dir=output,
        candidate_worktree=worktree,
    )
from docspectra_capstone.git_subprocess import verification_git_executable
