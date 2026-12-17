"""Evidence-backed deterministic author/editor negotiation."""

from __future__ import annotations

import difflib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Callable, Any

import yaml
from pydantic import ValidationError

from docspectra_capstone.artifacts import sha256_json, stable_id
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.authorability import (
    AuthorabilityError,
    validate_candidate_authorability,
)
from docspectra_capstone.contracts import (
    ACTION_SPACES,
    APPEND_ONLY_ACTION_SPACE,
    EditTarget,
    AuthoringPolicyIdentity,
    AuthoringPolicySource,
    AuthorCallContext,
    AuthorTransformationManifest,
    AuthorRevisionResponse,
    AuthorRolePayload,
    EditorDecision,
    EditorRolePayload,
    EvidenceCitation,
    ImprovementCandidate,
    ModelInvocation,
    NegotiationOutcome,
    NegotiationStatus,
    PatchProposal,
    PatchType,
    PatchRevisionAudit,
    PatchWhitespaceNormalizationAudit,
    ResearchFinding,
    RevisionRolePayload,
    RunStatus,
    WorkflowProvenance,
    governed_author_output_schema,
)
from docspectra_capstone.contracts.core import (
    EditorDecisionType,
    EditorObjectionType,
    ResearchOutcome,
    RevisionResponseType,
    RiskLevel,
)
from docspectra_capstone.contracts.execution import (
    DataClassification,
    InferenceRequest,
    ModelPolicyConfig,
    PersonalHybridProfileConfig,
)
from docspectra_capstone.execution import run_personal_inference
from docspectra_capstone.leakage import (
    RoleLeakageError,
    validate_no_evaluation_leakage,
    validate_role_artifact,
)
from docspectra_capstone.patch_normalization import (
    build_patch_whitespace_audit,
    normalize_model_authored_addition,
)

from .edit_constructor import (
    EditTargetError,
    REASON_LINK_TARGET_NOT_IN_CORPUS,
    REASON_PATCH_TYPE_NOT_ADMITTED,
    build_edit_diff,
    linked_targets,
    replaced_body_text,
)
from docspectra_capstone.contracts.authoring import (
    DETERMINISTIC_LINK_AUTHOR_ADAPTER,
    LINK_DECISION_LINK,
    link_repair_editor_output_schema,
    link_repair_revision_output_schema,
)
from docspectra_capstone.contracts.core import (
    DOCSTYLE_ACTION_SPACE,
    LINK_ONLY_ACTION_SPACE,
    LINK_REPAIR_ACTION_SPACE,
    V2_ACTION_SPACES,
    SignalFamily,
)
from docspectra_capstone.contracts.refinement_v2 import (
    DISPOSITION_ACCEPTED,
    DISPOSITION_BUDGET_DEFERRED,
    DISPOSITION_MECHANICALLY_REJECTED,
    DISPOSITION_SEMANTIC_REJECTED,
    DISPOSITION_UNSUPPORTED,
    DISPOSITION_WITHDRAWN,
    REASON_AUTHOR_REFUSED,
    REASON_CONTEXT_LIMIT,
    REASON_NO_ACTION_REGISTERED,
    REASON_OUTPUT_UNPARSABLE,
    REASON_REVISION_EXHAUSTED,
    DEFAULT_EDITORIAL_POLICY_GLOBS,
    REFINEMENT_POLICY_V2,
    ROLE_CAPS,
    AuthorDiagnosis,
    AuthorIntervention,
    DeficiencyType,
    DiagnosisOutcome,
    InterventionAction,
    InterventionOperands,
    LinkOccurrenceClass,
    RefinementProposalV2,
    RoundDecision,
)
from .content_evidence import ContentEvidenceSearch
from .refinement_docstyle import (
    DocstyleIngestion,
    construct_docstyle_repair,
    enumerate_items_of,
    prepare_docstyle_candidate,
)
from .refinement_v2 import (
    CorpusIndex,
    LinkRepairRefused,
    LinkRepairRejected,
    Preparation,
    V2_METADATA_KEY,
    V2_SKIP_PREFIX,
    before_after_of,
    construct_link_repair,
    parse_link_repair_output,
    prepare_link_candidate,
    v2_metadata,
    v2_metadata_of,
)
from .interfaces import AuthorEditorAdapter
from .provenance import (
    AuthorProvenanceError,
    build_final_diff_artifact,
    build_proposal_artifact,
    finalize_patch_proposal,
    parse_author_response as _parse_author_response,
    persist_author_transformation,
    revise_patch_proposal,
)

AUTHORING_POLICY_SCHEMA_VERSION = "docspectra.authoring_policy.v1"
AUTHORING_ENGINE_VERSION = "bounded-author-editor-v1"
# S038: the link arms' rejection reasons the constructor does not own.
REASON_MENTION_NOT_A_REFERENCE = "mention_not_a_reference"
REASON_LINK_IN_TEXT_FORBIDDEN = "link_in_text_forbidden"
LINK_PAIR_METADATA_KEY = "link_pair"


class AuthoringError(ValueError):
    """Raised when policy, payload, or adapter output fails closed."""


# E-EXP2L D3 (S023c): a candidate whose source page itself trips the
# evaluation-language canary is withdrawn before any model call, with this
# reason; the condition continues (the S024 rule: a per-candidate defect is a
# withdrawn proposal, never a lost condition). The canary's guarantee holds --
# nothing reached the adapter.
REASON_SOURCE_CONTEXT_CANARY = "source_context_leakage_canary"
AUTHOR_REQUEST_WITHHELD_PREFIX = "Author request withheld; candidate withdrawn: "


class AuthorOutputRejected(AuthoringError):
    """One model-authored proposal failed a content gate.

    The gate (evaluation-language leakage, size, shape, identity) still holds:
    the proposal is discarded. Since S024 the negotiator withdraws that one
    candidate instead of failing the whole condition, so a lifted change
    budget is not lost to a single rejected output; budget exhaustion and
    inference failures remain condition-fatal.
    """


class BudgetDeferred(AuthorOutputRejected):
    """S050: the v2 pair reservation (author+editor, or revision+editor) does not fit.

    The candidate is ``budget_deferred``: nothing is authored or applied
    unreviewed, the condition continues, and a resume with budget re-offers
    the candidate (spec §10).
    """


BUDGET_DEFERRED_PREFIX = "Budget deferred; candidate not authored: "


EDITOR_UNPARSABLE_PREFIX = "Editor output unparsable; candidate withdrawn: "
REASON_EDITOR_OUTPUT_UNPARSABLE = "editor_output_unparsable"
SEMANTIC_REQUEST_WITHHELD_PREFIX = "Semantic request withheld; candidate withdrawn: "


class EditorOutputUnparsable(AuthoringError):
    """S050: the semantic editor (or the model revision) returned no usable object.

    Spec §8's narrow catch for new editor-output errors: malformed
    structured output or an object outside the decision vocabulary rejects
    the candidate (``editor_output_unparsable``, nothing applied) instead of
    failing the condition; transport, ambiguous-dispatch and identity
    failures keep their current, condition-fatal semantics. ``reason`` and
    ``prefix`` name the row; ``call_made`` says whether the semantic call
    was dispatched (it counts as a model call only then).
    """

    reason = REASON_EDITOR_OUTPUT_UNPARSABLE
    prefix = EDITOR_UNPARSABLE_PREFIX
    call_made = True


class SemanticRequestOverflow(EditorOutputUnparsable):
    """S051b D1: the editor's (or the revision's) bounded request does not fit its input cap.

    Spec §10 refuses with ``context_limit`` when the bounded request does
    not fit, as the author's cap already does (``_v2_role_cap``); before
    this class the editor's overflow raised a condition-fatal
    ``AuthoringError`` (the E-EXP5 VS Code docstyle lane, 2026-09-20). No
    call is made; the candidate is withdrawn unreviewed and the condition
    continues.
    """

    reason = REASON_CONTEXT_LIMIT
    prefix = SEMANTIC_REQUEST_WITHHELD_PREFIX
    call_made = False

    def __init__(self, role: str) -> None:
        super().__init__(f"{role} request exceeds its input cap")


@dataclass(frozen=True)
class LoadedAuthoringPolicy:
    source: AuthoringPolicySource
    identity: AuthoringPolicyIdentity


@dataclass(frozen=True)
class NegotiationResult:
    patch: PatchProposal | None
    editor_decisions: list[EditorDecision]
    revision_responses: list[AuthorRevisionResponse]
    model_invocations: list[ModelInvocation]
    outcome: NegotiationOutcome
    normalization_audit: PatchWhitespaceNormalizationAudit | None = None
    transformation_manifest: AuthorTransformationManifest | None = None
    revision_audits: list[PatchRevisionAudit] | None = None
    # S050: the v2 proposal row (one per selected candidate, skips included)
    # and whether the candidate was deferred by the pair reservation.
    v2_row: RefinementProposalV2 | None = None
    budget_deferred: bool = False
    # S050: the corpus-structure evidence records the lane adds to its index.
    structural_evidence: list[Any] | None = None


def parse_author_response(value: str):
    try:
        return _parse_author_response(value)
    except AuthorProvenanceError as error:
        raise AuthoringError(str(error)) from error


def validate_role_payload(value: Any, *, location: str) -> None:
    """Backward-compatible recursive wrapper around the S014 validator."""

    try:
        validate_no_evaluation_leakage(value, location=location)
    except RoleLeakageError as error:
        raise AuthoringError(str(error)) from error


def load_authoring_policy(path: str | Path) -> LoadedAuthoringPolicy:
    policy_path = Path(path).resolve()
    if not policy_path.is_file():
        raise AuthoringError(f"authoring policy is missing: {policy_path}")
    try:
        raw = load_portable_yaml(policy_path)
    except (ValueError, yaml.YAMLError) as error:
        raise AuthoringError(f"invalid authoring policy YAML: {error}") from error
    if not isinstance(raw, dict):
        raise AuthoringError("authoring policy must be a YAML mapping")
    bundle_path = raw.get("author_prompt_file")
    if bundle_path is not None:
        # S027: the author prompt is a tracked bundle beside the policy
        # (``configs/prompts/<bundle>.json``); its text becomes
        # ``author_prompt`` before validation, so the policy content hash and
        # the prompt bundle identity cover the exact words the model saw.
        raw = dict(raw)
        raw["author_prompt"] = _load_author_prompt_bundle(
            policy_path.parent / str(bundle_path),
            expected_version=str(raw.get("prompt_bundle_version", "")),
        )
    try:
        source = AuthoringPolicySource.model_validate(raw)
    except ValidationError as error:
        raise AuthoringError(f"invalid authoring policy: {error}") from error
    if source.schema_version != AUTHORING_POLICY_SCHEMA_VERSION:
        raise AuthoringError(
            f"unsupported authoring policy schema: {source.schema_version}"
        )
    prompt_payload = {
        "prompt_bundle_version": source.prompt_bundle_version,
        "author_prompt": source.author_prompt,
        "editor_prompt": source.editor_prompt,
        "revision_prompt": source.revision_prompt,
    }
    content_hash = sha256_json(source)
    identity = AuthoringPolicyIdentity(
        schema_version=AUTHORING_POLICY_SCHEMA_VERSION,
        policy_id=stable_id(
            "authoring_policy",
            {
                "policy_name": source.policy_name,
                "policy_version": source.policy_version,
                "content_hash": content_hash,
            },
        ),
        policy_name=source.policy_name,
        policy_version=source.policy_version,
        prompt_bundle_id=stable_id("prompt_bundle", prompt_payload),
        prompt_bundle_version=source.prompt_bundle_version,
        content_hash=content_hash,
    )
    return LoadedAuthoringPolicy(source=source, identity=identity)


def _load_author_prompt_bundle(path: Path, *, expected_version: str) -> str:
    bundle_path = path.resolve()
    if not bundle_path.is_file():
        raise AuthoringError(f"author prompt bundle is missing: {bundle_path}")
    try:
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AuthoringError(f"invalid author prompt bundle: {error}") from error
    if (
        not isinstance(bundle, dict)
        or bundle.get("schema_version") != "docspectra.author_prompt_bundle.v1"
        or not isinstance(bundle.get("author_prompt"), str)
        or not bundle["author_prompt"].strip()
        or bundle.get("prompt_version") != expected_version
    ):
        raise AuthoringError(
            "author prompt bundle must carry schema_version, prompt_version "
            "matching the policy's prompt_bundle_version, and author_prompt"
        )
    return bundle["author_prompt"]


def _modified_line_count(unified_diff: str) -> int:
    return sum(
        1
        for line in unified_diff.splitlines()
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith(("+++", "---"))
    )


def _serialize_unified_diff(
    original: list[str],
    revised: list[str],
    *,
    path: str,
) -> str:
    serialized: list[str] = []
    for line in difflib.unified_diff(
        original,
        revised,
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    ):
        if line.endswith("\n"):
            serialized.append(line)
        else:
            serialized.extend((line + "\n", "\\ No newline at end of file\n"))
    return "".join(serialized)


def _build_append_diff(*, source_context: str, addition: str, path: str) -> str:
    last_lf = source_context.rfind("\n")
    newline = (
        "\r\n"
        if last_lf > 0 and source_context[last_lf - 1] == "\r"
        else "\n"
    )
    original = source_context.splitlines(keepends=True)
    revised = list(original)
    if revised and not revised[-1].endswith("\n"):
        revised[-1] += newline
    if revised and revised[-1].strip():
        revised.append(newline)
    revised.extend(f"{line}{newline}" for line in addition.splitlines())
    return _serialize_unified_diff(original, revised, path=path)


def _risk_for_text(text: str) -> RiskLevel:
    lowered = text.casefold()
    if any(term in lowered for term in ("security", "credential", "permission")):
        return RiskLevel.HIGH
    if any(term in lowered for term in ("workflow", "architecture", "cross-page")):
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _citation(record: Any) -> EvidenceCitation:
    if (
        record.repository_commit is None
        or record.start_line is None
        or record.end_line is None
        or record.excerpt is None
    ):
        raise AuthoringError("authoring evidence lacks repository line provenance")
    return EvidenceCitation(
        evidence_id=record.evidence_id,
        source_path=record.source_path,
        repository_commit=record.repository_commit,
        start_line=record.start_line,
        end_line=record.end_line,
        excerpt=record.excerpt,
        claim_supported=record.claim_supported,
        confidence=record.confidence,
    )


def _safe_source(repo_path: Path, path: str) -> Path:
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts:
        raise AuthoringError(f"candidate path escapes repository: {path}")
    target = (repo_path / Path(*pure.parts)).resolve()
    try:
        target.relative_to(repo_path)
    except ValueError as error:
        raise AuthoringError(f"candidate path escapes repository: {path}") from error
    if not target.is_file():
        raise AuthoringError(f"candidate source path is missing: {path}")
    return target


def _read_indexed_source(repo_path: Path, path: str) -> str:
    _safe_source(repo_path, path)
    completed = subprocess.run(
        [verification_git_executable(), "-C", str(repo_path), "show", f":{path}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AuthoringError(
            f"candidate source is unavailable from the Git index: {path}: {detail}"
        )
    try:
        return completed.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise AuthoringError(
            f"candidate source is not valid UTF-8 in the Git index: {path}"
        ) from error


class DeterministicAuthorEditor:
    """No-network adapter used to exercise the normalized model boundary."""

    provider = "deterministic"
    model_name = "author-editor-stub-v1"

    def __init__(self, policy: LoadedAuthoringPolicy) -> None:
        self.policy = policy
        # S050b D3 (review finding 5): the destination-anchor resolver the
        # ``Negotiator`` injects for ``link_repair_v2`` (its corpus index);
        # ``construct_link_repair`` refuses an unevidenced fragment without it.
        self.anchors_of: Callable[[str], Any] | None = None

    def author(self, payload: AuthorRolePayload) -> PatchProposal:
        citation = payload.evidence[0]
        claim = citation.claim_supported.strip().rstrip(".")
        addition = f"> Evidence-backed clarification: {claim}.\n"
        diff = _build_append_diff(
            source_context=payload.source_context,
            addition=addition,
            path=payload.path,
        )
        text = " ".join((payload.issue_type, payload.objective, claim))
        identity = {
            "candidate_id": payload.candidate_id,
            "research_id": payload.research_id,
            "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
            "unified_diff": diff,
        }
        return PatchProposal(
            patch_id=stable_id("patch", identity),
            candidate_id=payload.candidate_id,
            corpus_id=payload.corpus_id,
            author_id="deterministic_author_v1",
            path=payload.path,
            summary=f"Add evidence-backed clarification for {payload.issue_type}.",
            rationale=(
                f"Repository evidence {citation.evidence_id} supports the "
                "bounded clarification."
            ),
            unified_diff=diff,
            evidence_ids=[item.evidence_id for item in payload.evidence],
            risk_level=_risk_for_text(text),
            expected_effect=(
                "Clarify the documented behavior without claiming an "
                "evaluation outcome."
            ),
            created_at=datetime.fromisoformat(
                payload.metadata["created_at"]
            ),
            workflow_provenance=payload.workflow_provenance,
            metadata={
                "authoring_engine_version": AUTHORING_ENGINE_VERSION,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                "patch_type": "clarification",
            },
        )

    def edit(self, payload: EditorRolePayload) -> EditorDecision:
        patch = payload.patch
        objections: list[EditorObjectionType] = []
        required: list[str] = []
        evidence_ids = {item.evidence_id for item in payload.evidence}
        if not set(patch.evidence_ids).issubset(evidence_ids):
            objections.append(EditorObjectionType.UNSUPPORTED_CLAIM)
            required.append("Cite only evidence present in the research packet.")
        if _modified_line_count(patch.unified_diff) > (
            self.policy.source.max_modified_lines
        ):
            objections.append(EditorObjectionType.PATCH_TOO_LARGE)
            required.append("Reduce the patch to the configured line bound.")
        combined = " ".join(
            (patch.summary, patch.rationale, patch.unified_diff, patch.expected_effect)
        ).casefold()
        if any(term.casefold() in combined for term in self.policy.source.forbidden_claim_terms):
            objections.append(EditorObjectionType.UNSUPPORTED_CLAIM)
            required.append("Remove metric-optimization or evaluation claims.")
        added = [
            line[1:]
            for line in patch.unified_diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        if added and all(line in payload.source_context for line in added if line):
            objections.append(EditorObjectionType.UNNECESSARY_CHANGE)
            required.append("Withdraw text already present in the source.")
        if "\t" in "\n".join(added):
            objections.append(EditorObjectionType.STYLE_MISMATCH)
            required.append("Use the source document's space-based style.")
        expected_risk = _risk_for_text(combined)
        if list(RiskLevel).index(patch.risk_level) < list(RiskLevel).index(expected_risk):
            objections.append(EditorObjectionType.WORKFLOW_RISK)
            required.append(f"Raise risk classification to {expected_risk.value}.")
        decision = (
            EditorDecisionType.REVISE_RECOMMENDED
            if objections
            else EditorDecisionType.ACCEPT_RECOMMENDED
        )
        return EditorDecision(
            editor_decision_id=stable_id(
                "editor_decision",
                {
                    "patch_id": patch.patch_id,
                    "round_number": payload.round_number,
                    "decision": decision.value,
                    "objections": [item.value for item in objections],
                },
            ),
            patch_id=patch.patch_id,
            editor_id="deterministic_editor_v1",
            round_number=payload.round_number,
            decision=decision,
            objections=objections,
            required_changes=required,
            evidence_assessment=(
                "All substantive additions cite the supplied repository evidence."
                if not objections
                else "One or more evidence or scope checks require correction."
            ),
            risk_assessment=f"Declared patch risk is {patch.risk_level.value}.",
            created_at=patch.created_at,
            workflow_provenance=payload.workflow_provenance,
            metadata={
                "authoring_engine_version": AUTHORING_ENGINE_VERSION,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
            },
        )

    def revise(self, payload: RevisionRolePayload) -> AuthorRevisionResponse:
        return AuthorRevisionResponse(
            revision_response_id=stable_id(
                "revision_response",
                {
                    "patch_id": payload.patch.patch_id,
                    "editor_decision_id": (
                        payload.editor_decision.editor_decision_id
                    ),
                    "round_number": payload.round_number,
                },
            ),
            patch_id=payload.patch.patch_id,
            editor_decision_id=payload.editor_decision.editor_decision_id,
            round_number=payload.round_number,
            response_type=RevisionResponseType.WITHDRAW_PATCH,
            changes_made=[],
            new_unified_diff=None,
            response_rationale=(
                "The deterministic stub withdraws a proposal that fails a "
                "governance check rather than inventing unsupported content."
            ),
            created_at=payload.patch.created_at,
            workflow_provenance=payload.workflow_provenance,
        )


_LINK_SYNTAX_RE = re.compile(r"\]\(|\]\[|^\s*\[[^\]]+\]:|<https?://", re.MULTILINE)


def addition_contains_link(path: str, text: str) -> bool:
    """S038 prose arm: does the addition carry any Markdown link (RA's grammar or a bare link form)?"""
    return bool(linked_targets(path, text)) or _LINK_SYNTAX_RE.search(text) is not None


def link_pair_of(payload: AuthorRolePayload) -> dict | None:
    """The planned link pair an S038 candidate carries, or None outside EXP-4."""
    pair = payload.metadata.get(LINK_PAIR_METADATA_KEY)
    return dict(pair) if isinstance(pair, dict) else None


def _require_link_pair(payload: AuthorRolePayload) -> dict:
    pair = link_pair_of(payload)
    if pair is None:
        raise AuthorOutputRejected("link author requires a planned link pair")
    return pair


def _mention_link_diff(payload: AuthorRolePayload, pair: dict, *, admitted: tuple[PatchType, ...]):
    try:
        return build_edit_diff(
            source_context=payload.source_context,
            patch_type=PatchType.LINK_MENTION_V1,
            target_heading=None,
            text="",
            path=payload.path,
            link_target=str(pair["href"]),
            admitted=admitted,
            anchor_line=int(pair["anchor_line"]),
            anchor_text=str(pair["anchor_text"]),
        )
    except EditTargetError as error:
        raise AuthorOutputRejected(f"edit target rejected: {error.reason}") from error


class DeterministicLinkAuthor(DeterministicAuthorEditor):
    """S038 rule arm: the planned mention becomes the link; no model is called.

    ``author()`` constructs ``link_mention_v1`` from the candidate's planned
    pair (``metadata.link_pair``: anchor line and text, href) through the
    same constructor the model arm uses; ``edit()`` and ``revise()`` are the
    deterministic editor's, unchanged.
    """

    provider = "deterministic"
    model_name = "link-author-rule-v1"

    def author(self, payload: AuthorRolePayload) -> PatchProposal:
        pair = _require_link_pair(payload)
        diff, edit_target = _mention_link_diff(
            payload, pair, admitted=ACTION_SPACES[self.policy.source.action_space])
        identity = {
            "candidate_id": payload.candidate_id,
            "research_id": payload.research_id,
            "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
            "unified_diff": diff,
        }
        summary = f"Link the mention of {pair['name']} to {pair['target']}."
        rationale = (f"The page names `{pair['name']}` on line {pair['anchor_line']} without linking "
                     f"the page that documents it ({pair['target']}); the link policy "
                     f"{pair.get('policy', '')} plans this pair at rank {pair['plan_rank']}.")
        expected_effect = "Route a reader of this page directly to the documented context it names."
        return PatchProposal(
            patch_id=stable_id("patch", identity),
            candidate_id=payload.candidate_id,
            corpus_id=payload.corpus_id,
            author_id="deterministic_link_author_v1",
            path=payload.path,
            summary=summary,
            rationale=rationale,
            unified_diff=diff,
            evidence_ids=[item.evidence_id for item in payload.evidence],
            # Declared over the same text the deterministic editor scores
            # (summary, rationale, diff, expected effect), so a rewritten line
            # that carries a risk word is declared at the editor's level
            # instead of being withdrawn as ``workflow_risk`` (seed-391960843
            # first pass: five of 53 links).
            risk_level=_risk_for_text(" ".join((summary, rationale, diff, expected_effect))),
            expected_effect=expected_effect,
            created_at=datetime.fromisoformat(payload.metadata["created_at"]),
            workflow_provenance=payload.workflow_provenance,
            patch_type=PatchType.LINK_MENTION_V1,
            edit_target=edit_target,
            metadata={
                "authoring_engine_version": AUTHORING_ENGINE_VERSION,
                "action_space": self.policy.source.action_space,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                "patch_type": "link_addition",
                LINK_PAIR_METADATA_KEY: pair,
            },
        )


class DeterministicLinkRepairAuthor(DeterministicAuthorEditor):
    """S050 stub arm of ``link_repair_v2``: the prepared object and its one supported
    destination become the diagnosis and a ``replace_link_v1`` intervention; no model
    is called. ``edit()``/``revise()`` are the deterministic editor's (fixture slots).
    """

    provider = "deterministic"
    model_name = "link-repair-rule-v1"

    def author(self, payload: AuthorRolePayload) -> PatchProposal:
        context = payload.target_context
        product = payload.product_evidence or []
        if context is None or not product:
            raise AuthorOutputRejected("link repair author requires a prepared target and product evidence")
        record = product[0]
        finding = (payload.diagnostic_evidence or [None])[0]
        missing_reference = context.original_text.startswith("[") and "](" not in context.original_text
        diagnosis = AuthorDiagnosis(
            outcome=DiagnosisOutcome.REPAIRABLE,
            deficiency_type=DeficiencyType.MISSING_LINK if missing_reference else DeficiencyType.INCORRECT_LINK,
            target_object_id=context.object_id,
            description=(f"The link {context.original_text[:80]} on line {context.source_line} does not reach a "
                         f"page of this documentation set; a reader following it lands nowhere. The intended "
                         f"page is {record.destination_path} ({record.relationship}).")[:320],
            diagnostic_evidence_ids=[finding.evidence_id] if finding is not None else [],
            content_evidence_ids=[record.evidence_id],
        )
        intervention = AuthorIntervention(
            action=InterventionAction.REPLACE_LINK_V1, target_object_id=context.object_id,
            operands=InterventionOperands(link_target=record.destination_path,
                                          fragment=record.destination_fragment or ""),
        )
        try:
            repair = construct_link_repair(payload, diagnosis, intervention,
                                           admitted=ACTION_SPACES[self.policy.source.action_space],
                                           anchors_of=self.anchors_of)
        except LinkRepairRejected as error:
            raise AuthorOutputRejected(f"edit target rejected: {error.reason}") from error
        summary = f"Repair the link {context.original_text[:60]} to {record.destination_path}."
        rationale = (f"The occurrence on line {context.source_line} does not resolve in the repository; "
                     f"{record.detail}.")
        expected_effect = "Route a reader of this page to the page the link was written to reach."
        identity = {"candidate_id": payload.candidate_id, "research_id": payload.research_id,
                    "prompt_bundle_id": self.policy.identity.prompt_bundle_id, "unified_diff": repair.unified_diff}
        return PatchProposal(
            patch_id=stable_id("patch", identity),
            candidate_id=payload.candidate_id,
            corpus_id=payload.corpus_id,
            author_id="deterministic_link_repair_author_v1",
            path=payload.path,
            summary=summary,
            rationale=rationale,
            unified_diff=repair.unified_diff,
            evidence_ids=sorted({item.evidence_id for item in payload.evidence
                                 if item.evidence_id in diagnosis.diagnostic_evidence_ids}
                                | set(repair.content_evidence_ids)),
            risk_level=_risk_for_text(" ".join((summary, rationale, repair.unified_diff, expected_effect))),
            expected_effect=expected_effect,
            created_at=datetime.fromisoformat(payload.metadata["created_at"]),
            workflow_provenance=payload.workflow_provenance,
            patch_type=repair.patch_type,
            edit_target=repair.edit_target,
            metadata={
                "authoring_engine_version": AUTHORING_ENGINE_VERSION,
                "action_space": self.policy.source.action_space,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                "patch_type": "link_repair",
                **v2_metadata(diagnosis, intervention, repair, context.object_id),
            },
        )


class DeterministicDocstyleAuthor(DeterministicAuthorEditor):
    """S051a stub arm of ``docstyle_v1``: no model is called; used only by tests and fixture slots that do
    not script the provider. ``enumerate_procedure_v1`` is the deterministic enumeration (one item per
    sentence of the section's prose); ``specify_unit_v1`` removes the unit's first vagueness marker and
    names, in a code span, the first content token of the cited excerpts the unit does not already carry --
    or refuses (``author_refused``) when no such token exists. ``edit()``/``revise()`` are the deterministic
    editor's.
    """

    provider = "deterministic"
    model_name = "docstyle-rule-v1"

    def author(self, payload: AuthorRolePayload) -> PatchProposal:
        context = payload.target_context
        if context is None or context.docstyle_object is None:
            raise AuthorOutputRejected("docstyle author requires a prepared docstyle object")
        target = context.docstyle_object
        finding = (payload.diagnostic_evidence or [None])[0]
        diagnostic_ids = [finding.evidence_id] if finding is not None else []
        content = list(payload.product_evidence or [])
        from .content_evidence import literal_tokens, token_occurs
        from .refinement_docstyle import docstyle_matchers

        if target.rule_id == "DOCSTYLE_PROSE_PROCEDURE":
            deficiency, action = DeficiencyType.PROSE_PROCEDURE, InterventionAction.ENUMERATE_PROCEDURE_V1
            operands = InterventionOperands(items=enumerate_items_of(target.original_text))
            content_ids: list[str] = []
            description = (f"The section on lines {target.line_start}-{target.line_end} is a step sequence written "
                           f"as prose; a reader cannot see where one step ends and the next begins.")[:320]
        else:
            deficiency, action = DeficiencyType.HEDGED_CLAIM, InterventionAction.SPECIFY_UNIT_V1
            matchers = docstyle_matchers()
            unit_text = target.original_text
            new_token = None
            for record in content:
                for token in literal_tokens(getattr(record, "excerpt", "")):
                    if not token_occurs(token.text, unit_text):
                        new_token = token.text
                        break
                if new_token is not None:
                    break
            match = matchers.vagueness.search(unit_text.casefold())
            if new_token is None or match is None:
                diagnosis = AuthorDiagnosis(
                    outcome=DiagnosisOutcome.UNSUPPORTED_OR_UNREPAIRABLE,
                    deficiency_type=DeficiencyType.UNSUPPORTED_OR_UNREPAIRABLE, target_object_id=context.object_id,
                    description="No cited excerpt carries a content token the unit does not already state.",
                    diagnostic_evidence_ids=diagnostic_ids, content_evidence_ids=[])
                # the Negotiator records the refusal as unsupported_or_unrepairable:author_refused with the diagnosis
                raise LinkRepairRefused(
                    REASON_AUTHOR_REFUSED, diagnosis.description, diagnosis=diagnosis,
                    intervention=AuthorIntervention(action=InterventionAction.NONE, target_object_id=context.object_id))
            start, end = match.span()
            replacement = (unit_text[:start] + unit_text[end:]).replace("  ", " ")
            replacement = replacement.rstrip(".") + f" (`{new_token}`)."
            operands = InterventionOperands(text=replacement)
            content_ids = sorted(record.evidence_id for record in content)
            description = (f"The unit on lines {target.line_start}-{target.line_end} hedges its claim; the cited "
                           f"excerpt names {new_token}.")[:320]
        diagnosis = AuthorDiagnosis(
            outcome=DiagnosisOutcome.REPAIRABLE, deficiency_type=deficiency, target_object_id=context.object_id,
            description=description, diagnostic_evidence_ids=diagnostic_ids, content_evidence_ids=content_ids)
        intervention = AuthorIntervention(action=action, target_object_id=context.object_id, operands=operands)
        # a mechanical rejection propagates typed (the Negotiator records the reason and the diagnosis)
        repair = construct_docstyle_repair(payload, diagnosis, intervention,
                                           admitted=ACTION_SPACES[self.policy.source.action_space])
        summary = f"{action.value} on lines {target.line_start}-{target.line_end} of {payload.path}."
        rationale = description
        expected_effect = ("Make the documented behaviour explicit for a reader without adding unevidenced content."
                           if action is InterventionAction.SPECIFY_UNIT_V1
                           else "Make the step sequence explicit for a reader without changing its content.")
        identity = {"candidate_id": payload.candidate_id, "research_id": payload.research_id,
                    "prompt_bundle_id": self.policy.identity.prompt_bundle_id, "unified_diff": repair.unified_diff}
        return PatchProposal(
            patch_id=stable_id("patch", identity),
            candidate_id=payload.candidate_id,
            corpus_id=payload.corpus_id,
            author_id="deterministic_docstyle_author_v1",
            path=payload.path,
            summary=summary,
            rationale=rationale,
            unified_diff=repair.unified_diff,
            evidence_ids=sorted({item.evidence_id for item in payload.evidence
                                 if item.evidence_id in diagnosis.diagnostic_evidence_ids}
                                | set(repair.content_evidence_ids) | set(repair.diagnostic_evidence_ids)),
            risk_level=_risk_for_text(" ".join((summary, rationale, repair.unified_diff, expected_effect))),
            expected_effect=expected_effect,
            created_at=datetime.fromisoformat(payload.metadata["created_at"]),
            workflow_provenance=payload.workflow_provenance,
            patch_type=repair.patch_type,
            edit_target=repair.edit_target,
            metadata={
                "authoring_engine_version": AUTHORING_ENGINE_VERSION,
                "action_space": self.policy.source.action_space,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                "patch_type": "docstyle_repair",
                **v2_metadata(diagnosis, intervention, repair, context.object_id),
            },
        )


class PersonalOllamaAuthorEditor(DeterministicAuthorEditor):
    """Bounded local-model author with deterministic editor and revision gates.

    S050: under ``link_repair_v2`` the editor and the revision are model calls
    too (``edit()``/``revise()`` below); under every other space they stay the
    deterministic gates inherited from ``DeterministicAuthorEditor``.
    """

    provider = "ollama"

    def __init__(
        self,
        policy: LoadedAuthoringPolicy,
        *,
        profile: PersonalHybridProfileConfig,
        model_policy: ModelPolicyConfig,
        budget_policy_path: str | Path,
        output_root: str | Path,
        created_at: datetime,
        max_input_tokens: int,
        max_output_tokens: int,
        max_total_tokens: int,
        max_model_runtime_seconds: float,
        max_wall_seconds: float,
        call_context: AuthorCallContext,
    ) -> None:
        super().__init__(policy)
        self.profile = profile
        self.model_policy = model_policy
        self.model_name = model_policy.model_name
        self.budget_policy_path = Path(budget_policy_path).resolve()
        self.output_root = Path(output_root).resolve()
        self.created_at = created_at
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_total_tokens = max_total_tokens
        self.max_model_runtime_seconds = max_model_runtime_seconds
        self.max_wall_seconds = max_wall_seconds
        self.call_context = call_context
        self.input_tokens = 0
        self.output_tokens = 0
        self.model_runtime_seconds = 0.0
        self.started = time.perf_counter()
        self._normalization_audits: dict[
            str, PatchWhitespaceNormalizationAudit
        ] = {}
        self._transformation_manifests: dict[
            str, AuthorTransformationManifest
        ] = {}
        # The call directory of the most recent author invocation; retired
        # out of ``model_calls`` when the negotiator rejects that output so
        # the condition's exact call set stays bijective with its proposals.
        self._pending_call_dir: Path | None = None

    def retire_rejected_call(self) -> Path | None:
        """Move the last author call's artifacts to ``rejected_model_calls``.

        Returns the retired directory, or ``None`` when nothing was pending.
        The artifacts are retained verbatim beside ``model_calls`` for audit;
        they are simply no longer part of the completed-call inventory.
        """
        pending = self._pending_call_dir
        self._pending_call_dir = None
        if pending is None or not pending.is_dir():
            return None
        destination = self.output_root.parent / "rejected_model_calls" / pending.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise AuthoringError(f"rejected call already retired: {pending.name}")
        pending.rename(destination)
        return destination

    @staticmethod
    def _validate_addition_language(value: str) -> None:
        if len(value) > 4000:
            raise AuthorOutputRejected("local author addition exceeds 4000 characters")
        if re.search(r"(?i)\b(held[-_ ]?out|gold answer|retrieval outcome)\b", value):
            raise AuthorOutputRejected("local author returned prohibited evaluation language")

    @classmethod
    def _validate_addition(cls, value: str) -> None:
        if not value.strip():
            raise AuthorOutputRejected("local author returned an empty addition")
        cls._validate_addition_language(value)

    def normalization_audit_for(
        self, patch_id: str
    ) -> PatchWhitespaceNormalizationAudit | None:
        return self._normalization_audits.get(patch_id)

    def transformation_manifest_for(
        self, patch_id: str
    ) -> AuthorTransformationManifest | None:
        return self._transformation_manifests.get(patch_id)

    def _prompt(self, payload: AuthorRolePayload) -> str:
        citations = [
            {
                "evidence_id": item.evidence_id,
                "path": item.source_path,
                "lines": [item.start_line, item.end_line],
                "claim": item.claim_supported,
                "excerpt": item.excerpt,
            }
            for item in payload.evidence
        ]
        source_context = payload.source_context[:12000]
        request = {
            "signal_lane": payload.workflow_provenance.lane.value,
            "path": payload.path,
            "issue_type": payload.issue_type,
            "objective": payload.objective,
            "claims": payload.research_claims,
            "evidence": citations,
            "source_context": source_context,
        }
        pair = link_pair_of(payload)
        if pair is not None:
            # S038: the planned pair (source line and text, the page it
            # names) is part of the request under every arm that carries it.
            request["link_pair"] = {
                "name": pair["name"], "anchor_line": pair["anchor_line"],
                "anchor_text": pair["anchor_text"], "target_page": pair["target"], "href": pair["href"],
                # S029 review BLOCKER-1: the target page speaks for itself (its
                # H1 and first prose paragraph, corpus text carried by the plan).
                "target_title": pair.get("target_title", ""), "target_excerpt": pair.get("target_excerpt", ""),
            }
        if self.policy.source.action_space in V2_ACTION_SPACES:
            return self._prompt_v2(payload, request)
        if self.policy.source.action_space == LINK_ONLY_ACTION_SPACE:
            return (
                f"{self.policy.source.author_prompt}\n"
                "Return exactly one JSON object with string fields decision, summary, "
                "and rationale. decision is \"link\" when the mention named in link_pair "
                "on this page refers to the page link_pair.target_page documents (its title "
                "and first paragraph are link_pair.target_title and link_pair.target_excerpt), and "
                "\"withdraw\" when it does not (a generic use of the words, a different "
                "concept, or a context the target page does not cover). Use only the "
                "supplied repository evidence. Do not mention metrics, evaluation, "
                "scores, questions, or held-out data.\n"
                f"INPUT={json.dumps(request, sort_keys=True)}"
            )
        if self.policy.source.action_space == APPEND_ONLY_ACTION_SPACE:
            prose_rule = ""
            if pair is not None:
                # S038 prose arm: the same pair, but the arm is prose by
                # definition -- the request carries no href and says so
                # (seed-391960843 first pass: given the href, the model linked
                # in 53 of 53 outputs, every one refused as
                # link_in_text_forbidden).
                request["link_pair"] = {k: v for k, v in request["link_pair"].items() if k != "href"}
                prose_rule = ("This change is prose only: name and explain the context in link_pair "
                              "(link_pair.target_title) in words; do not write a Markdown link, a URL, "
                              "or a file path. ")
            return (
                f"{self.policy.source.author_prompt}\n"
                "Return exactly one JSON object with string fields addition, summary, "
                "and rationale. addition must be bounded Markdown ready to append to "
                f"the named file. {prose_rule}Use only the supplied repository evidence. Do not "
                "mention metrics, evaluation, scores, questions, or held-out data.\n"
                f"INPUT={json.dumps(request, sort_keys=True)}"
            )
        actions = ", ".join(
            item.value for item in ACTION_SPACES[self.policy.source.action_space]
        )
        return (
            f"{self.policy.source.author_prompt}\n"
            "Return exactly one JSON object with string fields patch_type, "
            "target_heading, text, link_target, summary, and rationale. "
            f"patch_type is one of: {actions}. target_heading names one heading "
            "that occurs exactly once in the file (empty for append_v1). text is "
            "bounded Markdown (the addition, the inserted paragraph, or the new "
            "section body; empty for add_link_v1). link_target is a relative path "
            "to a Markdown file in this documentation set (add_link_v1 only; empty "
            "otherwise). Use only the supplied repository evidence. Do not mention "
            "metrics, evaluation, scores, questions, or held-out data.\n"
            f"INPUT={json.dumps(request, sort_keys=True)}"
        )

    # ---- S050: the v2 request, the per-role caps and the pair reservation ----

    @staticmethod
    def _v2_request(payload: Any) -> dict[str, Any]:
        context = payload.target_context
        return {
            "path": context.path,
            "target_context": context.model_dump(mode="json", exclude={"metadata"}),
            "target_object": {
                "object_id": context.object_id, "source_line": context.source_line,
                "original_text": context.original_text,
            },
            "diagnostic_evidence": [item.model_dump(mode="json", exclude={"metadata"})
                                    for item in payload.diagnostic_evidence or []],
            "product_evidence": [item.model_dump(mode="json", exclude={"metadata"})
                                 for item in payload.product_evidence or []],
            "editorial_policy": [item.model_dump(mode="json", exclude={"metadata"})
                                 for item in payload.editorial_policy or []],
        }

    def _prompt_v2(self, payload: AuthorRolePayload, request: dict[str, Any]) -> str:
        v2 = self._v2_request(payload)
        v2["issue_type"] = payload.issue_type
        v2["objective"] = payload.objective
        v2["signal_lane"] = request["signal_lane"]
        if self.policy.source.action_space == DOCSTYLE_ACTION_SPACE:
            # S051a: the docstyle object rides under target_context.docstyle_object;
            # the operands are text (specify_unit_v1) and items (enumerate_procedure_v1).
            return (
                f"{self.policy.source.author_prompt}\n"
                "Return exactly one JSON object with fields diagnosis (object: outcome, deficiency_type, "
                "target_object_id, description, diagnostic_evidence_ids, content_evidence_ids), intervention "
                "(object: action, target_object_id, operands{text, items}; text is the rewritten unit for "
                "specify_unit_v1 and empty otherwise; items is the ordered list of step texts for "
                "enumerate_procedure_v1 and empty otherwise), summary and rationale.\n"
                f"INPUT={json.dumps(v2, sort_keys=True)}"
            )
        return (
            f"{self.policy.source.author_prompt}\n"
            "Return exactly one JSON object with fields diagnosis (object: outcome, deficiency_type, "
            "target_object_id, description, diagnostic_evidence_ids, content_evidence_ids), intervention "
            "(object: action, target_object_id, operands{link_target, fragment, anchor_text, anchor_line, "
            "target_heading, text}; unused operands are empty strings), summary and rationale.\n"
            f"INPUT={json.dumps(v2, sort_keys=True)}"
        )

    @staticmethod
    def _estimated_tokens(prompt: str) -> int:
        return (len(prompt) + 2) // 3

    def _reserve_v2_pair(self, first: str, second: str) -> None:
        """Reserve ``first``+``second`` (author+editor or revision+editor) before ``first`` runs."""
        input_need = ROLE_CAPS[first][0] + ROLE_CAPS[second][0]
        output_need = ROLE_CAPS[first][1] + ROLE_CAPS[second][1]
        if (self.input_tokens + input_need > self.max_input_tokens
                or self.output_tokens + output_need > self.max_output_tokens
                or self.input_tokens + self.output_tokens + input_need + output_need > self.max_total_tokens):
            raise BudgetDeferred(f"{first}+{second} pair reservation exceeds the condition budget")

    def _v2_role_cap(self, role: str, prompt: str, *, reason_on_overflow: str) -> int:
        estimated = self._estimated_tokens(prompt)
        if estimated > ROLE_CAPS[role][0]:
            raise AuthorOutputRejected(f"edit target rejected: {reason_on_overflow}")
        return estimated

    def author(self, payload: AuthorRolePayload) -> PatchProposal:
        elapsed_before_call = time.perf_counter() - self.started
        if elapsed_before_call > self.max_wall_seconds:
            raise AuthoringError("condition wall-time budget exhausted")
        prompt = self._prompt(payload)
        estimated_input = (len(prompt) + 2) // 3
        v2 = self.policy.source.action_space in V2_ACTION_SPACES
        max_output_tokens = self.model_policy.max_output_tokens
        if v2:
            # Spec §10: the author input cap (``context_limit`` when the
            # bounded request does not fit) and the pair reservation.
            estimated_input = self._v2_role_cap("author", prompt, reason_on_overflow=REASON_CONTEXT_LIMIT)
            self._reserve_v2_pair("author", "editor")
            max_output_tokens = min(max_output_tokens, ROLE_CAPS["author"][1])
        if self.input_tokens + estimated_input > self.max_input_tokens:
            raise AuthoringError("condition input-token budget exhausted before call")
        request_id = stable_id(
            "s019_author_request",
            {
                "candidate_id": payload.candidate_id,
                "model_policy_id": self.model_policy.policy_id,
                "prompt_hash": sha256_json({"prompt": prompt}),
            },
        )
        try:
            result = run_personal_inference(
                profile=self.profile,
                policy=self.model_policy,
                budget_policy_path=self.budget_policy_path,
                request=InferenceRequest(
                    request_id=request_id,
                    prompt=prompt,
                    model_policy_id=self.model_policy.policy_id,
                    estimated_input_tokens=estimated_input,
                    max_output_tokens=max_output_tokens,
                    data_classification=DataClassification.REPOSITORY_INTERNAL,
                    structured_output_schema=governed_author_output_schema(
                        self.policy.source.action_space
                    ),
                ),
                output_dir=self.output_root / request_id,
                allow_live_ollama=True,
                run_allows_cloud=False,
                created_at=self.created_at,
                identity_observed_at=self.created_at,
                request_identity_context={
                    "source_identity_id": self.call_context.source_identity_id,
                    "corpus_id": self.call_context.corpus_id,
                    "experiment_id": self.call_context.experiment_id,
                    "block_id": self.call_context.block_id,
                    "seed": self.call_context.seed,
                    "condition_id": self.call_context.condition_id,
                    "condition_execution_id": (
                        self.call_context.condition_execution_id
                    ),
                    "candidate_id": payload.candidate_id,
                    "role": "author",
                    "authoring_policy_hash": self.policy.identity.content_hash,
                    "lane_protocol_hash": (
                        payload.workflow_provenance.lane_protocol_content_hash
                    ),
                    "selection_policy_hash": (
                        payload.workflow_provenance.selection_policy_content_hash
                    ),
                },
                wall_time_limit_seconds=(
                    self.max_wall_seconds - elapsed_before_call
                ),
            )
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            raise AuthoringError(f"local author inference failed: {error}") from error
        self._pending_call_dir = self.output_root / request_id
        # Every completed call is charged to the condition budget before its
        # output is judged, so a rejected proposal still consumes budget.
        self.input_tokens += result.response.input_tokens
        self.output_tokens += result.response.output_tokens
        self.model_runtime_seconds += result.response.latency_ms / 1000.0
        if (
            self.output_tokens > self.max_output_tokens
            or self.input_tokens + self.output_tokens > self.max_total_tokens
            or self.model_runtime_seconds > self.max_model_runtime_seconds
        ):
            raise AuthoringError("condition model budget exhausted after call")
        action_space = self.policy.source.action_space
        try:
            parsed = _parse_author_response(
                result.response.output_text, action_space=action_space
            )
        except (AuthorProvenanceError, ValueError, json.JSONDecodeError) as error:
            # Details stay in the retired call directory; the outcome reason
            # must not echo model text into scanned authoring artifacts.
            if action_space in V2_ACTION_SPACES:
                reason = getattr(getattr(error, "__cause__", None), "reason", REASON_OUTPUT_UNPARSABLE)
                raise LinkRepairRejected(reason, "local author response unparsable") from error
            raise AuthorOutputRejected("local author response unparsable") from error
        patch_type = parsed.patch_type or PatchType.APPEND_V1
        raw_addition = parsed.addition
        link_pair = link_pair_of(payload)
        v2_repair = None
        if action_space in V2_ACTION_SPACES:
            # S050: identity, evidence roles, action compatibility, operand
            # caps, exact-target revalidation and construction, in that order;
            # a refusal or a rejection carries the typed diagnosis for the row.
            # S051a: the docstyle space runs its own constructors and checks.
            assert parsed.diagnosis is not None and parsed.intervention is not None
            if action_space == DOCSTYLE_ACTION_SPACE:
                v2_repair = construct_docstyle_repair(
                    payload, parsed.diagnosis, parsed.intervention, admitted=ACTION_SPACES[action_space])
            else:
                v2_repair = construct_link_repair(
                    payload, parsed.diagnosis, parsed.intervention, admitted=ACTION_SPACES[action_space],
                    anchors_of=self.anchors_of)
            patch_type = v2_repair.patch_type
            raw_addition = v2_repair.addition
        if action_space == LINK_ONLY_ACTION_SPACE:
            # S038 model link arm: the model links the planned mention or
            # withdraws it; the construction is the rule arm's.
            if link_pair is None:
                raise AuthorOutputRejected("link author requires a planned link pair")
            if parsed.decision != LINK_DECISION_LINK:
                raise AuthorOutputRejected(f"edit target rejected: {REASON_MENTION_NOT_A_REFERENCE}")
            patch_type = PatchType.LINK_MENTION_V1
        elif link_pair is not None and patch_type is PatchType.APPEND_V1:
            # S038 prose arm: the addition may name the context, never link it.
            if addition_contains_link(payload.path, raw_addition):
                raise AuthorOutputRejected(f"edit target rejected: {REASON_LINK_IN_TEXT_FORBIDDEN}")
        if v2_repair is not None:
            self._validate_addition_language(parsed.summary + " " + parsed.rationale + " " + raw_addition)
        elif patch_type is PatchType.LINK_MENTION_V1:
            self._validate_addition_language(parsed.summary + " " + parsed.rationale)
        elif patch_type is PatchType.ADD_LINK_V1:
            # A link action carries no text; the size and language gates
            # apply to the link target and the summary instead.
            self._validate_addition_language(raw_addition + " " + (parsed.link_target or ""))
        else:
            self._validate_addition(raw_addition)
        normalized_addition = normalize_model_authored_addition(raw_addition)
        addition = normalized_addition.normalized_text
        summary = parsed.summary.strip()
        rationale = parsed.rationale.strip()
        if not summary or not rationale:
            raise AuthorOutputRejected("local author response requires summary and rationale")
        if v2_repair is not None:
            diff, edit_target = v2_repair.unified_diff, v2_repair.edit_target
        elif patch_type is PatchType.LINK_MENTION_V1:
            diff, edit_target = _mention_link_diff(payload, link_pair or {}, admitted=ACTION_SPACES[action_space])
        else:
            try:
                diff, edit_target = build_edit_diff(
                    source_context=payload.source_context,
                    patch_type=patch_type,
                    target_heading=parsed.target_heading,
                    text=addition,
                    path=payload.path,
                    link_target=parsed.link_target,
                    admitted=ACTION_SPACES[action_space],
                )
            except EditTargetError as error:
                raise AuthorOutputRejected(f"edit target rejected: {error.reason}") from error
        observed = result.observed_model_identity
        observed_post = result.observed_model_identity_post
        if observed is None or observed_post is None:
            raise AuthoringError(
                "local author response requires observed pre/post identity"
            )
        if observed.identity_hash != observed_post.identity_hash:
            raise AuthoringError(
                "local author observed identity changed across the call"
            )
        request_journal = getattr(result, "request_journal", None)
        scientific_request_identity_hash = (
            request_journal.request_identity.identity_hash
            if request_journal is not None
            else None
        )
        raw_proposal = build_proposal_artifact(
            stage="raw",
            addition=raw_addition,
            summary=summary,
            rationale=rationale,
        )
        normalized_proposal = build_proposal_artifact(
            stage="normalized",
            addition=addition,
            summary=summary,
            rationale=rationale,
        )
        patch = finalize_patch_proposal(PatchProposal(
            patch_id="pending_content_identity",
            candidate_id=payload.candidate_id,
            corpus_id=payload.corpus_id,
            author_id=f"ollama:{result.response.model_revision}",
            path=payload.path,
            summary=summary,
            rationale=rationale,
            unified_diff=diff,
            evidence_ids=(sorted({item.evidence_id for item in payload.evidence
                                  if parsed.diagnosis is not None
                                  and item.evidence_id in parsed.diagnosis.diagnostic_evidence_ids}
                                 | set(v2_repair.content_evidence_ids) | set(v2_repair.diagnostic_evidence_ids))
                          if v2_repair is not None else [item.evidence_id for item in payload.evidence]),
            risk_level=_risk_for_text(" ".join((payload.issue_type, summary, rationale))),
            expected_effect="Clarify the documented behavior without claiming an evaluation outcome.",
            created_at=self.created_at,
            workflow_provenance=payload.workflow_provenance,
            patch_type=patch_type,
            edit_target=edit_target,
            metadata={
                "authoring_engine_version": "bounded-ollama-author-v1",
                "action_space": action_space,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                "model_policy_id": self.model_policy.policy_id,
                "input_tokens": result.response.input_tokens,
                "output_tokens": result.response.output_tokens,
                "latency_ms": result.response.latency_ms,
                "output_hash": result.response.output_hash,
                "declared_model_identity_hash": (
                    result.declared_model_identity.claim_hash
                    if result.declared_model_identity is not None
                    else None
                ),
                "observed_model_identity_hash": observed.identity_hash,
                "observed_model_digest": observed.model_digest,
                "observed_model_identity_post_hash": observed_post.identity_hash,
                **(
                    {
                        "scientific_request_id": request_id,
                        "scientific_request_identity_hash": (
                            scientific_request_identity_hash
                        ),
                    }
                    if scientific_request_identity_hash is not None
                    else {}
                ),
                "patch_type": ("docstyle_repair" if v2_repair is not None and action_space == DOCSTYLE_ACTION_SPACE
                               else "link_repair" if v2_repair is not None
                               else "link_addition" if patch_type is PatchType.LINK_MENTION_V1 else "clarification"),
                **({LINK_PAIR_METADATA_KEY: link_pair} if link_pair is not None else {}),
                **(v2_metadata(parsed.diagnosis, parsed.intervention, v2_repair, payload.target_context.object_id)
                   if v2_repair is not None and parsed.diagnosis is not None and parsed.intervention is not None
                   and payload.target_context is not None else {}),
            },
        ))
        audit = build_patch_whitespace_audit(
            candidate_id=payload.candidate_id,
            patch_id=patch.patch_id,
            path=payload.path,
            raw_model_response_hash=result.response.output_hash,
            raw_addition=raw_addition,
            normalized_addition=normalized_addition,
            unified_diff=diff,
            raw_proposal_hash=raw_proposal.proposal_hash,
            normalized_proposal_hash=normalized_proposal.proposal_hash,
            observed_model_identity_hash=observed.identity_hash,
            observed_model_identity_pre_record_hash=observed.record_hash,
            observed_model_identity_post_record_hash=observed_post.record_hash,
        )
        self._normalization_audits[patch.patch_id] = audit
        manifest = persist_author_transformation(
            call_dir=result.output_dir,
            context=self.call_context,
            candidate_id=payload.candidate_id,
            parsed_response=parsed,
            raw_proposal=raw_proposal,
            normalized_proposal=normalized_proposal,
            normalization_audit=audit,
            final_diff=build_final_diff_artifact(
                path=payload.path, unified_diff=diff
            ),
            final_patch=patch,
            observed_model_identity_hash=observed.identity_hash,
        )
        self._transformation_manifests[patch.patch_id] = manifest
        return patch

    # ---- S050: the semantic editor and the model revision (link_repair_v2) ----

    def _semantic_call(self, *, role: str, prompt: str, schema: Any, request_key: dict[str, Any],
                       candidate_id: str) -> Any:
        """One bounded Ollama call of a non-author role; artifacts under ``semantic_calls/``.

        The call is charged to the condition budget before its output is
        judged (the author's rule); its directory sits beside ``model_calls``
        so the condition call set, which is bijective with author calls and
        proposals, is unchanged.
        """
        elapsed_before_call = time.perf_counter() - self.started
        if elapsed_before_call > self.max_wall_seconds:
            raise AuthoringError("condition wall-time budget exhausted")
        estimated_input = self._estimated_tokens(prompt)
        if estimated_input > ROLE_CAPS[role][0]:
            # Spec §10: refuse this candidate with context_limit (S051b D1); the condition continues.
            raise SemanticRequestOverflow(role)
        request_id = stable_id(f"s050_{role}_request", {**request_key, "prompt_hash": sha256_json({"prompt": prompt})})
        output_dir = self.output_root.parent / "semantic_calls" / request_id
        try:
            result = run_personal_inference(
                profile=self.profile,
                policy=self.model_policy,
                budget_policy_path=self.budget_policy_path,
                request=InferenceRequest(
                    request_id=request_id,
                    prompt=prompt,
                    model_policy_id=self.model_policy.policy_id,
                    estimated_input_tokens=estimated_input,
                    max_output_tokens=min(self.model_policy.max_output_tokens, ROLE_CAPS[role][1]),
                    data_classification=DataClassification.REPOSITORY_INTERNAL,
                    structured_output_schema=schema,
                ),
                output_dir=output_dir,
                allow_live_ollama=True,
                run_allows_cloud=False,
                created_at=self.created_at,
                identity_observed_at=self.created_at,
                request_identity_context={
                    "source_identity_id": self.call_context.source_identity_id,
                    "corpus_id": self.call_context.corpus_id,
                    "experiment_id": self.call_context.experiment_id,
                    "block_id": self.call_context.block_id,
                    "seed": self.call_context.seed,
                    "condition_id": self.call_context.condition_id,
                    "condition_execution_id": self.call_context.condition_execution_id,
                    "candidate_id": candidate_id,
                    "role": role,
                    "authoring_policy_hash": self.policy.identity.content_hash,
                },
                wall_time_limit_seconds=self.max_wall_seconds - elapsed_before_call,
            )
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            if "malformed structured output" in str(error):
                raise EditorOutputUnparsable(f"local {role} output malformed: {error}") from error
            raise AuthoringError(f"local {role} inference failed: {error}") from error
        self.input_tokens += result.response.input_tokens
        self.output_tokens += result.response.output_tokens
        self.model_runtime_seconds += result.response.latency_ms / 1000.0
        if (self.output_tokens > self.max_output_tokens
                or self.input_tokens + self.output_tokens > self.max_total_tokens
                or self.model_runtime_seconds > self.max_model_runtime_seconds):
            raise AuthoringError("condition model budget exhausted after call")
        return result

    @staticmethod
    def _call_metadata(result: Any) -> dict[str, Any]:
        observed = result.observed_model_identity
        return {
            "input_tokens": result.response.input_tokens,
            "output_tokens": result.response.output_tokens,
            "latency_ms": result.response.latency_ms,
            "output_hash": result.response.output_hash,
            "observed_model_identity_hash": observed.identity_hash if observed is not None else None,
            "observed_model_digest": observed.model_digest if observed is not None else None,
            "declared_model_identity_hash": (result.declared_model_identity.claim_hash
                                             if result.declared_model_identity is not None else None),
            "semantic_request_id": result.output_dir.name,
        }

    def _editor_prompt_v2(self, payload: EditorRolePayload) -> str:
        assert payload.before_after is not None
        request = self._v2_request(payload)
        request.update({
            "round_number": payload.round_number,
            # The S050 calibration replay carries no diagnosis or intervention:
            # the editor judges the proposal as it stands.
            "diagnosis": (payload.diagnosis.model_dump(mode="json", exclude={"metadata"})
                          if payload.diagnosis is not None else "none supplied: judge the proposal as it stands"),
            "intervention": (payload.intervention.model_dump(mode="json", exclude={"metadata"})
                             if payload.intervention is not None else {"action": payload.patch.patch_type.value}),
            "before_after": payload.before_after.model_dump(mode="json", exclude={"metadata"}),
            "proposal": {"summary": payload.patch.summary, "rationale": payload.patch.rationale,
                         "patch_type": payload.patch.patch_type.value},
        })
        return (
            f"{self.policy.source.editor_prompt}\n"
            "Return exactly one JSON object with fields decision (accept_recommended, revise_recommended or "
            "reject_recommended), objections (a list of objection codes; empty when accepting), "
            "required_changes (a list of strings; the one bounded correction when revising, else empty), "
            "evidence_assessment and risk_assessment (short strings).\n"
            f"INPUT={json.dumps(request, sort_keys=True)}"
        )

    def edit(self, payload: EditorRolePayload) -> EditorDecision:
        if self.policy.source.action_space not in V2_ACTION_SPACES:
            return super().edit(payload)
        patch = payload.patch
        prompt = self._editor_prompt_v2(payload)
        result = self._semantic_call(
            role="editor", prompt=prompt, schema=link_repair_editor_output_schema(),
            request_key={"patch_id": patch.patch_id, "round_number": payload.round_number,
                         "model_policy_id": self.model_policy.policy_id},
            candidate_id=patch.candidate_id)
        try:
            output = json.loads(result.response.output_text)
            decision = EditorDecisionType(str(output["decision"]))
            objections = sorted({EditorObjectionType(str(item)) for item in output["objections"]},
                                key=lambda item: item.value)
            required = [str(item) for item in output["required_changes"]]
            evidence_assessment = str(output["evidence_assessment"])
            risk_assessment = str(output["risk_assessment"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise EditorOutputUnparsable("malformed editor output: semantic editor response unparsable") from error
        if decision not in (EditorDecisionType.ACCEPT_RECOMMENDED, EditorDecisionType.REVISE_RECOMMENDED,
                            EditorDecisionType.REJECT_RECOMMENDED):
            raise EditorOutputUnparsable("malformed editor output: decision outside the semantic vocabulary")
        if decision is EditorDecisionType.ACCEPT_RECOMMENDED:
            objections, required = [], []
        return EditorDecision(
            editor_decision_id=stable_id("editor_decision", {
                "patch_id": patch.patch_id, "round_number": payload.round_number,
                "decision": decision.value, "objections": [item.value for item in objections],
                "semantic_request_id": result.output_dir.name}),
            patch_id=patch.patch_id,
            editor_id=f"ollama_semantic_editor:{result.response.model_revision}",
            round_number=payload.round_number,
            decision=decision,
            objections=objections,
            required_changes=required,
            evidence_assessment=evidence_assessment[:1000],
            risk_assessment=risk_assessment[:1000],
            created_at=self.created_at,
            workflow_provenance=payload.workflow_provenance,
            metadata={
                "authoring_engine_version": "bounded-ollama-semantic-editor-v1",
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                "model_policy_id": self.model_policy.policy_id,
                **self._call_metadata(result),
            },
        )

    def revise(self, payload: RevisionRolePayload) -> AuthorRevisionResponse:
        if self.policy.source.action_space not in V2_ACTION_SPACES:
            return super().revise(payload)
        action_space = self.policy.source.action_space
        docstyle = action_space == DOCSTYLE_ACTION_SPACE
        assert payload.diagnosis is not None and payload.intervention is not None and payload.before_after is not None
        patch = payload.patch
        self._reserve_v2_pair("revision", "editor")
        request = self._v2_request(payload)
        request.update({
            "round_number": payload.round_number,
            "diagnosis": payload.diagnosis.model_dump(mode="json", exclude={"metadata"}),
            "intervention": payload.intervention.model_dump(mode="json", exclude={"metadata"}),
            "before_after": payload.before_after.model_dump(mode="json", exclude={"metadata"}),
            "editor_decision": {
                "decision": payload.editor_decision.decision.value,
                "objections": [item.value for item in payload.editor_decision.objections],
                "required_changes": payload.editor_decision.required_changes,
                "evidence_assessment": payload.editor_decision.evidence_assessment,
            },
        })
        prompt = (
            f"{self.policy.source.revision_prompt}\n"
            "Return exactly one JSON object with fields response_type (revise_patch or withdraw_patch), "
            "intervention (the complete replacement: action, target_object_id, operands; action none when "
            "withdrawing), changes_made (a list of strings) and response_rationale.\n"
            f"INPUT={json.dumps(request, sort_keys=True)}"
        )
        result = self._semantic_call(
            role="revision", prompt=prompt, schema=link_repair_revision_output_schema(action_space),
            request_key={"patch_id": patch.patch_id, "editor_decision_id": payload.editor_decision.editor_decision_id,
                         "round_number": payload.round_number, "model_policy_id": self.model_policy.policy_id},
            candidate_id=patch.candidate_id)
        try:
            output = json.loads(result.response.output_text)
            response_type = RevisionResponseType(str(output["response_type"]))
            changes = [str(item) for item in output["changes_made"]]
            rationale = str(output["response_rationale"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise EditorOutputUnparsable("malformed revision output: revision response unparsable") from error
        if response_type is RevisionResponseType.DEFEND_PATCH:
            raise EditorOutputUnparsable("malformed revision output: a v2 revision replaces or withdraws")
        base = {
            "revision_response_id": stable_id("revision_response", {
                "patch_id": patch.patch_id, "editor_decision_id": payload.editor_decision.editor_decision_id,
                "round_number": payload.round_number, "semantic_request_id": result.output_dir.name}),
            "patch_id": patch.patch_id,
            "editor_decision_id": payload.editor_decision.editor_decision_id,
            "round_number": payload.round_number,
            "changes_made": changes,
            "response_rationale": rationale[:2000],
            "created_at": self.created_at,
            "workflow_provenance": payload.workflow_provenance,
        }
        call_metadata = {"authoring_engine_version": "bounded-ollama-author-revision-v1",
                         "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                         "model_policy_id": self.model_policy.policy_id, **self._call_metadata(result)}
        if response_type is RevisionResponseType.WITHDRAW_PATCH:
            return AuthorRevisionResponse(**base, response_type=response_type, new_unified_diff=None,
                                          metadata=call_metadata)
        author_payload = AuthorRolePayload(
            candidate_id=patch.candidate_id, corpus_id=patch.corpus_id, path=patch.path,
            issue_type="docstyle_repair" if docstyle else "link_repair",
            objective="revise the diagnosed docstyle repair" if docstyle else "revise the diagnosed link repair",
            required_evidence=[],
            finding_ids=list(payload.workflow_provenance.finding_ids) if hasattr(payload.workflow_provenance, "finding_ids") else [],
            research_id="revision", research_result=ResearchOutcome.SUPPORTED, research_claims=[],
            evidence=payload.evidence, source_context=payload.source_context,
            workflow_provenance=payload.workflow_provenance,  # type: ignore[arg-type]
            refinement_policy=REFINEMENT_POLICY_V2, target_context=payload.target_context,
            diagnostic_evidence=payload.diagnostic_evidence, product_evidence=payload.product_evidence,
            editorial_policy=payload.editorial_policy,
        )
        try:
            _diagnosis, intervention = parse_link_repair_output(
                {"diagnosis": payload.diagnosis.model_dump(mode="json", exclude={"metadata"}),
                 "intervention": output.get("intervention")})
            if docstyle:
                repair = construct_docstyle_repair(author_payload, payload.diagnosis, intervention,
                                                   admitted=ACTION_SPACES[action_space])
            else:
                repair = construct_link_repair(author_payload, payload.diagnosis, intervention,
                                               admitted=ACTION_SPACES[action_space], anchors_of=self.anchors_of)
        except LinkRepairRejected as error:
            # A revision that cannot be constructed withdraws the proposal
            # (nothing unreviewed is ever applied); the reason rides along.
            return AuthorRevisionResponse(
                **base, response_type=RevisionResponseType.WITHDRAW_PATCH, new_unified_diff=None,
                metadata={**call_metadata, "revision_rejected": error.reason})
        if repair.unified_diff == patch.unified_diff:
            return AuthorRevisionResponse(
                **base, response_type=RevisionResponseType.WITHDRAW_PATCH, new_unified_diff=None,
                metadata={**call_metadata, "revision_rejected": "replacement_unchanged"})
        return AuthorRevisionResponse(
            **base, response_type=RevisionResponseType.REVISE_PATCH, new_unified_diff=repair.unified_diff,
            metadata={**call_metadata,
                      "revised_edit_target": (repair.edit_target.model_dump(mode="json", exclude={"metadata"})
                                              if repair.edit_target is not None else None),
                      "revised_patch_type": repair.patch_type.value,
                      **v2_metadata(payload.diagnosis, intervention, repair, payload.target_context.object_id)})


class Negotiator:
    def __init__(
        self,
        *,
        repo_path: str | Path,
        policy: LoadedAuthoringPolicy,
        adapter: AuthorEditorAdapter | None = None,
        editorial_policy_globs: list[str] | tuple[str, ...] | None = None,
        ingestion_dir: str | Path | None = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.policy = policy
        if adapter is None:
            adapter = (DeterministicLinkAuthor(policy)
                       if policy.source.adapter == DETERMINISTIC_LINK_AUTHOR_ADAPTER
                       else DeterministicLinkRepairAuthor(policy)
                       if policy.source.action_space == LINK_REPAIR_ACTION_SPACE
                       else DeterministicDocstyleAuthor(policy)
                       if policy.source.action_space == DOCSTYLE_ACTION_SPACE
                       else DeterministicAuthorEditor(policy))
        self.adapter = adapter
        # S050: the v2 preparer's inputs -- the corpus's editorial-policy
        # paths and the ingestion graph (destination pages, titles); without
        # an ingestion directory the tracked Markdown files of the pinned
        # clone are the page inventory.
        self.editorial_policy_globs = tuple(editorial_policy_globs) if editorial_policy_globs else None
        self.ingestion_dir = Path(ingestion_dir).resolve() if ingestion_dir is not None else None
        self._corpus_index: CorpusIndex | None = None
        # S051a: the docstyle preparer's inputs, read once per lane -- the
        # slot's text units and nodes, and the content-evidence search (the
        # document-frequency cap computed once over the ingestion's pages).
        self._docstyle_ingestion: DocstyleIngestion | None = None
        self._evidence_search: ContentEvidenceSearch | None = None

    @property
    def is_refinement_v2(self) -> bool:
        """S050/S051a: the policy runs a v2 space (``link_repair_v2`` or ``docstyle_v1``)."""
        return self.policy.source.action_space in V2_ACTION_SPACES

    @property
    def is_link_repair(self) -> bool:
        return self.policy.source.action_space == LINK_REPAIR_ACTION_SPACE

    def docstyle_ingestion(self) -> DocstyleIngestion:
        if self._docstyle_ingestion is None:
            if self.ingestion_dir is None:
                raise AuthoringError("docstyle candidates need the ingestion directory for their text units")
            self._docstyle_ingestion = DocstyleIngestion.load(self.ingestion_dir)
        return self._docstyle_ingestion

    def evidence_search(self) -> ContentEvidenceSearch:
        if self._evidence_search is None:
            if self.ingestion_dir is None:
                raise AuthoringError("docstyle candidates need the ingestion directory for the content-evidence search")
            self._evidence_search = ContentEvidenceSearch.build(
                source_root=self.repo_path, ingestion_dir=self.ingestion_dir,
                editorial_globs=self.editorial_policy_globs or DEFAULT_EDITORIAL_POLICY_GLOBS)
        return self._evidence_search

    def _read_page(self, path: str) -> str | None:
        try:
            return _read_indexed_source(self.repo_path, path)
        except AuthoringError:
            return None

    def corpus_index(self) -> CorpusIndex:
        if self._corpus_index is None:
            if self.ingestion_dir is not None and (self.ingestion_dir / "doc_nodes.jsonl").is_file():
                self._corpus_index = CorpusIndex.from_ingestion(self.ingestion_dir, self._read_page)
            else:
                completed = subprocess.run(
                    [verification_git_executable(), "-C", str(self.repo_path), "ls-files", "-z"],
                    check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if completed.returncode != 0:
                    raise AuthoringError("could not list the pinned clone for the v2 page inventory")
                paths = [item for item in completed.stdout.decode("utf-8").split("\0") if item]
                self._corpus_index = CorpusIndex.from_paths(paths, self._read_page)
        return self._corpus_index

    def _invocation(
        self,
        *,
        candidate_id: str,
        role: str,
        round_number: int,
        payload: Any,
        output: Any,
        created_at: datetime,
    ) -> ModelInvocation:
        payload_hash = sha256_json(payload)
        output_hash = sha256_json(output)
        identity = {
            "candidate_id": candidate_id,
            "role": role,
            "round_number": round_number,
            "payload_hash": payload_hash,
            "output_hash": output_hash,
        }
        metadata = output.metadata if hasattr(output, "metadata") else {}
        return ModelInvocation(
            invocation_id=stable_id("model_invocation", identity),
            session_id=stable_id(
                "negotiation_session",
                {"candidate_id": candidate_id, "policy_id": self.policy.identity.policy_id},
            ),
            step_name=f"{role}.round_{round_number}",
            agent_role=role,
            model_provider=self.adapter.provider,
            model_name=self.adapter.model_name,
            model_tier=0 if self.adapter.provider == "deterministic" else 1,
            input_token_estimate=int(metadata.get("input_tokens", 0)),
            output_token_count=int(metadata.get("output_tokens", 0)),
            latency_ms=float(metadata.get("latency_ms", 0.0)),
            declared_model_identity_hash=metadata.get(
                "declared_model_identity_hash"
            ),
            observed_model_identity_hash=metadata.get(
                "observed_model_identity_hash"
            ),
            observed_model_digest=metadata.get("observed_model_digest"),
            status=RunStatus.COMPLETED,
            created_at=created_at,
            metadata={
                "payload_hash": payload_hash,
                "output_hash": output_hash,
                "prompt_bundle_id": self.policy.identity.prompt_bundle_id,
                **(
                    {
                        "scientific_request_id": str(
                            metadata["scientific_request_id"]
                        ),
                        "scientific_request_identity_hash": str(
                            metadata["scientific_request_identity_hash"]
                        ),
                    }
                    if metadata.get("scientific_request_id") is not None
                    and metadata.get("scientific_request_identity_hash") is not None
                    else {}
                ),
            },
        )

    def run(
        self,
        candidate: ImprovementCandidate,
        research: ResearchFinding,
        *,
        provenance: WorkflowProvenance,
        created_at: datetime,
    ) -> NegotiationResult:
        try:
            validate_candidate_authorability(self.repo_path, candidate)
        except AuthorabilityError as error:
            raise AuthoringError(str(error)) from error
        citations = sorted(
            (_citation(record) for record in research.evidence_records),
            key=lambda item: item.evidence_id,
        )
        evidence_ids = [item.evidence_id for item in citations]
        base_identity = {
            "candidate_id": candidate.candidate_id,
            "research_id": research.research_id,
            "policy_id": self.policy.identity.policy_id,
        }
        # S050b D3 (review finding 1): under ``link_repair_v2`` the text
        # research's outcome does not gate the candidate -- the preparer
        # establishes the defect from the repository's structure, so the v1
        # gates below (``insufficient_evidence`` / ``unsupported`` stop the
        # candidate before authoring) apply to the v1 policy only. Every
        # selected v2 candidate reaches the preparer and gets exactly one row;
        # ``conflicting_evidence`` is the one research outcome that terminates
        # a v2 candidate (``prepare_link_candidate``, the Fixed decision), and
        # the author sees ``research_result`` as observed.
        if not self.is_refinement_v2 and research.outcome in {
            ResearchOutcome.INSUFFICIENT_EVIDENCE,
            ResearchOutcome.CONFLICTING_EVIDENCE,
        }:
            reason = (
                "Research must be expanded before patch authoring."
                if research.outcome == ResearchOutcome.INSUFFICIENT_EVIDENCE
                else "Conflicting repository evidence requires escalation to research."
            )
            outcome = NegotiationOutcome(
                negotiation_id=stable_id("negotiation", base_identity),
                candidate_id=candidate.candidate_id,
                research_id=research.research_id,
                status=NegotiationStatus.MORE_RESEARCH_REQUIRED,
                rounds_completed=0,
                evidence_ids=evidence_ids,
                reason=reason,
                created_at=created_at,
                workflow_provenance=provenance,
            )
            return NegotiationResult(None, [], [], [], outcome)
        if not self.is_refinement_v2 and research.outcome == ResearchOutcome.UNSUPPORTED:
            outcome = NegotiationOutcome(
                negotiation_id=stable_id("negotiation", base_identity),
                candidate_id=candidate.candidate_id,
                research_id=research.research_id,
                status=NegotiationStatus.REJECT_RECOMMENDED,
                rounds_completed=0,
                evidence_ids=evidence_ids,
                reason="Repository evidence refutes the proposed documentation claim.",
                created_at=created_at,
                workflow_provenance=provenance,
            )
            return NegotiationResult(None, [], [], [], outcome)

        source_context = _read_indexed_source(self.repo_path, candidate.path)
        preparation: Preparation | None = None
        if candidate.lane is SignalFamily.DOCSTYLE:
            # S051: the docstyle preparer's object check (zero calls, one v2
            # row); S051a: a candidate whose rule registers an action and whose
            # evidence exists continues to the author under the docstyle space.
            ingestion = self.docstyle_ingestion()
            if self.policy.source.action_space == DOCSTYLE_ACTION_SPACE:
                preparation = prepare_docstyle_candidate(
                    candidate, ingestion=ingestion, source_context=source_context, citations=citations,
                    editorial_globs=self.editorial_policy_globs, source_identity=research.repository_commit or "",
                    research_id=research.research_id, evidence_search=self.evidence_search())
            else:
                # under another policy the object check alone runs: a candidate whose object exists has
                # no action to run here (zero calls, one row)
                preparation = prepare_docstyle_candidate(candidate, ingestion=ingestion)
                if not preparation.terminal:
                    preparation.disposition, preparation.reason = DISPOSITION_UNSUPPORTED, REASON_NO_ACTION_REGISTERED
            if not preparation.terminal:
                citations = sorted([*citations, *(_citation(item) for item in preparation.evidence_records)],
                                   key=lambda item: item.evidence_id)
                evidence_ids = [item.evidence_id for item in citations]
            if preparation.terminal:
                assert preparation.disposition is not None
                outcome = NegotiationOutcome(
                    negotiation_id=stable_id("negotiation", base_identity),
                    candidate_id=candidate.candidate_id,
                    research_id=research.research_id,
                    status=NegotiationStatus.WITHDRAWN,
                    rounds_completed=0,
                    evidence_ids=evidence_ids,
                    reason=f"{V2_SKIP_PREFIX}{preparation.disposition}"
                           + (f":{preparation.reason}" if preparation.reason else ""),
                    created_at=created_at,
                    workflow_provenance=provenance,
                )
                return NegotiationResult(None, [], [], [], outcome,
                                         v2_row=self._v2_row(candidate, preparation, outcome, [], [], None, 0))
        elif self.is_link_repair:
            # S050b D3 (review finding 5): the adapter resolves an author's
            # fragment against this corpus index at construction.
            if getattr(self.adapter, "anchors_of", None) is None and hasattr(self.adapter, "anchors_of"):
                self.adapter.anchors_of = self.corpus_index().anchors
            # S050: deterministic preparation; a terminal skip takes zero calls.
            preparation = prepare_link_candidate(
                candidate, research, source_context=source_context, citations=citations,
                index=self.corpus_index(), editorial_globs=self.editorial_policy_globs,
                source_identity=research.repository_commit or "",
            )
            if not preparation.terminal:
                # The structural records join the packet the patch may cite
                # and the citations every role payload carries.
                citations = sorted([*citations, *(_citation(item) for item in preparation.evidence_records)],
                                   key=lambda item: item.evidence_id)
                evidence_ids = [item.evidence_id for item in citations]
            if preparation.terminal:
                assert preparation.disposition is not None
                outcome = NegotiationOutcome(
                    negotiation_id=stable_id("negotiation", base_identity),
                    candidate_id=candidate.candidate_id,
                    research_id=research.research_id,
                    status=NegotiationStatus.WITHDRAWN,
                    rounds_completed=0,
                    evidence_ids=evidence_ids,
                    reason=f"{V2_SKIP_PREFIX}{preparation.disposition}"
                           + (f":{preparation.reason}" if preparation.reason else ""),
                    created_at=created_at,
                    workflow_provenance=provenance,
                )
                return NegotiationResult(None, [], [], [], outcome,
                                         v2_row=self._v2_row(candidate, preparation, outcome, [], [], None, 0))
        author_payload = AuthorRolePayload(
            candidate_id=candidate.candidate_id,
            corpus_id=candidate.corpus_id,
            path=candidate.path,
            issue_type=candidate.issue_type,
            objective=candidate.objective,
            required_evidence=candidate.required_evidence,
            finding_ids=candidate.finding_ids,
            research_id=research.research_id,
            research_result=research.outcome,
            research_claims=research.claims,
            evidence=citations,
            source_context=source_context,
            workflow_provenance=provenance,
            metadata={"created_at": created_at.isoformat(),
                      # S038: the planned pair rides with the request; ``metadata``
                      # is an admitted field of every role class and is scanned.
                      **({LINK_PAIR_METADATA_KEY: candidate.metadata[LINK_PAIR_METADATA_KEY]}
                         if isinstance(candidate.metadata.get(LINK_PAIR_METADATA_KEY), dict) else {})},
            **(preparation.payload_fields() if preparation is not None else {}),
        )
        try:
            validate_role_artifact(
                "model_adapter",
                "author_request",
                author_payload,
                location="author_payload",
                validated_at=created_at,
            )
        except RoleLeakageError as error:
            if str(error).endswith("author_payload.source_context") or (
                    preparation is not None and ".target_context" in str(error)):
                # E-EXP2L D3: the page's own prose matched the canary (no
                # evaluator data exists on the authoring side); withdraw the
                # candidate without an author call and continue the condition.
                outcome = NegotiationOutcome(
                    negotiation_id=stable_id("negotiation", base_identity),
                    candidate_id=candidate.candidate_id,
                    research_id=research.research_id,
                    status=NegotiationStatus.WITHDRAWN,
                    rounds_completed=0,
                    evidence_ids=evidence_ids,
                    reason=f"{AUTHOR_REQUEST_WITHHELD_PREFIX}{REASON_SOURCE_CONTEXT_CANARY}",
                    created_at=created_at,
                    workflow_provenance=provenance,
                )
                return NegotiationResult(None, [], [], [], outcome, v2_row=(
                    self._v2_row(candidate, preparation, outcome, [], [], None, 0,
                                 disposition=DISPOSITION_UNSUPPORTED, reason=REASON_SOURCE_CONTEXT_CANARY)
                    if preparation is not None else None))
            raise AuthoringError(str(error)) from error
        v2_author_error: LinkRepairRejected | None = None
        try:
            try:
                raw_patch = self.adapter.author(author_payload)
            except LinkRepairRejected as error:
                # S050: a refusal (a valid outcome) or a mechanical rejection;
                # the typed diagnosis rides to the row, the call is retired.
                v2_author_error = error
                raise AuthorOutputRejected(f"edit target rejected: {error.reason}") from error
            try:
                patch = PatchProposal.model_validate(raw_patch)
            except ValidationError as error:
                raise AuthorOutputRejected("malformed author output") from error
            self._validate_patch(patch, candidate, research, evidence_ids, provenance)
        except BudgetDeferred as error:
            outcome = NegotiationOutcome(
                negotiation_id=stable_id("negotiation", base_identity),
                candidate_id=candidate.candidate_id,
                research_id=research.research_id,
                status=NegotiationStatus.WITHDRAWN,
                rounds_completed=0,
                evidence_ids=evidence_ids,
                reason=f"{BUDGET_DEFERRED_PREFIX}{DISPOSITION_BUDGET_DEFERRED}",
                created_at=created_at,
                workflow_provenance=provenance,
            )
            return NegotiationResult(None, [], [], [], outcome, budget_deferred=True, v2_row=(
                self._v2_row(candidate, preparation, outcome, [], [], None, 0,
                             disposition=DISPOSITION_BUDGET_DEFERRED, reason=str(error))
                if preparation is not None else None))
        except AuthorOutputRejected as error:
            # The content gate held; retain the rejection as a withdrawn
            # negotiation and let the condition continue with its other
            # candidates (S024). The rejected call's artifacts are retired to
            # rejected_model_calls (its tokens were charged to the budget) so
            # the exact call set stays bijective with the proposals.
            retire = getattr(self.adapter, "retire_rejected_call", None)
            if callable(retire):
                retire()
            outcome = NegotiationOutcome(
                negotiation_id=stable_id("negotiation", base_identity),
                candidate_id=candidate.candidate_id,
                research_id=research.research_id,
                status=NegotiationStatus.WITHDRAWN,
                rounds_completed=0,
                evidence_ids=evidence_ids,
                reason=f"Author output rejected; candidate withdrawn: {error}",
                created_at=created_at,
                workflow_provenance=provenance,
            )
            v2_row = None
            if preparation is not None:
                refused = isinstance(v2_author_error, LinkRepairRefused)
                v2_row = self._v2_row(
                    candidate, preparation, outcome, [], [], None, 1,
                    disposition=DISPOSITION_UNSUPPORTED if refused else DISPOSITION_MECHANICALLY_REJECTED,
                    reason=(v2_author_error.reason if v2_author_error is not None
                            else str(error).replace("edit target rejected: ", "")),
                    diagnosis=v2_author_error.diagnosis if v2_author_error is not None else None,
                    intervention=v2_author_error.intervention if v2_author_error is not None else None)
            return NegotiationResult(None, [], [], [], outcome, v2_row=v2_row)
        normalization_audit = None
        transformation_manifest = None
        audit_loader = getattr(self.adapter, "normalization_audit_for", None)
        if callable(audit_loader):
            normalization_audit = audit_loader(patch.patch_id)
        manifest_loader = getattr(self.adapter, "transformation_manifest_for", None)
        if callable(manifest_loader):
            transformation_manifest = manifest_loader(patch.patch_id)
        invocations = [
            self._invocation(
                candidate_id=candidate.candidate_id,
                role="author",
                round_number=1,
                payload=author_payload,
                output=patch,
                created_at=created_at,
            )
        ]
        decisions: list[EditorDecision] = []
        revisions: list[AuthorRevisionResponse] = []
        revision_audits: list[PatchRevisionAudit] = []
        status = NegotiationStatus.ESCALATED
        reason = "Maximum negotiation rounds reached."
        for round_number in range(1, self.policy.source.max_rounds + 1):
            editor_payload = EditorRolePayload(
                round_number=round_number,
                patch=patch,
                research_id=research.research_id,
                research_result=research.outcome,
                research_claims=research.claims,
                evidence=citations,
                source_context=source_context,
                workflow_provenance=provenance,
                patch_type=patch.patch_type,
                # The replaced body accompanies replace_section_v1 only; a S038
                # mention link also records its one replaced line, which the
                # editor reads from the diff, not from this field.
                replaced_text=(
                    replaced_body_text(source_context, patch.edit_target)
                    if patch.edit_target is not None and patch.patch_type is PatchType.REPLACE_SECTION_V1
                    else None
                ),
                **(self._v2_role_fields(preparation, patch) if preparation is not None else {}),
            )
            try:
                validate_role_artifact(
                    "model_adapter",
                    "editor_request",
                    editor_payload,
                    location="editor_payload",
                    validated_at=created_at,
                )
            except RoleLeakageError as error:
                raise AuthoringError(str(error)) from error
            try:
                raw_decision = self.adapter.edit(editor_payload)
            except EditorOutputUnparsable as error:
                # S050 (spec §8): a semantic editor output that cannot be read
                # rejects this candidate; the condition continues. The
                # proposal is withdrawn unreviewed: its author call is retired
                # like a rejected output so the call set stays bijective, and
                # the outcome carries no patch (no round completed). S051b D1:
                # an editor request over its input cap takes the same path with
                # ``context_limit`` and no editor call counted (spec §10).
                if not decisions:
                    retire = getattr(self.adapter, "retire_rejected_call", None)
                    if callable(retire):
                        retire()
                    outcome = NegotiationOutcome(
                        negotiation_id=stable_id("negotiation", {**base_identity, "status": "withdrawn",
                                                                 "reason": error.reason}),
                        candidate_id=candidate.candidate_id,
                        research_id=research.research_id,
                        status=NegotiationStatus.WITHDRAWN,
                        rounds_completed=0,
                        evidence_ids=evidence_ids,
                        reason=f"{error.prefix}{error.reason}",
                        created_at=created_at,
                        workflow_provenance=provenance,
                    )
                    v2_row = None
                    if preparation is not None:
                        meta = v2_metadata_of(patch) or {}
                        v2_row = self._v2_row(
                            candidate, preparation, outcome, [], [], None, 2 if error.call_made else 1,
                            disposition=DISPOSITION_WITHDRAWN, reason=error.reason,
                            diagnosis=(AuthorDiagnosis.model_validate_json(json.dumps(meta["diagnosis"]))
                                       if "diagnosis" in meta else None),
                            intervention=(AuthorIntervention.model_validate_json(json.dumps(meta["intervention"]))
                                          if "intervention" in meta else None))
                    return NegotiationResult(None, [], [], [], outcome, v2_row=v2_row,
                                             structural_evidence=(list(preparation.evidence_records)
                                                                  if preparation is not None else None))
                status = NegotiationStatus.WITHDRAWN
                reason = f"{error.prefix}{error.reason}"
                break
            try:
                decision = EditorDecision.model_validate(raw_decision)
            except ValidationError as error:
                raise AuthoringError(f"malformed editor output: {error}") from error
            self._validate_decision(decision, patch, round_number, provenance)
            if (
                round_number == self.policy.source.max_rounds
                and decision.decision == EditorDecisionType.REVISE_RECOMMENDED
            ):
                escalated_objections = sorted(
                    set(
                        [
                            *decision.objections,
                            EditorObjectionType.MAINTAINER_RISK,
                        ]
                    ),
                    key=lambda item: item.value,
                )
                decision = decision.model_copy(
                    update={
                        "editor_decision_id": stable_id(
                            "editor_decision",
                            {
                                "patch_id": patch.patch_id,
                                "round_number": round_number,
                                "decision": (
                                    EditorDecisionType.ESCALATE_TO_HUMAN.value
                                ),
                                "objections": [
                                    item.value for item in escalated_objections
                                ],
                            },
                        ),
                        "decision": EditorDecisionType.ESCALATE_TO_HUMAN,
                        "objections": escalated_objections,
                        "required_changes": [
                            *decision.required_changes,
                            "Human review is required after the maximum round.",
                        ],
                    }
                )
            decisions.append(decision)
            invocations.append(
                self._invocation(
                    candidate_id=candidate.candidate_id,
                    role="editor",
                    round_number=round_number,
                    payload=editor_payload,
                    output=decision,
                    created_at=created_at,
                )
            )
            terminal = {
                EditorDecisionType.ACCEPT_RECOMMENDED: (
                    NegotiationStatus.ACCEPT_RECOMMENDED,
                    "Editor checks passed; supervisor review remains required.",
                ),
                EditorDecisionType.REJECT_RECOMMENDED: (
                    NegotiationStatus.REJECT_RECOMMENDED,
                    "Editor recommends rejection.",
                ),
                EditorDecisionType.REQUEST_MORE_RESEARCH: (
                    NegotiationStatus.MORE_RESEARCH_REQUIRED,
                    "Editor requests additional repository evidence.",
                ),
                EditorDecisionType.ESCALATE_TO_HUMAN: (
                    NegotiationStatus.ESCALATED,
                    "Negotiation requires human review.",
                ),
            }
            if decision.decision in terminal:
                status, reason = terminal[decision.decision]
                break
            revision_payload = RevisionRolePayload(
                round_number=round_number,
                patch=patch,
                editor_decision=decision,
                evidence=citations,
                source_context=source_context,
                workflow_provenance=provenance,
                **(self._v2_role_fields(preparation, patch) if preparation is not None else {}),
            )
            try:
                validate_role_artifact(
                    "model_adapter",
                    "revision_request",
                    revision_payload,
                    location="revision_payload",
                    validated_at=created_at,
                )
            except RoleLeakageError as error:
                raise AuthoringError(str(error)) from error
            try:
                raw_revision = self.adapter.revise(revision_payload)
            except EditorOutputUnparsable as error:
                status = NegotiationStatus.WITHDRAWN
                reason = f"{error.prefix}{error.reason} (revision)"
                break
            except BudgetDeferred:
                # S050: the revision+editor pair does not fit; the proposal is
                # left unreviewed and therefore unapplied (spec §10).
                status = NegotiationStatus.WITHDRAWN
                reason = f"{BUDGET_DEFERRED_PREFIX}{DISPOSITION_BUDGET_DEFERRED} (revision)"
                break
            try:
                revision = AuthorRevisionResponse.model_validate(raw_revision)
            except ValidationError as error:
                raise AuthoringError(f"malformed revision output: {error}") from error
            self._validate_revision(revision, patch, decision, round_number, provenance)
            revisions.append(revision)
            invocations.append(
                self._invocation(
                    candidate_id=candidate.candidate_id,
                    role="author_revision",
                    round_number=round_number,
                    payload=revision_payload,
                    output=revision,
                    created_at=created_at,
                )
            )
            if revision.response_type == RevisionResponseType.WITHDRAW_PATCH:
                status = NegotiationStatus.WITHDRAWN
                reason = "Author withdrew the patch after editor challenge."
                break
            if revision.new_unified_diff is not None:
                revised_target = None
                revised_metadata = None
                if preparation is not None:
                    # S050: the complete replacement carries its own target
                    # and v2 metadata (the constructor's, never the model's).
                    target_value = revision.metadata.get("revised_edit_target")
                    revised_target = (EditTarget.model_validate_json(json.dumps(target_value))
                                      if isinstance(target_value, dict) else None)
                    revised_metadata = {**patch.metadata,
                                        **({V2_METADATA_KEY: revision.metadata[V2_METADATA_KEY]}
                                           if isinstance(revision.metadata.get(V2_METADATA_KEY), dict) else {})}
                # S050b D3 (review finding 2): the revised action rides with the
                # rebuilt proposal and the rebuild is re-validated; a refused
                # rebuild withdraws this candidate (nothing unreviewed is
                # applied) and the condition continues.
                revised_type = revision.metadata.get("revised_patch_type") if preparation is not None else None
                try:
                    patch, revision_audit = revise_patch_proposal(
                        patch,
                        new_unified_diff=revision.new_unified_diff,
                        revision_response_id=revision.revision_response_id,
                        edit_target=revised_target,
                        metadata=revised_metadata,
                        patch_type=PatchType(revised_type) if isinstance(revised_type, str) else None,
                    )
                except (AuthorProvenanceError, ValueError) as error:
                    status = NegotiationStatus.WITHDRAWN
                    reason = f"Revision rejected: {error}"
                    break
                revision_audits.append(revision_audit)
                self._validate_patch(
                    patch, candidate, research, evidence_ids, provenance
                )
        outcome = NegotiationOutcome(
            negotiation_id=stable_id(
                "negotiation",
                {**base_identity, "status": status.value, "patch_id": patch.patch_id},
            ),
            candidate_id=candidate.candidate_id,
            research_id=research.research_id,
            patch_id=patch.patch_id,
            final_editor_decision_id=(
                decisions[-1].editor_decision_id if decisions else None
            ),
            status=status,
            rounds_completed=len(decisions),
            evidence_ids=evidence_ids,
            reason=reason,
            created_at=created_at,
            workflow_provenance=provenance,
        )
        v2_row = None
        if preparation is not None:
            v2_row = self._v2_row(candidate, preparation, outcome, decisions, revisions, patch,
                                  len(invocations))
        return NegotiationResult(
            patch,
            decisions,
            revisions,
            invocations,
            outcome,
            normalization_audit,
            transformation_manifest,
            revision_audits,
            v2_row=v2_row,
            structural_evidence=(list(preparation.evidence_records) if preparation is not None else None),
        )

    # ---- S050: the v2 role fields and the proposal row ----

    @staticmethod
    def _v2_role_fields(preparation: Preparation, patch: PatchProposal) -> dict[str, Any]:
        meta = v2_metadata_of(patch) or {}
        diagnosis = AuthorDiagnosis.model_validate_json(json.dumps(meta["diagnosis"]))
        intervention = AuthorIntervention.model_validate_json(json.dumps(meta["intervention"]))
        assert preparation.target_context is not None
        return {
            **preparation.payload_fields(),
            "diagnosis": diagnosis,
            "intervention": intervention,
            "before_after": before_after_of(patch.unified_diff, path=patch.path,
                                            line=preparation.target_context.source_line),
        }

    def _v2_row(
        self,
        candidate: ImprovementCandidate,
        preparation: Preparation | None,
        outcome: NegotiationOutcome,
        decisions: list[EditorDecision],
        revisions: list[AuthorRevisionResponse],
        patch: PatchProposal | None,
        model_calls: int,
        *,
        disposition: str | None = None,
        reason: str | None = None,
        diagnosis: AuthorDiagnosis | None = None,
        intervention: AuthorIntervention | None = None,
    ) -> RefinementProposalV2:
        assert preparation is not None
        meta = v2_metadata_of(patch) if patch is not None else None
        if meta is not None:
            diagnosis = AuthorDiagnosis.model_validate_json(json.dumps(meta["diagnosis"]))
            intervention = AuthorIntervention.model_validate_json(json.dumps(meta["intervention"]))
        if disposition is None:
            if preparation.terminal:
                disposition, reason = preparation.disposition, preparation.reason
            elif outcome.status is NegotiationStatus.ACCEPT_RECOMMENDED:
                disposition = DISPOSITION_ACCEPTED
            elif outcome.status is NegotiationStatus.ESCALATED:
                disposition, reason = DISPOSITION_SEMANTIC_REJECTED, REASON_REVISION_EXHAUSTED
            elif outcome.status is NegotiationStatus.REJECT_RECOMMENDED:
                disposition = DISPOSITION_SEMANTIC_REJECTED
                reason = ",".join(item.value for item in decisions[-1].objections) if decisions else None
            elif outcome.status is NegotiationStatus.WITHDRAWN:
                disposition = DISPOSITION_WITHDRAWN
                reason = (str(revisions[-1].metadata.get("revision_rejected")) if revisions
                          and revisions[-1].metadata.get("revision_rejected") else outcome.reason)
            else:
                disposition, reason = DISPOSITION_SEMANTIC_REJECTED, outcome.reason
        rounds = [
            RoundDecision(round_number=item.round_number, role="editor", decision=item.decision.value,
                          objections=[o.value for o in item.objections], record_id=item.editor_decision_id)
            for item in decisions
        ] + [
            RoundDecision(round_number=item.round_number, role="author_revision",
                          decision=item.response_type.value, record_id=item.revision_response_id)
            for item in revisions
        ]
        rounds.sort(key=lambda item: (item.round_number, item.role != "editor"))
        return RefinementProposalV2(
            candidate_id=candidate.candidate_id,
            corpus_id=candidate.corpus_id,
            path=candidate.path,
            finding_ids=list(candidate.finding_ids),
            policy_id=self.policy.identity.policy_id,
            disposition=disposition,
            reason=reason,
            occurrence_classes=dict(preparation.occurrence_classes),
            primary_object=preparation.primary,
            deferred_same_page=list(preparation.deferred),
            deferred_same_page_count=len(preparation.deferred),
            skipped_unsupported_same_page=dict(preparation.skipped_unsupported),
            skipped_site_routes=preparation.skipped_site_routes,
            routed_evidence=[*preparation.diagnostic_evidence, *preparation.editorial_policy],
            product_evidence=list(preparation.product_evidence),
            diagnosis=diagnosis,
            intervention=intervention,
            round_decisions=rounds,
            model_calls=model_calls,
            patch_id=patch.patch_id if patch is not None else None,
            revision_response_id=revisions[-1].revision_response_id if revisions else None,
            negotiation_id=outcome.negotiation_id,
        )

    def _validate_patch(
        self,
        patch: PatchProposal,
        candidate: ImprovementCandidate,
        research: ResearchFinding,
        evidence_ids: list[str],
        provenance: WorkflowProvenance,
    ) -> None:
        if (
            patch.candidate_id != candidate.candidate_id
            or patch.corpus_id != candidate.corpus_id
            or patch.path != candidate.path
        ):
            raise AuthorOutputRejected("author output does not match candidate identity")
        if patch.workflow_provenance != provenance:
            raise AuthorOutputRejected("author output loses workflow provenance")
        if not set(patch.evidence_ids).issubset(evidence_ids):
            raise AuthorOutputRejected("author output cites evidence outside research packet")
        if _modified_line_count(patch.unified_diff) > self.policy.source.max_modified_lines:
            raise AuthorOutputRejected("author output exceeds maximum modified lines")
        if patch.patch_type not in ACTION_SPACES[self.policy.source.action_space]:
            raise AuthorOutputRejected(
                f"edit target rejected: {REASON_PATCH_TYPE_NOT_ADMITTED}"
            )
        if (patch.patch_type in (PatchType.ADD_LINK_V1, PatchType.LINK_MENTION_V1, PatchType.REPLACE_LINK_V1)
                and patch.edit_target is not None):
            # The constructor checked the link's shape; existence in the
            # candidate corpus is resolved here, against the indexed source.
            try:
                _safe_source(self.repo_path, patch.edit_target.link_target or "")
            except AuthoringError as error:
                raise AuthorOutputRejected(
                    f"edit target rejected: {REASON_LINK_TARGET_NOT_IN_CORPUS}"
                ) from error
        try:
            validate_role_artifact(
                "model_adapter", "patch_proposal", patch, location="author_output"
            )
        except RoleLeakageError as error:
            raise AuthorOutputRejected(str(error)) from error

    @staticmethod
    def _validate_decision(
        decision: EditorDecision,
        patch: PatchProposal,
        round_number: int,
        provenance: WorkflowProvenance,
    ) -> None:
        if decision.patch_id != patch.patch_id or decision.round_number != round_number:
            raise AuthoringError("editor output does not match patch round")
        if decision.workflow_provenance != provenance:
            raise AuthoringError("editor output loses workflow provenance")
        try:
            validate_role_artifact(
                "model_adapter",
                "editor_decision",
                decision,
                location="editor_output",
            )
        except RoleLeakageError as error:
            raise AuthoringError(str(error)) from error

    @staticmethod
    def _validate_revision(
        revision: AuthorRevisionResponse,
        patch: PatchProposal,
        decision: EditorDecision,
        round_number: int,
        provenance: WorkflowProvenance,
    ) -> None:
        if (
            revision.patch_id != patch.patch_id
            or revision.editor_decision_id != decision.editor_decision_id
            or revision.round_number != round_number
        ):
            raise AuthoringError("revision output does not match editor round")
        if revision.workflow_provenance != provenance:
            raise AuthoringError("revision output loses workflow provenance")
        if (
            revision.response_type == RevisionResponseType.REVISE_PATCH
            and not revision.new_unified_diff
        ):
            raise AuthoringError("revise_patch response requires a new unified diff")
        try:
            validate_role_artifact(
                "model_adapter",
                "revision_response",
                revision,
                location="revision_output",
            )
        except RoleLeakageError as error:
            raise AuthoringError(str(error)) from error
from docspectra_capstone.git_subprocess import verification_git_executable
