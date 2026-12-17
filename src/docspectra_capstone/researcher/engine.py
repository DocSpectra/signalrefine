"""Deterministic, repository-grounded evidence research."""

from __future__ import annotations

import fnmatch
import hashlib
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

import yaml

from docspectra_capstone.artifacts import sha256_file, sha256_json, stable_id
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.authorability import (
    AuthorabilityError,
    validate_candidate_authorability,
)
from docspectra_capstone.contracts import (
    EvidenceRecord,
    ImprovementCandidate,
    ResearchFinding,
    ResearchMode,
    ResearchOutcome,
    ResearcherPolicyIdentity,
    ResearcherPolicySource,
    WorkflowProvenance,
)
from docspectra_capstone.contracts.core import (
    EvidenceRelation,
    EvidenceSourceType,
)
from docspectra_capstone.ingestion.source import (
    IngestionError,
    ResolvedSource,
    assert_source_unchanged,
    resolve_source,
)
from docspectra_capstone.leakage import RoleLeakageError, validate_role_artifact

RESEARCHER_POLICY_SCHEMA_VERSION = "docspectra.researcher_policy.v1"
RESEARCH_FINDING_SCHEMA_VERSION = "docspectra.research_finding.v1"
RESEARCHER_ENGINE_VERSION = "deterministic-repository-researcher-v1"
_STOP_WORDS = {
    "about",
    "after",
    "before",
    "candidate",
    "clarify",
    "current",
    "documentation",
    "evidence",
    "grounded",
    "improvement",
    "investigate",
    "page",
    "related",
    "repository",
    "scoped",
    "structure",
    "through",
    "workflow",
}
_CODE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".java",
    ".js",
    ".kt",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".sh",
    ".swift",
    ".ts",
    ".tsx",
}
_CONFIG_SUFFIXES = {
    ".cfg",
    ".conf",
    ".ini",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
}
_DOC_SUFFIXES = {".md", ".markdown", ".rst", ".txt"}
_ASSIGNMENT = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.-]*)\s*[:=]\s*([^\s#,\"']+)"
)
_FORBIDDEN_EVALUATION_TOKENS = {
    "audit_label",
    "gold_answer",
    "held_out",
    "retrieval_outcome",
    "retrieved_context",
    "support_mapping",
    "support_membership",
}


class ResearcherError(ValueError):
    """Raised when the repository research boundary cannot be honored."""


@dataclass(frozen=True)
class LoadedResearcherPolicy:
    source: ResearcherPolicySource
    identity: ResearcherPolicyIdentity


def _git(repo: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise ResearcherError("Git executable is not available") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ResearcherError(detail or f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def load_researcher_policy(path: str | Path) -> LoadedResearcherPolicy:
    """Strictly load and content-address one repository research policy."""

    policy_path = Path(path).resolve()
    if not policy_path.is_file():
        raise ResearcherError(f"researcher policy is missing: {policy_path}")
    try:
        raw = load_portable_yaml(policy_path)
    except (ValueError, yaml.YAMLError) as error:
        raise ResearcherError(f"invalid researcher policy YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ResearcherError("researcher policy must be a YAML mapping")
    adapted = dict(raw)
    source_types = raw.get("allowed_source_types")
    if isinstance(source_types, list):
        try:
            adapted["allowed_source_types"] = [
                EvidenceSourceType(value) for value in source_types
            ]
        except ValueError as error:
            raise ResearcherError(f"invalid evidence source type: {error}") from error
    try:
        source = ResearcherPolicySource.model_validate(adapted)
    except (TypeError, ValueError) as error:
        raise ResearcherError(f"invalid researcher policy: {error}") from error
    if source.schema_version != RESEARCHER_POLICY_SCHEMA_VERSION:
        raise ResearcherError(
            f"unsupported researcher policy schema: {source.schema_version}"
        )
    content_hash = sha256_json(source)
    identity = ResearcherPolicyIdentity(
        schema_version=RESEARCHER_POLICY_SCHEMA_VERSION,
        policy_id=stable_id(
            "researcher_policy",
            {
                "policy_name": source.policy_name,
                "policy_version": source.policy_version,
                "adapter": source.adapter,
                "content_hash": content_hash,
            },
        ),
        policy_name=source.policy_name,
        policy_version=source.policy_version,
        adapter=source.adapter,
        content_hash=content_hash,
    )
    return LoadedResearcherPolicy(source=source, identity=identity)


def _matches(path: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        normalized = pattern.replace("\\", "/")
        if fnmatch.fnmatchcase(path, normalized):
            return True
        if normalized.startswith("**/") and fnmatch.fnmatchcase(
            path, normalized[3:]
        ):
            return True
    return False


def _source_type(path: str) -> EvidenceSourceType | None:
    pure = PurePosixPath(path)
    name = pure.name.casefold()
    parts = {part.casefold() for part in pure.parts}
    suffix = pure.suffix.casefold()
    if (
        "test" in parts
        or "tests" in parts
        or name.startswith("test_")
        or name.endswith("_test.py")
    ):
        return EvidenceSourceType.TEST
    if name.startswith("changelog") or name.startswith("release-notes"):
        return EvidenceSourceType.CHANGELOG
    if suffix in _DOC_SUFFIXES or name.startswith("readme"):
        return EvidenceSourceType.DOC
    if suffix in _CONFIG_SUFFIXES:
        return EvidenceSourceType.CONFIG
    if suffix in _CODE_SUFFIXES:
        return EvidenceSourceType.CODE
    return None


def _safe_candidate_path(repo_root: Path, value: str) -> tuple[str, Path]:
    normalized = value.replace("\\", "/")
    if not normalized:
        return "", repo_root
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts:
        raise ResearcherError(f"candidate path escapes repository: {value}")
    resolved = (repo_root / Path(*pure.parts)).resolve()
    try:
        relative = resolved.relative_to(repo_root)
    except ValueError as error:
        raise ResearcherError(f"candidate path escapes repository: {value}") from error
    return relative.as_posix(), resolved


def _tracked_files(
    source: ResolvedSource,
    policy: ResearcherPolicySource,
) -> list[tuple[str, Path, EvidenceSourceType]]:
    raw = _git(source.repo_root, "ls-files", "-z")
    paths = sorted(item for item in raw.split("\0") if item)
    allowed = set(policy.allowed_source_types)
    records: list[tuple[str, Path, EvidenceSourceType]] = []
    for path in paths:
        if not _matches(path, policy.include_globs):
            continue
        if _matches(path, policy.exclude_globs):
            continue
        kind = _source_type(path)
        if kind is None or kind not in allowed:
            continue
        resolved = (source.repo_root / Path(*PurePosixPath(path).parts)).resolve()
        try:
            resolved.relative_to(source.repo_root)
        except ValueError as error:
            raise ResearcherError(f"tracked path escapes repository: {path}") from error
        if not resolved.is_file() or resolved.stat().st_size > policy.max_file_bytes:
            continue
        records.append((path, resolved, kind))
    return records


def _terms(candidate: ImprovementCandidate) -> list[str]:
    values = [
        candidate.issue_type,
        candidate.objective,
        *candidate.required_evidence,
        PurePosixPath(candidate.path.replace("\\", "/")).stem,
    ]
    words = {
        word.casefold()
        for value in values
        for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", value)
    }
    return sorted(
        word
        for word in words
        if len(word) >= 4 and word not in _STOP_WORDS
    )


def _conflicting_assignments(excerpts: list[str]) -> bool:
    values: dict[str, set[str]] = {}
    for excerpt in excerpts:
        for key, value in _ASSIGNMENT.findall(excerpt):
            values.setdefault(key.casefold(), set()).add(value.casefold())
    return any(len(items) > 1 for items in values.values())


def _reject_evaluation_canary(value: str, *, location: str) -> None:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.casefold())
    if any(token in normalized for token in _FORBIDDEN_EVALUATION_TOKENS):
        raise ResearcherError(
            f"forbidden evaluation-bearing evidence at {location}"
        )


class DeterministicRepositoryResearcher:
    """Bounded no-network researcher over one clean, commit-pinned worktree."""

    def __init__(
        self,
        *,
        repo_path: str | Path,
        policy: LoadedResearcherPolicy,
    ) -> None:
        try:
            self.source = resolve_source(
                repo_path=repo_path,
                docs_root=".",
                require_clean_worktree=True,
            )
        except IngestionError as error:
            raise ResearcherError(str(error)) from error
        self.policy = policy
        self.files = _tracked_files(self.source, policy.source)

    def research(
        self,
        candidate: ImprovementCandidate,
        *,
        provenance: WorkflowProvenance,
        created_at: datetime,
    ) -> ResearchFinding:
        try:
            authorability = validate_candidate_authorability(
                self.source.repo_root,
                candidate,
            )
        except AuthorabilityError as error:
            raise ResearcherError(str(error)) from error
        try:
            validate_role_artifact(
                "researcher",
                "improvement_candidate",
                candidate,
                location="researcher.candidate",
                validated_at=created_at,
            )
        except RoleLeakageError as error:
            raise ResearcherError(str(error)) from error
        candidate_path, candidate_file = _safe_candidate_path(
            self.source.repo_root,
            candidate.path,
        )
        allowed_paths = {path for path, _, _ in self.files}
        if (
            candidate_path
            and candidate_file.exists()
            and candidate_path not in allowed_paths
        ):
            raise ResearcherError(
                f"candidate path is not allowed by researcher policy: {candidate.path}"
            )
        terms = _terms(candidate)
        ordered_files = sorted(
            self.files,
            key=lambda item: (item[0] != candidate_path, item[0]),
        )[: self.policy.source.max_files_searched]
        research_id = stable_id(
            "research",
            {
                "candidate_id": candidate.candidate_id,
                "lane_protocol_id": provenance.lane_protocol_id,
                "researcher_policy_id": self.policy.identity.policy_id,
                "repository_commit": self.source.head_commit,
            },
        )
        capacity = min(
            self.policy.source.max_evidence_records,
            self.policy.source.context_unit_budget_per_candidate
            // self.policy.source.context_units_per_evidence,
        )
        matches: list[tuple[int, str, Path, EvidenceSourceType, int, str]] = []
        searched: list[str] = []
        for path, resolved, kind in ordered_files:
            searched.append(path)
            try:
                lines = resolved.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for line_number, line in enumerate(lines, start=1):
                folded = line.casefold()
                score = sum(term in folded for term in terms)
                if score:
                    matches.append(
                        (
                            -score,
                            path,
                            resolved,
                            kind,
                            line_number,
                            line,
                        )
                    )
        matches.sort(key=lambda item: (item[0], item[1], item[4], item[5]))
        selected = matches[:capacity]
        for _, path, _, _, line_number, line in selected:
            _reject_evaluation_canary(path, location=path)
            _reject_evaluation_canary(
                line,
                location=f"{path}:{line_number}",
            )
        excerpts = [
            line[: self.policy.source.max_excerpt_chars]
            for _, _, _, _, _, line in selected
        ]
        conflicting = _conflicting_assignments(excerpts)
        suspects_absence = bool(
            re.search(
                r"\b(absent|lacks?|missing|without)\b",
                candidate.objective,
                flags=re.IGNORECASE,
            )
        )
        target_match = any(path == candidate_path for _, path, *_ in selected)
        if not selected:
            outcome = ResearchOutcome.INSUFFICIENT_EVIDENCE
            claim = ""
            relation = EvidenceRelation.CONTEXT
            confidence = 0.0
            limitations = [
                "No allowlisted repository line matched the bounded research terms."
            ]
        elif conflicting:
            outcome = ResearchOutcome.CONFLICTING_EVIDENCE
            claim = (
                "Allowlisted repository sources contain conflicting declarations "
                f"for candidate {candidate.candidate_id}."
            )
            relation = EvidenceRelation.CONTEXT
            confidence = 0.5
            limitations = [
                "Conflicting repository declarations require human or editor review."
            ]
        elif suspects_absence and target_match:
            outcome = ResearchOutcome.UNSUPPORTED
            claim = (
                "Repository evidence refutes the candidate's suspected absence "
                f"for {candidate.path}."
            )
            relation = EvidenceRelation.REFUTES
            confidence = 0.9
            limitations = []
        else:
            outcome = ResearchOutcome.SUPPORTED
            claim = (
                "Allowlisted repository evidence supports further work on "
                f"candidate {candidate.candidate_id}."
            )
            relation = EvidenceRelation.SUPPORTS
            confidence = 0.85
            limitations = []
        evidence_records: list[EvidenceRecord] = []
        if outcome != ResearchOutcome.INSUFFICIENT_EVIDENCE:
            for _, path, resolved, kind, line_number, line in selected:
                excerpt = line[: self.policy.source.max_excerpt_chars]
                excerpt_hash = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
                evidence_id = stable_id(
                    "evidence",
                    {
                        "research_id": research_id,
                        "source_path": path,
                        "repository_commit": self.source.head_commit,
                        "source_content_hash": sha256_file(resolved),
                        "line_number": line_number,
                        "excerpt_hash": excerpt_hash,
                    },
                )
                evidence_records.append(
                    EvidenceRecord(
                        evidence_id=evidence_id,
                        source_type=kind,
                        source_path=path,
                        repository_commit=self.source.head_commit,
                        source_content_hash=sha256_file(resolved),
                        start_line=line_number,
                        end_line=line_number,
                        excerpt=excerpt,
                        excerpt_hash=excerpt_hash,
                        claim_supported=claim,
                        relation=relation,
                        confidence=confidence,
                        research_id=research_id,
                        candidate_id=candidate.candidate_id,
                    )
                )
        evidence_records.sort(key=lambda item: item.evidence_id)
        consumed = (
            len(evidence_records)
            * self.policy.source.context_units_per_evidence
        )
        assert_source_unchanged(self.source)
        finding = ResearchFinding(
            research_id=research_id,
            candidate_id=candidate.candidate_id,
            corpus_id=candidate.corpus_id,
            schema_version=RESEARCH_FINDING_SCHEMA_VERSION,
            research_mode=ResearchMode.CONFIRMATORY,
            outcome=outcome,
            claims=[claim] if claim else [],
            evidence_records=evidence_records,
            evidence_ids=sorted(item.evidence_id for item in evidence_records),
            confidence=confidence,
            limitations=limitations,
            sources_searched=searched,
            artifacts_read=sorted({item.source_path for item in evidence_records}),
            repository_commit=self.source.head_commit,
            researcher_policy_id=self.policy.identity.policy_id,
            researcher_policy_content_hash=self.policy.identity.content_hash,
            context_units_consumed=consumed,
            context_unit_budget=(
                self.policy.source.context_unit_budget_per_candidate
            ),
            created_by=RESEARCHER_ENGINE_VERSION,
            created_at=created_at,
            workflow_provenance=provenance,
            metadata={
                "researcher_engine_version": RESEARCHER_ENGINE_VERSION,
                "search_terms": terms,
                "authorability": authorability.model_dump(mode="json"),
            },
        )
        try:
            validate_role_artifact(
                "researcher",
                "research_finding",
                finding,
                location="researcher.finding",
                validated_at=created_at,
            )
            validate_role_artifact(
                "researcher",
                "evidence_record",
                finding.evidence_records,
                location="researcher.evidence",
                validated_at=created_at,
            )
        except RoleLeakageError as error:
            raise ResearcherError(str(error)) from error
        return finding


def validate_evidence_record(
    record: EvidenceRecord,
    *,
    repo_path: str | Path,
) -> None:
    """Reject evidence whose commit, file content, or cited line is stale."""

    root = Path(_git(Path(repo_path).resolve(), "rev-parse", "--show-toplevel"))
    root = root.resolve()
    if record.repository_commit is None or record.source_content_hash is None:
        raise ResearcherError("evidence record lacks repository provenance")
    if _git(root, "rev-parse", "HEAD") != record.repository_commit:
        raise ResearcherError("evidence repository commit is stale")
    relative, resolved = _safe_candidate_path(root, record.source_path)
    if relative != record.source_path or not resolved.is_file():
        raise ResearcherError("evidence source path is invalid")
    if sha256_file(resolved) != record.source_content_hash:
        raise ResearcherError("evidence source content is stale")
    if record.start_line is None or record.end_line is None or record.excerpt is None:
        raise ResearcherError("evidence record lacks a complete line citation")
    lines = resolved.read_text(encoding="utf-8").splitlines()
    if record.end_line > len(lines):
        raise ResearcherError("evidence line citation is stale")
    excerpt = "\n".join(lines[record.start_line - 1 : record.end_line])
    excerpt = excerpt[: len(record.excerpt)]
    if excerpt != record.excerpt:
        raise ResearcherError("evidence excerpt is stale")
from docspectra_capstone.git_subprocess import verification_git_executable
