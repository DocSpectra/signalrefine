"""Engineering-only deterministic replay of retained S019c author proposals."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess

from docspectra_capstone.artifacts import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    write_json,
)
from docspectra_capstone.authoring.engine import (
    _build_append_diff,
    _read_indexed_source,
)
from docspectra_capstone.contracts import (
    ExecutionManifest,
    InferenceResponse,
    PatchProposal,
    PreS019dProposalReplay,
    PreS019dReplaySummary,
    RequestExecutionJournal,
)
from docspectra_capstone.patch_normalization import (
    PATCH_WHITESPACE_NORMALIZATION_POLICY,
    build_patch_whitespace_audit,
    normalize_model_authored_addition,
)


class PreS019dReplayError(RuntimeError):
    """Raised when retained raw evidence cannot be replayed fail closed."""


def _hashed(model_type: type, values: dict[str, object], field: str):
    provisional = model_type.model_construct(
        **values,
        **{field: "0" * 64},
        metadata={},
    )
    digest = sha256_json(
        provisional.model_dump(
            mode="json",
            exclude={field, "metadata"},
        )
    )
    return model_type(**values, **{field: digest})


def _parse_addition(response: InferenceResponse) -> str:
    expected = sha256_json({"output_text": response.output_text})
    if response.output_hash != expected:
        raise PreS019dReplayError("retained raw model response hash does not match")
    try:
        payload = json.loads(response.output_text)
    except json.JSONDecodeError as error:
        raise PreS019dReplayError(
            "retained raw model response is not valid JSON"
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("addition"), str):
        raise PreS019dReplayError(
            "retained raw model response lacks a string addition"
        )
    return payload["addition"]


def _check_identity(
    *,
    journal: RequestExecutionJournal,
    response: InferenceResponse,
    manifest: ExecutionManifest,
    candidate_id: str,
) -> tuple[str, str, str, str]:
    observed = manifest.observed_model_identity
    observed_post = manifest.observed_model_identity_post
    if observed is None or observed_post is None:
        raise PreS019dReplayError(
            "retained proposal lacks observed pre/post identity"
        )
    if (
        observed.identity_hash != observed_post.identity_hash
        or observed.model_digest != observed_post.model_digest
        or journal.request_identity.observed_model_identity_hash
        != observed.identity_hash
        or journal.request_identity.candidate_id != candidate_id
        or response.observed_model_identity_hash != observed.identity_hash
        or response.observed_model_digest != observed.model_digest
    ):
        raise PreS019dReplayError(
            "retained proposal identity evidence is missing or mismatched"
        )
    return (
        observed.identity_hash,
        observed.model_digest,
        observed.record_hash,
        observed_post.record_hash,
    )


def replay_retained_s019c_proposals(
    raw_root: str | Path,
    *,
    output_path: str | Path | None = None,
) -> PreS019dReplaySummary:
    """Replay retained responses without model calls or scientific interpretation."""

    root = Path(raw_root).resolve()
    seed_roots = sorted(
        path for path in root.glob("seed-*") if path.is_dir()
    )
    if not seed_roots:
        raise PreS019dReplayError("no retained S019c seed roots were found")

    proposal_replays: list[PreS019dProposalReplay] = []
    totals: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    for seed_root in seed_roots:
        try:
            seed = int(seed_root.name.removeprefix("seed-"))
        except ValueError as error:
            raise PreS019dReplayError("invalid retained seed directory") from error
        source = seed_root / "source"
        lane = seed_root / "conditions" / "lightweight_only" / "lane"
        if not (source / ".git").exists() or not lane.is_dir():
            raise PreS019dReplayError("retained seed lacks source or lane evidence")
        clean = subprocess.run(
            [verification_git_executable(), "-C", str(source), "status", "--porcelain"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if clean.returncode != 0 or clean.stdout:
            raise PreS019dReplayError("retained source repository is not clean")
        patches = {
            item.candidate_id: item
            for item in read_jsonl(lane / "patch_proposals.jsonl", PatchProposal)
        }
        call_roots = sorted(
            path.parent
            for path in (lane / "model_calls").glob(
                "*/response_received.json"
            )
        )
        for call_root in call_roots:
            response_path = call_root / "response_received.json"
            response = read_json(response_path, InferenceResponse)
            journal = read_json(
                call_root / "execution_journal.json",
                RequestExecutionJournal,
            )
            manifest = read_json(
                call_root / "execution_manifest.json",
                ExecutionManifest,
            )
            candidate_id = journal.request_identity.candidate_id
            patch = patches.get(candidate_id)
            if patch is None:
                raise PreS019dReplayError(
                    "retained author response has no matching proposal"
                )
            if response.request_id != journal.request_identity.request_id:
                raise PreS019dReplayError(
                    "retained response and journal request IDs differ"
                )
            (
                identity_hash,
                model_digest,
                pre_record_hash,
                post_record_hash,
            ) = _check_identity(
                journal=journal,
                response=response,
                manifest=manifest,
                candidate_id=candidate_id,
            )
            raw_addition = _parse_addition(response)
            normalized = normalize_model_authored_addition(raw_addition)
            source_context = _read_indexed_source(source, patch.path)
            unified_diff = _build_append_diff(
                source_context=source_context,
                addition=normalized.normalized_text,
                path=patch.path,
            )
            audit = build_patch_whitespace_audit(
                candidate_id=candidate_id,
                patch_id=patch.patch_id,
                path=patch.path,
                raw_model_response_hash=response.output_hash,
                raw_addition=raw_addition,
                normalized_addition=normalized,
                unified_diff=unified_diff,
                observed_model_identity_hash=identity_hash,
                observed_model_identity_pre_record_hash=pre_record_hash,
                observed_model_identity_post_record_hash=post_record_hash,
            )
            checked = subprocess.run(
                [
                    verification_git_executable(),
                    "-C",
                    str(source),
                    "apply",
                    "--check",
                    "--index",
                    "--whitespace=error-all",
                    "-",
                ],
                input=unified_diff.encode("utf-8"),
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            admitted = checked.returncode == 0
            detail = (
                "admitted by matching observed identity and strict Git index check"
                if admitted
                else "rejected by strict Git index applicability/whitespace check"
            )
            values: dict[str, object] = {
                "seed": seed,
                "request_id": response.request_id,
                "candidate_id": candidate_id,
                "patch_id": patch.patch_id,
                "path": patch.path,
                "raw_response_artifact_hash": sha256_file(response_path),
                "raw_model_response_hash": response.output_hash,
                "raw_proposal_hash": audit.raw_proposal_hash,
                "normalized_proposal_hash": audit.normalized_proposal_hash,
                "normalized_diff_hash": audit.normalized_diff_hash,
                "normalization_audit_hash": audit.audit_hash,
                "affected_line_count": audit.affected_line_count,
                "removed_space_count": audit.removed_space_count,
                "removed_tab_count": audit.removed_tab_count,
                "markdown_hard_break_line_count": (
                    audit.markdown_hard_break_line_count
                ),
                "observed_model_identity_hash": identity_hash,
                "observed_model_digest": model_digest,
                "observed_pre_record_hash": pre_record_hash,
                "observed_post_record_hash": post_record_hash,
                "identity_admitted": True,
                "git_apply_check_admitted": admitted,
                "admission_detail": detail,
            }
            proposal_replays.append(
                _hashed(PreS019dProposalReplay, values, "replay_hash")
            )
            totals["affected_lines"] += audit.affected_line_count
            totals["removed_spaces"] += audit.removed_space_count
            totals["removed_tabs"] += audit.removed_tab_count
            totals["markdown_hard_break_lines"] += (
                audit.markdown_hard_break_line_count
            )
            outcomes["identity_admitted"] += 1
            outcomes[
                "git_apply_admitted" if admitted else "git_apply_rejected"
            ] += 1

    proposal_replays.sort(
        key=lambda item: (item.seed, item.candidate_id, item.request_id)
    )
    values = {
        "policy_id": PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_id,
        "policy_version": PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_version,
        "policy_hash": PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_hash,
        "source_label": "retained_s019c_raw_author_proposals",
        "seed_count": len({item.seed for item in proposal_replays}),
        "proposal_count": len(proposal_replays),
        "normalization_counts": dict(sorted(totals.items())),
        "admission_outcomes": dict(sorted(outcomes.items())),
        "no_model_calls": True,
        "scientific_effects_constructed": False,
        "proposals": proposal_replays,
    }
    summary = _hashed(PreS019dReplaySummary, values, "summary_hash")
    if output_path is not None:
        write_json(output_path, summary)
    return summary
from docspectra_capstone.git_subprocess import verification_git_executable
