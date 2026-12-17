"""Typed, hash-preserving ingress for the registered Retrieval Arena operator.

This module owns only the cross-repository artifact boundary.  It neither owns
container lifecycle nor invents a result: the Capstone verification launcher
selects the platform adapter and performs launch, terminalization, and cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from collections.abc import Sequence
from typing import Any

from docspectra_capstone.artifacts import sha256_file, sha256_json, write_json
from docspectra_capstone.contracts.retrieval import (
    DualProfileEvaluationBinding,
    DualProfileRunnerOutput,
    RetrievalArenaV2Binding,
)
from docspectra_capstone.retrieval.dual_profile import (
    DualProfileAdapterError,
    DualProfileInputBundle,
    normalize_dual_profile_output,
    validate_dual_profile_binding,
)
from docspectra_capstone.retrieval.ranked_v2 import RA_V2_COMMIT, RA_V2_TREE, RA_ENDPOINTS, RegisteredRAEndpoint, registered_ra_endpoint, validate_ranked_v2_binding


RA_DOCKER_IMAGE = "sha256:93fd715d9a688aea48880dd645d134f364a5f25e7dc5fc543a2911fb37a90816"
RA_DOCKER_IMAGE_DIGEST = "sha256:93fd715d9a688aea48880dd645d134f364a5f25e7dc5fc543a2911fb37a90816"
RA_DEPENDENCY_LOCK_SHA256 = "e68cad00f78ff58d0abfa644338ca46b056b5b74c88efbb98b56f75cdea89bca"
RA_OPERATOR_REQUEST_SCHEMA = "retrieval_arena.profile_evaluation_request.v1"
RA_OPERATOR_RECEIPT_SCHEMA = "retrieval_arena.profile_evaluation_operator_receipt.v1"
RA_OPERATOR_COMMAND = "evaluate-profile"
RA_OUTPUT_MARKER = ".retrieval-arena-output-owner"
RA_OUTPUT_MARKER_CONTENT = "retrieval_arena.output_root.v1\n"
RA_CANDIDATE_REQUEST_SCHEMA = "retrieval_arena.candidate_retrieval_request.v1"
RA_CANDIDATE_CONFIG_SCHEMA = "retrieval_arena.candidate_retrieval_config.v1"
RA_CANDIDATE_COMMAND = "candidate-retrieve"
# S044: every candidate request declares the lowercased-path id rule of the
# S019 import (the support ids' rule); RA reproduces it as this policy id.
RA_IMPORT_POLICY = "cikm_flat_path_sha1_lower_v1"
# S047: the corpus exclusion policy every direct-lane request declares. The
# rule of record is configs/pinned_cikm_exporter.yaml (faq_patterns,
# exclude_faq_from_corpus); RA applies it at prepare under this id and the
# receipt names the pages it removed. The export stays whole-tree.
RA_EXCLUDE_POLICY = "cikm_faq_pattern_v1"
# S023: ``cikm_faq_pattern_v2`` -- the corpus's own FAQ pattern list declared on
# the request (``corpus.faq_patterns``) plus the CIKM exporter's
# underscore-directory skip; the patterns are required under v2 and refused
# under v1 (RA validates the same closed pair).
RA_EXCLUDE_POLICY_V2 = "cikm_faq_pattern_v2"
RA_EXCLUDE_POLICIES = (RA_EXCLUDE_POLICY, RA_EXCLUDE_POLICY_V2)
RA_LEXICAL_PROVIDER_IMAGE = "retrieval-arena/rag-lexical-topk@sha256:af35a19b05c699e72f88ec96bf2b05270355e4043435e9304b1ff7ee1f8eeac3"
RA_CANDIDATE_ANSWER_POLICIES = ("head_of_document_v1", "best_passage_v1", "agent_answer_v1")
# S025: the providers RA's candidate-retrieve admits, with the config keys each
# one carries beyond name/image/answer_policy (mirrors RA's ProviderProfile
# table; the graph provider's top_k is the sum of seed_top_k and neighbor_budget).
RA_CANDIDATE_PROVIDERS = {
    "rag_lexical_topk": {"image_repository": "retrieval-arena/rag-lexical-topk", "extra_keys": (), "network": "none"},
    "rag_graph_ranked_expand": {"image_repository": "retrieval-arena/rag-graph-ranked-expand",
                                "extra_keys": ("graph_expansion_hops", "seed_top_k", "neighbor_budget"),
                                "network": "none"},
    # S026: the navigator; its model policy is a closed block RA validates, and
    # its container is the one that reaches the host model alias.
    "rag_llm_guided_search": {"image_repository": "retrieval-arena/rag-llm-guided-search",
                              "extra_keys": ("model_policy", "page_visit_budget", "model_call_budget", "page_char_limit"),
                              "network": "host_model_alias"},
    # S046: the repo-search agent reader in its two variants (one image); the
    # variant is fixed by the name and its follow_links value, checked here
    # and again by RA at admission. S046b: the landing policy is declared per
    # request (closed enum, RA_LANDING_POLICIES).
    "rag_repo_search_agent": {"image_repository": "retrieval-arena/rag-repo-search-agent",
                              "extra_keys": ("model_policy", "search_budget", "search_hit_files", "search_hit_lines_per_file",
                                             "page_visit_budget", "model_call_budget", "page_char_limit", "follow_links",
                                             "landing_policy"),
                              "network": "host_model_alias"},
    "rag_repo_search_agent_nolinks": {"image_repository": "retrieval-arena/rag-repo-search-agent",
                                      "extra_keys": ("model_policy", "search_budget", "search_hit_files", "search_hit_lines_per_file",
                                                     "page_visit_budget", "model_call_budget", "page_char_limit", "follow_links",
                                                     "landing_policy"),
                                      "network": "host_model_alias"},
}
# S046b: the reader's landing policies RA admits -- the literal whole-question
# grep of E-EXP1e and the tokenised content-word landing.
RA_LANDING_POLICIES = ("search_question_text", "tokenised_content_words_v1")
RA_NAVIGATOR_PROVIDER = "rag_llm_guided_search"
# S046: the providers whose answer is the agent's own text (agent_answer_v1) and
# whose container reaches the host model alias; the follow_links value each
# repo-search name fixes.
RA_AGENT_PROVIDERS = ("rag_llm_guided_search", "rag_repo_search_agent", "rag_repo_search_agent_nolinks")
RA_REPO_SEARCH_FOLLOW_LINKS = {"rag_repo_search_agent": True, "rag_repo_search_agent_nolinks": False}
RA_MODEL_POLICY_KEYS = frozenset({"backend", "model", "digest", "temperature", "top_p", "seed", "context_window_tokens",
                                  "max_output_tokens", "timeout_seconds", "max_attempts", "endpoint", "thinking"})
RA_PROVIDER_IMAGE_PATTERN = re.compile(r"^retrieval-arena/[a-z0-9-]+@sha256:[0-9a-f]{64}$")
RA_PROVIDER_SPEC_KEYS = frozenset({"name", "image", "answer_policy", "max_context_chars_per_doc"})


def candidate_provider_config(spec: dict[str, Any] | None, *, top_k: int,
                              answer_policy: str | None = None, provider_image: str | None = None) -> dict[str, Any]:
    """Return the closed ``provider`` block of one RA candidate-retrieval config.

    ``spec`` is an experiment-config provider entry (``name``, ``image``,
    optional ``answer_policy``/``max_context_chars_per_doc`` and the
    provider-specific keys); ``None`` keeps the S020/S024 flat form built
    from ``provider_image``/``answer_policy``. The image must be pinned by
    digest under the provider's own repository name.
    """
    if spec is None:
        spec = {"name": "rag_lexical_topk",
                "image": RA_LEXICAL_PROVIDER_IMAGE if provider_image is None else provider_image,
                **({"answer_policy": answer_policy} if answer_policy is not None else {})}
    if type(spec) is not dict or type(spec.get("name")) is not str or spec["name"] not in RA_CANDIDATE_PROVIDERS:
        raise RetrievalArenaDockerError("ra-candidate-provider-undeclared")
    profile = RA_CANDIDATE_PROVIDERS[spec["name"]]
    if set(spec) - (RA_PROVIDER_SPEC_KEYS | set(profile["extra_keys"])) or any(key not in spec for key in profile["extra_keys"]):
        raise RetrievalArenaDockerError("ra-candidate-provider-fields")
    image = spec.get("image")
    if (type(image) is not str or RA_PROVIDER_IMAGE_PATTERN.fullmatch(image) is None
            or not image.startswith(profile["image_repository"] + "@sha256:")):
        raise RetrievalArenaDockerError("ra-candidate-provider-image-invalid")
    policy = spec.get("answer_policy")
    if policy is not None and policy not in RA_CANDIDATE_ANSWER_POLICIES:
        raise RetrievalArenaDockerError("ra-candidate-answer-policy-invalid")
    max_chars = spec.get("max_context_chars_per_doc", 1500)
    extras = {key: spec[key] for key in profile["extra_keys"]}
    model_policy = extras.get("model_policy")
    if (type(max_chars) is not int or max_chars < 0
            or any(type(value) is not int for key, value in extras.items()
                   if key not in ("model_policy", "follow_links", "landing_policy"))
            or ("landing_policy" in extras and extras["landing_policy"] not in RA_LANDING_POLICIES)
            or ("seed_top_k" in extras and extras["seed_top_k"] + extras["neighbor_budget"] != top_k)
            or extras.get("graph_expansion_hops", 1) != 1
            or (spec["name"] in RA_AGENT_PROVIDERS) != (policy == "agent_answer_v1")
            or ("follow_links" in extras and extras["follow_links"] is not RA_REPO_SEARCH_FOLLOW_LINKS.get(spec["name"]))
            or ("model_policy" in extras and (type(model_policy) is not dict or set(model_policy) != RA_MODEL_POLICY_KEYS
                                              or model_policy["max_attempts"] != 1
                                              or model_policy["endpoint"] != "http://host.docker.internal:11434"))):
        raise RetrievalArenaDockerError("ra-candidate-provider-policy")
    return {"name": spec["name"], "image": image, "platform": "linux/amd64", "network": profile["network"],
            "top_k": top_k, "max_context_chars_per_doc": max_chars,
            **({"answer_policy": policy} if policy is not None else {}), **extras}


class RetrievalArenaDockerError(ValueError):
    """Stable failure class for the registered RA Docker artifact boundary."""


@dataclass(frozen=True)
class RegisteredRAEvaluationRequest:
    """One closed-world request for a launcher-owned RA operator invocation."""

    input_root: Path
    output_root: Path
    operator_request_path: Path
    input_inventory: tuple[dict[str, str], ...]
    argv: tuple[str, ...]
    image_reference: str
    dependency_lock_sha256: str
    image_receipt_sha256: str
    operator_script_sha256: str
    image_receipt_path: Path
    operator_script_path: Path


@dataclass(frozen=True)
class RegisteredRAEvaluationOutput:
    """Normalized RA output plus the independently admitted operator receipt."""

    normalized: DualProfileRunnerOutput
    operator_receipt_sha256: str
    operator_receipt_path: Path
    output_inventory: tuple[dict[str, str], ...]
    image_digest: str
    dependency_lock_sha256: str
    image_receipt_sha256: str


@dataclass(frozen=True)
class RegisteredRACandidateRequest:
    """Closed candidate/query handoff to RA's prediction-only endpoint."""

    input_root: Path
    candidate_root: Path
    output_root: Path
    operator_request_path: Path
    argv: tuple[str, ...]
    image_receipt_path: Path
    operator_script_path: Path
    image_reference: str
    dependency_lock_sha256: str
    image_receipt_sha256: str
    operator_script_sha256: str


def load_dual_profile_input_bundle(input_root: str | Path) -> DualProfileInputBundle:
    """Reconstruct a frozen Capstone bundle from its fixed external filenames."""

    unresolved = Path(input_root)
    if unresolved.is_symlink():
        raise RetrievalArenaDockerError("ra-docker-input-root-symlink")
    root = unresolved.resolve(strict=True)
    config_path = root / "config.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise RetrievalArenaDockerError("ra-docker-config-path-invalid")
    config = _object(config_path, label="config")
    fixed_names = {
        "profile_policy_path": (
            "operational_automatic.v1.json",
            "scientific_calibration.v1.json",
        ),
        "ranked_dataset_path": ("ranked_dataset.v2.json",),
        "automatic_qrels_path": ("automatic_qrels.v2.jsonl",),
        "ranked_predictions_path": ("ranked_predictions.v2.jsonl",),
        "ranked_metric_policy_path": ("ranked_metric_policy.v2.json",),
        "requirements_path": ("evidence_requirements.v1.json",),
        "bindings_path": ("requirement_bindings.v1.json",),
        "lineage_path": ("support_lineage.v1.json",),
        "requirement_predictions_path": ("requirement_predictions.v1.jsonl",),
        "review_policy_path": ("review_policy.v1.json",),
        "review_packet_path": ("review_packet.v1.json",),
        "judgment_artifact_path": ("judgment_artifact.v1.json",),
    }
    answer_names = {
        "answer_pairs_path": ("answer_pairs.v1.jsonl",),
        "bertscore_provider_path": ("bertscore_provider.v1.json",),
        "bertscore_scores_path": ("bertscore_scores.v1.json",),
    }
    fixed_names.update(answer_names)
    paths: dict[str, Path | None] = {}
    for field, allowed in fixed_names.items():
        value = config.get(field)
        if field in {"review_policy_path", "review_packet_path", "judgment_artifact_path", *answer_names} and value is None:
            paths[field] = None
            continue
        if not isinstance(value, str) or value not in allowed:
            raise RetrievalArenaDockerError(f"ra-docker-config-path-invalid:{field}")
        path = root / value
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
            raise RetrievalArenaDockerError(f"ra-docker-config-path-invalid:{field}")
        paths[field] = path
    input_hashes = {
        field: sha256_file(path) if path is not None else None
        for field, path in paths.items()
    }
    input_hashes.update({
        "config": sha256_file(config_path),
    })
    return DualProfileInputBundle(
        output_dir=root,
        config_path=config_path,
        profile_policy_path=paths["profile_policy_path"],  # type: ignore[arg-type]
        requirements_path=paths["requirements_path"],  # type: ignore[arg-type]
        bindings_path=paths["bindings_path"],  # type: ignore[arg-type]
        lineage_path=paths["lineage_path"],  # type: ignore[arg-type]
        requirement_predictions_path=paths["requirement_predictions_path"],  # type: ignore[arg-type]
        ranked_dataset_path=paths["ranked_dataset_path"],  # type: ignore[arg-type]
        automatic_qrels_path=paths["automatic_qrels_path"],  # type: ignore[arg-type]
        ranked_predictions_path=paths["ranked_predictions_path"],  # type: ignore[arg-type]
        ranked_metric_policy_path=paths["ranked_metric_policy_path"],  # type: ignore[arg-type]
        input_hashes=dict(sorted(input_hashes.items())),
    )


def _object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RetrievalArenaDockerError(f"ra-docker-{label}-invalid") from error
    if not isinstance(value, dict):
        raise RetrievalArenaDockerError(f"ra-docker-{label}-shape-invalid")
    return value


def _relative_regular_inventory(root: Path, *, excluded: frozenset[str] = frozenset()) -> tuple[dict[str, str], ...]:
    if not root.is_dir() or root.is_symlink():
        raise RetrievalArenaDockerError("ra-docker-root-invalid")
    rows: list[dict[str, str]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        if path.is_symlink():
            raise RetrievalArenaDockerError("ra-docker-path-symlink")
        if path.is_dir():
            continue
        if not path.is_file() or not relative or "\\" in relative or relative.startswith("/") or ".." in Path(relative).parts:
            raise RetrievalArenaDockerError("ra-docker-path-invalid")
        rows.append({"path": relative, "sha256": sha256_file(path)})
    if [row["path"] for row in rows] != sorted({row["path"] for row in rows}):
        raise RetrievalArenaDockerError("ra-docker-inventory-invalid")
    return tuple(rows)


def build_registered_ra_candidate_request(
    *, execution_id: str, experiment_id: str, candidate_commit: str,
    candidate_tree: str, candidate_root: str | Path,
    questions: list[dict[str, str]], input_root: str | Path,
    output_root: str | Path, operator_script: str | Path,
    host_shell_path: str | Path | None, image_receipt_path: str | Path,
    ranked_binding: RetrievalArenaV2Binding, docs_root: str = "docs",
    answer_policy: str | None = None, provider_image: str | None = None,
    provider: dict[str, Any] | None = None, corpus_exclude_policy: str | None = None,
    corpus_faq_patterns: Sequence[str] | None = None,
    expected_image_reference: str | None = None,
) -> RegisteredRACandidateRequest:
    """Publish one exact RA candidate-retrieval request without executing it.

    S047: ``corpus_exclude_policy`` (the closed id ``RA_EXCLUDE_POLICY``) is
    written into the request's ``corpus`` block; RA applies it at prepare and
    refuses a direct-lane request that omits it. S023: ``RA_EXCLUDE_POLICY_V2``
    carries ``corpus_faq_patterns`` on the block (required under v2, refused
    otherwise).
    """

    if corpus_exclude_policy is not None and corpus_exclude_policy not in RA_EXCLUDE_POLICIES:
        raise RetrievalArenaDockerError("ra-candidate-exclude-policy-invalid")
    if (corpus_exclude_policy == RA_EXCLUDE_POLICY_V2) != (corpus_faq_patterns is not None):
        raise RetrievalArenaDockerError("ra-candidate-faq-patterns-invalid")
    if corpus_faq_patterns is not None and (
            not corpus_faq_patterns or any(type(p) is not str or not p.strip() or "/" in p or "\\" in p
                                           for p in corpus_faq_patterns)
            or len(set(corpus_faq_patterns)) != len(corpus_faq_patterns)):
        raise RetrievalArenaDockerError("ra-candidate-faq-patterns-invalid")
    endpoint = registered_ra_endpoint(ranked_binding)
    validate_ranked_v2_binding(ranked_binding)
    provider_block = candidate_provider_config(provider, top_k=ranked_binding.context_item_budget_k,
                                               answer_policy=answer_policy, provider_image=provider_image)
    if (not execution_id or not experiment_id or
            re.fullmatch(r"[0-9a-f]{40}", candidate_commit) is None or
            re.fullmatch(r"[0-9a-f]{40}", candidate_tree) is None or
            not docs_root or "\\" in docs_root or Path(docs_root).is_absolute()
            or ".." in Path(docs_root).parts):
        raise RetrievalArenaDockerError("ra-candidate-identity-invalid")
    if (not questions or any(type(row) is not dict or set(row) != {"question_id", "question"}
            or any(type(row[key]) is not str or not row[key] for key in row)
            for row in questions)
            or [row["question_id"] for row in questions]
            != list(dict.fromkeys(row["question_id"] for row in questions))):
        raise RetrievalArenaDockerError("ra-candidate-query-inventory-invalid")
    candidate = Path(candidate_root)
    if candidate.is_symlink() or not candidate.resolve(strict=True).is_dir():
        raise RetrievalArenaDockerError("ra-candidate-root-invalid")
    candidate = candidate.resolve(strict=True)
    root = Path(input_root)
    if root.exists() or root.is_symlink() or not root.parent.resolve(strict=True).is_dir():
        raise RetrievalArenaDockerError("ra-candidate-input-root-not-fresh")
    root.mkdir()
    def candidate_inventory() -> list[dict[str, Any]]:
        return [{"path": row["path"], "sha256": row["sha256"],
                 "size_bytes": (root / row["path"]).stat().st_size}
                for row in _relative_regular_inventory(root)]

    questions_path = root / "questions.jsonl"
    questions_path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                                      for row in questions), encoding="utf-8", newline="\n")
    payload_inventory = candidate_inventory()
    config = {
        "schema_version": RA_CANDIDATE_CONFIG_SCHEMA,
        "experiment_id": experiment_id, "execution_id": execution_id,
        "candidate": {"commit": candidate_commit, "tree": candidate_tree},
        "corpus": {"root": docs_root, "extensions": [".md"],
                   "import_policy": RA_IMPORT_POLICY,
                   **({"exclude_policy": corpus_exclude_policy} if corpus_exclude_policy is not None else {}),
                   **({"faq_patterns": list(corpus_faq_patterns)} if corpus_faq_patterns is not None else {})},
        "queries_path": "questions.jsonl",
        "provider": provider_block,
        "ranked": {"schema_version": "retrieval_arena.ranked_prediction.v2",
                   "context_item_budget_k": ranked_binding.context_item_budget_k},
        "input_inventory": payload_inventory,
        "input_inventory_sha256": sha256_json(payload_inventory),
    }
    config["output_identity"] = sha256_json({
        "config": config,
        "endpoint": {
            "commit": endpoint.commit,
            "tree": endpoint.tree,
            "image": expected_image_reference if expected_image_reference is not None else endpoint.image,
            "dependency_lock": endpoint.dependency_lock,
        },
    })
    write_json(root / "config.json", config)
    request_inventory = candidate_inventory()
    request = {"schema_version": RA_CANDIDATE_REQUEST_SCHEMA,
               "command": RA_CANDIDATE_COMMAND, "config_path": "config.json",
               "input_inventory": request_inventory,
               "input_inventory_sha256": sha256_json(request_inventory)}
    request_path = root / "operator-request.json"
    write_json(request_path, request)
    script, receipt = Path(operator_script), Path(image_receipt_path)
    if any(path.is_symlink() or not path.resolve(strict=True).is_file() for path in (script, receipt)):
        raise RetrievalArenaDockerError("ra-candidate-authority-invalid")
    script, receipt = script.resolve(strict=True), receipt.resolve(strict=True)
    image_reference, lock_sha256 = _validate_image_receipt(
        receipt, expected_endpoint=endpoint, expected_image_reference=expected_image_reference,
    )
    destination = Path(output_root)
    if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
        raise RetrievalArenaDockerError("ra-candidate-output-root-not-fresh")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / RA_OUTPUT_MARKER).write_text(RA_OUTPUT_MARKER_CONTENT, encoding="utf-8", newline="\n")
    if script.suffix.lower() == ".ps1":
        shell = Path(host_shell_path).resolve(strict=True) if host_shell_path else None
        if shell is None or not shell.is_file():
            raise RetrievalArenaDockerError("ra-docker-host-shell-invalid")
        argv = (str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script),
                "-Command", RA_CANDIDATE_COMMAND, "-InputRoot", str(root), "-OutputRoot", str(destination),
                "-CandidateRoot", str(candidate), "-Receipt", str(receipt))
    elif host_shell_path is not None:
        raise RetrievalArenaDockerError("ra-docker-unexpected-host-shell")
    else:
        argv = (str(script), RA_CANDIDATE_COMMAND, str(root), str(destination), str(candidate), str(receipt))
    return RegisteredRACandidateRequest(root.resolve(), candidate, destination.resolve(), request_path.resolve(),
        argv, receipt, script, image_reference, lock_sha256, sha256_file(receipt), sha256_file(script))


def _require_identity(
    *, binding: DualProfileEvaluationBinding, ranked_binding: RetrievalArenaV2Binding
) -> None:
    try:
        validate_ranked_v2_binding(ranked_binding)
        validate_dual_profile_binding(binding, ranked_binding)
    except ValueError as error:
        raise RetrievalArenaDockerError("ra-docker-evaluator-binding-invalid") from error


def _validate_image_receipt(path: Path, *, expected_endpoint: RegisteredRAEndpoint | None = None,
                            expected_image_reference: str | None = None) -> tuple[str, str]:
    """Admit the immutable RA image before an operator request can exist."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise RetrievalArenaDockerError("ra-docker-image-receipt-invalid") from error
    return validate_image_receipt_bytes(
        data, expected_endpoint=expected_endpoint, expected_image_reference=expected_image_reference,
    )


def validate_image_receipt_bytes(data: bytes, *, expected_endpoint: RegisteredRAEndpoint | None = None,
                                 expected_image_reference: str | None = None) -> tuple[str, str]:
    """Validate already admitted bytes without reopening an evaluator path."""
    try:
        raw = data.decode("utf-8")
        document = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise RetrievalArenaDockerError("ra-docker-image-receipt-invalid") from error
    if not isinstance(document, dict) or set(document) != {
        "schema_version", "dependency_lock_sha256", "image", "platform", "receipt_sha256", "source_commit", "source_tree"
    } or document.get("schema_version") != "retrieval_arena.verification_image_receipt.v2":
        raise RetrievalArenaDockerError("ra-docker-image-receipt-shape-invalid")
    claimed = document.get("receipt_sha256")
    image = document.get("image")
    if not isinstance(claimed, str) or not isinstance(image, dict) or set(image) != {"reference", "tag"}:
        raise RetrievalArenaDockerError("ra-docker-image-receipt-shape-invalid")
    if raw.count(claimed) != 1 or hashlib.sha256(raw.replace(claimed, "0" * 64).encode("utf-8")).hexdigest() != claimed:
        raise RetrievalArenaDockerError("ra-docker-image-receipt-self-hash-invalid")
    endpoints = [
        item for item in RA_ENDPOINTS
        if (document.get("source_commit"), document.get("source_tree"), document.get("dependency_lock_sha256"), document.get("platform"))
        == (item.commit, item.tree, item.dependency_lock, "linux/amd64")
    ]
    if len(endpoints) != 1 or (expected_endpoint is not None and endpoints[0] != expected_endpoint):
        raise RetrievalArenaDockerError("ra-docker-image-receipt-identity-mismatch")
    endpoint = endpoints[0]
    reference = image.get("reference")
    expected_image = endpoint.image if expected_image_reference is None else expected_image_reference
    if (
        not isinstance(reference, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", reference) is None
        or reference != expected_image
    ):
        raise RetrievalArenaDockerError("ra-docker-image-receipt-image-invalid")
    return reference, document["dependency_lock_sha256"]


def build_registered_ra_evaluation_request(
    *,
    input_bundle: DualProfileInputBundle,
    binding: DualProfileEvaluationBinding,
    ranked_binding: RetrievalArenaV2Binding,
    output_root: str | Path,
    operator_script: str | Path,
    host_shell_path: str | Path | None,
    image_receipt_path: str | Path,
) -> RegisteredRAEvaluationRequest:
    """Write the RA-owned request manifest and return an array-native adapter argv.

    This is intentionally pre-consumption only.  The returned argv must be
    transported by ``verification_launcher.py`` or its admitted platform
    adapter; this function never starts Docker or creates lifecycle state.
    """

    _require_identity(binding=binding, ranked_binding=ranked_binding)
    unresolved_root = Path(input_bundle.output_dir)
    if unresolved_root.is_symlink():
        raise RetrievalArenaDockerError("ra-docker-input-root-symlink")
    root = unresolved_root.resolve()
    if input_bundle.config_path.resolve() != root / "config.json" or not input_bundle.config_path.is_file():
        raise RetrievalArenaDockerError("ra-docker-config-path-invalid")
    if (root / "operator-request.json").exists():
        raise RetrievalArenaDockerError("ra-docker-request-already-exists")
    script = Path(operator_script)
    receipt = Path(image_receipt_path)
    if script.is_symlink() or receipt.is_symlink():
        raise RetrievalArenaDockerError("ra-docker-operator-adapter-symlink")
    script = script.resolve()
    receipt = receipt.resolve()
    if not script.is_file() or not receipt.is_file():
        raise RetrievalArenaDockerError("ra-docker-operator-adapter-invalid")
    image_reference, lock_sha256 = _validate_image_receipt(receipt, expected_endpoint=registered_ra_endpoint(ranked_binding))
    inventory = _relative_regular_inventory(root)
    if not inventory or "config.json" not in {row["path"] for row in inventory}:
        raise RetrievalArenaDockerError("ra-docker-input-inventory-invalid")
    request = {
        "schema_version": RA_OPERATOR_REQUEST_SCHEMA,
        "command": RA_OPERATOR_COMMAND,
        "config_path": "config.json",
        "input_inventory": list(inventory),
        "input_inventory_sha256": sha256_json(list(inventory)),
    }
    request_path = root / "operator-request.json"
    write_json(request_path, request)
    unresolved_destination = Path(output_root)
    if unresolved_destination.is_symlink():
        raise RetrievalArenaDockerError("ra-docker-output-root-symlink")
    destination = unresolved_destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise RetrievalArenaDockerError("ra-docker-output-root-not-empty")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / RA_OUTPUT_MARKER).write_text(RA_OUTPUT_MARKER_CONTENT, encoding="utf-8", newline="\n")
    if script.suffix.lower() == ".ps1":
        shell = Path(host_shell_path).resolve() if host_shell_path is not None else None
        if shell is None or not shell.is_file():
            raise RetrievalArenaDockerError("ra-docker-host-shell-invalid")
        argv = (str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script), RA_OPERATOR_COMMAND, str(root), str(destination), str(receipt))
    elif host_shell_path is not None:
        raise RetrievalArenaDockerError("ra-docker-unexpected-host-shell")
    else:
        argv = (str(script), RA_OPERATOR_COMMAND, str(root), str(destination), str(receipt))
    return RegisteredRAEvaluationRequest(
        input_root=root,
        output_root=destination,
        operator_request_path=request_path,
        input_inventory=inventory,
        argv=argv,
        image_reference=image_reference,
        dependency_lock_sha256=lock_sha256,
        image_receipt_sha256=sha256_file(receipt),
        operator_script_sha256=sha256_file(script),
        image_receipt_path=receipt,
        operator_script_path=script,
    )


def validate_registered_ra_evaluation_output(
    *,
    request: RegisteredRAEvaluationRequest,
    input_bundle: DualProfileInputBundle,
    binding: DualProfileEvaluationBinding,
    ranked_binding: RetrievalArenaV2Binding,
) -> RegisteredRAEvaluationOutput:
    """Verify the terminal RA receipt, inventories, identities, then normalize RA files."""

    _require_identity(binding=binding, ranked_binding=ranked_binding)
    endpoint = registered_ra_endpoint(ranked_binding)
    admitted_image, admitted_lock = _validate_image_receipt(request.image_receipt_path, expected_endpoint=endpoint)
    if (request.image_reference, request.dependency_lock_sha256) != (admitted_image, admitted_lock):
        raise RetrievalArenaDockerError("ra-docker-request-endpoint-mismatch")
    root = request.output_root.resolve()
    if (
        not request.image_receipt_path.is_file()
        or not request.operator_script_path.is_file()
        or sha256_file(request.image_receipt_path) != request.image_receipt_sha256
        or sha256_file(request.operator_script_path) != request.operator_script_sha256
    ):
        raise RetrievalArenaDockerError("ra-docker-request-binding-invalid")
    marker = root / RA_OUTPUT_MARKER
    receipt_path = root / "operator_receipt.v1.json"
    if (
        not marker.is_file()
        or marker.is_symlink()
        or marker.read_text(encoding="utf-8") != RA_OUTPUT_MARKER_CONTENT
        or not receipt_path.is_file()
        or receipt_path.is_symlink()
    ):
        raise RetrievalArenaDockerError("ra-docker-output-receipt-missing")
    receipt = _object(receipt_path, label="operator-receipt")
    required = {
        "schema_version", "command", "argv", "request_sha256", "input_inventory",
        "input_inventory_sha256", "output_inventory", "identity", "exit_classification",
        "exit_code", "started_at", "finished_at", "error_code", "receipt_sha256",
        "effective_config_path", "effective_output_path", "isolation", "publication",
    }
    if set(receipt) != required or receipt.get("schema_version") != RA_OPERATOR_RECEIPT_SCHEMA:
        raise RetrievalArenaDockerError("ra-docker-receipt-shape-invalid")
    unsigned = dict(receipt)
    claimed_hash = unsigned["receipt_sha256"]
    unsigned["receipt_sha256"] = "0" * 64
    if claimed_hash != sha256_json(unsigned):
        raise RetrievalArenaDockerError("ra-docker-receipt-self-hash-invalid")
    if receipt.get("command") != RA_OPERATOR_COMMAND or receipt.get("request_sha256") != sha256_file(request.operator_request_path):
        raise RetrievalArenaDockerError("ra-docker-receipt-request-mismatch")
    expected_argv = [
        RA_OPERATOR_COMMAND,
        "--config",
        "/workspace/input/config.json",
        "--out-dir",
        "/workspace/output",
    ]
    if (
        receipt.get("argv") != expected_argv
        or receipt.get("effective_config_path") != "/workspace/input/config.json"
        or receipt.get("effective_output_path") != "/workspace/output"
    ):
        raise RetrievalArenaDockerError("ra-docker-receipt-effective-command-mismatch")
    if receipt.get("input_inventory") != list(request.input_inventory) or receipt.get("input_inventory_sha256") != sha256_json(list(request.input_inventory)):
        raise RetrievalArenaDockerError("ra-docker-receipt-input-inventory-mismatch")
    identity = receipt.get("identity")
    expected_identity = {
        "source_commit": endpoint.commit,
        "source_tree": endpoint.tree,
        "dependency_lock_sha256": request.dependency_lock_sha256,
        "image_reference": request.image_reference,
        "platform": "linux/amd64",
    }
    if identity != expected_identity:
        raise RetrievalArenaDockerError("ra-docker-receipt-identity-mismatch")
    if receipt.get("exit_classification") != "completed" or receipt.get("exit_code") != 0 or receipt.get("error_code") is not None:
        raise RetrievalArenaDockerError("ra-docker-operator-not-completed")
    if receipt.get("isolation") != {
        "network": "none",
        "root_filesystem": "read_only",
        "input_mount": "read_only",
        "source_mount": "read_only",
        "tmpdir": "/tmp",
    } or receipt.get("publication") != {
        "partial_outputs_published": False,
        "cleanup": "container_ephemeral_tmpfs",
    }:
        raise RetrievalArenaDockerError("ra-docker-receipt-isolation-mismatch")
    output_inventory = _relative_regular_inventory(root, excluded=frozenset({RA_OUTPUT_MARKER, "operator_receipt.v1.json"}))
    if receipt.get("output_inventory") != list(output_inventory):
        raise RetrievalArenaDockerError("ra-docker-receipt-output-inventory-mismatch")
    family = "automatic" if binding.evaluation_profile.value == "operational_automatic" else "calibration"
    expected_output_paths = {
        f"{family}_result.v1.json", f"{family}_replay.v1.json", f"{family}_audit.v1.json",
        f"{family}_evidence.v1.json", f"{family}_report.v1.md",
    }
    if {row["path"] for row in output_inventory} != expected_output_paths:
        raise RetrievalArenaDockerError("ra-docker-output-family-inventory-mismatch")
    try:
        normalized = normalize_dual_profile_output(
            output_dir=root,
            input_bundle=input_bundle,
            binding=binding,
            ranked_binding=ranked_binding,
        )
    except DualProfileAdapterError as error:
        raise RetrievalArenaDockerError(f"ra-docker-output-invalid:{error}") from error
    return RegisteredRAEvaluationOutput(
        normalized=normalized,
        operator_receipt_sha256=claimed_hash,
        operator_receipt_path=receipt_path,
        output_inventory=output_inventory,
        image_digest=request.image_reference,
        dependency_lock_sha256=request.dependency_lock_sha256,
        image_receipt_sha256=request.image_receipt_sha256,
    )
