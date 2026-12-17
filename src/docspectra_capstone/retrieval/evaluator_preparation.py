"""Evaluator-owned preparation; never import this ingress into authoring.

The environment-only command publishes a closed public manifest. All source,
joined records, partition membership and isolation artifacts stay private.
This is scientific input preparation, not a launcher or scoring operator.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from pydantic import ValidationError

from docspectra_capstone.artifacts import canonical_json_bytes, finalize_manifest, sha256_json, validate_manifest_hash, write_jsonl
from docspectra_capstone.contracts.evaluator_preparation import (
    ExposureProvenance, PreparationRequest, PreparedCommitments, SourceHashes,
    RegistrationBertScoreProvider, RegistrationBertScoreProviderV2,
)
from docspectra_capstone.contracts.immutable_evaluation import RetainedBaselineLock
from docspectra_capstone.contracts.isolation import EvaluationAccessPolicy, IsolationRole, SealedEvaluationManifest, SupportRecord
from docspectra_capstone.isolation import engine as isolation_engine
from docspectra_capstone.isolation.engine import IsolationError, partition_evaluation
from .ranked_v2 import RankedV2AdapterError, registered_ra_endpoint, validate_ranked_v2_binding
from .ra_docker import RetrievalArenaDockerError, validate_image_receipt_bytes
from .immutable import (
    ImmutableEvaluationError, load_immutable_evaluator_policy,
    verify_retained_baseline_lock,
)

SOURCE_FILES = {
    "questions": "questions.json", "answers": "answers.json", "support": "support.json",
    "scoring": "scoring.json", "request": "request.json", "exposure": "exposure.json",
    "image": "image.json", "provider": "provider.json", "dependency_lock": "requirements.lock",
}
PRIVATE_FILES = (
    "translated_support_records.jsonl", "development/development_support_records.jsonl",
    "development/development_partition_manifest.json", "development/evaluation_commitment.json",
    "evaluation/held_out_support_records.jsonl", "evaluation/ineligible_support_records.jsonl",
    "evaluation/support_groups.jsonl", "evaluation/partition_assignments.jsonl",
    "evaluation/sealed_evaluation_manifest.json", "evaluation/access_policy.json",
    "evaluation/evaluation_isolation_record.json",
)
PUBLIC_FILES = ("commitments.json",)
S019_CORPUS_ID = "argo_cd_docs"


class EvaluatorPreparationError(ValueError):
    """Only constant allowlisted codes may cross this boundary."""


def _require(ok, code):
    if not ok:
        raise EvaluatorPreparationError(code)


def _root(value):
    path = Path(value)
    _require(path.is_absolute() and ".." not in path.parts, "evaluator-preparation-root")
    for item in (path, *path.parents):
        info = item.lstat()
        _require(stat.S_ISDIR(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 0x400),
                 "evaluator-preparation-root")
    return path.resolve(strict=True)


def _roots(source, private, public):
    roots = tuple(_root(p) for p in (source, private, public))
    _require(all(not a.is_relative_to(b) and not b.is_relative_to(a)
                 for i, a in enumerate(roots) for b in roots[i + 1:]),
             "evaluator-preparation-overlapping-roots")
    return roots


def _inventory(root, allowed):
    """Names and lstat only: unknown entries are never opened to classify them."""
    expected = {root / p for p in allowed}
    dirs = {parent for p in expected for parent in p.parents if parent.is_relative_to(root)}
    found = set()
    for directory, subdirs, files in os.walk(root, followlinks=False):
        for name in subdirs + files:
            path = Path(directory) / name
            info = path.lstat()
            _require(not (getattr(info, "st_file_attributes", 0) & 0x400), "evaluator-preparation-inventory")
            if stat.S_ISDIR(info.st_mode):
                _require(path in dirs, "evaluator-preparation-inventory")
            else:
                _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path in expected,
                         "evaluator-preparation-inventory")
                found.add(path)
    _require(found == expected, "evaluator-preparation-inventory")


def _read(path):
    # Traverse every component by descriptor; a parent swap must not escape the
    # evaluator namespace between inventory admission and the actual read.
    _require(os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"),
             "evaluator-preparation-descriptor-runtime-required")
    directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 16 * 1024 * 1024,
                 "evaluator-preparation-file")
        data = stream.read(16 * 1024 * 1024 + 1)
    _require(len(data) <= 16 * 1024 * 1024, "evaluator-preparation-file")
    return data


def _input_path(value):
    """Keep caller path components intact so descriptor traversal can reject links."""
    path = Path(value)
    _require(path.is_absolute() and ".." not in path.parts, "evaluator-preparation-file")
    return path


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        _require(key not in value, "evaluator-preparation-duplicate-field")
        value[key] = item
    return value


def _json(data):
    return json.loads(data, object_pairs_hook=_pairs,
                      parse_constant=lambda _: _require(False, "evaluator-preparation-nonfinite"))


def _typed(kind, data):
    return kind.model_validate_json(canonical_json_bytes(_json(data)))


def _jsonl(data):
    _require(bool(data.strip()), "evaluator-preparation-record-shape")
    return [_json(line) for line in data.splitlines() if line.strip()]


def _rows(value, keys, identity):
    _require(type(value) is list and bool(value), "evaluator-preparation-record-shape")
    result = {}
    for row in value:
        _require(type(row) is dict and set(row) == set(keys), "evaluator-preparation-record-shape")
        _require(all(type(row[k]) is str and bool(row[k].strip()) for k in keys if k != "target_ids"),
                 "evaluator-preparation-record-shape")
        key = row[identity]
        _require(key not in result, "evaluator-preparation-duplicate-record")
        result[key] = row
    return result


def _translate(raw):
    questions = _rows(_json(raw["questions"]), ("record_id", "query_id", "corpus_id", "question_text"), "query_id")
    answers = _rows(_json(raw["answers"]), ("query_id", "gold_answer"), "query_id")
    support = _json(raw["support"])
    _require(type(support) is dict and set(support) == {"targets", "records"}, "evaluator-preparation-support-shape")
    targets = _rows(support["targets"], ("target_id", "corpus_id"), "target_id")
    joins = _rows(support["records"], ("query_id", "target_ids"), "query_id")
    _require(questions.keys() == answers.keys() == joins.keys(), "evaluator-preparation-join")
    _require(len({q["record_id"] for q in questions.values()}) == len(questions), "evaluator-preparation-duplicate-record")
    records = []
    used = set()
    for query in sorted(questions):
        q = questions[query]
        ids = joins[query]["target_ids"]
        _require(type(ids) is list and bool(ids) and all(type(v) is str and v.strip() for v in ids),
                 "evaluator-preparation-support-shape")
        _require(len(ids) == len(set(ids)), "evaluator-preparation-duplicate-record")
        _require(all(v in targets and targets[v]["corpus_id"] == q["corpus_id"] for v in ids),
                 "evaluator-preparation-join")
        used.update(ids)
        records.append(SupportRecord(**q, gold_answer=answers[query]["gold_answer"], support_target_ids=sorted(ids)))
    _require(used == targets.keys(), "evaluator-preparation-join")
    return sorted(records, key=lambda r: r.record_id)


def _metadata(raw):
    request = _typed(PreparationRequest, raw["request"])
    exposure = _typed(ExposureProvenance, raw["exposure"])
    _require((request.purpose == "synthetic_fixture") == (exposure.source_kind == "synthetic"),
             "evaluator-preparation-purpose-mismatch")
    # Known agent exposure cannot be made eligible by a blanket historical split.
    _require(exposure.agent_exposure != "known", "evaluator-preparation-exposed-inputs-require-explicit-exclusion")
    validate_ranked_v2_binding(request.ranked)
    endpoint = registered_ra_endpoint(request.ranked)
    validate_image_receipt_bytes(raw["image"], expected_endpoint=endpoint)
    _require(_hash(raw["dependency_lock"]) == endpoint.dependency_lock, "evaluator-preparation-dependency-lock")
    provider_raw = _json(raw["provider"])
    version = "retrieval_arena.bertscore_provider.v2" if endpoint.ranked_schema.endswith(".v2") else "retrieval_arena.bertscore_provider.v1"
    _require(type(provider_raw) is dict and provider_raw.get("schema_version") == version,
             "registration-runtime-provider-version-mismatch")
    provider = _typed(RegistrationBertScoreProviderV2 if version.endswith(".v2") else RegistrationBertScoreProvider,
                      raw["provider"])
    scoring = _json(raw["scoring"])
    _require(scoring == {"schema_version": "docspectra.historical_scoring_policy.v1",
             "profile": "operational_automatic", "context_item_budget_k": request.ranked.context_item_budget_k,
             "ranked_binding_hash": request.ranked.binding_hash, "provider_sha256": provider.provider_sha256},
             "evaluator-preparation-scoring-policy")
    _require(type(scoring["context_item_budget_k"]) is int, "evaluator-preparation-scoring-policy")
    return request, exposure, scoring


def _validate_source_package(source, expected_request_sha256):
    _inventory(source, SOURCE_FILES.values())
    request_bytes = _read(source / "request.json")
    _require(_hash(request_bytes) == expected_request_sha256, "evaluator-preparation-request-binding")
    raw = {role: _read(source / file) for role, file in SOURCE_FILES.items()}
    _require(raw["request"] == request_bytes, "evaluator-preparation-request-binding")
    request, exposure, scoring = _metadata(raw)
    records = _translate(raw)
    return raw, request, exposure, scoring, records


def _project_ra_rows(questions_bytes, answers_bytes, support_bytes):
    questions, answers, joins = {}, {}, {}
    for row in _jsonl(questions_bytes):
        _require(type(row) is dict and set(row) == {"question_id", "question"},
                 "evaluator-preparation-record-shape")
        query_id, question = row["question_id"], row["question"]
        _require(type(query_id) is str and query_id.strip() and type(question) is str and question.strip(),
                 "evaluator-preparation-record-shape")
        _require(query_id not in questions, "evaluator-preparation-duplicate-record")
        questions[query_id] = question
    for row in _jsonl(answers_bytes):
        _require(type(row) is dict and set(row) == {"question_id", "answer"},
                 "evaluator-preparation-record-shape")
        query_id, answer = row["question_id"], row["answer"]
        _require(type(query_id) is str and query_id.strip() and type(answer) is str and answer.strip(),
                 "evaluator-preparation-record-shape")
        _require(query_id not in answers, "evaluator-preparation-duplicate-record")
        answers[query_id] = answer
    for row in _jsonl(support_bytes):
        _require(type(row) is dict, "evaluator-preparation-support-shape")
        query_id = row.get("question_id")
        _require(type(query_id) is str and query_id.strip() and query_id not in joins,
                 "evaluator-preparation-duplicate-record")
        present = [key for key in ("top_docs", "support_target_doc_ids", "support_doc_ids") if key in row]
        _require(len(present) == 1 and type(row[present[0]]) is list and bool(row[present[0]]),
                 "evaluator-preparation-support-shape")
        target_ids = []
        for item in row[present[0]]:
            target_id = item if type(item) is str else item.get("doc_id") if type(item) is dict else None
            _require(type(target_id) is str and target_id.strip(), "evaluator-preparation-support-shape")
            _require(target_id not in target_ids, "evaluator-preparation-duplicate-record")
            target_ids.append(target_id)
        joins[query_id] = sorted(target_ids)
    _require(bool(questions) and questions.keys() == answers.keys() == joins.keys(),
             "evaluator-preparation-join")
    target_ids = sorted({target for values in joins.values() for target in values})
    projected = {
        "questions": [dict(record_id=query_id, query_id=query_id, corpus_id=S019_CORPUS_ID,
                           question_text=questions[query_id]) for query_id in sorted(questions)],
        "answers": [dict(query_id=query_id, gold_answer=answers[query_id]) for query_id in sorted(answers)],
        "support": {
            "targets": [dict(target_id=target_id, corpus_id=S019_CORPUS_ID) for target_id in target_ids],
            "records": [dict(query_id=query_id, target_ids=joins[query_id]) for query_id in sorted(joins)],
        },
    }
    return projected


def project_retained_s019_inputs(*, retained_lock_path, retained_root, immutable_policy_path,
                                 evaluator_repository,
                                 request_path, exposure_path, provider_path, image_receipt_path,
                                 dependency_lock_path, source_root, expected_request_sha256,
                                 expected_source_commit, expected_source_docs_tree):
    """Project one verified S019 RA baseline into the closed nine-file source package."""
    source, retained = _root(source_root), _root(retained_root)
    _require(not source.is_relative_to(retained) and not retained.is_relative_to(source),
             "evaluator-preparation-overlapping-roots")
    _inventory(source, ())
    lock = _typed(RetainedBaselineLock, _read(_input_path(retained_lock_path)))
    policy = load_immutable_evaluator_policy(immutable_policy_path)
    verify_retained_baseline_lock(lock=lock, retained_root=retained, policy=policy,
                                  evaluator_repository=evaluator_repository)
    _require(lock.source_commit == expected_source_commit and
             lock.source_docs_tree == expected_source_docs_tree,
             "evaluator-preparation-retained-source-identity")
    dataset_relative = Path(lock.dataset_root)
    _require(not dataset_relative.is_absolute() and ".." not in dataset_relative.parts,
             "evaluator-preparation-retained-input")
    dataset = _root(retained / dataset_relative)
    _require(dataset.is_relative_to(retained), "evaluator-preparation-retained-input")
    ra = {name: _read(dataset / filename) for name, filename in {
        "questions": "questions.jsonl", "answers": "answers.jsonl",
        "support": "faq_support_audit.jsonl",
    }.items()}
    _require(_hash(ra["questions"]) == lock.questions_sha256 and
             _hash(ra["answers"]) == lock.answers_sha256 and
             _hash(ra["support"]) == lock.support_sha256,
             "evaluator-preparation-retained-input")
    projected = _project_ra_rows(ra["questions"], ra["answers"], ra["support"])
    _require(len(projected["questions"]) == lock.question_count and
             len(projected["answers"]) == lock.answer_count,
             "evaluator-preparation-retained-input")
    supplied = {
        "request": _read(_input_path(request_path)),
        "exposure": _read(_input_path(exposure_path)),
        "provider": _read(_input_path(provider_path)),
        "image": _read(_input_path(image_receipt_path)),
        "dependency_lock": _read(_input_path(dependency_lock_path)),
    }
    _require(_hash(supplied["request"]) == expected_request_sha256,
             "evaluator-preparation-request-binding")
    request = _typed(PreparationRequest, supplied["request"])
    provider_raw = _json(supplied["provider"])
    provider_kind = (RegistrationBertScoreProviderV2
                     if provider_raw.get("schema_version") == "retrieval_arena.bertscore_provider.v2"
                     else RegistrationBertScoreProvider)
    provider = _typed(provider_kind, supplied["provider"])
    scoring = dict(schema_version="docspectra.historical_scoring_policy.v1",
                   profile="operational_automatic",
                   context_item_budget_k=request.ranked.context_item_budget_k,
                   ranked_binding_hash=request.ranked.binding_hash,
                   provider_sha256=provider.provider_sha256)
    output = {
        "questions": canonical_json_bytes(projected["questions"]) + b"\n",
        "answers": canonical_json_bytes(projected["answers"]) + b"\n",
        "support": canonical_json_bytes(projected["support"]) + b"\n",
        "scoring": canonical_json_bytes(scoring) + b"\n",
        **supplied,
    }
    # Validate the full in-memory package before publishing any byte.
    _metadata(output)
    _translate(output)
    for role, filename in SOURCE_FILES.items():
        with (source / filename).open("xb") as stream:
            stream.write(output[role])
            stream.flush()
            os.fsync(stream.fileno())
    raw, _, _, _, records = _validate_source_package(source, expected_request_sha256)
    _require(all(raw[role] == output[role] for role in SOURCE_FILES),
             "evaluator-preparation-source-changed")
    return {"status": "source_package_projected", "record_count": len(records),
            "source_hashes": {role: _hash(data) for role, data in raw.items()}}


def project_exp2_carrier_inputs(*, carrier_root, retained_ids, support, corpus_id, source_root,
                                expected_request_sha256):
    """S023: project one verified EXP-2 carrier into the closed nine-file source package.

    The carrier's CIKM files are read verbatim; only the questions the hygiene
    retained (``retained_ids``, verified by ``exp2_corpus.verify_corpus_carrier``)
    and their ``supported`` targets (``support``, the projected shape) enter
    the package. No retained baseline lock exists for these corpora: the
    carrier's self-hashed inventory is the admission (checked by the caller
    before this projection).
    """
    source, carrier = _root(source_root), _root(carrier_root)
    _require(not source.is_relative_to(carrier) and not carrier.is_relative_to(source),
             "evaluator-preparation-overlapping-roots")
    _inventory(source, ())
    questions = {}
    for row in _jsonl(_read(carrier / "questions.jsonl")):
        _require(type(row) is dict and set(row) == {"question_id", "question"}, "evaluator-preparation-record-shape")
        questions[row["question_id"]] = row["question"]
    answers = {}
    for row in _jsonl(_read(carrier / "answers.jsonl")):
        _require(type(row) is dict and set(row) == {"question_id", "answer"}, "evaluator-preparation-record-shape")
        answers[row["question_id"]] = row["answer"]
    retained = list(retained_ids)
    _require(bool(retained) and len(set(retained)) == len(retained) and set(retained) <= set(questions)
             and set(retained) <= set(answers), "evaluator-preparation-join")
    records = {row["query_id"]: row["target_ids"] for row in support["records"]}
    _require(set(records) == set(retained), "evaluator-preparation-join")
    projected = {
        "questions": [dict(record_id=qid, query_id=qid, corpus_id=corpus_id, question_text=questions[qid])
                      for qid in sorted(retained)],
        "answers": [dict(query_id=qid, gold_answer=answers[qid]) for qid in sorted(retained)],
        "support": {"targets": [dict(target_id=t["target_id"], corpus_id=corpus_id) for t in support["targets"]],
                    "records": [dict(query_id=qid, target_ids=sorted(records[qid])) for qid in sorted(retained)]},
    }
    supplied = {
        "request": _read(_input_path(carrier / "request.json")),
        "exposure": _read(_input_path(carrier / "exposure.json")),
        "provider": _read(_input_path(carrier / "provider.json")),
        "image": _read(_input_path(carrier / "image.json")),
        "dependency_lock": _read(_input_path(carrier / "requirements.lock")),
    }
    _require(_hash(supplied["request"]) == expected_request_sha256, "evaluator-preparation-request-binding")
    request = _typed(PreparationRequest, supplied["request"])
    provider_raw = _json(supplied["provider"])
    provider_kind = (RegistrationBertScoreProviderV2
                     if provider_raw.get("schema_version") == "retrieval_arena.bertscore_provider.v2"
                     else RegistrationBertScoreProvider)
    provider = _typed(provider_kind, supplied["provider"])
    scoring = dict(schema_version="docspectra.historical_scoring_policy.v1",
                   profile="operational_automatic",
                   context_item_budget_k=request.ranked.context_item_budget_k,
                   ranked_binding_hash=request.ranked.binding_hash,
                   provider_sha256=provider.provider_sha256)
    output = {
        "questions": canonical_json_bytes(projected["questions"]) + b"\n",
        "answers": canonical_json_bytes(projected["answers"]) + b"\n",
        "support": canonical_json_bytes(projected["support"]) + b"\n",
        "scoring": canonical_json_bytes(scoring) + b"\n",
        **supplied,
    }
    _metadata(output)
    _translate(output)
    for role, filename in SOURCE_FILES.items():
        with (source / filename).open("xb") as stream:
            stream.write(output[role])
            stream.flush()
            os.fsync(stream.fileno())
    raw, _, _, _, records_out = _validate_source_package(source, expected_request_sha256)
    _require(all(raw[role] == output[role] for role in SOURCE_FILES), "evaluator-preparation-source-changed")
    return {"status": "source_package_projected", "record_count": len(records_out),
            "source_hashes": {role: _hash(data) for role, data in raw.items()}}


def _sanitize(operation):
    """Suppress exception chains and all private validation input representations."""
    def wrapped(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except EvaluatorPreparationError:
            raise
        except RankedV2AdapterError as error:
            # This owner emits field names only, never caller values.
            raise EvaluatorPreparationError(str(error)) from None
        except RetrievalArenaDockerError:
            raise EvaluatorPreparationError("evaluator-preparation-endpoint") from None
        except ImmutableEvaluationError:
            raise EvaluatorPreparationError("evaluator-preparation-retained-input") from None
        except (ValidationError, IsolationError, ValueError, TypeError, KeyError, OSError, RecursionError):
            raise EvaluatorPreparationError("evaluator-preparation-invalid-input") from None
    return wrapped


project_retained_s019_inputs = _sanitize(project_retained_s019_inputs)
project_exp2_carrier_inputs = _sanitize(project_exp2_carrier_inputs)


@_sanitize
def prepare_evaluator_inputs(*, source_root, private_output_root, public_root, expected_request_sha256):
    source, private, public = _roots(source_root, private_output_root, public_root)
    _inventory(private, ())
    _inventory(public, ())
    raw, request, exposure, scoring, records = _validate_source_package(source, expected_request_sha256)
    _roots(source, private, public)
    result = partition_evaluation(records=records,
        authoring_root=private / "development", evaluation_root=private / "evaluation",
        source_corpus_snapshot_id=request.source_corpus_snapshot_id,
        diagnostic_graph_snapshot_id=request.diagnostic_graph_snapshot_id,
        split_seed=request.split_seed, split_policy_version=request.selected_split_policy_version,
        created_at=datetime.fromisoformat(request.created_at.replace("Z", "+00:00")))
    if request.expected_sealed_manifest_hash is not None:
        _require(result.commitment.sealed_manifest_hash == request.expected_sealed_manifest_hash,
                 "evaluator-preparation-split-mismatch")
    write_jsonl(private / "translated_support_records.jsonl", records)
    _inventory(source, SOURCE_FILES.values())
    _require(all(_read(source / file) == raw[role] for role, file in SOURCE_FILES.items()),
             "evaluator-preparation-source-changed")
    _inventory(private, PRIVATE_FILES)
    output_hashes = {file: _hash(_read(private / file)) for file in PRIVATE_FILES}
    payload = dict(schema_version="docspectra.prepared_evaluator_commitments.v1",
        status="inputs_prepared_no_reveal", execution_authorized=False, purpose=request.purpose,
        adapter_version=request.adapter_version, identity_policy=request.identity_policy,
        duplicate_policy=request.duplicate_policy, scientific_decision_sha256=request.scientific_decision_sha256,
        source_hashes=SourceHashes(**{role: _hash(data) for role, data in raw.items()}).model_dump(),
        questions_sha256=result.sealed_manifest.source_question_set_hash,
        answers_sha256=sha256_json([{"query_id": r.query_id, "gold_answer": r.gold_answer} for r in records]),
        support_sha256=result.sealed_manifest.source_support_surface_hash,
        scoring_sha256=sha256_json(scoring), isolation=result.commitment.model_dump(mode="json"),
        isolation_record_hash=result.isolation_record.manifest_hash, private_output_hashes=output_hashes,
        exposure=exposure.model_dump(), allowed_claim=exposure.allowed_claim(),
        ranked_binding_hash=request.ranked.binding_hash)
    manifest = PreparedCommitments.model_validate_json(canonical_json_bytes(finalize_manifest(payload)))
    _inventory(public, ())
    with (public / "commitments.json").open("xb") as stream:
        stream.write(canonical_json_bytes(manifest) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return manifest


@_sanitize
def validate_evaluator_inputs(*, source_root, private_output_root, public_root,
                              expected_request_sha256, expected_manifest_hash):
    """Recheck bound bytes before consumers may use private prepared artifacts."""
    source, private, public = _roots(source_root, private_output_root, public_root)
    _inventory(public, PUBLIC_FILES)
    manifest = _typed(PreparedCommitments, _read(public / "commitments.json"))
    _require(manifest.manifest_hash == expected_manifest_hash, "evaluator-preparation-admission-binding")
    _require(manifest.source_hashes.request == expected_request_sha256, "evaluator-preparation-request-binding")
    _require(set(manifest.private_output_hashes) == set(PRIVATE_FILES), "evaluator-preparation-inventory")
    _inventory(source, SOURCE_FILES.values())
    _inventory(private, PRIVATE_FILES)
    # Hash comparison precedes parsing or returning any source content.
    for role, file in SOURCE_FILES.items():
        _require(_hash(_read(source / file)) == getattr(manifest.source_hashes, role),
                 "evaluator-preparation-source-changed")
    for file, expected in manifest.private_output_hashes.items():
        _require(_hash(_read(private / file)) == expected, "evaluator-preparation-output-changed")
    return manifest


@_sanitize
def _consume_prepared_support_records(*, private_output_root, commitments, expected_manifest_hash) -> None:
    """Admit evaluator-only held-out support records without exposing them."""
    _require(type(commitments) is PreparedCommitments, "evaluator-preparation-admission-binding")
    commitments = PreparedCommitments.model_validate_json(canonical_json_bytes(commitments))
    _require(commitments.manifest_hash == expected_manifest_hash, "evaluator-preparation-admission-binding")
    _require(set(commitments.private_output_hashes) == set(PRIVATE_FILES), "evaluator-preparation-inventory")
    private = _root(private_output_root)
    _inventory(private, PRIVATE_FILES)
    paths = {
        "policy": private / "evaluation/access_policy.json",
        "sealed": private / "evaluation/sealed_evaluation_manifest.json",
        "held_out": private / "evaluation/held_out_support_records.jsonl",
    }
    expected_files = {
        "policy": "evaluation/access_policy.json",
        "sealed": "evaluation/sealed_evaluation_manifest.json",
        "held_out": "evaluation/held_out_support_records.jsonl",
    }
    captured = {name: _read(paths[name]) for name in ("policy", "sealed")}
    _require(all(_hash(captured[name]) == commitments.private_output_hashes[expected_files[name]]
                 for name in captured), "evaluator-preparation-output-changed")
    try:
        policy = _typed(EvaluationAccessPolicy, captured["policy"])
        sealed = _typed(SealedEvaluationManifest, captured["sealed"])
        validate_manifest_hash(sealed)
        development, evaluation = _root(private / "development"), _root(private / "evaluation")
        _require(_root(policy.authoring_root) == development and _root(policy.evaluation_root) == evaluation,
                 "evaluator-preparation-private-admission")
        _require(policy.access_policy_version == commitments.isolation.access_policy_version,
                 "evaluator-preparation-private-admission")
        _require(sealed.manifest_hash == commitments.isolation.sealed_manifest_hash,
                 "evaluator-preparation-private-admission")
        _require(sealed.grouping_policy_version == commitments.isolation.grouping_policy_version and
                 sealed.split_policy_version == commitments.isolation.split_policy_version,
                 "evaluator-preparation-private-admission")
        isolation_engine.authorize_artifact_access(IsolationRole.EVALUATOR, paths["held_out"], policy)
    except (EvaluatorPreparationError, ValidationError, IsolationError, ValueError, TypeError, KeyError, OSError):
        raise EvaluatorPreparationError("evaluator-preparation-private-admission") from None
    captured["held_out"] = _read(paths["held_out"])
    _require(_hash(captured["held_out"]) == commitments.private_output_hashes[expected_files["held_out"]]
             and _hash(captured["held_out"]) == sealed.artifact_hashes.get("held_out_support_records.jsonl"),
             "evaluator-preparation-output-changed")
    try:
        held_out = [_typed(SupportRecord, line) for line in captured["held_out"].splitlines()]
        record_ids, query_ids = [record.record_id for record in held_out], [record.query_id for record in held_out]
        _require(record_ids == sorted(record_ids) == sealed.held_out_record_ids,
                 "evaluator-preparation-private-admission")
        _require(len(query_ids) == len(set(query_ids)) and sorted(query_ids) == sealed.held_out_query_ids,
                 "evaluator-preparation-private-admission")
        _require(len(held_out) == commitments.isolation.held_out_count,
                 "evaluator-preparation-private-admission")
        _require(not any(record.exposed_to_authoring for record in held_out),
                 "evaluator-preparation-private-admission")
    except (EvaluatorPreparationError, ValidationError, IsolationError, ValueError, TypeError, KeyError, OSError):
        raise EvaluatorPreparationError("evaluator-preparation-private-admission") from None
    _inventory(private, PRIVATE_FILES)
    _require(all(_read(paths[name]) == captured[name] for name in paths),
             "evaluator-preparation-output-changed")


def main():
    """Owner command: paths are environment inputs and never diagnostics."""
    try:
        mode = os.environ["DOCSPECTRA_EVALUATOR_MODE"]
        if mode == "project":
            result = project_retained_s019_inputs(
                retained_lock_path=os.environ["DOCSPECTRA_EVALUATOR_RETAINED_LOCK"],
                retained_root=os.environ["DOCSPECTRA_EVALUATOR_RETAINED_ROOT"],
                immutable_policy_path=os.environ["DOCSPECTRA_EVALUATOR_IMMUTABLE_POLICY"],
                evaluator_repository=os.environ["DOCSPECTRA_EVALUATOR_RA_REPOSITORY"],
                request_path=os.environ["DOCSPECTRA_EVALUATOR_REQUEST"],
                exposure_path=os.environ["DOCSPECTRA_EVALUATOR_EXPOSURE"],
                provider_path=os.environ["DOCSPECTRA_EVALUATOR_PROVIDER"],
                image_receipt_path=os.environ["DOCSPECTRA_EVALUATOR_IMAGE_RECEIPT"],
                dependency_lock_path=os.environ["DOCSPECTRA_EVALUATOR_DEPENDENCY_LOCK"],
                source_root=os.environ["DOCSPECTRA_EVALUATOR_SOURCE"],
                expected_request_sha256=os.environ["DOCSPECTRA_EVALUATOR_REQUEST_SHA256"],
                expected_source_commit=os.environ["DOCSPECTRA_EVALUATOR_SOURCE_COMMIT"],
                expected_source_docs_tree=os.environ["DOCSPECTRA_EVALUATOR_SOURCE_DOCS_TREE"],
            )
            print(json.dumps(result, sort_keys=True))
            return 0
        arguments = dict(source_root=os.environ["DOCSPECTRA_EVALUATOR_SOURCE"],
                         private_output_root=os.environ["DOCSPECTRA_EVALUATOR_OUTPUT"],
                         public_root=os.environ["DOCSPECTRA_EVALUATOR_PUBLIC"],
                         expected_request_sha256=os.environ["DOCSPECTRA_EVALUATOR_REQUEST_SHA256"])
        if mode == "prepare":
            manifest = prepare_evaluator_inputs(**arguments)
        elif mode == "validate":
            manifest = validate_evaluator_inputs(**arguments,
                expected_manifest_hash=os.environ["DOCSPECTRA_EVALUATOR_MANIFEST_HASH"])
        else:
            raise EvaluatorPreparationError("evaluator-preparation-command-mode")
        print(json.dumps({"status": manifest.status, "manifest_hash": manifest.manifest_hash}))
        return 0
    except KeyError:
        print('{"error":"evaluator-preparation-command-environment"}')
        return 2
    except EvaluatorPreparationError as error:
        print(json.dumps({"error": str(error)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
