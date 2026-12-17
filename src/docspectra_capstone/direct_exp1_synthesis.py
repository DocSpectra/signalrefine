"""EXP-1d synthesis stage (S031): a fixed answering model over retrieved passages.

Adds the ``synthesize`` step to the chain refine -> retrieve -> synthesize ->
judge without touching the first two. For every completed EXP-1b slot the
stage reads the flat retriever's ``best_passage_v1`` answer (the <= 1 500
character, three-passage extract with ``answer_provenance`` that S025
published) and asks one fixed local model, through the capsule's Ollama
relay with the same observed-identity admission as authoring
(``run_personal_inference``), for a short answer to the evaluator-only
question. A second arm (``no_context_v1``) asks the same model the question
alone, once per seed, and bounds the retrieval contribution.

Isolation: the host mounts only the flat ``generated_answers.v1.jsonl`` files
and ``questions.json`` into one input root (``slots/<slot>/...`` and
``questions.json``); the stage refuses any other file under that root
(``answers.json`` in particular), so gold text cannot enter a prompt. The
graph provider's outputs are never mounted.

Outputs (``<campaign>/synthesis/``): ``<slot>/synthesized_answers.v1.jsonl``
with the fixed row shape, one journalled model call per query under
``<slot>/calls/<query_id>/``, and a self-hashed ``synthesis-manifest.json``
with one entry per (slot, arm). Nothing here consumes a registry, receipt
chain, run card, or launcher lifecycle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from docspectra_capstone.artifacts import finalize_manifest, sha256_file, validate_manifest_hash, write_json
from docspectra_capstone.contracts.direct_exp1 import (
    DIRECT_EXP1_IDS, DIRECT_EXP1_SEEDS, DIRECT_EXP2_ELASTICSEARCH_ID, DIRECT_EXP2_VSCODE_ID,
    direct_exp1_conditions,
)
from docspectra_capstone.contracts.execution import (
    DataClassification, InferenceRequest, StructuredOutputObjectSchema,
    StructuredOutputStringProperty,
)
from docspectra_capstone.execution.interfaces import InferenceBackend
from docspectra_capstone.execution.personal import (
    PersonalInferenceError, load_model_policy, load_personal_profile, run_personal_inference,
)
from docspectra_capstone.leakage import validate_no_evaluation_leakage

EXPERIMENT_ID = "E-EXP1d-argo-historical-v1"
ROWS_SCHEMA = "docspectra.direct_exp1_synthesized_answers.v1"
MANIFEST_SCHEMA = "docspectra.direct_exp1_synthesis_manifest.v1"
BUNDLE_SCHEMA = "docspectra.synthesis_prompt_bundle.v1"
PROMPT_ID = "exp1d_synthesis_prompt_v1"
CORPUS_PROMPT_ID = "exp1d_synthesis_prompt_v2"
CORPUS_NAMES = {"elasticsearch_docs": "Elasticsearch", "vscode_docs": "VS Code"}
CAMPAIGN_CORPORA = {DIRECT_EXP2_ELASTICSEARCH_ID: "elasticsearch_docs", DIRECT_EXP2_VSCODE_ID: "vscode_docs",
                    "E-EXP-S061-elasticsearch-v1": "elasticsearch_docs", "E-EXP-S061-vscode-v1": "vscode_docs"}
RETRIEVED_ARM = "retrieved_passages_v1"
NO_CONTEXT_ARM = "no_context_v1"
ARMS = (RETRIEVED_ARM, NO_CONTEXT_ARM)
SOURCE_ANSWER_POLICY = "best_passage_v1"
SOURCE_PROVIDER = "rag_lexical_topk"
ROW_KEYS = ("query_id", "synthesized_answer", "context_policy", "source_answer_sha256", "answer_provenance",
            "model_digest", "prompt_hash", "input_tokens", "output_tokens", "latency_ms")
PROVENANCE_KEYS = ("doc_id", "section_heading", "passage_index", "char_start", "char_end")
# Fixed per-slot budget (S031 Fixed decisions): 32 calls, 1 800 000 ms of model
# runtime, 2 700 s of wall time. The per-call admission lives in the budget policy.
SLOT_BUDGET = {"calls": 32, "max_model_runtime_ms": 1_800_000, "wall_seconds": 2_700}
# S023: the S031 budget is one call per evaluator question (32 on Argo CD); on a
# corpus with N retained questions the slot budget is the same budget per
# question, scaled by ceil(N / 32) on the runtime and wall limits and N on the
# call count (the per-call admission is unchanged).
SLOT_BUDGET_QUERY_COUNT = 32


def slot_budget_for(query_count: int) -> dict:
    factor = -(-query_count // SLOT_BUDGET_QUERY_COUNT)
    return {"calls": query_count, "max_model_runtime_ms": SLOT_BUDGET["max_model_runtime_ms"] * factor,
            "wall_seconds": SLOT_BUDGET["wall_seconds"] * factor}
MAX_OUTPUT_TOKENS = 256
QUESTIONS_FILE = "questions.json"
ANSWERS_FILE = "generated_answers.v1.jsonl"
OUTPUT_FILE = "synthesized_answers.v1.jsonl"
MANIFEST_FILE = "synthesis-manifest.json"
# S038: EXP-4 (the link-policy arms) is admitted beside EXP-1/1b/1o/3; S047: the nofaq re-authoring (E-EXP1o-argo-nofaq-v1).
# S023: the EXP-2 corpora (E-EXP2-<corpus>-historical-v1) beside the Argo ids.
# S051a: the EXP-5 ids (the VS Code campaign and the docstyle fixture).
SLOT_PATTERN = re.compile(r"^(?P<experiment>E-EXP(?:1[bo]?|3|4)-argo-(?:historical|nofaq)-v1|E-EXP2L?-(?:elasticsearch|vscode|fixture)-historical-v[12]"
                          r"|E-EXP5-(?:vscode|fixture)-metric-families-v1|E-EXP-S061-(?:argo|elasticsearch|vscode)-v1)"
                          r"-(?P<seed>\d+)-(?P<condition>[a-z_]+)$")
OUTPUT_SCHEMA = StructuredOutputObjectSchema(properties={"answer": StructuredOutputStringProperty()}, required=["answer"])


class DirectExp1SynthesisError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_dir(path: Path, code: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise DirectExp1SynthesisError(f"{code}:{path}")
    return path.resolve(strict=True)


def _require_file(path: Path, code: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise DirectExp1SynthesisError(f"{code}:{path}")
    return path.resolve(strict=True)


def load_prompt_bundle(path: Path) -> dict:
    bundle = json.loads(_require_file(path, "direct-exp1-synthesis-prompt-bundle").read_bytes())
    if (type(bundle) is not dict or bundle.get("schema_version") != BUNDLE_SCHEMA
            or bundle.get("prompt_id") not in (PROMPT_ID, CORPUS_PROMPT_ID)):
        raise DirectExp1SynthesisError("direct-exp1-synthesis-prompt-bundle-shape")
    policies = bundle.get("context_policies")
    if (type(policies) is not dict or set(policies) != set(ARMS)
            or any(type(policy) is not dict or type(policy.get("template")) is not str for policy in policies.values())
            or "{question}" not in policies[RETRIEVED_ARM]["template"]
            or "{passages}" not in policies[RETRIEVED_ARM]["template"]
            or "{question}" not in policies[NO_CONTEXT_ARM]["template"]
            or "{passages}" in policies[NO_CONTEXT_ARM]["template"]):
        raise DirectExp1SynthesisError("direct-exp1-synthesis-prompt-bundle-shape")
    # The templates name no gold answers, metrics, or evaluator artifacts.
    for arm in ARMS:
        template = policies[arm]["template"]
        if bundle["prompt_id"] == CORPUS_PROMPT_ID and (
            not template.startswith("You answer a question about the {corpus} documentation")
            or template.count("{corpus}") != 1
        ):
            raise DirectExp1SynthesisError("direct-exp1-synthesis-prompt-corpus-template")
        validate_no_evaluation_leakage(template, location=f"synthesis.prompt.{arm}")
    bundle["bundle_sha256"] = sha256_file(path)
    return bundle


def admit_input_root(input_root: Path) -> tuple[Path, dict[str, Path]]:
    """Admit the mounted input root: ``questions.json`` plus ``slots/<slot>/generated_answers.v1.jsonl`` only.

    Any other file (``answers.json``, ``support.json``, a graph provider's
    output, an evaluator root) is refused before a prompt is rendered.
    """
    root = _require_dir(input_root, "direct-exp1-synthesis-input-root")
    questions: Path | None = None
    slots: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise DirectExp1SynthesisError(f"direct-exp1-synthesis-input-symlink:{relative.as_posix()}")
        if path.is_dir():
            continue
        parts = relative.parts
        if parts == (QUESTIONS_FILE,):
            questions = path
        elif len(parts) == 3 and parts[0] == "slots" and parts[2] == ANSWERS_FILE and SLOT_PATTERN.match(parts[1]):
            slots[parts[1]] = path
        else:
            raise DirectExp1SynthesisError(f"direct-exp1-synthesis-input-forbidden:{relative.as_posix()}")
    if questions is None:
        raise DirectExp1SynthesisError("direct-exp1-synthesis-questions-missing")
    if not slots:
        raise DirectExp1SynthesisError("direct-exp1-synthesis-slots-missing")
    return questions, slots


def parse_slot(slot: str) -> tuple[str, int, str]:
    match = SLOT_PATTERN.match(slot)
    if match is None or match["experiment"] not in DIRECT_EXP1_IDS:
        raise DirectExp1SynthesisError(f"direct-exp1-synthesis-slot-id:{slot}")
    seed, condition = int(match["seed"]), match["condition"]
    if seed not in DIRECT_EXP1_SEEDS or condition not in direct_exp1_conditions(match["experiment"]):
        raise DirectExp1SynthesisError(f"direct-exp1-synthesis-slot-id:{slot}")
    return match["experiment"], seed, condition


def load_questions(path: Path, *, corpus: str | None = None) -> dict[str, str]:
    rows = json.loads(path.read_bytes())
    if (type(rows) is not list or not rows
            or any(type(r) is not dict or type(r.get("query_id")) is not str or type(r.get("question_text")) is not str
                   for r in rows)):
        raise DirectExp1SynthesisError("direct-exp1-synthesis-questions-shape")
    questions = {row["query_id"]: row["question_text"] for row in rows}
    if len(questions) != len(rows):
        raise DirectExp1SynthesisError("direct-exp1-synthesis-questions-duplicate")
    if corpus is not None and any(row.get("corpus_id") != corpus for row in rows):
        raise DirectExp1SynthesisError("direct-exp1-synthesis-questions-corpus")
    return questions


def load_source_answers(path: Path, questions: dict[str, str]) -> dict[str, dict]:
    """Read one flat-retriever answer file; every query must carry one ``best_passage_v1`` row."""
    rows: dict[str, dict] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        provenance = row.get("answer_provenance")
        if (type(row) is not dict or row.get("answer_policy") != SOURCE_ANSWER_POLICY
                or type(row.get("generated_answer")) is not str or type(row.get("query_id")) is not str
                or type(provenance) is not list
                or any(type(p) is not dict or tuple(sorted(p)) != tuple(sorted(PROVENANCE_KEYS)) for p in provenance)):
            raise DirectExp1SynthesisError(f"direct-exp1-synthesis-source-row:{path.name}:{number}")
        if row["query_id"] in rows:
            raise DirectExp1SynthesisError(f"direct-exp1-synthesis-source-duplicate:{row['query_id']}")
        rows[row["query_id"]] = row
    if set(rows) != set(questions):
        raise DirectExp1SynthesisError(f"direct-exp1-synthesis-source-coverage:{path}")
    return rows


def render_passages(source_row: dict) -> str:
    """``exp1d_passages_v1``: provenance headings in document order, then the passage text."""
    lines = []
    for index, item in enumerate(source_row["answer_provenance"], 1):
        heading = item["section_heading"] if item["section_heading"] else "(no section heading)"
        lines.append(f"{index}. {item['doc_id']} - {heading}")
    lines.append(source_row["generated_answer"])
    return "\n".join(lines)


def render_prompt(bundle: dict, arm: str, question: str, source_row: dict | None, *, corpus: str | None = None) -> str:
    template = bundle["context_policies"][arm]["template"]
    if bundle["prompt_id"] == CORPUS_PROMPT_ID:
        if corpus not in CORPUS_NAMES:
            raise DirectExp1SynthesisError("direct-exp1-synthesis-corpus-required")
        template = template.replace("{corpus}", CORPUS_NAMES[corpus], 1)
        values = {"question": question}
        if arm == RETRIEVED_ARM:
            if source_row is None:
                raise DirectExp1SynthesisError("direct-exp1-synthesis-passages-required")
            values["passages"] = render_passages(source_row)
        return re.sub(r"\{(question|passages)\}", lambda match: values[match[1]], template)
    if arm == RETRIEVED_ARM:
        if source_row is None:
            raise DirectExp1SynthesisError("direct-exp1-synthesis-passages-required")
        return template.replace("{question}", question).replace("{passages}", render_passages(source_row))
    return template.replace("{question}", question)


def parse_answer(output_text: str) -> str | None:
    """Return the ``answer`` string of exactly one JSON object, or None when the output is not that."""
    try:
        decoded = json.loads(output_text)
    except (json.JSONDecodeError, RecursionError):
        return None
    if type(decoded) is not dict or set(decoded) != {"answer"} or type(decoded["answer"]) is not str:
        return None
    return decoded["answer"]


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def _canonical_line(row: dict) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read_synthesized_rows(path: Path) -> list[dict]:
    """Read a synthesized-answers file, refusing rows that depart from the fixed shape."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (type(row) is not dict or tuple(sorted(row)) != tuple(sorted(ROW_KEYS))
                or row["context_policy"] not in ARMS or type(row["synthesized_answer"]) is not str
                or type(row["answer_provenance"]) is not list or type(row["prompt_hash"]) is not str):
            raise DirectExp1SynthesisError(f"direct-exp1-synthesis-row-invalid:{number}")
        rows.append(row)
    return rows


def synthesize_arm(*, arm: str, directory: Path, questions: dict[str, str], source_rows: dict[str, dict] | None,
                   bundle: dict, profile, policy, budget_policy_path: Path, allow_live_ollama: bool,
                   backend: InferenceBackend | None, context: dict) -> dict:
    """Run one (slot, arm): one journalled call per question under the per-slot budget; write the rows file."""
    slot_budget = slot_budget_for(len(questions))
    directory.mkdir(parents=True, exist_ok=True)
    calls_root = directory / "calls"
    calls_root.mkdir(exist_ok=True)
    started_wall = time.monotonic()
    rows: list[dict] = []
    runtime_ms = 0.0
    parse_failures = 0
    status = "completed"
    stop_reason = None
    for query_id in sorted(questions):
        elapsed = time.monotonic() - started_wall
        if len(rows) >= slot_budget["calls"]:
            status, stop_reason = "budget_exhausted", "calls"
            break
        if runtime_ms > slot_budget["max_model_runtime_ms"]:
            status, stop_reason = "budget_exhausted", "max_model_runtime_ms"
            break
        if elapsed > slot_budget["wall_seconds"]:
            status, stop_reason = "budget_exhausted", "wall_seconds"
            break
        source_row = source_rows[query_id] if source_rows is not None else None
        prompt = render_prompt(bundle, arm, questions[query_id], source_row, corpus=context.get("corpus_id"))
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        request = InferenceRequest(
            request_id=f"{context['directory']}:{arm}:{query_id}", prompt=prompt, model_policy_id=policy.policy_id,
            estimated_input_tokens=_estimate_tokens(prompt), max_output_tokens=min(policy.max_output_tokens, MAX_OUTPUT_TOKENS),
            data_classification=DataClassification.REPOSITORY_INTERNAL, structured_output_schema=OUTPUT_SCHEMA)
        try:
            result = run_personal_inference(
                profile=profile, policy=policy, budget_policy_path=budget_policy_path, request=request,
                output_dir=calls_root / query_id, allow_live_ollama=allow_live_ollama, run_allows_cloud=False,
                backend=backend,
                request_identity_context={**context, "arm": arm, "query_id": query_id, "prompt_hash": prompt_hash,
                                          "prompt_id": bundle["prompt_id"], "role": "exp1d_synthesis"},
                wall_time_limit_seconds=slot_budget["wall_seconds"])
        except PersonalInferenceError as error:
            status, stop_reason = "failed", f"{query_id}: {error}"
            break
        response = result.response
        answer = parse_answer(response.output_text)
        if answer is None:
            parse_failures += 1
            answer = ""
        runtime_ms += float(response.latency_ms)
        rows.append({
            "query_id": query_id, "synthesized_answer": answer, "context_policy": arm,
            "source_answer_sha256": (hashlib.sha256(source_row["generated_answer"].encode("utf-8")).hexdigest()
                                     if source_row is not None else None),
            "answer_provenance": list(source_row["answer_provenance"]) if source_row is not None else [],
            "model_digest": response.observed_model_digest or f"{response.provider}:{response.model_revision}",
            "prompt_hash": prompt_hash, "input_tokens": int(response.input_tokens),
            "output_tokens": int(response.output_tokens), "latency_ms": float(response.latency_ms)})
    output = directory / OUTPUT_FILE
    payload = "".join(_canonical_line(row) + "\n" for row in rows)
    output.write_text(payload, encoding="utf-8", newline="\n")
    provenance = {"provider": policy.backend.value, "model_id": policy.model_name,
                  "model_revision": policy.model_revision, "prompt_version": bundle["prompt_id"],
                  "context_policy": arm, "temperature": policy.temperature, "top_p": policy.top_p,
                  "seed": policy.seed, "max_tokens": min(policy.max_output_tokens, MAX_OUTPUT_TOKENS)}
    return {"arm": arm, "directory": context["directory"], "output": str(output),
            "output_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(), "row_count": len(rows),
            "calls": len(rows), "parse_failures": parse_failures, "model_runtime_ms": runtime_ms,
            "wall_seconds": time.monotonic() - started_wall, "status": status, "stop_reason": stop_reason,
            "provider_provenance": provenance, "completed_at": _now()}


def _entry_key(entry: dict) -> tuple[str, str]:
    return entry["directory"], entry["arm"]


def run_synthesis(*, input_root: Path, output_root: Path, model_policy_path: Path, profile_path: Path,
                  budget_policy_path: Path, prompt_bundle_path: Path, arms: Sequence[str] = ARMS,
                  selected_slots: Sequence[str] | None = None, resume: bool = False,
                  allow_live_ollama: bool = True, backend: InferenceBackend | None = None,
                  corpus: str | None = None) -> dict:
    output = _require_dir(output_root, "direct-exp1-synthesis-output-root")
    questions_path, slot_files = admit_input_root(input_root)
    bundle = load_prompt_bundle(prompt_bundle_path)
    corrected = bundle["prompt_id"] == CORPUS_PROMPT_ID
    if corrected:
        if corpus not in CORPUS_NAMES:
            raise DirectExp1SynthesisError("direct-exp1-synthesis-corpus-required")
        if {CAMPAIGN_CORPORA.get(parse_slot(slot)[0]) for slot in slot_files} != {corpus}:
            raise DirectExp1SynthesisError("direct-exp1-synthesis-corpus-campaign")
    elif corpus is not None:
        raise DirectExp1SynthesisError("direct-exp1-synthesis-corpus-requires-v2")
    policy = load_model_policy(_require_file(model_policy_path, "direct-exp1-synthesis-model-policy"))
    profile = load_personal_profile(_require_file(profile_path, "direct-exp1-synthesis-profile"))
    budget = _require_file(budget_policy_path, "direct-exp1-synthesis-budget")
    if policy.max_attempts != 1:
        raise DirectExp1SynthesisError("direct-exp1-synthesis-policy-attempts")
    if any(arm not in ARMS for arm in arms):
        raise DirectExp1SynthesisError("direct-exp1-synthesis-arm-unknown")
    questions = load_questions(questions_path, corpus=corpus)
    slots = sorted(slot_files)
    if selected_slots:
        unknown = sorted(set(selected_slots) - set(slots))
        if unknown:
            raise DirectExp1SynthesisError(f"direct-exp1-synthesis-slot-unavailable:{','.join(unknown)}")
        slots = [slot for slot in slots if slot in set(selected_slots)]
    candidate_experiments = {parse_slot(slot)[0] for slot in slots}
    if len(candidate_experiments) != 1:
        raise DirectExp1SynthesisError("direct-exp1-synthesis-mixed-experiments")
    manifest_path = output / MANIFEST_FILE
    manifest = {"schema_version": MANIFEST_SCHEMA, "experiment_id": EXPERIMENT_ID,
                "candidate_experiment_id": next(iter(candidate_experiments)),
                "prompt_id": bundle["prompt_id"], "prompt_bundle_sha256": bundle["bundle_sha256"],
                "passage_rendering": bundle.get("passage_rendering"),
                "model_policy": {**policy.model_dump(mode="json"), "policy_sha256": sha256_file(model_policy_path)},
                "budget_policy_sha256": sha256_file(budget), "slot_budget": slot_budget_for(len(questions)),
                "questions_sha256": sha256_file(questions_path), "query_count": len(questions),
                "arms": list(ARMS), "entries": [], "started_at": _now()}
    if corrected:
        manifest.update(corpus_id=corpus, profile_sha256=sha256_file(profile_path),
                        source_answers_sha256={slot: sha256_file(path) for slot, path in sorted(slot_files.items())})
    existing: dict[tuple[str, str], dict] = {}
    if manifest_path.is_file():
        if not resume:
            raise DirectExp1SynthesisError("direct-exp1-synthesis-output-root-exists")
        previous = json.loads(manifest_path.read_bytes())
        validate_manifest_hash(previous)
        # The resumed root must be the same experiment: same prompt bundle,
        # policy, and questions; a completed entry is adopted only when its
        # file still hashes to the manifest value and, for the retrieved arm,
        # its source answers are the mounted ones (S029 FIX-5).
        if (previous.get("prompt_bundle_sha256") != bundle["bundle_sha256"]
                or previous.get("model_policy", {}).get("policy_sha256") != manifest["model_policy"]["policy_sha256"]
                or previous.get("questions_sha256") != manifest["questions_sha256"]):
            raise DirectExp1SynthesisError("direct-exp1-synthesis-resume-identity")
        if corrected and any(previous.get(key) != manifest[key] for key in (
            "corpus_id", "candidate_experiment_id", "source_answers_sha256", "profile_sha256",
            "model_policy", "budget_policy_sha256", "slot_budget",
        )):
            raise DirectExp1SynthesisError("direct-exp1-synthesis-resume-identity")
        manifest["started_at"] = previous.get("started_at", manifest["started_at"])
        manifest["resumed_at"] = _now()
        for entry in previous["entries"]:
            path = output / entry["directory"] / OUTPUT_FILE
            if entry["status"] != "completed" or not path.is_file() or \
                    hashlib.sha256(path.read_bytes()).hexdigest() != entry["output_sha256"]:
                continue
            if entry["arm"] == RETRIEVED_ARM and (entry["slot"] not in slot_files
                                                 or sha256_file(slot_files[entry["slot"]]) != entry["source_answers_sha256"]):
                raise DirectExp1SynthesisError(f"direct-exp1-synthesis-resume-source:{entry['directory']}")
            existing[_entry_key(entry)] = entry
    # Entries outside this invocation's slot/arm selection are carried forward
    # unchanged so a filtered resume never drops completed entries.
    selected_keys = ({(slot, RETRIEVED_ARM) for slot in slots} if RETRIEVED_ARM in arms else set()) | (
        {(f"no-context-{seed}", NO_CONTEXT_ARM) for seed in sorted({parse_slot(s)[1] for s in slots})}
        if NO_CONTEXT_ARM in arms else set())
    entries: list[dict] = [entry for key, entry in existing.items() if key not in selected_keys]

    def publish() -> None:
        manifest["entries"] = sorted(entries, key=_entry_key)
        manifest["completed_entries"] = sum(1 for e in entries if e["status"] == "completed")
        manifest["updated_at"] = _now()
        write_json(manifest_path, finalize_manifest(manifest))

    common = {"experiment_id": EXPERIMENT_ID, "prompt_bundle_sha256": bundle["bundle_sha256"],
              "model_policy_id": policy.policy_id}
    if corrected:
        common["corpus_id"] = corpus
        if not manifest_path.is_file():
            publish()
    if RETRIEVED_ARM in arms:
        for slot in slots:
            _, seed, condition = parse_slot(slot)
            entry = existing.get((slot, RETRIEVED_ARM))
            if entry is None:
                source_rows = load_source_answers(slot_files[slot], questions)
                entry = synthesize_arm(
                    arm=RETRIEVED_ARM, directory=output / slot, questions=questions, source_rows=source_rows,
                    bundle=bundle, profile=profile, policy=policy, budget_policy_path=budget,
                    allow_live_ollama=allow_live_ollama, backend=backend,
                    context={**common, "directory": slot, "slot": slot, "seed": seed, "condition": condition})
                entry.update({"slot": slot, "seed": seed, "condition": condition,
                              "source_answers_sha256": sha256_file(slot_files[slot]), "source_provider": SOURCE_PROVIDER})
            entries.append(entry)
            publish()
    if NO_CONTEXT_ARM in arms:
        seeds = sorted({parse_slot(slot)[1] for slot in slots})
        for seed in seeds:
            directory = f"no-context-{seed}"
            entry = existing.get((directory, NO_CONTEXT_ARM))
            if entry is None:
                entry = synthesize_arm(
                    arm=NO_CONTEXT_ARM, directory=output / directory, questions=questions, source_rows=None,
                    bundle=bundle, profile=profile, policy=policy, budget_policy_path=budget,
                    allow_live_ollama=allow_live_ollama, backend=backend,
                    context={**common, "directory": directory, "slot": None, "seed": seed, "condition": None})
                entry.update({"slot": None, "seed": seed, "condition": None, "source_answers_sha256": None,
                              "source_provider": None})
            entries.append(entry)
            publish()
    publish()
    incomplete = [e for e in entries if e["status"] != "completed"]
    return {"status": "completed" if not incomplete else "incomplete", "manifest": str(manifest_path),
            "entries": len(entries), "incomplete": [[e["directory"], e["arm"], e["status"], e["stop_reason"]] for e in incomplete],
            "calls": sum(e["calls"] for e in entries), "parse_failures": sum(e["parse_failures"] for e in entries)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synthesize-direct-exp1", allow_abbrev=False)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-policy", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--budget-policy", type=Path, required=True)
    parser.add_argument("--prompt-bundle", type=Path, required=True)
    parser.add_argument("--corpus", choices=sorted(CORPUS_NAMES))
    parser.add_argument("--arm", action="append", choices=ARMS, default=None)
    parser.add_argument("--slot", action="append", default=None, help="restrict the retrieved arm to these slots")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        result = run_synthesis(
            input_root=arguments.input_root, output_root=arguments.output_root,
            model_policy_path=arguments.model_policy, profile_path=arguments.profile,
            budget_policy_path=arguments.budget_policy, prompt_bundle_path=arguments.prompt_bundle,
            arms=arguments.arm or ARMS, selected_slots=arguments.slot, resume=arguments.resume, corpus=arguments.corpus)
    except Exception as error:  # noqa: BLE001 - the failure record is the deliverable
        import traceback
        failure = {"status": "failed", "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc(), "recorded_at": _now()}
        try:
            write_json(Path(arguments.output_root) / "synthesis-failure.json", failure)
        except OSError:
            pass
        print(json.dumps({"status": "failed", "error": failure["error"]}), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
