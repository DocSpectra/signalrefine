"""S058b step 2: the review judges.

- **Judge B** (``gemma4:12b``) and the **calibration-only judge** (``qwen3:14b``) run bundle-only
  through ``capsule_ollama_bridge`` (the relay at ``127.0.0.1:11434``), as the top-level command
  ``review-judge``. The settings come from ``review_stage_v1.json`` (seed, temperature 0, ``num_ctx``,
  ``num_predict``, ``think: false``, JSON structured output against the decision schema, timeout).
  Each bundle is first cut to the role's character budget under the envelope's priority order. The
  digest is checked before the first call; a prompt that fills the window (``prompt_eval_count`` at or
  above ``num_ctx - num_predict``) is recorded ``context_overflow``. Rows are appended to
  ``<stage>/judge_<role>.jsonl``; a row with the same prompt sha256 is adopted, never re-asked.
- **Judge A** (Opus 5.5, hosted) is not called from here. ``export_judge_a`` writes disjoint batches of
  bundles with the versioned prompt (with the mirror-search clause, or bundle-only for the calibration
  control) for fresh-context agent passes; ``import_judge_a`` schema-checks the returned decisions and
  records model id, effort and date. An optional ``checklist_proposal`` travels beside a decision; it
  is never a decision field and is shown only in the unblinded checklist pass.

A decision that fails the schema is recorded ``valid: false`` with its errors; it has no verdict, so
it cannot agree with anything and the item goes to the user.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import append_jsonl, canonical_json, read_json, read_jsonl, sha256_bytes, sha256_file, write_json
from docspectra_capstone.dataset_maker.review.envelope import DecisionSchema, ReviewError, fit
from docspectra_capstone.dataset_maker.review.schemas import schema_for

RELAY = "http://127.0.0.1:11434"
LOCAL_ROLES = {"judge_b": "judge_b", "calibration_qwen3": "calibration_judge"}
JUDGE_A_VARIANTS = ("search", "bundle_only")


def judge_file(stage_root: Path, role: str) -> Path:
    return stage_root / f"judge_{role}.jsonl"


def load_stage_config(path: Path, repo_root: Path) -> dict[str, Any]:
    """The stage config, with its prompt and every named decision schema checked against their hashes."""
    config = read_json(path)
    if config.get("schema_version") != "docspectra.review_stage_config.v1":
        raise ReviewError(f"stage-config-schema:{config.get('schema_version')}")
    prompt_path = repo_root / config["judge_prompt"]["path"]
    if sha256_file(prompt_path) != config["judge_prompt"]["sha256"]:
        raise ReviewError("judge-prompt-hash-mismatch")
    for schema_id, expected in config["decision_schemas"].items():
        if schema_for(schema_id).sha256() != expected:
            raise ReviewError(f"decision-schema-hash-mismatch:{schema_id}")
    config["_prompt_template"] = prompt_path.read_text(encoding="utf-8")
    config["_sha256"] = sha256_file(path)
    return config


def render_prompt(config: dict[str, Any], schema: DecisionSchema, bundle: dict[str, Any], search: bool) -> str:
    clause = config["judge_prompt"]["search_clause"] if search else ""
    # replace, never str.format: bundles carry braces
    return (config["_prompt_template"].replace("{search_clause}", clause)
            .replace("{decision_instructions}", schema.instructions)
            .replace("{bundle}", canonical_json(bundle)))


def parse_decision(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# --- local judges (Ollama through the bridge) -----------------------------------------------------------

def _observed_digest(model: str) -> str | None:
    with urllib.request.urlopen(f"{RELAY}/api/tags", timeout=30) as response:
        tags = json.loads(response.read().decode("utf-8"))
    return next((f"sha256:{row['digest']}" for row in tags.get("models", []) if row.get("name") == model), None)


def request_body(settings: dict[str, Any], schema: DecisionSchema, prompt: str) -> bytes:
    """The /api/chat body. Never key-sorted: the ``format`` schema's property order is the order the model
    fills the fields in, and the schema puts the reasoning before the verdict (E-EXP9 D2)."""
    return json.dumps({"model": settings["model"], "think": bool(settings["think"]), "stream": False,
                       "format": schema.json_schema, "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": settings["temperature"], "seed": settings["seed"],
                                   "num_ctx": settings["num_ctx"], "num_predict": settings["num_predict"]}},
                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _chat(settings: dict[str, Any], schema: DecisionSchema, prompt: str) -> tuple[str, dict[str, Any]]:
    body = request_body(settings, schema, prompt)
    request = urllib.request.Request(f"{RELAY}/api/chat", data=body, headers={"Content-Type": "application/json"}, method="POST")
    started = time.time()
    with urllib.request.urlopen(request, timeout=float(settings["timeout_seconds"])) as response:
        payload = json.loads(response.read().decode("utf-8"))
    text = ((payload.get("message") or {}).get("content") or "").strip()
    return text, {"seconds": round(time.time() - started, 1), "prompt_eval_count": payload.get("prompt_eval_count"),
                  "eval_count": payload.get("eval_count"), "done_reason": payload.get("done_reason")}


def run_local_judge(config: dict[str, Any], stage_root: Path, role: str, items: list[str] | None = None) -> dict[str, Any]:
    """Judge every bundle (or the listed item ids) with one local role; resumable by prompt sha256."""
    if role not in LOCAL_ROLES:
        raise ReviewError(f"judge-role:{role}")
    settings = config[LOCAL_ROLES[role]]
    observed = _observed_digest(settings["model"])
    if observed != settings["digest"]:
        raise ReviewError(f"judge-digest-mismatch:{role}:{observed}")
    bundles = read_jsonl(stage_root / "bundles.jsonl")
    if items is not None:
        wanted = set(items)
        bundles = [bundle for bundle in bundles if bundle["item_id"] in wanted]
        if len(bundles) != len(wanted):
            raise ReviewError(f"judge-items-unknown:{sorted(wanted - {b['item_id'] for b in bundles})[:3]}")
    out = judge_file(stage_root, role)
    done = {(row["item_id"], row["prompt_sha256"]) for row in read_jsonl(out)}
    counts = {"judged": 0, "adopted": 0, "invalid": 0, "cut": 0, "context_overflow": 0}
    for bundle in bundles:
        schema = schema_for(bundle["decision_schema"]["id"])
        fitted = fit(bundle, settings["bundle_char_budget"])
        prompt = render_prompt(config, schema, fitted, search=False)
        prompt_sha = sha256_bytes(prompt.encode("utf-8"))
        if (bundle["item_id"], prompt_sha) in done:
            counts["adopted"] += 1
            continue
        text, call = _chat(settings, schema, prompt)
        decision = parse_decision(text)
        errors = ["not-json"] if decision is None else schema.errors(decision)
        overflow = (call["prompt_eval_count"] or 0) >= settings["num_ctx"] - settings["num_predict"]
        row = {"item_id": bundle["item_id"], "stratum_key": bundle["stratum_key"], "role": role, "model": settings["model"],
               "digest": settings["digest"], "decision_schema": schema.schema_id, "prompt_id": config["judge_prompt"]["id"],
               "prompt_sha256": prompt_sha, "stage_config_sha256": config["_sha256"], "valid": not errors, "errors": errors,
               "decision": decision if not errors else None, "raw": None if not errors else text[:4000],
               "verdict": schema.verdict(decision) if not errors else None, "truncation": fitted["truncation"],
               "context_overflow": overflow, "response_sha256": sha256_bytes(text.encode("utf-8")), **call}
        append_jsonl(out, row)
        counts["judged"] += 1
        counts["invalid"] += int(bool(errors))
        counts["cut"] += int(fitted["truncation"]["cut"])
        counts["context_overflow"] += int(overflow)
    return {"role": role, "model": settings["model"], "bundles": len(bundles), **counts}


# --- judge A (hosted; export and import) ---------------------------------------------------------------

def export_judge_a(config: dict[str, Any], stage_root: Path, variant: str, items: list[str] | None = None) -> dict[str, Any]:
    """Disjoint batches of ``batch_size`` bundles, each self-contained (prompt text, schema, bundles)."""
    if variant not in JUDGE_A_VARIANTS:
        raise ReviewError(f"judge-a-variant:{variant}")
    bundles = read_jsonl(stage_root / "bundles.jsonl")
    if items is not None:
        wanted = set(items)
        bundles = [bundle for bundle in bundles if bundle["item_id"] in wanted]
    size = int(config["judge_a"]["batch_size"])
    root = stage_root / f"judge_a_{variant}"
    (root / "decisions").mkdir(parents=True, exist_ok=True)
    batches = []
    for start in range(0, len(bundles), size):
        chunk = bundles[start:start + size]
        name = f"batch-{start // size + 1:02d}"
        schema = schema_for(chunk[0]["decision_schema"]["id"])
        prompts = [{"item_id": b["item_id"], "prompt": render_prompt(config, schema, b, search=variant == "search")} for b in chunk]
        write_json(root / f"{name}.json", {"batch": name, "variant": variant, "decision_schema": schema.schema_id,
                                           "json_schema": schema.json_schema, "prompt_id": config["judge_prompt"]["id"],
                                           "items": prompts, "snapshots": {b["item_id"]: b["snapshots"] for b in chunk}})
        batches.append({"batch": name, "items": [b["item_id"] for b in chunk],
                        "prompt_sha256": [sha256_bytes(p["prompt"].encode("utf-8")) for p in prompts]})
    write_json(root / "export.json", {"variant": variant, "batch_size": size, "batches": batches,
                                      "stage_config_sha256": config["_sha256"], "judge": {k: config["judge_a"][k] for k in ("model", "effort")}})
    return {"variant": variant, "batches": len(batches), "items": len(bundles)}


def import_judge_a(config: dict[str, Any], stage_root: Path, variant: str, model: str, effort: str, date: str) -> dict[str, Any]:
    """Schema-check every returned decision (``decisions/<batch>.json``: ``[{item_id, decision, checklist_proposal?}]``)."""
    allowed = {config["judge_a"]["model"]: "primary", config["judge_a"]["fallback"]["model"]: "fallback"}
    if model not in allowed:
        raise ReviewError(f"judge-a-model:{model}")
    root = stage_root / f"judge_a_{variant}"
    export = read_json(root / "export.json")
    rows, missing = [], []
    for batch in export["batches"]:
        path = root / "decisions" / f"{batch['batch']}.json"
        if not path.is_file():
            missing.append(batch["batch"])
            continue
        returned = {row["item_id"]: row for row in read_json(path)}
        extra = set(returned) - set(batch["items"])
        if extra:
            raise ReviewError(f"judge-a-foreign-items:{batch['batch']}:{sorted(extra)[:3]}")
        for item_id, prompt_sha in zip(batch["items"], batch["prompt_sha256"]):
            answer = returned.get(item_id)
            schema = schema_for(read_json(root / f"{batch['batch']}.json")["decision_schema"])
            decision = None if answer is None else answer.get("decision")
            errors = ["missing"] if answer is None else schema.errors(decision)
            rows.append({"item_id": item_id, "role": f"judge_a_{variant}", "model": model, "identity": allowed[model],
                         "effort": effort, "date": date, "batch": batch["batch"], "decision_schema": schema.schema_id,
                         "prompt_sha256": prompt_sha, "stage_config_sha256": config["_sha256"], "valid": not errors,
                         "errors": errors, "decision": decision if not errors else None,
                         "verdict": schema.verdict(decision) if not errors else None,
                         "checklist_proposal": (answer or {}).get("checklist_proposal") if variant == "search" else None})
    if missing:
        raise ReviewError(f"judge-a-batches-missing:{missing}")
    out = judge_file(stage_root, f"a_{variant}")
    out.write_bytes(b"".join(canonical_json(row).encode("utf-8") + b"\n" for row in rows))
    write_json(stage_root / ("judge_a_identity.json" if variant == "search" else f"judge_a_identity.{variant}.json"),
               {"model": model, "identity": allowed[model], "effort": effort, "date": date, "variant": variant,
                "batch_size": export["batch_size"], "prompt_id": config["judge_prompt"]["id"],
                "prompt_sha256": config["judge_prompt"]["sha256"], "replayable": False})
    return {"variant": variant, "items": len(rows), "invalid": sum(1 for row in rows if not row["valid"])}
