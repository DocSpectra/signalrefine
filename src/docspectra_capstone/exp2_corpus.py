"""S023 (EXP-2): a CIKM processed corpus as a direct-lane evaluator carrier.

One corpus is a configuration, a source pin and a carrier, not code. This
module owns the conversion (``convert-exp2-carrier``, a capsule command with
no model call and no network) and the carrier's admission at the evaluator
phase:

* the corpus identity block of an ``E-EXP2-`` configuration
  (``validate_corpus_identity_block``): the CIKM provenance lock's source
  entry (repository, branch, docs root, locked commit), the export mapping
  (``corpus_root_mapping``: the source docs root maps under ``docs/`` in
  every candidate export) and the corpus's own FAQ pattern list (the
  ``faq_patterns`` of its CIKM config, declared on every request as
  ``cikm_faq_pattern_v2``);
* the page rule every id joins under: ``.md`` files under the docs root,
  ``cikm_flat_path_sha1_lower_v1`` ids (S044), ``cikm_faq_pattern_v2``
  exclusion (the FAQ patterns on the lowercased path or file name, ``faq`` in
  any path part, ``_``-prefixed directories other than ``_sources``) --
  the CIKM exporter's rule and Retrieval Arena's, reproduced here so the
  carrier proves every support id joins a page before any authoring;
* the question hygiene (E-S047, ``exp2_question_hygiene_v1``): exact
  duplicate question texts (the first kept), questions with at most two
  landing terms under ``tokenised_content_words_v1``, questions whose gold
  answer's first 60 characters occur verbatim on a support page, and
  questions without a ``supported`` audit row are removed, never rewritten;
  every removal is listed by id and rule;
* the pre-registered landing split (E-S046b): for every retained question
  the tokenised landing over the FAQ-free page set (the rule of the
  repo-search reader: the question's content words as a set, files ranked by
  matched-word count, the best line, the id; ten files) and the rank of the
  first support page among them -- ``none`` / ``rank_1`` / ``rank_2_10``;
* the carrier itself: the CIKM files verbatim (questions, answers, the
  support audit, the dataset manifest), the projected ``support.json`` of the
  retained set, the evaluator binding files copied from the EXP-1 carrier
  (BERTScore provider, image receipt, dependency lock, exposure) and a
  ``request.json`` re-issued for this corpus, all inventoried and self-hashed
  in ``carrier.json``; ``verify_corpus_carrier`` recomputes every hash, the
  hygiene and the split at the evaluator phase.

The landing rule (``STOP_WORDS_EN_V1``, ``landing_terms``, the ranking) is
Retrieval Arena's ``candidate_retrieval.py`` / ``tests/rag_repo_search_agent/runner.py``
at ``58274f0`` (S046b), copied verbatim: Capstone cannot import the evaluator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from docspectra_capstone.artifacts import (
    canonical_json_bytes, finalize_manifest, sha256_file, sha256_json, validate_manifest_hash, write_json,
)

CARRIER_SCHEMA = "docspectra.exp2_evaluator_carrier.v1"
CARRIER_FILE = "carrier.json"
CIKM_FILES = ("questions.jsonl", "answers.jsonl", "faq_support_audit.jsonl", "cikm_manifest.json")
BINDING_FILES = ("exposure.json", "provider.json", "image.json", "requirements.lock")
CARRIER_FILES = (CARRIER_FILE, *CIKM_FILES, *BINDING_FILES, "request.json", "support.json", "landing_split.json")
IMPORT_POLICY = "cikm_flat_path_sha1_lower_v1"
EXCLUDE_POLICY_V2 = "cikm_faq_pattern_v2"
EXCLUDE_UNDERSCORE_EXEMPT = ("_sources",)
QUESTION_POLICY_ID = "exp2_question_hygiene_v1"
QUESTION_RULES = ("duplicate_question_text", "generic_landing_terms", "gold_prefix_on_support_page",
                  "no_supported_audit_row")
GOLD_PREFIX_CHARS = 60
GENERIC_TERM_MAX = 2
SUPPORTED_LABEL = "supported"
LANDING_POLICY = "tokenised_content_words_v1"
LANDING_FILES = 10
LANDING_CLASSES = ("none", "rank_1", "rank_2_10")
CORPUS_IDENTITY_FIELDS = {"source_id", "upstream_repo", "upstream_branch", "docs_root", "corpus_root_mapping",
                          "faq_patterns", "locked_from"}
CORPUS_ROOT_MAPPING_FIELDS = {"source", "export"}
EXPORT_DOCS_ROOT = "docs"
# Retrieval Arena's landing rule (candidate_retrieval.py, S046b), verbatim.
STOP_WORDS_EN_V1 = (
    "a an the and or but if of to in on at by for from with without into onto over under about as is are was "
    "were be been being am do does did doing have has had having can could should would may might must will "
    "shall i you he she it we they me him her us them my your his its our their this that these those what "
    "which who whom whose when where why how not no yes any some all each every there here than then so too "
    "very just also only up down out off again further once more most other such own same").split()
LANDING_TOKEN_RE = re.compile(r"[a-z0-9]+")
LANDING_QUERY_CHAR_LIMIT = 200
LANDING_MIN_TOKEN_CHARS = 2
_GIT_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}


class Exp2CorpusError(ValueError):
    pass


def landing_terms(question: str) -> list[str]:
    """The tokenised landing's terms for one question (RA's rule)."""
    stop = set(STOP_WORDS_EN_V1)
    return list(dict.fromkeys(t for t in LANDING_TOKEN_RE.findall(question[:LANDING_QUERY_CHAR_LIMIT].lower())
                              if len(t) >= LANDING_MIN_TOKEN_CHARS and t not in stop))


def validate_corpus_identity_block(value: object) -> dict:
    """The closed ``corpus_identity`` block of an ``E-EXP2-`` configuration."""
    if type(value) is not dict or set(value) != CORPUS_IDENTITY_FIELDS:
        raise Exp2CorpusError("exp2-corpus-identity-block")
    mapping = value["corpus_root_mapping"]
    if (any(type(value[name]) is not str or not value[name] for name in ("source_id", "upstream_repo", "upstream_branch",
                                                                          "docs_root", "locked_from"))
            or value["locked_from"] != "cikm"
            or type(mapping) is not dict or set(mapping) != CORPUS_ROOT_MAPPING_FIELDS
            or mapping["source"] != value["docs_root"] or mapping["export"] != EXPORT_DOCS_ROOT
            or type(value["faq_patterns"]) is not list or not value["faq_patterns"]
            or any(type(p) is not str or not p.strip() or "/" in p or "\\" in p for p in value["faq_patterns"])
            or len(set(value["faq_patterns"])) != len(value["faq_patterns"])):
        raise Exp2CorpusError("exp2-corpus-identity-block")
    docs_root = value["docs_root"]
    if docs_root != "." and (docs_root.startswith("/") or "\\" in docs_root
                             or any(part in {"", ".", ".."} for part in docs_root.split("/"))):
        raise Exp2CorpusError("exp2-corpus-identity-block")
    return dict(value)


def document_id(relative_path: str) -> str:
    """``cikm_flat_path_sha1_lower_v1``: the CIKM importer's ``stable_doc_id`` (S044's rule of record)."""
    lowered = relative_path.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", re.sub(r"\.[a-z0-9]+$", "", lowered)).strip("_") or "doc"
    return f"{stem}__{hashlib.sha1(lowered.encode('utf-8'), usedforsecurity=False).hexdigest()[:8]}"


def excluded_by_cikm_pattern_v2(relative_path: str, faq_patterns: Sequence[str]) -> bool:
    """RA's ``cikm_faq_pattern_v2``: the declared patterns, ``faq`` in any part, ``_`` directories."""
    lowered = relative_path.lower()
    parts = lowered.split("/")
    if any(part.startswith("_") and part not in EXCLUDE_UNDERSCORE_EXEMPT for part in parts[:-1]):
        return True
    return (any(fnmatch.fnmatch(lowered, p.lower()) or fnmatch.fnmatch(parts[-1], p.lower()) for p in faq_patterns)
            or any("faq" in part for part in parts))


def discover_corpus_pages(docs_root: Path, faq_patterns: Sequence[str]) -> dict[str, dict]:
    """Every ``.md`` under the docs root by id: path, whether the v2 rule excludes it."""
    root = Path(docs_root)
    pages: dict[str, dict] = {}
    for path in sorted(root.rglob("*.md")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if ".git" in path.relative_to(root).parts:
            continue
        doc_id = document_id(relative)
        if doc_id in pages:
            raise Exp2CorpusError(f"exp2-corpus-document-id-collision:{relative}")
        pages[doc_id] = {"path": relative, "excluded": excluded_by_cikm_pattern_v2(relative, faq_patterns)}
    if not pages:
        raise Exp2CorpusError("exp2-corpus-empty")
    return pages


def _jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if type(row) is not dict:
                raise Exp2CorpusError(f"exp2-corpus-jsonl-shape:{path.name}")
            rows.append(row)
    return rows


def read_cikm_rows(root: Path) -> tuple[list[dict], dict[str, str], dict[str, dict]]:
    """The processed corpus's questions (ordered), answers by id and audit rows by id."""
    questions = _jsonl(root / "questions.jsonl")
    if any(set(q) != {"question", "question_id"} for q in questions):
        raise Exp2CorpusError("exp2-corpus-questions-shape")
    ids = [q["question_id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise Exp2CorpusError("exp2-corpus-duplicate-question-id")
    answers = {}
    for row in _jsonl(root / "answers.jsonl"):
        if set(row) != {"answer", "question_id"} or row["question_id"] in answers:
            raise Exp2CorpusError("exp2-corpus-answers-shape")
        answers[row["question_id"]] = row["answer"]
    audit = {}
    for row in _jsonl(root / "faq_support_audit.jsonl"):
        if type(row.get("question_id")) is not str or row["question_id"] in audit:
            raise Exp2CorpusError("exp2-corpus-audit-shape")
        audit[row["question_id"]] = row
    if set(ids) != set(answers) or set(ids) != set(audit):
        raise Exp2CorpusError("exp2-corpus-join")
    return questions, answers, audit


def support_targets(audit_row: dict) -> list[str]:
    """The ``top_docs`` ids of one ``supported`` audit row (sorted, distinct); empty otherwise."""
    if audit_row.get("support_label") != SUPPORTED_LABEL:
        return []
    docs = audit_row.get("top_docs")
    if type(docs) is not list:
        raise Exp2CorpusError("exp2-corpus-audit-shape")
    ids = []
    for item in docs:
        target = item.get("doc_id") if type(item) is dict else item
        if type(target) is not str or not target:
            raise Exp2CorpusError("exp2-corpus-audit-shape")
        ids.append(target)
    return sorted(set(ids))


def _normalized(text: str) -> str:
    return " ".join(text.split())


def apply_question_hygiene(questions: Sequence[dict], answers: Mapping[str, str], audit: Mapping[str, dict],
                           page_text_by_id: Mapping[str, str]) -> dict:
    """The four E-S047 rules, in order, on every question; nothing is rewritten.

    ``page_text_by_id`` carries the retained (FAQ-free) pages only, so a
    support target that is not a page cannot host a gold prefix. Rule 3 reads
    the gold answer's first 60 characters against the text of every support
    page of the corpus (the union of all ``supported`` targets), whitespace
    collapsed on both sides.
    """
    seen_texts: set[str] = set()
    support_ids = sorted({t for row in audit.values() for t in support_targets(row)})
    support_texts = [_normalized(page_text_by_id[t]) for t in support_ids if t in page_text_by_id]
    removed = []
    retained = []
    for question in questions:
        qid, text = question["question_id"], question["question"]
        fired = []
        key = text.strip()
        if key in seen_texts:
            fired.append(QUESTION_RULES[0])
        seen_texts.add(key)
        if len(landing_terms(text)) <= GENERIC_TERM_MAX:
            fired.append(QUESTION_RULES[1])
        prefix = _normalized(answers[qid])[:GOLD_PREFIX_CHARS]
        if prefix and any(prefix in page for page in support_texts):
            fired.append(QUESTION_RULES[2])
        if not support_targets(audit[qid]):
            fired.append(QUESTION_RULES[3])
        if fired:
            removed.append({"question_id": qid, "rules": fired})
        else:
            retained.append(qid)
    return {"policy_id": QUESTION_POLICY_ID, "rules": list(QUESTION_RULES), "gold_prefix_chars": GOLD_PREFIX_CHARS,
            "generic_term_max": GENERIC_TERM_MAX, "landing_policy": LANDING_POLICY,
            "question_count": len(questions), "retained_count": len(retained), "retained_ids": retained,
            "removed": removed, "removed_counts": {rule: sum(1 for r in removed if rule in r["rules"])
                                                   for rule in QUESTION_RULES}}


def _line_tokens(text: str) -> list[set[str]]:
    return [set(LANDING_TOKEN_RE.findall(line.lower())) for line in text.splitlines()]


def landing_split(questions: Sequence[dict], retained_ids: Sequence[str], audit: Mapping[str, dict],
                  page_text_by_id: Mapping[str, str]) -> dict:
    """The reader's landing (RA's tokenised rule, ten files) and the support rank per retained question."""
    lines_by_id = {doc_id: _line_tokens(text) for doc_id, text in page_text_by_id.items()}
    file_tokens = {doc_id: set().union(*lines) if lines else set() for doc_id, lines in lines_by_id.items()}
    by_id = {q["question_id"]: q["question"] for q in questions}
    classes: dict[str, list[str]] = {name: [] for name in LANDING_CLASSES}
    rows = []
    for qid in retained_ids:
        terms = landing_terms(by_id[qid])
        term_set = set(terms)
        ranked = []
        for doc_id, tokens in file_tokens.items():
            matched = term_set & tokens
            if not matched:
                continue
            best = max((len(term_set & line) for line in lines_by_id[doc_id]), default=0)
            ranked.append((-len(matched), -best, doc_id))
        ranked.sort()
        offered = [doc_id for _, _, doc_id in ranked[:LANDING_FILES]]
        targets = set(support_targets(audit[qid]))
        rank = next((index for index, doc_id in enumerate(offered, 1) if doc_id in targets), None)
        cls = "none" if rank is None else "rank_1" if rank == 1 else "rank_2_10"
        classes[cls].append(qid)
        rows.append({"question_id": qid, "landing_terms": terms, "offered": offered, "landing_support_rank": rank,
                     "class": cls})
    return {"policy": LANDING_POLICY, "landing_files": LANDING_FILES, "stop_words": "STOP_WORDS_EN_V1",
            "counts": {name: len(ids) for name, ids in classes.items()}, "classes": classes, "questions": rows}


def projected_support(retained_ids: Sequence[str], audit: Mapping[str, dict], corpus_id: str) -> dict:
    """The evaluator's ``support.json`` shape for the retained questions (targets and records)."""
    records = [{"query_id": qid, "target_ids": support_targets(audit[qid])} for qid in sorted(retained_ids)]
    targets = sorted({t for record in records for t in record["target_ids"]})
    return {"targets": [{"target_id": t, "corpus_id": corpus_id} for t in targets], "records": records}


def _git(repo: Path, *arguments: str) -> str:
    completed = subprocess.run(["/usr/bin/git", "-c", f"safe.directory={repo}", "-C", str(repo), *arguments],
                               check=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, env=_GIT_ENV, timeout=300)
    if completed.returncode != 0:
        raise Exp2CorpusError(f"exp2-corpus-git:{arguments[0]}:{completed.stderr.strip()[:200]}")
    return completed.stdout.strip()


def source_identity(repo: Path, expected_commit: str, docs_root: str, derivation: Mapping | None = None) -> dict:
    """The pin's HEAD, its tree and the docs-root tree (the root tree when the docs root is ``.``).

    With a ``source_derivation`` block (S047's ``path_removal_v1``) the pin is
    the base commit minus exactly the named paths: ``git diff --name-status``
    must list one ``D`` row per path and nothing else, and the base's docs-root
    tree must be the declared one; the identity then carries the base too.
    """
    head = _git(repo, "rev-parse", "HEAD")
    if head != expected_commit:
        raise Exp2CorpusError("exp2-corpus-source-commit")
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise Exp2CorpusError("exp2-corpus-source-dirty")

    def docs_tree_of(commit: str) -> str:
        return _git(repo, "rev-parse", f"{commit}^{{tree}}" if docs_root == "." else f"{commit}:{docs_root}")

    identity = {"commit": head, "tree": _git(repo, "rev-parse", f"{head}^{{tree}}"), "docs_tree": docs_tree_of(head)}
    if derivation is not None:
        if (derivation.get("kind") != "path_removal_v1" or type(derivation.get("removed_paths")) is not list
                or not derivation["removed_paths"]):
            raise Exp2CorpusError("exp2-corpus-source-derivation-block")
        rows = _git(repo, "diff", "--name-status", "--no-renames", derivation["base_commit"], head).splitlines()
        observed = sorted(tuple(row.split("\t", 1)) for row in rows if row)
        if observed != sorted(("D", path) for path in derivation["removed_paths"]):
            raise Exp2CorpusError("exp2-corpus-source-derivation-diff")
        if docs_tree_of(derivation["base_commit"]) != derivation["base_docs_tree"]:
            raise Exp2CorpusError("exp2-corpus-source-derivation-base-tree")
        identity["derivation"] = {**dict(derivation), "verification": "git_diff_name_status_exact"}
    return identity


def read_page_texts(docs_root: Path, pages: Mapping[str, dict]) -> dict[str, str]:
    return {doc_id: (Path(docs_root) / page["path"]).read_text(encoding="utf-8", errors="replace")
            for doc_id, page in pages.items() if not page["excluded"]}


def lock_source_entry(lock_path: Path, source_id: str) -> tuple[dict, str]:
    document = json.loads(Path(lock_path).read_bytes())
    entries = [s for s in document.get("sources", []) if s.get("source_id") == source_id]
    if len(entries) != 1:
        raise Exp2CorpusError("exp2-corpus-lock-entry")
    return entries[0], sha256_file(lock_path)


def build_request(template: dict, *, source_commit: str, docs_tree: str, graph_sha256: str,
                  support_sha256: str, corpus_id: str, created_at: str) -> dict:
    """The EXP-1 carrier's request re-issued for this corpus: the same scoring binding, this corpus's identities."""
    from docspectra_capstone.contracts.retrieval import RetrievalArenaV2Binding
    ranked = dict(template["ranked"])
    ranked["parity_corpus_sha256"] = support_sha256
    draft = RetrievalArenaV2Binding.model_construct(**ranked)
    payload = draft.model_dump(mode="json")
    payload.pop("binding_hash", None)
    ranked["binding_hash"] = sha256_json(payload)
    RetrievalArenaV2Binding.model_validate(ranked)
    request = dict(template)
    request["ranked"] = ranked
    request["source_corpus_snapshot_id"] = f"{source_commit}:{docs_tree}"
    request["diagnostic_graph_snapshot_id"] = graph_sha256
    request["scientific_decision_sha256"] = sha256_json({"corpus_id": corpus_id, "question_policy": QUESTION_POLICY_ID,
                                                          "landing_policy": LANDING_POLICY,
                                                          "split_policy_version": template["split_policy_version"]})
    request["created_at"] = created_at
    return request


def _inventory(root: Path, names: Sequence[str]) -> list[dict]:
    return [{"path": name, "sha256": sha256_file(root / name), "size_bytes": (root / name).stat().st_size}
            for name in sorted(names)]


def convert_corpus_carrier(*, config: Mapping, processed_root: Path, provenance_lock: Path, source_repo: Path,
                           source_commit: str, binding_template: Path, output_root: Path,
                           created_at: str = "2026-09-17T00:00:00Z") -> dict:
    """Write one EXP-2 evaluator carrier from the CIKM processed files and the source pin.

    Deterministic, model-free, network-free. Fails closed on any disagreement
    between the configuration, the provenance lock, the processed manifest and
    the pin; writes nothing on failure.
    """
    identity = validate_corpus_identity_block(config["corpus_identity"])
    corpus_id = config["corpus_id"]
    processed = Path(processed_root)
    output = Path(output_root)
    if output.exists():
        raise Exp2CorpusError("exp2-corpus-carrier-exists")
    entry, lock_sha256 = lock_source_entry(provenance_lock, identity["source_id"])
    derivation = config.get("source_derivation")
    locked_commit = derivation["base_commit"] if derivation is not None else source_commit
    if (entry["repo_url"] != identity["upstream_repo"] or entry["branch"] != identity["upstream_branch"]
            or entry["docs_path"] != identity["docs_root"] or entry["retrieval_commit"] != locked_commit
            or source_commit != config["upstream_commit"] or entry["locked_from"] != identity["locked_from"]):
        raise Exp2CorpusError("exp2-corpus-lock-mismatch")
    cikm_manifest = json.loads((processed / "manifest.json").read_bytes())
    if (cikm_manifest.get("corpus_name") != identity["source_id"]
            or list(cikm_manifest.get("faq_patterns", [])) != list(identity["faq_patterns"])):
        raise Exp2CorpusError("exp2-corpus-manifest-mismatch")
    source = source_identity(Path(source_repo), source_commit, identity["docs_root"], derivation)
    if (source["tree"] != config["upstream_tree"] or source["docs_tree"] != config["upstream_docs_tree"]):
        raise Exp2CorpusError("exp2-corpus-source-tree")
    docs_root = Path(source_repo) / identity["docs_root"] if identity["docs_root"] != "." else Path(source_repo)
    pages = discover_corpus_pages(docs_root, identity["faq_patterns"])
    questions, answers, audit = read_cikm_rows(processed)
    if len(questions) != cikm_manifest.get("num_questions"):
        raise Exp2CorpusError("exp2-corpus-manifest-mismatch")
    texts = read_page_texts(docs_root, pages)
    all_targets = sorted({t for row in audit.values() for t in support_targets(row)})
    unjoined = [t for t in all_targets if t not in texts]
    hygiene = apply_question_hygiene(questions, answers, audit, texts)
    expected = config["evaluation"]["expected_counts"]
    if (hygiene["retained_count"] != expected["evaluator_only"] or expected["development"] != 0
            or expected["ineligible"] != 0):
        raise Exp2CorpusError(f"exp2-corpus-retained-count:{hygiene['retained_count']}")
    split = landing_split(questions, hygiene["retained_ids"], audit, texts)
    support = projected_support(hygiene["retained_ids"], audit, corpus_id)
    retained_targets = [t["target_id"] for t in support["targets"]]
    if any(t not in texts for t in retained_targets):
        raise Exp2CorpusError("exp2-corpus-support-unjoined")
    template_root = Path(binding_template)
    template = json.loads((template_root / "request.json").read_bytes())
    graph_sha256 = sha256_file(processed / "graph_edges.csv")
    audit_sha256 = sha256_file(processed / "faq_support_audit.jsonl")
    request = build_request(template, source_commit=source_commit, docs_tree=source["docs_tree"],
                            graph_sha256=graph_sha256, support_sha256=audit_sha256, corpus_id=corpus_id,
                            created_at=created_at)
    output.mkdir(parents=True)
    try:
        for name, source_name in (("questions.jsonl", "questions.jsonl"), ("answers.jsonl", "answers.jsonl"),
                                  ("faq_support_audit.jsonl", "faq_support_audit.jsonl"),
                                  ("cikm_manifest.json", "manifest.json")):
            (output / name).write_bytes((processed / source_name).read_bytes())
        for name in BINDING_FILES:
            (output / name).write_bytes((template_root / name).read_bytes())
        (output / "request.json").write_bytes(canonical_json_bytes(request) + b"\n")
        (output / "support.json").write_bytes(canonical_json_bytes(support) + b"\n")
        (output / "landing_split.json").write_bytes(canonical_json_bytes(split) + b"\n")
        excluded = sorted(doc_id for doc_id, page in pages.items() if page["excluded"])
        carrier = finalize_manifest({
            "schema_version": CARRIER_SCHEMA, "experiment_id": config["experiment_id"], "corpus_id": corpus_id,
            "corpus_identity": identity, "provenance_lock": {"sha256": lock_sha256, "entry": entry},
            "source": source,
            "cikm": {"manifest_sha256": sha256_file(processed / "manifest.json"),
                     "graph_edges_sha256": graph_sha256, "num_source_pages": cikm_manifest.get("num_source_pages"),
                     "num_corpus_pages": cikm_manifest.get("num_corpus_pages"),
                     "num_faq_pages": cikm_manifest.get("num_faq_pages"), "num_questions": len(questions),
                     "support_label_counts": cikm_manifest.get("faq_support_audit", {}).get("support_label_counts")},
            "pages": {"import_policy": IMPORT_POLICY, "exclude_policy": EXCLUDE_POLICY_V2,
                      "faq_patterns": list(identity["faq_patterns"]), "discovered": len(pages),
                      "retained": len(pages) - len(excluded), "excluded_count": len(excluded), "excluded_ids": excluded,
                      "excluded_paths": [pages[d]["path"] for d in excluded],
                      "retained_ids_sha256": sha256_json(sorted(texts))},
            "join": {"support_target_ids": len(all_targets), "unjoined_before_hygiene": unjoined,
                     "retained_support_target_ids": len(retained_targets), "unjoined": []},
            "question_policy": hygiene,
            "landing_split": {"policy": split["policy"], "landing_files": split["landing_files"],
                              "counts": split["counts"], "classes": split["classes"]},
            "support_sha256": hashlib.sha256(canonical_json_bytes(support) + b"\n").hexdigest(),
            "request_sha256": hashlib.sha256(canonical_json_bytes(request) + b"\n").hexdigest(),
            "created_at": created_at,
            "inventory": _inventory(output, [n for n in CARRIER_FILES if n != CARRIER_FILE]),
        })
        write_json(output / CARRIER_FILE, carrier)
        validate_manifest_hash(carrier)
        return carrier
    except Exception:
        import shutil
        shutil.rmtree(output, ignore_errors=True)
        raise


def load_carrier(carrier_root: Path) -> dict:
    root = Path(carrier_root)
    if root.is_symlink() or not root.is_dir() or {p.name for p in root.iterdir()} != set(CARRIER_FILES):
        raise Exp2CorpusError("exp2-corpus-carrier-inventory")
    carrier = json.loads((root / CARRIER_FILE).read_bytes())
    if carrier.get("schema_version") != CARRIER_SCHEMA:
        raise Exp2CorpusError("exp2-corpus-carrier-schema")
    validate_manifest_hash(carrier)
    if carrier["inventory"] != _inventory(root, [n for n in CARRIER_FILES if n != CARRIER_FILE]):
        raise Exp2CorpusError("exp2-corpus-carrier-inventory")
    return carrier


def verify_corpus_carrier(*, carrier_root: Path, config: Mapping, source_repo: Path, source_commit: str) -> dict:
    """Admit one carrier at the evaluator phase: every hash, the hygiene and the split recomputed."""
    root = Path(carrier_root)
    carrier = load_carrier(root)
    identity = validate_corpus_identity_block(config["corpus_identity"])
    # S023c: an EXP-2L id admits the carrier converted under its EXP-2 sibling id.
    from docspectra_capstone.contracts.direct_exp1 import carrier_experiment_id
    if (carrier["experiment_id"] != carrier_experiment_id(config["experiment_id"]) or carrier["corpus_id"] != config["corpus_id"]
            or carrier["corpus_identity"] != identity or carrier["source"]["commit"] != source_commit
            or carrier["source"]["tree"] != config["upstream_tree"]
            or carrier["source"]["docs_tree"] != config["upstream_docs_tree"]):
        raise Exp2CorpusError("exp2-corpus-carrier-identity")
    source = source_identity(Path(source_repo), source_commit, identity["docs_root"], config.get("source_derivation"))
    if source != carrier["source"]:
        raise Exp2CorpusError("exp2-corpus-carrier-source")
    docs_root = Path(source_repo) / identity["docs_root"] if identity["docs_root"] != "." else Path(source_repo)
    pages = discover_corpus_pages(docs_root, identity["faq_patterns"])
    texts = read_page_texts(docs_root, pages)
    questions, answers, audit = read_cikm_rows(root)
    hygiene = apply_question_hygiene(questions, answers, audit, texts)
    if hygiene != carrier["question_policy"]:
        raise Exp2CorpusError("exp2-corpus-carrier-hygiene")
    if hygiene["retained_count"] != config["evaluation"]["expected_counts"]["evaluator_only"]:
        raise Exp2CorpusError("exp2-corpus-carrier-retained-count")
    split = landing_split(questions, hygiene["retained_ids"], audit, texts)
    recorded = json.loads((root / "landing_split.json").read_bytes())
    if split != recorded or {k: split[k] for k in ("policy", "landing_files", "counts", "classes")} != carrier["landing_split"]:
        raise Exp2CorpusError("exp2-corpus-carrier-landing-split")
    support = projected_support(hygiene["retained_ids"], audit, config["corpus_id"])
    if (root / "support.json").read_bytes() != canonical_json_bytes(support) + b"\n":
        raise Exp2CorpusError("exp2-corpus-carrier-support")
    excluded = sorted(doc_id for doc_id, page in pages.items() if page["excluded"])
    if excluded != carrier["pages"]["excluded_ids"] or sha256_json(sorted(texts)) != carrier["pages"]["retained_ids_sha256"]:
        raise Exp2CorpusError("exp2-corpus-carrier-pages")
    if any(t["target_id"] not in texts for t in support["targets"]):
        raise Exp2CorpusError("exp2-corpus-carrier-support-unjoined")
    return {"carrier": carrier, "questions": questions, "answers": answers, "audit": audit,
            "retained_ids": hygiene["retained_ids"], "support": support}



def build_parser():
    import argparse
    parser = argparse.ArgumentParser(prog="convert-exp2-carrier", allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="the tracked E-EXP2- experiment configuration")
    parser.add_argument("--processed-root", type=Path, required=True,
                        help="the CIKM processed corpus directory (questions, answers, audit, manifest, graph edges)")
    parser.add_argument("--provenance-lock", type=Path, required=True, help="the CIKM corpus_provenance.lock.json")
    parser.add_argument("--source-repo", type=Path, required=True, help="the LF source pin at the locked commit")
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--binding-template", type=Path, required=True,
                        help="the EXP-1 evaluator carrier (request, exposure, provider, image, lock are reused)")
    parser.add_argument("--output-root", type=Path, required=True, help="the carrier directory to create")
    parser.add_argument("--created-at", default="2026-09-17T00:00:00Z")
    return parser


def main(argv=None) -> int:
    arguments = build_parser().parse_args(argv)
    config = json.loads(Path(arguments.config).read_bytes())
    try:
        carrier = convert_corpus_carrier(
            config=config, processed_root=arguments.processed_root, provenance_lock=arguments.provenance_lock,
            source_repo=arguments.source_repo, source_commit=arguments.source_commit.lower(),
            binding_template=arguments.binding_template, output_root=arguments.output_root,
            created_at=arguments.created_at)
    except Exception as error:  # noqa: BLE001 - the failure line is the deliverable
        print(json.dumps({"status": "failed", "error": f"{type(error).__name__}: {error}"}), file=sys.stderr)
        return 2
    summary = {"status": "carrier_written", "corpus_id": carrier["corpus_id"], "manifest_hash": carrier["manifest_hash"],
               "pages": {k: v for k, v in carrier["pages"].items() if k not in ("excluded_ids", "excluded_paths")},
               "question_policy": {"question_count": carrier["question_policy"]["question_count"],
                                   "retained_count": carrier["question_policy"]["retained_count"],
                                   "removed_counts": carrier["question_policy"]["removed_counts"]},
               "landing_split": carrier["landing_split"]["counts"], "join": carrier["join"]}
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
