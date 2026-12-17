"""Thin EXP-1 direct lane: one capsule command over the three existing phases.

The host starts one container and mounts a trusted local Git clone of the
documentation source at the exact experiment commit, the tracked experiment
configuration, the per-seed workflow configurations, the retained evaluator
carrier, the Retrieval Arena operator binding, and one writable output root.
Everything scientific happens here, in order:

1. ``authoring``  - 21 real workflow slots through the existing engine and the
   capsule's Ollama relay; slot-specific candidate Git freeze; one closed
   authoring manifest.
2. ``evaluator``  - evaluator-only 0/32/0 preparation from the retained carrier.
3. ``requests``   - one Retrieval Arena candidate-retrieval request per
   completed slot and declared provider (S025: ``retrieval_arena.providers``,
   flat and graph) plus a plan the host walks verbatim; the phase refuses an
   existing ``ra-requests`` root so a rescoring pass never overwrites the
   predictions a record already cites.
5. ``search-navigation`` - S046 (EXP-1e): one candidate-retrieval request
   per selected slot and per variant of the repo-search agent reader
   (``retrieval_arena.search_navigation``: ``seeds``, ``conditions``,
   ``providers`` keyed ``links`` / ``nolinks``), in
   ``ra-requests-search-navigation`` with plan ``ra-plan.search-navigation.json``;
   ``--sensitivity`` reads ``retrieval_arena.search_navigation_sensitivity``
   (the looser budgets, its own ``suffix``) into
   ``ra-requests-search-navigation.<suffix>``; S046b: ``--request-suffix``
   writes ``ra-requests-search-navigation.<suffix>`` and
   ``ra-plan.search-navigation.<suffix>.json`` (a re-walk of the reader under
   a newer evaluator identity, beside the cited root) and is refused together
   with ``--sensitivity``.
4. ``navigation`` - S026 (EXP-1c): one candidate-retrieval request per
   selected slot for the navigator provider declared under
   ``retrieval_arena.navigation`` (its own scope of seeds and conditions),
   in a separate ``ra-requests-navigation`` root with its own candidate
   exports and plan (``ra-plan.navigation.json``); the S025 root is untouched.

S037 (the oracle ceiling arm, ``E-EXP1o-*``): the configuration carries the
``oracle`` block and the oracle condition list (``baseline`` plus the four
``oracle_support_*`` conditions; refused under any other id, and the plain
list is refused under an oracle id); the host mounts the ids-only
``support_targets.json`` at ``--oracle-input-root`` (exactly that one file is
admitted) and every workflow slot's selection stage runs behind the support
filter. The run manifest, the authoring manifest, the evaluator manifest and
the request manifests carry the label ``oracle: true`` /
``leakage: evaluator_target_ids``. A bound, never a pipeline result.

Nothing here consumes a registry, receipt chain, run card, or launcher
lifecycle. Provenance is the image digest, the source commit, and the
self-hashed manifests written to the output root.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from docspectra_capstone.artifacts import read_json, read_jsonl, sha256_file, sha256_json, validate_manifest_hash, write_json
from docspectra_capstone.contracts.direct_exp1 import (
    DENSITY_ARGO_EXPERIMENT_ID, DENSITY_CONDITION, DENSITY_PARENT_EXPERIMENTS,
    DIRECT_EXP1_IDS, DIRECT_EXP1_RECORD_COUNT, DIRECT_EXP1_SEEDS, EXP5_CONDITION_ACTION_SPACES,
    LINK_CONDITION_ACTION_SPACES, DirectExp1AuthoringManifest,
    direct_exp1_conditions, direct_exp1_seeds, is_control_condition, is_lifted_lane_experiment, is_link_policy_experiment,
    is_metric_families_experiment, is_oracle_experiment, is_refinement_v2_experiment, is_two_corpus_experiment,
    workflow_condition,
)
from docspectra_capstone.authoring import AuthoringError, load_authoring_policy
from docspectra_capstone.contracts.core import LINK_REPAIR_ACTION_SPACE, V2_ACTION_SPACES
from docspectra_capstone.contracts.refinement_v2 import REFINEMENT_POLICIES, REFINEMENT_POLICY_V1, REFINEMENT_POLICY_V2
from docspectra_capstone.exp2_corpus import Exp2CorpusError, validate_corpus_identity_block
from docspectra_capstone.selection_control import CONTROL_FRAMES, CONTROL_RULE, CONTROL_RULE_V2
from docspectra_capstone.link_policy import LinkPolicy, LinkPolicyError, validate_link_policy_block
from docspectra_capstone.oracle_support import (
    OracleSupportError, OracleSupportTargets, admit_oracle_input_root, load_support_targets, validate_oracle_block,
)
from docspectra_capstone.contracts.governance import CandidateBranchManifest
from docspectra_capstone.contracts.retrieval import RetrievalArenaV2Binding
from docspectra_capstone.contracts.workflow import WorkflowConditionId
from docspectra_capstone.direct_exp1 import (
    TRUNCATED_REQUEST_SUFFIX, DirectExp1Error, candidate_upstream_commit, prepare_direct_exp1_candidate_requests,
    prepare_direct_exp1_evaluator, run_direct_exp1_authoring, slot_workflow_config, truncation_plan,
    validate_source_derivation_block, verify_source_derivation,
)
from docspectra_capstone.retrieval.ra_docker import RA_EXCLUDE_POLICIES, RA_EXCLUDE_POLICY, RA_EXCLUDE_POLICY_V2, RA_IMPORT_POLICY
from docspectra_capstone.retrieval.ranked_v2 import RankedV2AdapterError, endpoint_for_source
from docspectra_capstone.source_governance import RepositoryPath, RepositorySource, SourceCommit
from docspectra_capstone.contracts.core import ImprovementCandidate, RunStatus, SignalFamily
from docspectra_capstone.lanes import load_lane_protocol, plan_lane_candidates
from docspectra_capstone.selection.lightweight_density import POLICY as DENSITY_POLICY
from docspectra_capstone.workflow.engine import load_workflow_config, run_workflow


PHASES = ("authoring", "evaluator", "requests", "navigation", "search-navigation")
REQUEST_ROOT = "ra-requests"
REQUEST_PLAN = "ra-plan.json"
NAVIGATION_REQUEST_ROOT = "ra-requests-navigation"
NAVIGATION_PLAN = "ra-plan.navigation.json"
SEARCH_NAVIGATION_REQUEST_ROOT = "ra-requests-search-navigation"
SEARCH_NAVIGATION_PLAN = "ra-plan.search-navigation.json"
SEARCH_NAVIGATION_ROLES = ("links", "nolinks")
SEARCH_NAVIGATION_PROVIDERS = {"links": "rag_repo_search_agent", "nolinks": "rag_repo_search_agent_nolinks"}
# S044: a re-walk of an existing campaign under a newer evaluator identity
# (the reconciled document-id rule) writes ra-requests.<suffix>/ and
# ra-plan.<suffix>.json beside the cited originals instead of refusing.
REQUEST_SUFFIX = re.compile(r"[A-Za-z0-9_-]+")
CONFIG_SCHEMA = "docspectra.exp1_argo_historical.v1"
# S023: an EXP-2 configuration (another corpus under the same instrument) carries
# the corpus identity block and its own retained question count.
CONFIG_SCHEMA_EXP2 = "docspectra.exp2_corpus_historical.v1"
CONFIG_SCHEMAS = (CONFIG_SCHEMA, CONFIG_SCHEMA_EXP2)
RUN_MANIFEST_SCHEMA = "docspectra.direct_exp1_run.v1"
PLAN_SCHEMA = "docspectra.direct_exp1_ra_plan.v2"
# Only candidate-bound prediction generation is composable today; the
# evaluate-profile and score-bertscore inputs for a refined candidate corpus
# require the dual-profile lineage composition (write_dual_profile_inputs),
# which the direct lane has not yet been given. The plan therefore stops at
# predictions; scoring steps are appended once that composition exists.
RA_OPERATIONS = ("candidate-retrieve",)
SEED_CONFIG_NAME = "s019d_argo_seed_{seed}.yaml"


class DirectExp1RunnerError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_dir(path: Path, code: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise DirectExp1RunnerError(f"{code}:{path}")
    return path.resolve(strict=True)


def _require_file(path: Path, code: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise DirectExp1RunnerError(f"{code}:{path}")
    return path.resolve(strict=True)


def load_experiment_config(path: Path, *, source_commit: str) -> dict:
    """Load the tracked EXP-1 configuration and check the fixed protocol."""
    document = json.loads(_require_file(path, "direct-exp1-config").read_bytes())
    experiment_id = document.get("experiment_id") if type(document) is dict else None
    if (type(document) is not dict or document.get("schema_version") not in CONFIG_SCHEMAS
            or experiment_id not in DIRECT_EXP1_IDS
            or document.get("conditions") != list(direct_exp1_conditions(experiment_id))
            or document.get("seeds") != list(direct_exp1_seeds(experiment_id))
            or document.get("upstream_commit") != source_commit):
        raise DirectExp1RunnerError("direct-exp1-config-protocol")
    if experiment_id in DENSITY_PARENT_EXPERIMENTS:
        if document.get("lightweight_selection") != DENSITY_POLICY:
            raise DirectExp1RunnerError("direct-exp1-lightweight-density-policy")
    elif "lightweight_selection" in document:
        raise DirectExp1RunnerError("direct-exp1-lightweight-density-experiment")
    # S038: a link policy beside an oracle block is refused before anything else.
    if "link_policy" in document and "oracle" in document:
        raise DirectExp1RunnerError("link-policy-oracle-forbidden")
    # S037: the oracle block is present exactly under an E-EXP1o- id, with its
    # two fixed values; the arm's conditions are admitted by the id alone.
    if is_oracle_experiment(experiment_id) != ("oracle" in document):
        raise DirectExp1RunnerError("direct-exp1-config-protocol")
    if "oracle" in document:
        try:
            validate_oracle_block(document["oracle"])
        except OracleSupportError as error:
            raise DirectExp1RunnerError("direct-exp1-config-oracle-block") from error
    # S038: the link_policy block is present exactly under an E-EXP4- id, with
    # its fixed values, and never beside an oracle block; the arms' conditions
    # are admitted by the id alone and each arm's action space by its name.
    if is_link_policy_experiment(experiment_id) != ("link_policy" in document):
        raise DirectExp1RunnerError("direct-exp1-config-protocol")
    if "link_policy" in document:
        if "action_space" in document:
            raise DirectExp1RunnerError("direct-exp1-config-link-policy")
        try:
            validate_link_policy_block(document["link_policy"])
        except LinkPolicyError as error:
            raise DirectExp1RunnerError("direct-exp1-config-link-policy") from error
    # S044: the configuration states the one document-id rule every candidate
    # request declares; a configuration naming another rule is refused.
    if document.get("retrieval_arena", {}).get("document_id_policy", RA_IMPORT_POLICY) != RA_IMPORT_POLICY:
        raise DirectExp1RunnerError("direct-exp1-config-document-id-policy")
    # S047: the configuration states the corpus exclusion policy every
    # candidate request declares; a configuration without it, or naming
    # another rule, is refused (the FAQ pages would enter the scored corpus).
    # S023: an EXP-2 configuration declares cikm_faq_pattern_v2 with the
    # corpus identity block (its faq_patterns ride on every request) and its
    # own retained question count; an Argo configuration keeps v1 and 32.
    # S023c: an EXP-2L configuration declares the control block with its fixed
    # values (the rule, the lane, the condition) and nothing else; any other id
    # carrying the block is refused.
    # S051a: an E-EXP5 configuration declares the v2 control block -- the rule,
    # one frame per control condition (``CONTROL_FRAMES``) and the applied
    # floor the S051b report reads -- and nothing else; the runner passes the
    # frames to ``run_direct_exp1_authoring(control_frames=...)``.
    control_block = {"rule": CONTROL_RULE, "lane": "lightweight", "condition": "random_selection_control"}
    metric_families = is_metric_families_experiment(experiment_id)
    if (is_lifted_lane_experiment(experiment_id) or metric_families) != ("selection_control" in document):
        raise DirectExp1RunnerError("direct-exp1-config-protocol")
    if "selection_control" in document and not metric_families and document["selection_control"] != control_block:
        raise DirectExp1RunnerError("direct-exp1-config-selection-control")
    if metric_families:
        control = document["selection_control"]
        controls = {c for c in direct_exp1_conditions(experiment_id) if is_control_condition(c)}
        if (type(control) is not dict or set(control) != {"rule", "frames", "applied_floor"}
                or control["rule"] != CONTROL_RULE_V2 or type(control["frames"]) is not dict
                or set(control["frames"]) != controls
                or any(frame not in CONTROL_FRAMES for frame in control["frames"].values())
                or type(control["applied_floor"]) is not int or isinstance(control["applied_floor"], bool)
                or control["applied_floor"] < 1):
            raise DirectExp1RunnerError("direct-exp1-config-selection-control")
    two_corpus = is_two_corpus_experiment(experiment_id)
    exclude_policy = document.get("retrieval_arena", {}).get("corpus_exclude_policy")
    if exclude_policy != (RA_EXCLUDE_POLICY_V2 if two_corpus else RA_EXCLUDE_POLICY):
        raise DirectExp1RunnerError("direct-exp1-config-corpus-exclude-policy")
    if two_corpus != ("corpus_identity" in document) or two_corpus != (document["schema_version"] == CONFIG_SCHEMA_EXP2):
        raise DirectExp1RunnerError("direct-exp1-config-protocol")
    if two_corpus:
        try:
            validate_corpus_identity_block(document["corpus_identity"])
        except Exp2CorpusError as error:
            raise DirectExp1RunnerError("direct-exp1-config-corpus-identity") from error
        counts = document.get("evaluation", {}).get("expected_counts")
        if (type(counts) is not dict or set(counts) != {"development", "evaluator_only", "ineligible"}
                or type(counts["evaluator_only"]) is not int or counts["evaluator_only"] < 1
                or counts["development"] != 0 or counts["ineligible"] != 0
                or type(document.get("corpus_id")) is not str or not document["corpus_id"]):
            raise DirectExp1RunnerError("direct-exp1-config-expected-counts")
    # S047 (Part 2): a derived source pin declares its base and the removed
    # paths; the runner proves the derivation against the clone before any
    # phase and the evaluator phase binds the retained lock to the base.
    if "source_derivation" in document:
        try:
            validate_source_derivation_block(document["source_derivation"])
        except DirectExp1Error as error:
            raise DirectExp1RunnerError(str(error)) from error
    budget = document.get("change_budget")
    if budget is not None and (type(budget) is not dict
                               or "{seed}" not in str(budget.get("workflow_config_name", SEED_CONFIG_NAME))
                               or type(budget.get("max_approved_patches")) is not int
                               or type(budget.get("max_wall_seconds_per_condition")) is not int):
        raise DirectExp1RunnerError("direct-exp1-config-change-budget")
    # S050: the refinement policy factor. ``refinement_policy`` is ``v1`` when
    # absent; ``v2`` is admitted only under a ``-v2`` EXP-2L id whose
    # ``change_budget.authoring_policy`` names a ``link_repair_v2`` policy
    # (a repository-relative path, ``configs/...``, resolved from the root
    # two levels above ``configs/experiments/`` -- S050b D2) and whose
    # ``action_space`` is that space -- a mismatch on either side is refused.
    # ``editorial_policy_globs`` (the corpus's writing-policy paths) rides
    # with the factor; a v1 configuration carries neither.
    # S051a: an E-EXP5 configuration declares ``refinement_policy: v2`` too;
    # its arms bind their policies per condition through the seed YAMLs
    # (``workflow_configs`` checks each against ``EXP5_CONDITION_ACTION_SPACES``),
    # so ``change_budget.authoring_policy`` and a top-level ``action_space``
    # are dropped there; ``editorial_policy_globs`` rides with the factor.
    policy = document.get("refinement_policy", REFINEMENT_POLICY_V1)
    if policy not in REFINEMENT_POLICIES or (policy == REFINEMENT_POLICY_V2) != is_refinement_v2_experiment(experiment_id):
        raise DirectExp1RunnerError("direct-exp1-config-refinement-policy")
    if policy == REFINEMENT_POLICY_V2:
        globs = document.get("editorial_policy_globs")
        if (budget is None or type(globs) is not list or not globs
                or any(type(item) is not str or not item.strip() for item in globs)):
            raise DirectExp1RunnerError("direct-exp1-config-refinement-policy")
        if metric_families:
            if "action_space" in document or "authoring_policy" in budget:
                raise DirectExp1RunnerError("direct-exp1-config-refinement-policy")
        else:
            if document.get("action_space") != LINK_REPAIR_ACTION_SPACE:
                raise DirectExp1RunnerError("direct-exp1-config-refinement-policy")
            policy_path = path.parents[2] / str(budget.get("authoring_policy", ""))
            try:
                declared = load_authoring_policy(policy_path).source.action_space
            except AuthoringError as error:
                raise DirectExp1RunnerError("direct-exp1-config-refinement-policy") from error
            if declared != LINK_REPAIR_ACTION_SPACE:
                raise DirectExp1RunnerError("direct-exp1-config-refinement-policy")
    elif "editorial_policy_globs" in document or document.get("action_space") in V2_ACTION_SPACES:
        raise DirectExp1RunnerError("direct-exp1-config-refinement-policy")
    return document


def seed_config_name(config: dict) -> str:
    return str(config.get("change_budget", {}).get("workflow_config_name", SEED_CONFIG_NAME))


def workflow_configs(config_dir: Path, config: dict | None = None) -> dict[int, object]:
    """Resolve the per-seed workflow YAMLs and cross-check the change budget.

    When the experiment configuration carries a ``change_budget`` block, the
    loaded seed YAML must state the same approved-patch cap and wall budget;
    the experiment record names those values, so a silent drift between the
    two files is refused before any slot runs.

    S038: a ``workflow_config_name`` carrying ``{condition}`` resolves one
    YAML per (seed, condition) -- ``{seed: {condition: path}}`` -- and each
    arm's YAML must declare the action space its condition name fixes
    (``LINK_CONDITION_ACTION_SPACES``); ``{seed}`` alone keeps the per-seed
    shape and the S027 check against the configuration's ``action_space``.
    """
    root = _require_dir(config_dir, "direct-exp1-workflow-config-dir")
    name = seed_config_name(config or {})
    budget = (config or {}).get("change_budget")
    per_condition = "{condition}" in name
    experiment_id = str((config or {}).get("experiment_id", ""))
    conditions = direct_exp1_conditions(experiment_id)
    # S051a: an E-EXP5 configuration resolves one YAML per (seed, condition) as EXP-4 does;
    # each arm's YAML names its own authoring policy and the space its condition fixes.
    if per_condition != (is_link_policy_experiment(experiment_id) or is_metric_families_experiment(experiment_id)):
        raise DirectExp1RunnerError("direct-exp1-config-change-budget")
    condition_spaces = EXP5_CONDITION_ACTION_SPACES if is_metric_families_experiment(experiment_id) else LINK_CONDITION_ACTION_SPACES

    def check(path: Path, seed: int, action_space: str) -> None:
        loaded = load_workflow_config(path).source
        if budget is not None and (
                loaded.max_approved_patches != budget["max_approved_patches"]
                or loaded.metadata.get("max_wall_seconds_per_condition")
                != budget["max_wall_seconds_per_condition"]):
            raise DirectExp1RunnerError(f"direct-exp1-change-budget-mismatch:{seed}")
        if loaded.action_space != action_space:
            raise DirectExp1RunnerError(f"direct-exp1-action-space-mismatch:{seed}")
        # S050: the seed YAML states the same editorial-policy globs the
        # experiment configuration declares (the lane reads them from the
        # workflow metadata); a v1 configuration's YAML states none.
        if loaded.metadata.get("editorial_policy_globs") != (config or {}).get("editorial_policy_globs"):
            raise DirectExp1RunnerError(f"direct-exp1-editorial-policy-mismatch:{seed}")

    if per_condition:
        nested: dict[int, object] = {}
        for seed in direct_exp1_seeds(experiment_id):
            entry = {}
            for condition in conditions:
                path = _require_file(root / name.format(seed=seed, condition=condition), "direct-exp1-workflow-config")
                check(path, seed, condition_spaces[condition])
                entry[condition] = path
            nested[seed] = entry
        return nested
    paths = {seed: _require_file(root / name.format(seed=seed), "direct-exp1-workflow-config")
             for seed in direct_exp1_seeds(experiment_id)}
    # S027: an experiment that declares its action space binds every seed
    # YAML to it (the YAML in turn binds the authoring policy, checked by the
    # workflow engine); an undeclared space is EXP-1's append-only default.
    action_space = (config or {}).get("action_space", "append_only_v1")
    for seed, path in paths.items():
        check(path, seed, action_space)
    return paths


def candidate_ranked_binding(carrier: Path, config: dict) -> RetrievalArenaV2Binding:
    """Derive the candidate-endpoint binding from the retained ranked policy.

    Scoring semantics (metrics, engine, oracle, k) come from the retained
    evaluator request; only the endpoint identity moves to the pinned
    candidate-retrieval commit named by the experiment configuration.
    """
    request = json.loads((carrier / "request.json").read_bytes())
    ranked = dict(request["ranked"])
    try:
        endpoint = endpoint_for_source(config["retrieval_arena"]["commit"], config["retrieval_arena"]["tree"])
    except RankedV2AdapterError as error:
        raise DirectExp1RunnerError("direct-exp1-ra-endpoint-unknown") from error
    ranked["schema_version"] = endpoint.ranked_schema
    ranked["retrieval_arena_commit"] = endpoint.commit
    ranked["retrieval_arena_tree"] = endpoint.tree
    # The binding is self-hashed over its complete serialized field set, so
    # derive the hash from the model's own projection rather than a raw dict.
    draft = RetrievalArenaV2Binding.model_construct(**ranked)
    payload = draft.model_dump(mode="json")
    payload.pop("binding_hash", None)
    ranked["binding_hash"] = sha256_json(payload)
    return RetrievalArenaV2Binding.model_validate(ranked)


def run_trial_slots(*, source: RepositorySource, source_commit: str, experiment_id: str,
                    configs: dict[int, object], output_root: Path, slot_count: int,
                    oracle_targets: OracleSupportTargets | None = None,
                    link_policy: LinkPolicy | None = None) -> dict:
    """Run the first ``slot_count`` real slots; no closed manifest is written."""
    trial = output_root / "trial"
    trial.mkdir(exist_ok=True)
    rows = []
    order = [(seed, condition) for seed in DIRECT_EXP1_SEEDS for condition in direct_exp1_conditions(experiment_id)]
    for seed, condition in order[:slot_count]:
        execution_id = f"{experiment_id}-{seed}-{condition}"
        slot_root = trial / "slots" / execution_id
        if slot_root.exists():
            shutil.rmtree(slot_root)
        slot_root.parent.mkdir(exist_ok=True)
        started = _now()
        result = run_workflow(config_path=slot_workflow_config(configs, seed, condition), output_dir=slot_root,
                              selected_condition=WorkflowConditionId(workflow_condition(condition)),
                              allow_live_ollama=True, source_input=source,
                              **({"oracle_targets": oracle_targets} if oracle_targets is not None else {}),
                              **({"link_policy": link_policy} if link_policy is not None and condition != "baseline" else {}))
        record = result.manifest.condition_records[0]
        prefix = "control" if condition == "baseline" else "governance"
        candidate_path = slot_root / record.artifact_root / prefix / "candidate_branch_manifest.json"
        candidate = read_json(candidate_path, CandidateBranchManifest)
        validate_manifest_hash(candidate)
        if candidate_upstream_commit(candidate, candidate_path) != source_commit or record.status is not RunStatus.COMPLETED:
            raise DirectExp1RunnerError(f"direct-exp1-trial-binding:{execution_id}")
        rows.append({"execution_id": execution_id, "started_at": started, "completed_at": _now(),
                     "candidate_manifest": str(candidate_path),
                     "candidate_manifest_sha256": sha256_file(candidate_path),
                     "candidate_commit": candidate.candidate_commit,
                     "candidate_tree": candidate.candidate_tree, "run_id": candidate.run_id})
    report = {"schema_version": "docspectra.direct_exp1_trial.v1", "experiment_id": experiment_id,
              "source_commit": source_commit, "slots": rows}
    write_json(trial / "trial-manifest.json", report)
    return report


def write_ra_plan(*, output_root: Path, request_manifest: dict, operator_script: Path,
                  image_receipt: Path, experiment_id: str, plan_name: str = "ra-plan.json") -> Path:
    """Write the ordered RA operation plan the host walks without decisions.

    Steps are ordered slot-major, provider-minor; each carries ``provider``.
    """
    steps = []
    for slot in request_manifest["slots"]:
        if slot["state"] != "ready":
            continue
        for request in slot["requests"]:
            for operation in RA_OPERATIONS:
                steps.append({"execution_id": slot["execution_id"], "provider": request["provider"],
                              "operation": operation,
                              "input_root": request["input_root"], "output_root": request["output_root"],
                              "candidate_root": slot["candidate_root"] if operation == "candidate-retrieve" else None})
    plan = {"schema_version": PLAN_SCHEMA, "experiment_id": experiment_id,
            "capsule_output_root": str(output_root), "operator_script": str(operator_script),
            "image_receipt": str(image_receipt), "operations": list(RA_OPERATIONS),
            "providers": request_manifest.get("providers"), "steps": steps}
    path = output_root / plan_name
    write_json(path, plan)
    return path


def run_direct_exp1(*, config_path: Path, source_repo: Path, source_commit: str,
                    workflow_config_dir: Path, evaluator_carrier: Path,
                    ra_operator_script: Path, ra_image_receipt: Path, output_root: Path,
                    phases: Sequence[str], trial_slots: int = 0, resume: bool = False,
                    selected_seeds: Sequence[int] | None = None, request_suffix: str | None = None,
                    oracle_input_root: Path | None = None, sensitivity: bool = False,
                    truncated: bool = False) -> dict:
    output = _require_dir(output_root, "direct-exp1-output-root")
    if request_suffix is not None and REQUEST_SUFFIX.fullmatch(request_suffix) is None:
        raise DirectExp1RunnerError(f"direct-exp1-request-suffix:{request_suffix}")
    # S046b: a sensitivity replay carries the configuration's own suffix; the two never combine.
    if sensitivity and request_suffix is not None:
        raise DirectExp1RunnerError("direct-exp1-sensitivity-with-request-suffix")
    # S051b: the dose-matched reading is its own suffix (``truncated``) on the
    # three request phases alone; it never combines with another suffix, the
    # sensitivity block, authoring or the evaluator phase.
    if truncated:
        if request_suffix is not None or sensitivity or set(phases) - {"requests", "navigation", "search-navigation"}:
            raise DirectExp1RunnerError("direct-exp1-truncated-phases")
        request_suffix = TRUNCATED_REQUEST_SUFFIX
    requests_root_name = REQUEST_ROOT if request_suffix is None else f"{REQUEST_ROOT}.{request_suffix}"
    request_plan_name = REQUEST_PLAN if request_suffix is None else f"ra-plan.{request_suffix}.json"
    # S047: the navigation phase gains the suffix as the requests phase has it.
    navigation_root_name = (NAVIGATION_REQUEST_ROOT if request_suffix is None
                            else f"{NAVIGATION_REQUEST_ROOT}.{request_suffix}")
    navigation_plan_name = (NAVIGATION_PLAN if request_suffix is None
                            else NAVIGATION_PLAN.replace(".json", f".{request_suffix}.json"))
    config = load_experiment_config(config_path, source_commit=source_commit)
    experiment_id = config["experiment_id"]
    density_experiment = experiment_id in DENSITY_PARENT_EXPERIMENTS
    if "selection" in phases and (not density_experiment or tuple(phases) != ("selection",) or trial_slots or resume):
        raise DirectExp1RunnerError("direct-exp1-selection-phase")
    if density_experiment and trial_slots:
        raise DirectExp1RunnerError("direct-exp1-density-use-selection-phase")
    if density_experiment and "authoring" in phases and tuple(phases) != ("authoring",):
        raise DirectExp1RunnerError("direct-exp1-density-isolated-authoring-required")
    if truncated and not is_metric_families_experiment(experiment_id):
        raise DirectExp1RunnerError("direct-exp1-truncated-experiment")
    # S037: the oracle input root is required exactly for an oracle id; it is
    # admitted (one file) and read before any phase, and the ids are the same
    # object every phase and every workflow slot sees.
    oracle_targets: OracleSupportTargets | None = None
    if is_oracle_experiment(experiment_id) != (oracle_input_root is not None):
        raise DirectExp1RunnerError("direct-exp1-oracle-input-root")
    if oracle_input_root is not None:
        try:
            oracle_targets = load_support_targets(admit_oracle_input_root(oracle_input_root))
        except OracleSupportError as error:
            raise DirectExp1RunnerError(str(error)) from error
    configs = workflow_configs(workflow_config_dir, config)
    # S038: the link policy is the configuration's block, validated closed;
    # no input root exists for it (the plan is derived inside each slot).
    link_policy: LinkPolicy | None = (validate_link_policy_block(config["link_policy"])
                                      if "link_policy" in config else None)
    source = RepositorySource(repository_path=RepositoryPath(_require_dir(source_repo, "direct-exp1-source-repo")),
                              expected_commit=SourceCommit(source_commit))
    carrier = _require_dir(evaluator_carrier, "direct-exp1-evaluator-carrier")
    # S047 (Part 2): the derivation is proven on the clone before any phase.
    derivation: dict | None = None
    if "source_derivation" in config:
        try:
            derivation = verify_source_derivation(source.repository_path.value, source_commit, config["source_derivation"],
                                                  docs_root=config.get("corpus_identity", {}).get("docs_root", "docs"))
        except DirectExp1Error as error:
            raise DirectExp1RunnerError(str(error)) from error
    # S023: the corpus's request-side identity (the v2 patterns, the retained count).
    two_corpus = is_two_corpus_experiment(experiment_id)
    corpus_faq_patterns = list(config["corpus_identity"]["faq_patterns"]) if two_corpus else None
    expected_record_count = (config["evaluation"]["expected_counts"]["evaluator_only"] if two_corpus
                             else DIRECT_EXP1_RECORD_COUNT)
    exp2_admission = ({"config": config, "source_repo": source.repository_path.value, "source_commit": source_commit}
                      if two_corpus else None)
    manifest_path = output / "run-manifest.json"
    manifest = (json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {
        "schema_version": RUN_MANIFEST_SCHEMA, "experiment_id": experiment_id,
        "source_commit": source_commit, "config_sha256": sha256_file(config_path),
        "model": config["model"], "retrieval_arena": config["retrieval_arena"],
        "change_budget": config.get("change_budget"), "phases": {},
        **({"source_derivation": derivation} if derivation is not None else {}),
        **({"corpus_id": config["corpus_id"], "corpus_identity": config["corpus_identity"],
            "expected_counts": config["evaluation"]["expected_counts"]} if two_corpus else {}),
        **({"oracle": {**config["oracle"], **oracle_targets.identity}} if oracle_targets is not None else {}),
        **(link_policy.identity if link_policy is not None else {}),
        **({"lightweight_selection": DENSITY_POLICY} if density_experiment else {}),
        # S051b: the applied floor and the frames ride on the run manifest so the
        # report reads the floor from the campaign root it scores.
        **({"selection_control": dict(config["selection_control"])} if is_metric_families_experiment(experiment_id) else {})})
    if (is_metric_families_experiment(experiment_id) and "selection_control" in manifest
            and manifest["selection_control"] != config["selection_control"]):
        raise DirectExp1RunnerError("direct-exp1-selection-control-changed")
    if density_experiment and manifest["config_sha256"] != sha256_file(config_path):
        raise DirectExp1RunnerError("direct-exp1-density-config-changed")
    if (oracle_targets is not None) and manifest.get("oracle", {}).get("support_targets_sha256") != oracle_targets.sha256:
        raise DirectExp1RunnerError("direct-exp1-oracle-targets-changed")

    def record(phase: str, **fields) -> None:
        manifest["phases"][phase] = {"completed_at": _now(), **fields}
        write_json(manifest_path, manifest)

    if "selection" in phases:
        seed, = direct_exp1_seeds(experiment_id)
        rows = []
        for condition in ("lightweight_only", DENSITY_CONDITION):
            slot_id = f"{experiment_id}-{seed}-{condition}"
            slot_root = output / "selection" / slot_id
            config_path = slot_workflow_config(configs, seed, condition)
            augmented = condition == DENSITY_CONDITION
            result = run_workflow(
                config_path=config_path, output_dir=slot_root, source_input=source,
                selected_condition=WorkflowConditionId.LIGHTWEIGHT_ONLY,
                stop_after="selection_full", lightweight_density=augmented,
            )
            if result.pause is None or "selection_full" not in result.pause.completed_steps:
                raise DirectExp1RunnerError(f"direct-exp1-selection-incomplete:{slot_id}")
            candidates_path = slot_root / "stages" / "selection_full" / "improvement_candidates.jsonl"
            candidates = read_jsonl(candidates_path, ImprovementCandidate)
            workflow = load_workflow_config(config_path)
            protocol = load_lane_protocol(workflow.resolve(workflow.source.lane_configs[WorkflowConditionId.LIGHTWEIGHT_ONLY]))
            queued, deferred = plan_lane_candidates(
                protocol, candidates, preserve_selection_order=augmented,
            )[SignalFamily.LIGHTWEIGHT]
            rows.append({
                "condition": condition,
                "candidates_sha256": sha256_file(candidates_path),
                "selected_count": len(candidates),
                "queued_candidate_ids": [candidate.candidate_id for candidate in queued],
                "deferred_candidate_ids": [candidate.candidate_id for candidate in deferred],
            })
        record("selection", slots=rows)
        return {"status": "completed", "phases": ["selection"], "manifest": str(manifest_path)}

    if trial_slots:
        report = run_trial_slots(source=source, source_commit=source_commit, experiment_id=experiment_id,
                                 configs=configs, output_root=output, slot_count=trial_slots,
                                 oracle_targets=oracle_targets, link_policy=link_policy)
        record("trial", slot_count=trial_slots, trial_manifest=str(output / "trial" / "trial-manifest.json"))
        return {"status": "trial_completed", "slots": [row["execution_id"] for row in report["slots"]],
                "manifest": str(manifest_path)}

    authoring_root = output / "authoring"
    authoring_manifest = authoring_root / "authoring-manifest.json"
    if "authoring" in phases:
        run_direct_exp1_authoring(source_commit=source_commit, source=source, workflow_configs=configs,
                                  admitted_output_root=output, output_root=authoring_root, resume=resume,
                                  selected_seeds=selected_seeds,
                                  experiment_id=experiment_id, oracle_targets=oracle_targets,
                                  link_policy=link_policy,
                                  # S051a: the per-arm control frames of an E-EXP5 configuration.
                                  **({"control_frames": dict(config["selection_control"]["frames"])}
                                     if is_metric_families_experiment(experiment_id) else {}))
        record("authoring", authoring_manifest_sha256=sha256_file(authoring_manifest),
               selected_seeds=list(selected_seeds) if selected_seeds else list(direct_exp1_seeds(experiment_id)))

    private_root, public_root, scratch_root = (output / "evaluator-private", output / "evaluator-public",
                                               output / "evaluation-scratch")
    public_manifest = public_root / "prepared" / "evaluator-preparation-manifest.json"
    if "evaluator" in phases:
        for root in (private_root, public_root, scratch_root):
            root.mkdir(exist_ok=True)
        request_sha256 = sha256_file(carrier / "request.json")
        prepare_direct_exp1_evaluator(
            authoring_manifest_path=authoring_manifest,
            expected_authoring_manifest_sha256=sha256_file(authoring_manifest),
            evaluator_carrier_root=carrier, expected_request_sha256=request_sha256,
            admitted_private_root=private_root, private_output_root=private_root / "prepared",
            admitted_public_root=public_root, public_output_root=public_root / "prepared",
            admitted_scratch_root=scratch_root, scratch_root=scratch_root / "prepared",
            experiment_id=experiment_id, oracle_targets=oracle_targets,
            retained_source_commit=None if derivation is None else derivation["base_commit"],
            exp2_admission=exp2_admission)
        record("evaluator", evaluator_request_sha256=request_sha256,
               evaluator_preparation_manifest_sha256=sha256_file(public_manifest))

    # S051b: *k* per lane slot from its control slot's applied count, computed once
    # from the authoring manifest and recorded with every truncated phase.
    truncation = None
    if truncated:
        truncation = truncation_plan(read_json(authoring_manifest, DirectExp1AuthoringManifest))
        if not truncation:
            raise DirectExp1RunnerError("direct-exp1-truncation-no-lane-slot")

    if "requests" in phases:
        requests_root = output / requests_root_name
        if requests_root.exists():
            raise DirectExp1RunnerError("direct-exp1-requests-root-exists")
        # A rescoring pass (S025) can carry a newer evaluator identity than the
        # authoring run; the manifest keeps every identity it was run with.
        if manifest.get("retrieval_arena") != config["retrieval_arena"]:
            manifest.setdefault("retrieval_arena_history", []).append(manifest.get("retrieval_arena"))
            manifest["retrieval_arena"] = config["retrieval_arena"]
        request_manifest = prepare_direct_exp1_candidate_requests(
            authoring_manifest_path=authoring_manifest, evaluator_preparation_manifest_path=public_manifest,
            evaluator_source_root=scratch_root / "prepared" / "projected-source",
            admitted_request_root=output, request_root=requests_root,
            operator_script=_require_file(ra_operator_script, "direct-exp1-ra-operator"),
            host_shell_path=None, image_receipt_path=_require_file(ra_image_receipt, "direct-exp1-ra-receipt"),
            ranked_binding=candidate_ranked_binding(carrier, config), experiment_id=experiment_id,
            answer_policy=config["retrieval_arena"].get("answer_policy"),
            provider_image=config["retrieval_arena"].get("provider_image"),
            providers=config["retrieval_arena"].get("providers"),
            corpus_exclude_policy=config["retrieval_arena"]["corpus_exclude_policy"],
            corpus_faq_patterns=corpus_faq_patterns, expected_record_count=expected_record_count,
            truncation=truncation,
            replay_image_reference=(config["retrieval_arena"]["image"]
                                    if experiment_id == DENSITY_ARGO_EXPERIMENT_ID else None))
        plan = write_ra_plan(output_root=output, request_manifest=request_manifest,
                             operator_script=ra_operator_script, image_receipt=ra_image_receipt,
                             experiment_id=experiment_id, plan_name=request_plan_name)
        record("requests" if request_suffix is None else f"requests.{request_suffix}",
               ra_request_manifest_sha256=sha256_file(requests_root / "request-manifest.json"),
               ra_plan=str(plan), ready_slots=sum(1 for s in request_manifest["slots"] if s["state"] == "ready"),
               providers=request_manifest["providers"], requests_root=requests_root_name,
               **({"truncation": _truncation_summary(request_manifest)} if truncation is not None else {}))

    if "navigation" in phases:
        navigation = config["retrieval_arena"].get("navigation")
        if (type(navigation) is not dict or set(navigation) != {"seeds", "conditions", "provider"}
                or type(navigation["provider"]) is not dict):
            raise DirectExp1RunnerError("direct-exp1-navigation-config")
        navigation_root = output / navigation_root_name
        if navigation_root.exists():
            raise DirectExp1RunnerError("direct-exp1-navigation-root-exists")
        if manifest.get("retrieval_arena") != config["retrieval_arena"]:
            manifest.setdefault("retrieval_arena_history", []).append(manifest.get("retrieval_arena"))
            manifest["retrieval_arena"] = config["retrieval_arena"]
        request_manifest = prepare_direct_exp1_candidate_requests(
            authoring_manifest_path=authoring_manifest, evaluator_preparation_manifest_path=public_manifest,
            evaluator_source_root=scratch_root / "prepared" / "projected-source",
            admitted_request_root=output, request_root=navigation_root,
            operator_script=_require_file(ra_operator_script, "direct-exp1-ra-operator"),
            host_shell_path=None, image_receipt_path=_require_file(ra_image_receipt, "direct-exp1-ra-receipt"),
            ranked_binding=candidate_ranked_binding(carrier, config), experiment_id=experiment_id,
            providers={"navigator": navigation["provider"]},
            selection={"seeds": list(navigation["seeds"]), "conditions": list(navigation["conditions"])},
            corpus_exclude_policy=config["retrieval_arena"]["corpus_exclude_policy"],
            corpus_faq_patterns=corpus_faq_patterns, expected_record_count=expected_record_count,
            truncation=truncation)
        plan = write_ra_plan(output_root=output, request_manifest=request_manifest,
                             operator_script=ra_operator_script, image_receipt=ra_image_receipt,
                             experiment_id=experiment_id, plan_name=navigation_plan_name)
        record("navigation" if request_suffix is None else f"navigation.{request_suffix}",
               ra_request_manifest_sha256=sha256_file(navigation_root / "request-manifest.json"),
               ra_plan=str(plan), ready_slots=sum(1 for s in request_manifest["slots"] if s["state"] == "ready"),
               providers=request_manifest["providers"], selection=request_manifest["selection"],
               requests_root=navigation_root_name,
               **({"truncation": _truncation_summary(request_manifest)} if truncation is not None else {}))
    if "search-navigation" in phases:
        block_name = "search_navigation_sensitivity" if sensitivity else "search_navigation"
        block = config["retrieval_arena"].get(block_name)
        expected = {"seeds", "conditions", "providers"} | ({"suffix"} if sensitivity else set())
        if (type(block) is not dict or set(block) != expected or type(block["providers"]) is not dict
                or set(block["providers"]) - set(SEARCH_NAVIGATION_ROLES) or not block["providers"]
                or any(type(spec) is not dict or spec.get("name") != SEARCH_NAVIGATION_PROVIDERS[role]
                       or spec.get("follow_links") is not (role == "links") for role, spec in block["providers"].items())
                or (sensitivity and REQUEST_SUFFIX.fullmatch(str(block["suffix"])) is None)):
            raise DirectExp1RunnerError(f"direct-exp1-{block_name.replace('_', '-')}-config")
        suffix = f".{block['suffix']}" if sensitivity else ("" if request_suffix is None else f".{request_suffix}")
        search_root = output / (SEARCH_NAVIGATION_REQUEST_ROOT + suffix)
        if search_root.exists():
            raise DirectExp1RunnerError("direct-exp1-search-navigation-root-exists")
        if manifest.get("retrieval_arena") != config["retrieval_arena"]:
            manifest.setdefault("retrieval_arena_history", []).append(manifest.get("retrieval_arena"))
            manifest["retrieval_arena"] = config["retrieval_arena"]
        request_manifest = prepare_direct_exp1_candidate_requests(
            authoring_manifest_path=authoring_manifest, evaluator_preparation_manifest_path=public_manifest,
            evaluator_source_root=scratch_root / "prepared" / "projected-source",
            admitted_request_root=output, request_root=search_root,
            operator_script=_require_file(ra_operator_script, "direct-exp1-ra-operator"),
            host_shell_path=None, image_receipt_path=_require_file(ra_image_receipt, "direct-exp1-ra-receipt"),
            ranked_binding=candidate_ranked_binding(carrier, config), experiment_id=experiment_id,
            providers={role: block["providers"][role] for role in SEARCH_NAVIGATION_ROLES if role in block["providers"]},
            selection={"seeds": list(block["seeds"]), "conditions": list(block["conditions"])},
            corpus_exclude_policy=config["retrieval_arena"]["corpus_exclude_policy"],
            corpus_faq_patterns=corpus_faq_patterns, expected_record_count=expected_record_count,
            truncation=truncation)
        plan_name = SEARCH_NAVIGATION_PLAN.replace(".json", suffix + ".json")
        plan = write_ra_plan(output_root=output, request_manifest=request_manifest,
                             operator_script=ra_operator_script, image_receipt=ra_image_receipt,
                             experiment_id=experiment_id, plan_name=plan_name)
        record("search-navigation" + suffix, ra_request_manifest_sha256=sha256_file(search_root / "request-manifest.json"),
               ra_plan=str(plan), ready_slots=sum(1 for s in request_manifest["slots"] if s["state"] == "ready"),
               providers=request_manifest["providers"], selection=request_manifest["selection"],
               requests_root=search_root.name,
               **({"truncation": _truncation_summary(request_manifest)} if truncation is not None else {}))
    return {"status": "completed", "phases": list(phases), "manifest": str(manifest_path)}


def _truncation_summary(request_manifest: dict) -> list[dict]:
    """S051b: the per-slot truncation records of a dose-matched request manifest (the run manifest keeps them)."""
    return [{"execution_id": slot["execution_id"], "state": slot["state"],
             **({"truncation": slot["truncation"]} if slot["state"] == "ready" else {"reason": slot.get("reason")})}
            for slot in request_manifest["slots"] if slot["state"] == "ready" or slot.get("reason")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run-direct-exp1", allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--workflow-config-dir", type=Path, required=True)
    parser.add_argument("--evaluator-carrier", type=Path, required=True)
    parser.add_argument("--ra-operator-script", type=Path, required=True)
    parser.add_argument("--ra-image-receipt", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--phase", action="append", choices=(*PHASES, "selection"), default=None)
    parser.add_argument("--trial-slots", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", action="append", type=int, choices=DIRECT_EXP1_SEEDS, default=None,
                        help="author only this seed now; other seeds' slots are retained as deferred")
    parser.add_argument("--request-suffix", default=None,
                        help="S044: write the requests phase to ra-requests.<suffix>/ and ra-plan.<suffix>.json; "
                             "S047: the navigation phase likewise to ra-requests-navigation.<suffix>/; "
                             "S046b: the search-navigation phase likewise to ra-requests-search-navigation.<suffix>/")
    parser.add_argument("--oracle-input-root", type=Path, default=None,
                        help="S037: the root holding support_targets.json alone (required for an E-EXP1o- id)")
    parser.add_argument("--sensitivity", action="store_true",
                        help="S046: with --phase search-navigation, write the search_navigation_sensitivity block's "
                             "requests to ra-requests-search-navigation.<suffix>")
    parser.add_argument("--truncated", action="store_true",
                        help="S051b: with --phase requests / navigation / search-navigation on an E-EXP5 configuration, "
                             "write the dose-matched roots (ra-requests.truncated, ra-plan.truncated.json, ...): each lane "
                             "arm's candidate export applies only its first k applied patches in priority order, "
                             "k = its control's applied count")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        result = run_direct_exp1(
            config_path=arguments.config, source_repo=arguments.source_repo,
            source_commit=arguments.source_commit.lower(), workflow_config_dir=arguments.workflow_config_dir,
            evaluator_carrier=arguments.evaluator_carrier, ra_operator_script=arguments.ra_operator_script,
            ra_image_receipt=arguments.ra_image_receipt, output_root=arguments.output_root,
            phases=arguments.phase or PHASES, trial_slots=arguments.trial_slots, resume=arguments.resume,
            selected_seeds=arguments.seed, request_suffix=arguments.request_suffix,
            oracle_input_root=arguments.oracle_input_root, sensitivity=arguments.sensitivity,
            truncated=arguments.truncated)
    except Exception as error:  # noqa: BLE001 - the failure record is the deliverable
        import traceback
        failure = {"status": "failed", "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc(), "recorded_at": _now()}
        try:
            write_json(Path(arguments.output_root) / "runner-failure.json", failure)
        except OSError:
            pass
        print(json.dumps({"status": "failed", "error": failure["error"]}), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
