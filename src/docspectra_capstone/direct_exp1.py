"""Bounded historical EXP-1 phases outside B1--B6 qualification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from docspectra_capstone.artifacts import (
    finalize_manifest, read_json, sha256_file, validate_manifest_hash, write_json,
)
from docspectra_capstone.contracts.direct_exp1 import (
    DIRECT_EXP1_CONDITIONS, DIRECT_EXP1_ID, DIRECT_EXP1_IDS, DIRECT_EXP1_RECORD_COUNT, DIRECT_EXP1_SEEDS,
    DENSITY_ARGO_EXPERIMENT_ID, DENSITY_CONDITION, EXP5_CONTROL_CONDITION_LANES,
    DirectExp1AuthoringManifest, DirectExp1AuthoringSlot,
    DirectExp1EvaluatorPreparationManifest, DirectExp1EvaluatorPreparationSlot,
    control_lane_of, direct_exp1_conditions, direct_exp1_seeds, has_control_arm, is_control_condition, is_lifted_lane_experiment,
    is_link_policy_experiment, is_metric_families_experiment, is_oracle_experiment, is_two_corpus_experiment,
    workflow_condition,
)
from docspectra_capstone import exp2_corpus
from docspectra_capstone.selection_control import CONTROL_RULE, CONTROL_RULE_V2, SelectionControl, SelectionControlV2
from docspectra_capstone.contracts.core import SignalFamily
from docspectra_capstone.link_policy import LinkPolicy
from docspectra_capstone.oracle_support import (
    OracleSupportError, OracleSupportTargets, support_target_ids_from_support,
)
from docspectra_capstone.contracts.core import RunStatus
from docspectra_capstone.contracts.governance import CandidateBranchManifest
from docspectra_capstone.contracts.workflow import WorkflowConditionId
from docspectra_capstone.source_governance import RepositorySource
from docspectra_capstone.workflow.engine import WorkflowError, WorkflowRunResult, run_workflow
from docspectra_capstone.retrieval import evaluator_preparation
from docspectra_capstone.retrieval.ra_docker import build_registered_ra_candidate_request, candidate_provider_config
from docspectra_capstone.contracts.retrieval import RetrievalArenaV2Binding
from docspectra_capstone.isolation.engine import ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION


class DirectExp1Error(ValueError):
    pass


CONDITIONS = DIRECT_EXP1_CONDITIONS
SEEDS = DIRECT_EXP1_SEEDS
EXPERIMENT_ID = DIRECT_EXP1_ID
EXPERIMENT_IDS = DIRECT_EXP1_IDS


def _admit_experiment_id(experiment_id: str) -> str:
    if experiment_id not in EXPERIMENT_IDS:
        raise DirectExp1Error("direct-exp1-experiment-id")
    return experiment_id


def _workflow_failure_code(error: BaseException) -> str:
    return "workflow_failed" if isinstance(error, WorkflowError) else f"slot_failed:{type(error).__name__}"


def candidate_upstream_commit(candidate: CandidateBranchManifest, candidate_path: Path) -> str | None:
    """Return the upstream source commit one candidate binds to.

    Governance candidates carry ``upstream_source_commit`` directly. The
    no-change control candidate carries only its source-identity proof, so its
    upstream commit is read from the slot's ingestion corpus snapshot, which
    must share that exact source identity manifest hash.
    """
    if candidate.upstream_source_commit is not None:
        return candidate.upstream_source_commit
    if candidate.source_identity_manifest_hash is None:
        return None
    for parent in Path(candidate_path).resolve().parents:
        snapshot_path = parent / "stages" / "ingestion" / "corpus_snapshot.json"
        if snapshot_path.is_file():
            snapshot = json.loads(snapshot_path.read_bytes())
            if snapshot.get("source_identity_manifest_hash") != candidate.source_identity_manifest_hash:
                return None
            value = snapshot.get("upstream_source_commit")
            return value if isinstance(value, str) else None
    return None


def slot_workflow_config(configs: Mapping[int, object], seed: int, condition: str) -> Path:
    """The seed YAML of one slot: per seed, or per (seed, condition) under S038's ``{condition}`` name."""
    entry = configs[seed]
    if isinstance(entry, Mapping):
        return Path(entry[condition])
    return Path(entry)  # type: ignore[arg-type]


def _admit_workflow_configs(workflow_configs: Mapping[int, object], conditions: Sequence[str],
                            seeds: Sequence[int]) -> dict[int, object]:
    if set(workflow_configs) != set(seeds):
        raise DirectExp1Error("direct-exp1-workflow-configs")
    configs: dict[int, object] = {}
    for seed in seeds:
        entry = workflow_configs[seed]
        if isinstance(entry, Mapping):
            if set(entry) != set(conditions):
                raise DirectExp1Error("direct-exp1-workflow-configs")
            resolved = {}
            for condition, value in entry.items():
                path = Path(value)  # type: ignore[arg-type]
                if not path.is_absolute() or path.is_symlink() or not path.is_file():
                    raise DirectExp1Error("direct-exp1-workflow-configs")
                resolved[condition] = path.resolve(strict=True)
            configs[seed] = resolved
        else:
            path = Path(entry)  # type: ignore[arg-type]
            if not path.is_absolute() or path.is_symlink() or not path.is_file():
                raise DirectExp1Error("direct-exp1-workflow-configs")
            configs[seed] = path.resolve(strict=True)
    return configs


def run_direct_exp1_authoring(
    *,
    source_commit: str,
    source: RepositorySource,
    workflow_configs: Mapping[int, object],
    admitted_output_root: Path,
    output_root: Path,
    workflow_runner: Callable[..., WorkflowRunResult] = run_workflow,
    resume: bool = False,
    experiment_id: str = DIRECT_EXP1_ID,
    selected_seeds: Sequence[int] | None = None,
    oracle_targets: OracleSupportTargets | None = None,
    link_policy: LinkPolicy | None = None,
    control_frames: Mapping[str, str] | None = None,
) -> DirectExp1AuthoringManifest:
    """Run all fixed authoring slots without any evaluator mount or input.

    S051: under an ``E-EXP5-`` id ``control_frames`` (control condition ->
    ``corpus`` | ``rule_pool``, read by the runner from the experiment
    configuration's ``selection_control`` block, one entry per control
    condition) is required; each control slot samples its lane under its
    frame with ``seeded_random_lane_v2``. Outside EXP-5 it is refused.

    S037: under an ``E-EXP1o-`` id the inventory is the oracle condition list
    and ``oracle_targets`` (the ids-only support target file the runner
    admitted) is required and passed to every workflow slot; each oracle
    condition runs the workflow condition it names and keeps the oracle name
    on its slot. Outside the arm ``oracle_targets`` is refused.

    With ``resume`` an existing output root is reused: a slot whose directory
    already holds exactly one hash-valid candidate branch manifest bound to
    ``source_commit`` is adopted without re-running the workflow; any other
    existing slot directory is removed and the slot runs again.

    With ``selected_seeds`` only those seeds are authored now; every slot of
    a deferred seed is retained as ``failed`` with code
    ``slot_deferred:seed_not_selected`` (no slot directory is written), so a
    later ``resume`` over all seeds runs exactly the deferred slots. This is
    how S024 checks the dose on seed 391960843 before the other two seeds.
    """

    experiment_id = _admit_experiment_id(experiment_id)
    conditions = direct_exp1_conditions(experiment_id)
    seeds = direct_exp1_seeds(experiment_id)
    # S038: the link policy is present exactly under an E-EXP4- id and never
    # beside oracle targets (the plan is corpus-derived; support ids are the
    # S037 oracle and are refused here).
    if link_policy is not None and oracle_targets is not None:
        raise DirectExp1Error("link-policy-oracle-forbidden")
    # S023c: the control condition exists only in the EXP-2L inventory; its
    # rule is built per slot from the slot's seed (no input file, no block).
    # S051: the EXP-5 inventory carries two per-lane control conditions whose
    # v2 rule needs the frame the experiment configuration fixes
    # (``control_frame``) and the S051 rule catalog; the gate is has_control_arm.
    lifted = has_control_arm(experiment_id)
    if lifted and (oracle_targets is not None or link_policy is not None):
        raise DirectExp1Error("selection-control-arm-forbidden")
    if is_metric_families_experiment(experiment_id) != (control_frames is not None):
        raise DirectExp1Error("direct-exp1-control-frame")
    if control_frames is not None and set(control_frames) != {c for c in conditions if is_control_condition(c)}:
        raise DirectExp1Error("direct-exp1-control-frame")
    control_frame = None if control_frames is None else dict(sorted(control_frames.items()))
    if is_oracle_experiment(experiment_id) != (oracle_targets is not None):
        raise DirectExp1Error("direct-exp1-oracle-targets")
    if is_link_policy_experiment(experiment_id) != (link_policy is not None):
        raise DirectExp1Error("direct-exp1-link-policy")
    expected_commit = source.expected_commit.value
    if source_commit != expected_commit:
        raise DirectExp1Error("direct-exp1-source-commit")
    configs = _admit_workflow_configs(workflow_configs, conditions, seeds)
    admitted = Path(admitted_output_root)
    root = Path(output_root)
    if (not admitted.is_absolute() or admitted.is_symlink() or not admitted.is_dir()
            or not root.is_absolute() or (root.exists() and not resume)
            or root.parent.resolve(strict=True) != admitted.resolve(strict=True)):
        raise DirectExp1Error("direct-exp1-output-root")
    seeds_now = set(seeds) if selected_seeds is None else set(selected_seeds)
    if not seeds_now or not seeds_now <= set(seeds):
        raise DirectExp1Error("direct-exp1-selected-seeds")
    root.mkdir(exist_ok=resume)
    slots: list[DirectExp1AuthoringSlot] = []
    for seed in seeds:
        for condition in conditions:
            execution_id = f"{experiment_id}-{seed}-{condition}"
            slot_root = root / "slots" / execution_id
            slot_root.parent.mkdir(exist_ok=True)
            if resume and slot_root.exists():
                adopted = _adopt_completed_slot(slot_root, source_commit)
                if adopted is not None:
                    slots.append(DirectExp1AuthoringSlot(
                        execution_id=execution_id, seed=seed, condition=condition,
                        state="completed", **adopted))
                    continue
                shutil.rmtree(slot_root)
            if seed not in seeds_now:
                slots.append(DirectExp1AuthoringSlot(
                    execution_id=execution_id, seed=seed, condition=condition,
                    state="failed", failure_code="slot_deferred:seed_not_selected"))
                continue
            try:
                result = workflow_runner(
                    config_path=slot_workflow_config(configs, seed, condition), output_dir=slot_root,
                    selected_condition=WorkflowConditionId(workflow_condition(condition)),
                    allow_live_ollama=True, source_input=source,
                    **({"lightweight_density": True} if condition == DENSITY_CONDITION else {}),
                    **({"oracle_targets": oracle_targets} if oracle_targets is not None else {}),
                    # S038: the baseline slot authors nothing and gets no plan; the arms do.
                    **({"link_policy": link_policy} if link_policy is not None and condition != "baseline" else {}),
                    # S023c: the control slot samples with its own seed; every other slot is untouched.
                    # S051: an EXP-5 control slot samples its lane under the configured frame (v2).
                    **({"selection_control": _slot_selection_control(experiment_id, condition, seed, control_frames)}
                       if is_control_condition(condition) else {}),
                )
                if (result.output_dir.resolve() != slot_root.resolve()
                        or result.pause is not None or result.manifest is None
                        or len(result.manifest.condition_records) != 1):
                    raise DirectExp1Error("direct-exp1-workflow-incomplete")
                record = result.manifest.condition_records[0]
                if record.condition_id.value != workflow_condition(condition) or record.status is not RunStatus.COMPLETED:
                    raise DirectExp1Error("direct-exp1-workflow-result-binding")
                prefix = "control" if condition == "baseline" else "governance"
                candidate_path = slot_root / record.artifact_root / prefix / "candidate_branch_manifest.json"
                if candidate_path.is_symlink() or not candidate_path.is_file():
                    raise DirectExp1Error("direct-exp1-candidate-file")
                candidate = read_json(candidate_path, CandidateBranchManifest)
                validate_manifest_hash(candidate)
                if (candidate.manifest_hash != record.candidate_manifest_hash
                        or candidate.run_id != record.run_id
                        or candidate.candidate_commit != record.candidate_commit
                        or candidate.candidate_tree != record.candidate_tree
                        or candidate_upstream_commit(candidate, candidate_path) != source_commit):
                    raise DirectExp1Error("direct-exp1-candidate-binding")
                slots.append(DirectExp1AuthoringSlot(
                    execution_id=execution_id, seed=seed, condition=condition, state="completed",
                    candidate_manifest_path=str(candidate_path),
                    candidate_manifest_sha256=sha256_file(candidate_path),
                    candidate_commit=candidate.candidate_commit, candidate_tree=candidate.candidate_tree,
                ))
            except DirectExp1Error:
                raise
            except Exception as error:  # noqa: BLE001 - every slot failure is retained, never fatal
                # Complete failure retention: a governance, application, or
                # inference failure inside one slot is recorded with its type
                # and the campaign continues; only lane-level binding errors
                # (DirectExp1Error) abort.
                slots.append(DirectExp1AuthoringSlot(
                    execution_id=execution_id, seed=seed, condition=condition,
                    state="failed", failure_code=_workflow_failure_code(error),
                ))
                write_json(root / "slots" / f"{execution_id}.failure.json", {
                    "execution_id": execution_id, "error_type": type(error).__name__,
                    "message": str(error)[:4000]})
    manifest = DirectExp1AuthoringManifest.model_validate(finalize_manifest({
        "schema_version": "docspectra.direct_exp1_authoring.v1",
        "experiment_id": experiment_id, "source_commit": source_commit,
        "conditions": list(conditions), "seeds": list(seeds),
        "slots": [slot.model_dump(mode="json") for slot in slots],
        "metadata": (oracle_targets.identity if oracle_targets is not None
                     else link_policy.identity if link_policy is not None
                     else {"control": True,
                           "selection_control_rule": (CONTROL_RULE_V2 if is_metric_families_experiment(experiment_id)
                                                      else CONTROL_RULE),
                           "control_conditions": [c for c in conditions if is_control_condition(c)],
                           **({"selection_control_frames": control_frame} if control_frame is not None else {})} if lifted
                     else {}),
    }))
    write_json(root / "authoring-manifest.json", manifest)
    validate_manifest_hash(manifest)
    return manifest


def _slot_selection_control(experiment_id: str, condition: str, seed: int,
                            control_frames: Mapping[str, str] | None) -> SelectionControl | SelectionControlV2:
    """S023c: v1 for an EXP-2L control slot; S051: v2 with the arm's frame for an EXP-5 control slot."""
    if is_metric_families_experiment(experiment_id):
        if control_frames is None or condition not in control_frames:
            raise DirectExp1Error("direct-exp1-control-frame")
        return SelectionControlV2(seed=seed, lane=SignalFamily(control_lane_of(condition)),
                                  frame=control_frames[condition])
    return SelectionControl(seed=seed)


def _adopt_completed_slot(slot_root: Path, source_commit: str) -> dict[str, str] | None:
    """Return the completed-slot fields for one resumable slot, else None.

    S051b D4: a slot is adopted only when its workflow finished — the
    condition is in ``workflow_run_status.json``'s completed set with no
    failed condition and its isolation scan passed — not on the candidate
    manifest alone (the E-EXP5 VS Code ``structural_control`` slot had a
    candidate branch but had failed at ``finalize_observability``, and a
    resume adopted it without a scan, 2026-09-21).
    """
    try:
        status = json.loads((slot_root / "workflow_run_status.json").read_bytes())
        scan = json.loads((slot_root / "authoring_isolation_scan.json").read_bytes())
    except (OSError, ValueError):
        return None
    if (not status.get("completed_conditions") or status.get("failed_conditions")
            or status.get("authoring_isolation_passed") is not True or scan.get("passed") is not True):
        return None
    candidates = [path for path in slot_root.rglob("candidate_branch_manifest.json")
                  if not path.is_symlink() and path.is_file()]
    if len(candidates) != 1:
        return None
    candidate_path = candidates[0]
    try:
        candidate = read_json(candidate_path, CandidateBranchManifest)
        validate_manifest_hash(candidate)
    except Exception:
        return None
    if candidate_upstream_commit(candidate, candidate_path) != source_commit:
        return None
    return {
        "candidate_manifest_path": str(candidate_path),
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "candidate_commit": candidate.candidate_commit,
        "candidate_tree": candidate.candidate_tree,
    }


def _admit_new_child(path: Path, admitted_root: Path, code: str) -> tuple[Path, Path]:
    root = Path(admitted_root)
    child = Path(path)
    if (not root.is_absolute() or root.is_symlink() or not root.is_dir()
            or not child.is_absolute() or ".." in child.parts or child.exists()
            or child.parent.resolve(strict=True) != root.resolve(strict=True)):
        raise DirectExp1Error(code)
    return child, root.resolve(strict=True)


def prepare_direct_exp1_evaluator(
    *,
    authoring_manifest_path: Path,
    expected_authoring_manifest_sha256: str,
    evaluator_carrier_root: Path,
    expected_request_sha256: str,
    admitted_private_root: Path,
    private_output_root: Path,
    admitted_public_root: Path,
    public_output_root: Path,
    admitted_scratch_root: Path,
    scratch_root: Path,
    git_executable: Path = Path("/usr/bin/git"),
    retained_source_commit: str | None = None,
    retained_source_docs_tree: str = "ccf648d676ed76f865c1bd23c735bba05edbb5d7",
    experiment_id: str = DIRECT_EXP1_ID,
    oracle_targets: OracleSupportTargets | None = None,
    exp2_admission: Mapping | None = None,
) -> DirectExp1EvaluatorPreparationManifest:
    """Prepare private evaluator inputs and a public commitment manifest.

    This capsule phase launches no evaluator and emits no query membership.
    S037: under an ``E-EXP1o-`` id the target ids the arm authored with must
    equal the projected ``support.json``'s target ids (closure), else refused.
    S023: under an ``E-EXP2-`` id the carrier is an EXP-2 corpus carrier
    (``exp2_corpus``): ``exp2_admission`` -- the configuration, the source
    pin and its commit -- is required, the carrier is verified against it
    (every hash, the hygiene, the landing split recomputed), the retained
    questions are projected into the nine-file package and the allocation is
    checked against the configuration's ``expected_counts``; the retained
    S019 lock path is not read.
    """

    experiment_id = _admit_experiment_id(experiment_id)
    two_corpus = is_two_corpus_experiment(experiment_id)
    if two_corpus != (exp2_admission is not None):
        raise DirectExp1Error("direct-exp1-exp2-admission")
    expected_counts = (0, DIRECT_EXP1_RECORD_COUNT, 0)
    if two_corpus:
        counts = exp2_admission["config"]["evaluation"]["expected_counts"]
        expected_counts = (counts["development"], counts["evaluator_only"], counts["ineligible"])
    authoring_path = Path(authoring_manifest_path)
    if (not authoring_path.is_absolute() or authoring_path.is_symlink()
            or not authoring_path.is_file()
            or sha256_file(authoring_path) != expected_authoring_manifest_sha256):
        raise DirectExp1Error("direct-exp1-authoring-admission")
    authoring = read_json(authoring_path, DirectExp1AuthoringManifest)
    validate_manifest_hash(authoring)
    if authoring.experiment_id != experiment_id:
        raise DirectExp1Error("direct-exp1-experiment-id")

    private, admitted_private = _admit_new_child(
        private_output_root, admitted_private_root, "direct-exp1-evaluator-private")
    public, admitted_public = _admit_new_child(
        public_output_root, admitted_public_root, "direct-exp1-evaluator-public")
    work, admitted_scratch = _admit_new_child(
        scratch_root, admitted_scratch_root, "direct-exp1-evaluation-scratch")
    roots = (admitted_private, admitted_public, admitted_scratch)
    if len(set(roots)) != len(roots) or any(
            left in right.parents or right in left.parents
            for index, left in enumerate(roots) for right in roots[index + 1:]):
        raise DirectExp1Error("direct-exp1-evaluator-root-overlap")
    carrier_input = Path(evaluator_carrier_root)
    if not carrier_input.is_absolute() or carrier_input.is_symlink():
        raise DirectExp1Error("direct-exp1-evaluator-carrier")
    carrier = carrier_input.resolve(strict=True)
    protected = (authoring_path.resolve(strict=True), carrier)
    if any(root == item or root in item.parents or item in root.parents
           for root in roots for item in protected):
        raise DirectExp1Error("direct-exp1-evaluator-root-overlap")
    required = {
        "request.json", "historical-ra.bundle", "s019_argo_development_baseline.lock.json",
        "immutable_development_evaluator_policy.yaml", "exposure.json", "provider.json",
        "image.json", "requirements.lock", "retained",
    }
    if two_corpus:
        required = set(exp2_corpus.CARRIER_FILES)
    if (not carrier.is_dir() or required != {path.name for path in carrier.iterdir()}):
        raise DirectExp1Error("direct-exp1-evaluator-carrier")
    for name in required - {"retained"}:
        path = carrier / name
        if path.is_symlink() or not path.is_file():
            raise DirectExp1Error("direct-exp1-evaluator-carrier")
    if not two_corpus and ((carrier / "retained").is_symlink() or not (carrier / "retained").is_dir()):
        raise DirectExp1Error("direct-exp1-evaluator-carrier")
    exp2_verified: dict | None = None
    if two_corpus:
        try:
            exp2_verified = exp2_corpus.verify_corpus_carrier(
                carrier_root=carrier, config=exp2_admission["config"],
                source_repo=Path(exp2_admission["source_repo"]), source_commit=authoring.source_commit)
        except (exp2_corpus.Exp2CorpusError, ValueError, OSError) as error:
            raise DirectExp1Error(f"direct-exp1-exp2-carrier:{str(error)[:120]}") from error
        if exp2_admission["source_commit"] != authoring.source_commit:
            raise DirectExp1Error("direct-exp1-exp2-carrier:source-commit")

    request = carrier / "request.json"
    if sha256_file(request) != expected_request_sha256:
        raise DirectExp1Error("direct-exp1-evaluator-request")
    git_input = Path(git_executable)
    if (not git_input.is_absolute() or git_input.is_symlink()
            or git_input.resolve(strict=True) != Path("/usr/bin/git").resolve(strict=True)
            or not git_input.is_file()):
        raise DirectExp1Error("direct-exp1-git-executable")
    created: list[Path] = []
    try:
        for path in (private, public, work):
            path.mkdir()
            created.append(path)
        projected = work / "projected-source"
        repository = work / "historical-ra"
        projected.mkdir()
        if two_corpus:
            assert exp2_verified is not None
            evaluator_preparation.project_exp2_carrier_inputs(
                carrier_root=carrier, retained_ids=exp2_verified["retained_ids"],
                support=exp2_verified["support"], corpus_id=exp2_admission["config"]["corpus_id"],
                source_root=projected, expected_request_sha256=expected_request_sha256)
        else:
            completed = subprocess.run(
                [str(git_input), "clone", "--no-hardlinks", str(carrier / "historical-ra.bundle"),
                 str(repository)], check=False, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                     "TZ": "UTC", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"},
            )
            if completed.returncode != 0:
                raise DirectExp1Error("direct-exp1-evaluator-repository")
            evaluator_preparation.project_retained_s019_inputs(
                retained_lock_path=carrier / "s019_argo_development_baseline.lock.json",
                retained_root=carrier / "retained",
                immutable_policy_path=carrier / "immutable_development_evaluator_policy.yaml",
                evaluator_repository=repository, request_path=request,
                exposure_path=carrier / "exposure.json", provider_path=carrier / "provider.json",
                image_receipt_path=carrier / "image.json",
                dependency_lock_path=carrier / "requirements.lock", source_root=projected,
                expected_request_sha256=expected_request_sha256,
                # S047: a derived source pin (Part 2) authors on a commit whose
                # base the retained evaluator lock names; the runner passes it.
                expected_source_commit=(authoring.source_commit if retained_source_commit is None
                                        else retained_source_commit),
                expected_source_docs_tree=retained_source_docs_tree,
            )
        commitments = evaluator_preparation.prepare_evaluator_inputs(
            source_root=projected, private_output_root=private, public_root=public,
            expected_request_sha256=expected_request_sha256,
        )
        isolation = commitments.isolation
        if ((isolation.development_count, isolation.held_out_count, isolation.ineligible_count)
                != expected_counts
                or isolation.split_policy_version
                != ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION):
            raise DirectExp1Error("direct-exp1-evaluator-allocation")
        evaluator_preparation.validate_evaluator_inputs(
            source_root=projected, private_output_root=private, public_root=public,
            expected_request_sha256=expected_request_sha256,
            expected_manifest_hash=commitments.manifest_hash,
        )
        # S037 closure: the ids the arm's authoring read (the authoring
        # manifest's label) must be exactly the target ids of this campaign's
        # own support.json; the arm is then labelled on this manifest too.
        oracle_closure: dict = {}
        if is_oracle_experiment(experiment_id):
            label = authoring.metadata
            try:
                projected_ids = support_target_ids_from_support(projected / "support.json")
            except (OSError, ValueError, OracleSupportError) as error:
                raise DirectExp1Error("direct-exp1-oracle-support-closure") from error
            if (label.get("oracle") is not True or oracle_targets is None
                    or tuple(oracle_targets.target_ids) != projected_ids
                    or label.get("support_targets_sha256") != oracle_targets.sha256):
                raise DirectExp1Error("direct-exp1-oracle-support-closure")
            oracle_closure = {**oracle_targets.identity, "support_sha256": sha256_file(projected / "support.json"),
                              "support_closure": "target_ids_equal"}
        elif authoring.metadata.get("oracle") is True or oracle_targets is not None:
            raise DirectExp1Error("direct-exp1-oracle-targets")
        manifest_label: dict = oracle_closure
        if is_link_policy_experiment(experiment_id):
            # S038: the arms' label rides through to the evaluator manifest;
            # no closure against evaluator data exists because the plan read none.
            if "link_policy" not in authoring.metadata:
                raise DirectExp1Error("direct-exp1-link-policy")
            manifest_label = dict(authoring.metadata)
        elif "link_policy" in authoring.metadata:
            raise DirectExp1Error("direct-exp1-link-policy")
        # S023c: the control label rides through to the evaluator manifest; no
        # closure against evaluator data exists because the sample read none.
        if has_control_arm(experiment_id) != (authoring.metadata.get("control") is True):
            raise DirectExp1Error("direct-exp1-selection-control")
        if has_control_arm(experiment_id):
            manifest_label = dict(authoring.metadata)
        if two_corpus:
            # S023: the public manifest names the corpus, the carrier, the
            # question policy and its counts -- never a question, an answer
            # or a support membership (the removal ids are in the carrier).
            assert exp2_verified is not None
            carrier_document = exp2_verified["carrier"]
            policy = carrier_document["question_policy"]
            # S023c review FIX-1: every EXP-2L id is also two-corpus; the corpus
            # label is merged over the control label, never in its place.
            manifest_label = {
                **manifest_label,
                "corpus_id": carrier_document["corpus_id"], "carrier_manifest_hash": carrier_document["manifest_hash"],
                "corpus_exclude_policy": carrier_document["pages"]["exclude_policy"],
                "faq_patterns": list(carrier_document["pages"]["faq_patterns"]),
                "excluded_document_count": carrier_document["pages"]["excluded_count"],
                "retained_document_count": carrier_document["pages"]["retained"],
                "question_policy": policy["policy_id"], "question_count": policy["question_count"],
                "retained_question_count": policy["retained_count"], "removed_counts": dict(policy["removed_counts"]),
                "landing_split_counts": dict(carrier_document["landing_split"]["counts"]),
            }
        slots = []
        for row in authoring.slots:
            if row.state == "failed":
                slots.append(DirectExp1EvaluatorPreparationSlot(
                    execution_id=row.execution_id, seed=row.seed, condition=row.condition,
                    state="unavailable", reason="authoring_failed"))
            else:
                slots.append(DirectExp1EvaluatorPreparationSlot(
                    execution_id=row.execution_id, seed=row.seed, condition=row.condition,
                    state="eligible", candidate_manifest_sha256=row.candidate_manifest_sha256,
                    candidate_commit=row.candidate_commit, candidate_tree=row.candidate_tree))
        manifest = DirectExp1EvaluatorPreparationManifest.model_validate(finalize_manifest({
            "schema_version": "docspectra.direct_exp1_evaluator_preparation.v1",
            "experiment_id": experiment_id, "source_commit": authoring.source_commit,
            "authoring_manifest_sha256": expected_authoring_manifest_sha256,
            "authoring_manifest_hash": authoring.manifest_hash,
            "evaluator_request_sha256": expected_request_sha256,
            "evaluator_commitments_hash": commitments.manifest_hash,
            "evaluator_record_count": isolation.held_out_count,
            "conditions": list(authoring.conditions), "seeds": list(authoring.seeds),
            "slots": [slot.model_dump(mode="json") for slot in slots],
            "metadata": manifest_label,
        }))
        write_json(public / "evaluator-preparation-manifest.json", manifest)
        validate_manifest_hash(manifest)
        return manifest
    except Exception as error:
        for path in reversed(created):
            try:
                if (path.exists() and not path.is_symlink()
                        and path.parent.resolve(strict=True) in roots):
                    shutil.rmtree(path)
            except Exception as cleanup_error:
                error.add_note(f"direct-exp1-cleanup-failed:{path}:{cleanup_error}")
        raise


_RA_EXPORT_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
                  "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                  "GIT_AUTHOR_NAME": "docspectra-direct-exp1", "GIT_AUTHOR_EMAIL": "direct-exp1@docspectra.invalid",
                  "GIT_COMMITTER_NAME": "docspectra-direct-exp1", "GIT_COMMITTER_EMAIL": "direct-exp1@docspectra.invalid",
                  "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"}


def _export_git(repo: Path, *arguments: str, git_executable: Path = Path("/usr/bin/git"),
                trusted_mount: bool = False, input_text: str | None = None) -> str:
    # S047: the source pin is a read-only bind mount owned by another uid; git
    # must be told it is safe (the export repositories are the capsule's own).
    safe = ["-c", f"safe.directory={repo}"] if trusted_mount else []
    # S051b: ``git apply`` of a replayed patch reads the diff text from stdin.
    completed = subprocess.run([str(git_executable), *safe, "-C", str(repo), *arguments], check=False,
                               **({"stdin": subprocess.DEVNULL} if input_text is None else {"input": input_text}),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, env=_RA_EXPORT_ENV, timeout=300)
    if completed.returncode != 0:
        raise DirectExp1Error(f"direct-exp1-candidate-export:{arguments[0]}:{completed.stderr.strip()[:200]}")
    return completed.stdout.strip()


def export_candidate_for_ra(worktree: Path, candidate_commit: str, candidate_tree: str,
                            destination: Path, *, docs_root: str = "docs") -> dict[str, str]:
    """Publish one self-contained RA candidate repository.

    The authored candidate is a linked git worktree of the slot's translated
    source repository, whose ``.git`` file names a capsule-absolute gitdir that
    no other container can resolve, and its documentation tree sits at the
    worktree root while Retrieval Arena admits only a subdirectory corpus root.
    This writes a standalone repository whose single deterministic commit holds
    the exact candidate tree under ``docs_root``; document identities, derived
    from paths relative to that root, are unchanged.
    """
    destination = Path(destination)
    if destination.exists():
        raise DirectExp1Error("direct-exp1-candidate-export-exists")
    destination.mkdir(parents=True)
    _export_git(destination, "init", "-q")
    _export_git(destination, "config", "core.autocrlf", "false")
    _export_git(destination, "fetch", "-q", str(worktree), candidate_commit)
    if _export_git(destination, "rev-parse", "FETCH_HEAD^{tree}") != candidate_tree:
        raise DirectExp1Error("direct-exp1-candidate-export-tree")
    _export_git(destination, "read-tree", f"--prefix={docs_root}/", candidate_tree)
    export_tree = _export_git(destination, "write-tree")
    export_commit = _export_git(destination, "commit-tree", export_tree, "-m",
                                f"Retrieval Arena export of candidate {candidate_commit}")
    _export_git(destination, "update-ref", "HEAD", export_commit)
    _export_git(destination, "checkout", "-q", "-f", "HEAD", "--", ".")
    if _export_git(destination, "status", "--porcelain", "--untracked-files=all"):
        raise DirectExp1Error("direct-exp1-candidate-export-dirty")
    return {"export_commit": export_commit, "export_tree": export_tree,
            "authored_candidate_commit": candidate_commit, "authored_candidate_tree": candidate_tree,
            "docs_root": docs_root}


# S051b: the dose-matched (truncated) candidate export -- the lane arm's first
# *k* applied patches in the lane's priority order (``applied_patch_order`` of
# the candidate branch manifest, the order governance applied them in: rank
# within the rule first), *k* = the applied count of the arm's control slot at
# the same seed. The edge cases are fixed here, before any result exists
# (readiness review R2): *k* above the lane's applied count is
# ``lane_under_control_dose`` and exports the lane's natural tree (never a clamp
# called matched); *k* equal to it is ``equal_dose`` (the natural tree again);
# *k* = 0 is ``unchanged_source`` (the translated source tree, no patch);
# otherwise ``truncated``. The truncated tree is rebuilt by replaying the kept
# patches' diffs (``lane/patch_proposals.jsonl``) onto the parent tree in the
# export repository and must equal the receipt chain's ``index_tree`` after the
# *k*-th application -- every untouched file is therefore byte-identical to the
# natural export by construction, and a diff that drifted from its receipt's
# ``normalized_diff_hash`` is refused before it is applied.
TRUNCATION_RULE = "control_applied_count_v1"
TRUNCATED_REQUEST_SUFFIX = "truncated"
TRUNCATION_STATUSES = ("truncated", "unchanged_source", "equal_dose", "lane_under_control_dose")


def applied_patch_prefix(candidate_manifest: CandidateBranchManifest, k: int) -> dict:
    """The truncation record of one lane candidate at dose *k* (no export; pure)."""
    if type(k) is not int or isinstance(k, bool) or k < 0:
        raise DirectExp1Error(f"direct-exp1-truncation-k:{k!r}")
    order = list(candidate_manifest.applied_patch_order or candidate_manifest.applied_patch_ids or [])
    receipts = list(candidate_manifest.application_receipts or [])
    if ([receipt.patch_id for receipt in receipts] != order
            or [receipt.apply_ordinal for receipt in receipts] != list(range(1, len(order) + 1))
            or sorted(order) != sorted(candidate_manifest.applied_patch_ids or [])):
        raise DirectExp1Error("direct-exp1-truncation-receipt-order")
    parent_tree = candidate_manifest.candidate_parent_tree or candidate_manifest.translated_execution_tree
    if parent_tree is None:
        raise DirectExp1Error("direct-exp1-truncation-parent-tree")
    lane_applied = len(order)
    if k == 0:
        status, kept, expected_tree = "unchanged_source", [], parent_tree
    elif k > lane_applied:
        status, kept, expected_tree = "lane_under_control_dose", order, candidate_manifest.candidate_tree
    elif k == lane_applied:
        status, kept, expected_tree = "equal_dose", order, candidate_manifest.candidate_tree
    else:
        status, kept, expected_tree = "truncated", order[:k], receipts[k - 1].index_tree
    return {"rule": TRUNCATION_RULE, "k": k, "lane_applied": lane_applied, "status": status,
            "applied_patch_ids_kept": kept, "kept_count": len(kept), "expected_docs_tree": expected_tree,
            "receipt_normalized_diff_hashes": {receipt.patch_id: receipt.normalized_diff_hash for receipt in receipts[:len(kept)]}}


def truncation_plan(authoring: DirectExp1AuthoringManifest) -> dict[str, dict]:
    """*k* per completed lane slot from its control slot's applied count (same seed).

    A lane slot whose control slot did not complete carries no entry (the
    request row records ``control_slot_unavailable``); control and baseline
    slots never carry one -- the truncated arm is always the lane.
    """
    lanes = {lane: control for control, lane in EXP5_CONTROL_CONDITION_LANES.items()}
    by_key = {(slot.seed, slot.condition): slot for slot in authoring.slots}
    plan: dict[str, dict] = {}
    for slot in authoring.slots:
        if slot.condition not in lanes or slot.state != "completed":
            continue
        control = by_key.get((slot.seed, lanes[slot.condition]))
        if control is None or control.state != "completed":
            continue
        control_manifest = read_json(Path(control.candidate_manifest_path).resolve(strict=True), CandidateBranchManifest)
        validate_manifest_hash(control_manifest)
        plan[slot.execution_id] = {"k": len(control_manifest.applied_patch_ids or []),
                                   "control_execution_id": control.execution_id,
                                   "control_condition": control.condition}
    return plan


def export_truncated_candidate_for_ra(worktree: Path, candidate_manifest: CandidateBranchManifest,
                                      patch_diffs: Mapping[str, str], k: int, destination: Path, *,
                                      docs_root: str = "docs") -> dict:
    """Publish the dose-matched RA candidate repository of one lane slot (see above).

    ``patch_diffs`` maps the lane's patch ids to their unified diffs (the
    lane's ``patch_proposals.jsonl``); only the kept ids are read.
    """
    record = applied_patch_prefix(candidate_manifest, k)
    candidate_commit, candidate_tree = candidate_manifest.candidate_commit, candidate_manifest.candidate_tree
    destination = Path(destination)
    if destination.exists():
        raise DirectExp1Error("direct-exp1-candidate-export-exists")
    destination.mkdir(parents=True)
    _export_git(destination, "init", "-q")
    _export_git(destination, "config", "core.autocrlf", "false")
    _export_git(destination, "fetch", "-q", str(worktree), candidate_commit)
    if _export_git(destination, "rev-parse", "FETCH_HEAD^{tree}") != candidate_tree:
        raise DirectExp1Error("direct-exp1-candidate-export-tree")
    parent_tree = candidate_manifest.candidate_parent_tree or candidate_manifest.translated_execution_tree
    if record["status"] == "truncated":
        base_tree = parent_tree
    elif record["status"] == "unchanged_source":
        base_tree = parent_tree
    else:
        base_tree = candidate_tree
    if _export_git(destination, "cat-file", "-t", base_tree) != "tree":
        raise DirectExp1Error("direct-exp1-truncated-export-base-tree")
    _export_git(destination, "read-tree", f"--prefix={docs_root}/", base_tree)
    if record["status"] == "truncated":
        # The kept patches replayed in priority order into the index and the working
        # tree (``-u`` refreshes the stat cache so ``apply --index`` trusts the files).
        _export_git(destination, "checkout-index", "-a", "-f", "-u")
        for patch_id in record["applied_patch_ids_kept"]:
            diff = patch_diffs.get(patch_id)
            if diff is None:
                raise DirectExp1Error(f"direct-exp1-truncated-export-diff-missing:{patch_id}")
            if hashlib.sha256(diff.encode("utf-8")).hexdigest() != record["receipt_normalized_diff_hashes"][patch_id]:
                raise DirectExp1Error(f"direct-exp1-truncated-export-diff-hash:{patch_id}")
            _export_git(destination, "apply", "--check", "--whitespace=error-all", f"--directory={docs_root}", "-",
                        input_text=diff)
            _export_git(destination, "apply", "--index", "--whitespace=error-all", f"--directory={docs_root}", "-",
                        input_text=diff)
    export_tree = _export_git(destination, "write-tree")
    docs_tree = _export_git(destination, "rev-parse", f"{export_tree}:{docs_root}")
    if docs_tree != record["expected_docs_tree"]:
        raise DirectExp1Error(f"direct-exp1-truncated-export-tree:{record['status']}:{docs_tree}")
    export_commit = _export_git(destination, "commit-tree", export_tree, "-m",
                                f"Retrieval Arena truncated export ({record['status']}, k={k}) of candidate {candidate_commit}")
    _export_git(destination, "update-ref", "HEAD", export_commit)
    _export_git(destination, "checkout", "-q", "-f", "HEAD", "--", ".")
    if _export_git(destination, "status", "--porcelain", "--untracked-files=all"):
        raise DirectExp1Error("direct-exp1-candidate-export-dirty")
    truncation = {key: value for key, value in record.items() if key != "receipt_normalized_diff_hashes"}
    return {"export_commit": export_commit, "export_tree": export_tree,
            "authored_candidate_commit": candidate_commit, "authored_candidate_tree": candidate_tree,
            "docs_root": docs_root, "truncation": truncation}


def read_patch_diffs(lane_root: Path) -> dict[str, str]:
    """``patch_id -> unified_diff`` of a lane's ``patch_proposals.jsonl``."""
    diffs: dict[str, str] = {}
    path = Path(lane_root) / "patch_proposals.jsonl"
    if not path.is_file():
        return diffs
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            diffs[row["patch_id"]] = row["unified_diff"]
    return diffs


SOURCE_DERIVATION_KIND = "path_removal_v1"
SOURCE_DERIVATION_FIELDS = {"kind", "base_commit", "base_docs_tree", "removed_paths", "rule"}


def validate_source_derivation_block(value: object) -> dict:
    """S047: the closed ``source_derivation`` block of a derived-pin configuration."""
    if (type(value) is not dict or set(value) != SOURCE_DERIVATION_FIELDS
            or value["kind"] != SOURCE_DERIVATION_KIND
            or any(type(value[name]) is not str or re.fullmatch(r"[0-9a-f]{40}", value[name]) is None
                   for name in ("base_commit", "base_docs_tree"))
            or type(value["rule"]) is not str or not value["rule"]
            or type(value["removed_paths"]) is not list or not value["removed_paths"]
            or any(type(path) is not str or not path or path.startswith("/") or "\\" in path
                   or any(part in {"", ".", ".."} for part in path.split("/"))
                   for path in value["removed_paths"])
            or value["removed_paths"] != sorted(set(value["removed_paths"]))):
        raise DirectExp1Error("direct-exp1-source-derivation-block")
    return dict(value)


def verify_source_derivation(repository: Path, source_commit: str, derivation: dict,
                             docs_root: str = "docs") -> dict:
    """S047 (FX-4): prove the derived pin is the base commit minus exactly the named paths.

    ``git diff --name-status <base> <derived>`` must list one ``D`` row per
    removed path and nothing else, and the base commit's ``docs`` subtree must
    be the tree the retained evaluator lock names. Read inside the capsule
    from the trusted local clone; nothing is written. S023: ``docs_root`` is
    the corpus's (``.`` reads the root tree).
    """
    derivation = validate_source_derivation_block(derivation)
    repo = Path(repository)
    rows = _export_git(repo, "diff", "--name-status", "--no-renames",
                       derivation["base_commit"], source_commit, trusted_mount=True).splitlines()
    observed = sorted(tuple(row.split("\t", 1)) for row in rows if row)
    expected = sorted(("D", path) for path in derivation["removed_paths"])
    if observed != expected:
        raise DirectExp1Error(f"direct-exp1-source-derivation-diff:{observed[:4]!r}")
    def docs_tree_of(commit: str) -> str:
        spec = f"{commit}^{{tree}}" if docs_root == "." else f"{commit}:{docs_root}"
        return _export_git(repo, "rev-parse", spec, trusted_mount=True)

    if docs_tree_of(derivation["base_commit"]) != derivation["base_docs_tree"]:
        raise DirectExp1Error("direct-exp1-source-derivation-base-tree")
    return {**derivation, "derived_commit": source_commit,
            "derived_tree": _export_git(repo, "rev-parse", f"{source_commit}^{{tree}}", trusted_mount=True),
            "derived_docs_tree": docs_tree_of(source_commit),
            "verification": "git_diff_name_status_exact"}


def prepare_direct_exp1_candidate_requests(
    *, authoring_manifest_path: Path, evaluator_preparation_manifest_path: Path,
    evaluator_source_root: Path, admitted_request_root: Path, request_root: Path,
    operator_script: Path, host_shell_path: Path | None, image_receipt_path: Path,
    ranked_binding: RetrievalArenaV2Binding, experiment_id: str = DIRECT_EXP1_ID,
    answer_policy: str | None = None, provider_image: str | None = None,
    providers: dict[str, dict] | None = None, selection: dict | None = None,
    corpus_exclude_policy: str | None = None, corpus_faq_patterns: Sequence[str] | None = None,
    expected_record_count: int = DIRECT_EXP1_RECORD_COUNT, truncation: Mapping[str, dict] | None = None,
    replay_image_reference: str | None = None,
) -> dict[str, object]:
    """Create all eligible candidate-bound RA requests after evaluator admission.

    S051b: ``truncation`` (``truncation_plan``'s ``execution_id -> {k, control_execution_id, ...}``)
    turns the root into the dose-matched reading: a slot with an entry is
    exported by ``export_truncated_candidate_for_ra`` at its *k* and its row
    carries the ``truncation`` record; every other slot is recorded
    ``unselected`` (``truncated_root_lane_arms_only``, or
    ``control_slot_unavailable`` for a lane slot whose control did not
    complete). The manifest carries ``truncation: {rule, suffix}``.

    S047: ``corpus_exclude_policy`` is declared on every request's ``corpus``
    block and recorded in the request manifest; the export itself stays the
    whole authored tree (the exclusion is the evaluator's rule at prepare).
    S023: under ``cikm_faq_pattern_v2`` the corpus's ``corpus_faq_patterns``
    ride on the block too; ``expected_record_count`` is the corpus's retained
    question count (32 for every Argo id).

    The function transports candidate and private query identities only. It does
    not inspect candidate corpus bytes, execute retrieval, score, or reveal
    evaluator records to the authoring phase.

    S025: one request per (slot, provider). ``providers`` maps a role key
    (``flat``, ``graph``) to an experiment-config provider entry; when absent
    the single S024 flat provider is used. Layout per slot:
    ``<request_root>/<execution_id>/candidate`` (one export shared by every
    provider) and ``.../<provider name>/{input,prediction-output}``.

    S026: ``selection`` (``{"seeds": [...], "conditions": [...]}``) restricts
    the requests to those slots (the navigator's fixed scope); slots outside
    it are recorded as ``unselected``. The manifest carries the selection.
    """

    experiment_id = _admit_experiment_id(experiment_id)
    if replay_image_reference is not None and experiment_id != DENSITY_ARGO_EXPERIMENT_ID:
        raise DirectExp1Error("direct-exp1-rebuilt-evaluator-experiment")
    authoring = read_json(Path(authoring_manifest_path), DirectExp1AuthoringManifest)
    preparation = read_json(Path(evaluator_preparation_manifest_path),
                            DirectExp1EvaluatorPreparationManifest)
    validate_manifest_hash(authoring)
    validate_manifest_hash(preparation)
    if authoring.experiment_id != experiment_id or preparation.experiment_id != experiment_id:
        raise DirectExp1Error("direct-exp1-experiment-id")
    if (preparation.authoring_manifest_hash != authoring.manifest_hash
            or preparation.evaluator_record_count != expected_record_count
            or [row.execution_id for row in preparation.slots]
            != [row.execution_id for row in authoring.slots]):
        raise DirectExp1Error("direct-exp1-candidate-preparation-binding")
    source = Path(evaluator_source_root).resolve(strict=True)
    question_path = source / "questions.json"
    if question_path.is_symlink() or not question_path.is_file():
        raise DirectExp1Error("direct-exp1-candidate-questions")
    question_document = json.loads(question_path.read_bytes())
    if (type(question_document) is not list or len(question_document) != expected_record_count
            or any(type(row) is not dict or set(row) != {
                "record_id", "query_id", "corpus_id", "question_text"}
                for row in question_document)):
        raise DirectExp1Error("direct-exp1-candidate-questions")
    questions = [{"question_id": row["query_id"], "question": row["question_text"]}
                 for row in question_document]
    admitted = Path(admitted_request_root).resolve(strict=True)
    requests = Path(request_root)
    if (requests.exists() or requests.is_symlink()
            or requests.parent.resolve(strict=True) != admitted):
        raise DirectExp1Error("direct-exp1-candidate-request-root")
    if providers is None:
        legacy = candidate_provider_config(None, top_k=ranked_binding.context_item_budget_k,
                                           answer_policy=answer_policy, provider_image=provider_image)
        provider_specs = {"flat": {key: legacy[key] for key in ("name", "image", "answer_policy") if key in legacy}}
    else:
        provider_specs = dict(providers)
    if (not provider_specs or any(type(role) is not str or not role or type(spec) is not dict
                                  or type(spec.get("name")) is not str for role, spec in provider_specs.items())
            or len({spec["name"] for spec in provider_specs.values()}) != len(provider_specs)):
        raise DirectExp1Error("direct-exp1-candidate-providers")
    if selection is not None and (type(selection) is not dict or set(selection) != {"seeds", "conditions"}
                                  or not selection["seeds"] or not selection["conditions"]
                                  or any(seed not in SEEDS for seed in selection["seeds"])
                                  or any(condition not in direct_exp1_conditions(experiment_id)
                                         for condition in selection["conditions"])):
        raise DirectExp1Error("direct-exp1-candidate-selection")
    if truncation is not None and (type(truncation) is not dict or not is_metric_families_experiment(experiment_id)
                                   or any(type(entry) is not dict or type(entry.get("k")) is not int
                                          or isinstance(entry.get("k"), bool) or entry["k"] < 0
                                          for entry in truncation.values())):
        raise DirectExp1Error("direct-exp1-candidate-truncation")
    lane_conditions = set(EXP5_CONTROL_CONDITION_LANES.values())
    requests.mkdir()
    rows = []
    try:
        for authored, eligible in zip(authoring.slots, preparation.slots):
            if selection is not None and (authored.seed not in selection["seeds"]
                                          or authored.condition not in selection["conditions"]):
                rows.append({"execution_id": authored.execution_id, "state": "unselected", "reason": None})
                continue
            if authored.state != "completed":
                rows.append({"execution_id": authored.execution_id,
                             "state": "authoring_unavailable", "reason": authored.failure_code})
                continue
            if truncation is not None and authored.execution_id not in truncation:
                reason = ("control_slot_unavailable" if authored.condition in lane_conditions
                          else "truncated_root_lane_arms_only")
                rows.append({"execution_id": authored.execution_id, "state": "unselected", "reason": reason})
                continue
            if eligible.state != "eligible":
                raise DirectExp1Error("direct-exp1-candidate-slot-binding")
            manifest_path = Path(authored.candidate_manifest_path).resolve(strict=True)
            candidate = read_json(manifest_path, CandidateBranchManifest)
            validate_manifest_hash(candidate)
            actual_manifest_sha256 = sha256_file(manifest_path)
            if (actual_manifest_sha256 != authored.candidate_manifest_sha256
                    or actual_manifest_sha256 != eligible.candidate_manifest_sha256
                    or candidate.candidate_commit != authored.candidate_commit
                    or candidate.candidate_commit != eligible.candidate_commit
                    or candidate.candidate_tree != authored.candidate_tree
                    or candidate.candidate_tree != eligible.candidate_tree
                    or candidate_upstream_commit(candidate, manifest_path) != authoring.source_commit
                    or preparation.source_commit != authoring.source_commit):
                raise DirectExp1Error("direct-exp1-candidate-slot-binding")
            worktree = manifest_path.parent.parent / "candidate-worktree"
            slot_root = requests / authored.execution_id
            slot_root.mkdir()
            if truncation is None:
                export = export_candidate_for_ra(worktree, authored.candidate_commit,
                                                 authored.candidate_tree, slot_root / "candidate")
            else:
                export = export_truncated_candidate_for_ra(
                    worktree, candidate, read_patch_diffs(manifest_path.parent.parent / "lane"),
                    truncation[authored.execution_id]["k"], slot_root / "candidate")
                export["truncation"] = {**export["truncation"],
                                        **{key: value for key, value in truncation[authored.execution_id].items() if key != "k"}}
            candidate_root = slot_root / "candidate"
            built_requests = []
            for role, spec in provider_specs.items():
                provider_root = slot_root / spec["name"]
                provider_root.mkdir()
                built = build_registered_ra_candidate_request(
                    execution_id=authored.execution_id, experiment_id=experiment_id,
                    candidate_commit=export["export_commit"],
                    candidate_tree=export["export_tree"], candidate_root=candidate_root,
                    questions=questions, input_root=provider_root / "input",
                    output_root=provider_root / "prediction-output",
                    operator_script=operator_script, host_shell_path=host_shell_path,
                    image_receipt_path=image_receipt_path, ranked_binding=ranked_binding,
                    answer_policy=answer_policy, provider_image=provider_image, provider=spec,
                    corpus_exclude_policy=corpus_exclude_policy, corpus_faq_patterns=corpus_faq_patterns,
                    expected_image_reference=replay_image_reference)
                built_requests.append({"provider": spec["name"], "role": role,
                                       "input_root": str(built.input_root),
                                       "output_root": str(built.output_root),
                                       "operator_request_sha256": sha256_file(built.operator_request_path),
                                       "argv": list(built.argv)})
            rows.append({"execution_id": authored.execution_id, "state": "ready",
                         "candidate_root": str(candidate_root), **export,
                         "requests": built_requests})
        result = finalize_manifest({"schema_version": "docspectra.direct_exp1_ra_requests.v2",
            "experiment_id": experiment_id, "authoring_manifest_hash": authoring.manifest_hash,
            "evaluator_preparation_hash": preparation.manifest_hash,
            "evaluator_record_count": preparation.evaluator_record_count,
            "endpoint_commit": ranked_binding.retrieval_arena_commit,
            "endpoint_tree": ranked_binding.retrieval_arena_tree,
            **({"endpoint_image": replay_image_reference} if replay_image_reference is not None else {}),
            "providers": {role: spec["name"] for role, spec in provider_specs.items()},
            "corpus_exclude_policy": corpus_exclude_policy,
            "corpus_faq_patterns": list(corpus_faq_patterns) if corpus_faq_patterns is not None else None,
            "selection": selection, "slots": rows,
            # S051b: the dose-matched root names its rule and suffix.
            **({"truncation": {"rule": TRUNCATION_RULE, "suffix": TRUNCATED_REQUEST_SUFFIX}} if truncation is not None else {}),
            # S037: the request manifest of an oracle campaign carries the arm's label.
            **({"oracle": authoring.metadata} if is_oracle_experiment(experiment_id) else {}),
            # S038: and an EXP-4 campaign's carries its link policy.
            **({"link_policy": authoring.metadata} if is_link_policy_experiment(experiment_id) else {}),
            # S023c: and an EXP-2L campaign's carries the control label (S051: an EXP-5 campaign's too).
            **({"control": authoring.metadata} if has_control_arm(experiment_id) else {})})
        write_json(requests / "request-manifest.json", result)
        return result
    except Exception:
        if requests.exists() and not requests.is_symlink() and requests.parent.resolve(strict=True) == admitted:
            shutil.rmtree(requests)
        raise
