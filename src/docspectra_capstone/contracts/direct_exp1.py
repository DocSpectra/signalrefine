"""Compact contracts for the bounded historical EXP-1 runner."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .base import ContractModel


class DirectExp1AuthoringSlot(ContractModel):
    execution_id: str
    seed: int
    condition: str
    state: Literal["completed", "failed"]
    failure_code: str | None = None
    candidate_manifest_path: str | None = None
    candidate_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    candidate_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")
    candidate_tree: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")

    @model_validator(mode="after")
    def complete_shape(self):
        artifacts = (self.candidate_manifest_path, self.candidate_manifest_sha256,
                     self.candidate_commit, self.candidate_tree)
        if self.state == "completed" and (self.failure_code is not None or any(v is None for v in artifacts)):
            raise ValueError("direct-exp1-completed-slot")
        if self.state == "failed" and (not self.failure_code or any(v is not None for v in artifacts)):
            raise ValueError("direct-exp1-failed-slot")
        return self


DIRECT_EXP1_CONDITIONS = (
    "baseline", "lightweight_only", "structural_full", "specificity_only",
    "combined", "frontier_direct", "structural_topology_only",
)
DIRECT_EXP1_SEEDS = (391960843, 864949252, 1477285248)
DIRECT_EXP1_ID = "E-EXP1-argo-historical-v1"
DIRECT_EXP1B_ID = "E-EXP1b-argo-historical-v1"
# S027: EXP-3 runs the same protocol (conditions, seeds, split) under the
# in-place action space; the experiment id is the only inventory difference.
DIRECT_EXP3_ID = "E-EXP3-argo-historical-v1"
# S037: the oracle ceiling arm (E-EXP1o-*) runs the four signal lanes with the
# candidate pool restricted to the evaluator-only support documents. It is
# labelled oracle on every artifact and is evaluator-id leakage by
# construction; its condition list is admitted only under an E-EXP1o- id and
# DIRECT_EXP1_CONDITIONS is untouched. Each oracle condition runs the workflow
# condition it names (ORACLE_CONDITION_LANES); the slot keeps the oracle name.
DIRECT_EXP1O_ID = "E-EXP1o-argo-historical-v1"
# S047 (Part 2): the same arm authored on the derived FAQ-free source pin
# (exp1o_argo_nofaq.json); a new experiment id, never compared to the
# FAQ-included candidates by hash, only by the paired per-query tables.
DIRECT_EXP1O_NOFAQ_ID = "E-EXP1o-argo-nofaq-v1"
DIRECT_EXP1O_PREFIX = "E-EXP1o-"
ORACLE_CONDITION_PREFIX = "oracle_support_"
ORACLE_CONDITION_LANES = {
    "oracle_support_lightweight": "lightweight_only",
    "oracle_support_specificity": "specificity_only",
    "oracle_support_structural_full": "structural_full",
    "oracle_support_combined": "combined",
}
DIRECT_EXP1O_CONDITIONS = ("baseline", *ORACLE_CONDITION_LANES)
# S038: EXP-4 (E-EXP4-*) runs the action as the manipulated factor under a
# named link policy: two link arms and one prose arm on the same planned
# pairs, every arm through the structural lane's workflow condition. The
# condition list is admitted only under an E-EXP4- id; each arm's action
# space is fixed by its name (the seed YAML per condition binds it).
DIRECT_EXP4_ID = "E-EXP4-argo-historical-v1"
DIRECT_EXP4_PREFIX = "E-EXP4-"
LINK_CONDITION_LANES = {
    "link_mention_rule": "structural_full",
    "link_mention_model": "structural_full",
    "prose_mention_model": "structural_full",
}
LINK_CONDITION_ACTION_SPACES = {
    "baseline": "in_place_v1",
    "link_mention_rule": "link_only_v1",
    "link_mention_model": "link_only_v1",
    "prose_mention_model": "append_only_v1",
}
DIRECT_EXP4_CONDITIONS = ("baseline", *LINK_CONDITION_LANES)
# S023 (EXP-2): the two-corpus replication -- the EXP-3 lanes (in_place_v1)
# on the Elasticsearch and VS Code corpora, one experiment id and one
# configuration per corpus. The condition list is the five EXP-3 lanes
# (no frontier_direct, no structural_topology_only); the seeds are the fixed
# three (one authored first, the other two only under the decision rule);
# the evaluator record count is the corpus's retained question count
# (declared by the configuration, checked by the evaluator phase), not 32.
DIRECT_EXP2_ELASTICSEARCH_ID = "E-EXP2-elasticsearch-historical-v1"
DIRECT_EXP2_VSCODE_ID = "E-EXP2-vscode-historical-v1"
DIRECT_EXP2_PREFIX = "E-EXP2-"
DIRECT_EXP2_CONDITIONS = ("baseline", "lightweight_only", "structural_full", "specificity_only", "combined")
# SP002c: the fixture campaign (the campaign runner's --smoke test mode) -- a
# seven-page corpus with four questions, built by scripts/campaign/build_fixture.py,
# admitted as a two-corpus experiment with the EXP-2 inventory. It proves that
# every step runs on a new host in minutes; it carries no science.
DIRECT_EXP2_FIXTURE_ID = "E-EXP2-fixture-historical-v1"
# S023c (EXP-2L, the SANER carve-out): the lifted lightweight lane on the
# S023 corpora -- the same corpus identity block, pins, carriers and split
# (admitted as a two-corpus experiment), its own condition inventory:
# ``lightweight_only`` authoring every lightweight candidate the S023
# selector selects (the lane cap lifted by the configuration, the selector
# untouched) and ``random_selection_control``, which runs the same workflow
# condition with the selection's lightweight candidates replaced by a seeded
# uniform sample of the same size from the corpus's whole lightweight pool
# (``selection_control.seeded_random_lane_v1``); the slot keeps the control
# name and is labelled ``control`` on every artifact.
DIRECT_EXP2L_ELASTICSEARCH_ID = "E-EXP2L-elasticsearch-historical-v1"
DIRECT_EXP2L_VSCODE_ID = "E-EXP2L-vscode-historical-v1"
DIRECT_EXP2L_PREFIX = "E-EXP2L-"
CONTROL_CONDITION_LANES = {"random_selection_control": "lightweight_only"}
DIRECT_EXP2L_CONDITIONS = ("baseline", "lightweight_only", *CONTROL_CONDITION_LANES)
# S050 (refinement pipeline v2): the same EXP-2L inventory and carriers under
# a ``-v2`` id; the policy factor (``refinement_policy: v2``) is declared by
# the experiment configuration, no new family, condition or lane.
DIRECT_EXP2L_VSCODE_V2_ID = "E-EXP2L-vscode-historical-v2"
DIRECT_EXP2L_FIXTURE_V2_ID = "E-EXP2L-fixture-historical-v2"
REFINEMENT_V2_SUFFIX = "-v2"
# S051 (EXP-5, the metric families as refinement signals): the S051 rule
# catalog and per-rule quota selector on the S023 VS Code corpus and carrier;
# two lanes, each with its own per-lane, unit-scoped control
# (``selection_control.seeded_random_lane_v2`` under the frame the S051b
# prompt fixes from Measurement 1). The experiment and seed configs are
# written in S051a; the prefix, conditions, control-lane map and carrier rule
# are registered here so the inventory is closed before any action exists.
DIRECT_EXP5_VSCODE_ID = "E-EXP5-vscode-metric-families-v1"
# S051a: the docstyle calibration fixture (its own pin, its own carrier converted
# under this id -- no EXP5_CARRIER_EXPERIMENT_IDS entry; the campaign runner's
# smoke of the five EXP-5 conditions).
DIRECT_EXP5_FIXTURE_ID = "E-EXP5-fixture-metric-families-v1"
DIRECT_EXP5_PREFIX = "E-EXP5-"
EXP5_CONTROL_CONDITION_LANES = {"docstyle_control": "docstyle_only", "structural_control": "structural_only"}
DIRECT_EXP5_CONDITIONS = ("baseline", "docstyle_only", "docstyle_control", "structural_only", "structural_control")
# S051a: each EXP-5 condition's action space (the seed YAML per (seed, condition)
# binds the authoring policy; ``workflow_configs`` checks it against this map).
# The baseline authors nothing; its space is the EXP-4 baseline's (unused).
EXP5_CONDITION_ACTION_SPACES = {
    "baseline": "in_place_v1",
    "docstyle_only": "docstyle_v1",
    "docstyle_control": "docstyle_v1",
    "structural_only": "link_repair_v2",
    "structural_control": "link_repair_v2",
}
# The S023 carrier an E-EXP5 VS Code id admits (converted under the EXP-2 id).
EXP5_CARRIER_EXPERIMENT_IDS = {DIRECT_EXP5_VSCODE_ID: DIRECT_EXP2_VSCODE_ID}
DENSITY_CONDITION = "lightweight_density"
DENSITY_CONDITIONS = ("baseline", "lightweight_only", DENSITY_CONDITION)
DENSITY_ARGO_EXPERIMENT_ID = "E-EXP-S061-argo-v1"
DENSITY_PARENT_EXPERIMENTS = {
    DENSITY_ARGO_EXPERIMENT_ID: DIRECT_EXP3_ID,
    "E-EXP-S061-elasticsearch-v1": DIRECT_EXP2_ELASTICSEARCH_ID,
    "E-EXP-S061-vscode-v1": DIRECT_EXP2_VSCODE_ID,
}
DIRECT_EXP1_RECORD_COUNT = 32
DIRECT_EXP1_IDS = (DIRECT_EXP1_ID, DIRECT_EXP1B_ID, DIRECT_EXP3_ID, DIRECT_EXP1O_ID, DIRECT_EXP4_ID,
                   DIRECT_EXP1O_NOFAQ_ID, DIRECT_EXP2_ELASTICSEARCH_ID, DIRECT_EXP2_VSCODE_ID,
                   DIRECT_EXP2L_ELASTICSEARCH_ID, DIRECT_EXP2L_VSCODE_ID, DIRECT_EXP2_FIXTURE_ID,
                   DIRECT_EXP2L_VSCODE_V2_ID, DIRECT_EXP2L_FIXTURE_V2_ID, DIRECT_EXP5_VSCODE_ID,
                   DIRECT_EXP5_FIXTURE_ID, *DENSITY_PARENT_EXPERIMENTS)


def direct_exp1_seeds(experiment_id: str) -> tuple[int, ...]:
    return DIRECT_EXP1_SEEDS[:1] if experiment_id in DENSITY_PARENT_EXPERIMENTS else DIRECT_EXP1_SEEDS


def is_oracle_experiment(experiment_id: str) -> bool:
    return experiment_id.startswith(DIRECT_EXP1O_PREFIX)


def is_two_corpus_experiment(experiment_id: str) -> bool:
    """S023: an EXP-2 id (another corpus under the Argo CD instrument); S023c's EXP-2L and S051's EXP-5 ids too."""
    parent = DENSITY_PARENT_EXPERIMENTS.get(experiment_id, experiment_id)
    return (parent.startswith(DIRECT_EXP2_PREFIX) or is_lifted_lane_experiment(experiment_id)
            or is_metric_families_experiment(experiment_id))


def is_lifted_lane_experiment(experiment_id: str) -> bool:
    """S023c: an EXP-2L id (the lifted lightweight lane and its random-selection control)."""
    return experiment_id.startswith(DIRECT_EXP2L_PREFIX)


def is_metric_families_experiment(experiment_id: str) -> bool:
    """S051: an EXP-5 id (the metric families as signals, two lanes with per-lane controls)."""
    return experiment_id.startswith(DIRECT_EXP5_PREFIX)


def has_control_arm(experiment_id: str) -> bool:
    """S051: the ids whose inventory carries a random-selection control condition (EXP-2L, EXP-5)."""
    return is_lifted_lane_experiment(experiment_id) or is_metric_families_experiment(experiment_id)


def carrier_experiment_id(experiment_id: str) -> str:
    """S023c: the experiment id an evaluator carrier was converted under.

    An EXP-2L experiment reuses its S023 corpus's carrier byte for byte (the
    corpus identity, the hygiene, the split); the carrier names the EXP-2 id
    it was converted under, so an ``E-EXP2L-<corpus>`` id admits the
    ``E-EXP2-<corpus>`` carrier. Every other id admits its own.
    """
    if is_lifted_lane_experiment(experiment_id):
        base = experiment_id[len(DIRECT_EXP2L_PREFIX):]
        if is_refinement_v2_experiment(experiment_id):
            # S050: a v2 id reuses its corpus's S023 carrier (converted under
            # the ``-v1`` EXP-2 id) byte for byte.
            base = base[: -len(REFINEMENT_V2_SUFFIX)] + "-v1"
        return DIRECT_EXP2_PREFIX + base
    if is_metric_families_experiment(experiment_id):
        # S051: an explicit entry per EXP-5 id (the S023 VS Code carrier).
        return EXP5_CARRIER_EXPERIMENT_IDS.get(experiment_id, experiment_id)
    return DENSITY_PARENT_EXPERIMENTS.get(experiment_id, experiment_id)


def is_refinement_v2_experiment(experiment_id: str) -> bool:
    """S050: an EXP-2L id whose configuration declares ``refinement_policy: v2``; S051a: every EXP-5 id
    (its arms run the v2 spaces ``docstyle_v1`` / ``link_repair_v2``, so the report emits the v2
    mechanism block per arm). The carrier rule tests the lifted-lane branch first and is unchanged."""
    return ((is_lifted_lane_experiment(experiment_id) and experiment_id.endswith(REFINEMENT_V2_SUFFIX))
            or is_metric_families_experiment(experiment_id))


def is_link_policy_experiment(experiment_id: str) -> bool:
    return experiment_id.startswith(DIRECT_EXP4_PREFIX)


def direct_exp1_conditions(experiment_id: str) -> tuple[str, ...]:
    """The fixed condition inventory of one experiment id (slot-major order)."""
    if experiment_id in DENSITY_PARENT_EXPERIMENTS:
        return DENSITY_CONDITIONS
    if is_oracle_experiment(experiment_id):
        return DIRECT_EXP1O_CONDITIONS
    if is_link_policy_experiment(experiment_id):
        return DIRECT_EXP4_CONDITIONS
    if is_lifted_lane_experiment(experiment_id):
        return DIRECT_EXP2L_CONDITIONS
    if is_metric_families_experiment(experiment_id):
        return DIRECT_EXP5_CONDITIONS
    if is_two_corpus_experiment(experiment_id):
        return DIRECT_EXP2_CONDITIONS
    return DIRECT_EXP1_CONDITIONS


def workflow_condition(condition: str) -> str:
    """The workflow condition an inventory condition runs (identity outside the arms)."""
    if condition == DENSITY_CONDITION:
        return "lightweight_only"
    return LINK_CONDITION_LANES.get(
        condition, ORACLE_CONDITION_LANES.get(
            condition, CONTROL_CONDITION_LANES.get(condition, EXP5_CONTROL_CONDITION_LANES.get(condition, condition))))


def is_control_condition(condition: str) -> bool:
    """S023c / S051: a random-selection control condition (the union of the EXP-2L and EXP-5 control maps)."""
    return condition in CONTROL_CONDITION_LANES or condition in EXP5_CONTROL_CONDITION_LANES


def control_lane_of(condition: str) -> str:
    """S051: the signal family a control condition samples (the lane its workflow condition runs)."""
    lane_condition = workflow_condition(condition)
    return {"lightweight_only": "lightweight", "docstyle_only": "docstyle", "structural_only": "structural"}[lane_condition]


class DirectExp1AuthoringManifest(ContractModel):
    schema_version: Literal["docspectra.direct_exp1_authoring.v1"] = "docspectra.direct_exp1_authoring.v1"
    experiment_id: str
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    conditions: list[str]
    seeds: list[int]
    slots: list[DirectExp1AuthoringSlot]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def closed_inventory(self):
        if (self.experiment_id not in DIRECT_EXP1_IDS
                or tuple(self.conditions) != direct_exp1_conditions(self.experiment_id)
                or tuple(self.seeds) != direct_exp1_seeds(self.experiment_id)):
            raise ValueError("direct-exp1-authoring-protocol")
        expected = [(seed, condition) for seed in self.seeds for condition in self.conditions]
        observed = [(slot.seed, slot.condition) for slot in self.slots]
        expected_ids = [f"{self.experiment_id}-{seed}-{condition}" for seed, condition in expected]
        if (observed != expected or [slot.execution_id for slot in self.slots] != expected_ids
                or len(set(expected_ids)) != len(expected_ids)):
            raise ValueError("direct-exp1-authoring-inventory")
        return self


class DirectExp1EvaluatorPreparationSlot(ContractModel):
    execution_id: str
    seed: int
    condition: str
    state: Literal["eligible", "unavailable"]
    reason: Literal["authoring_failed"] | None = None
    candidate_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    candidate_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")
    candidate_tree: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")

    @model_validator(mode="after")
    def state_shape(self):
        candidate = (self.candidate_manifest_sha256, self.candidate_commit, self.candidate_tree)
        if self.state == "eligible" and (self.reason is not None or any(value is None for value in candidate)):
            raise ValueError("direct-exp1-eligible-evaluation")
        if self.state == "unavailable" and (self.reason != "authoring_failed"
                                              or any(value is not None for value in candidate)):
            raise ValueError("direct-exp1-unavailable-evaluation")
        return self


class DirectExp1EvaluatorPreparationManifest(ContractModel):
    schema_version: Literal["docspectra.direct_exp1_evaluator_preparation.v1"] = "docspectra.direct_exp1_evaluator_preparation.v1"
    experiment_id: str
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    authoring_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    authoring_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluator_request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluator_commitments_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluator_record_count: int = Field(ge=1)
    conditions: list[str]
    seeds: list[int]
    slots: list[DirectExp1EvaluatorPreparationSlot]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def closed_inventory(self):
        # S023: an EXP-2 manifest carries its corpus's retained question count (the
        # evaluator phase checks it against the configuration); every Argo id keeps 32.
        expected_count = None if is_two_corpus_experiment(self.experiment_id) else DIRECT_EXP1_RECORD_COUNT
        if (self.experiment_id not in DIRECT_EXP1_IDS
                or (expected_count is not None and self.evaluator_record_count != expected_count)
                or tuple(self.conditions) != direct_exp1_conditions(self.experiment_id)
                or tuple(self.seeds) != direct_exp1_seeds(self.experiment_id)):
            raise ValueError("direct-exp1-evaluation-protocol")
        expected = [(seed, condition) for seed in self.seeds for condition in self.conditions]
        expected_ids = [f"{self.experiment_id}-{seed}-{condition}" for seed, condition in expected]
        if ([(slot.seed, slot.condition) for slot in self.slots] != expected
                or [slot.execution_id for slot in self.slots] != expected_ids):
            raise ValueError("direct-exp1-evaluation-inventory")
        return self
