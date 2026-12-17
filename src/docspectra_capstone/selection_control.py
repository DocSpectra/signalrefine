"""The random-selection control (S023c): a dose-matched, signal-blind selection.

The lifted lightweight lane (``E-EXP2L-*``) authors every lightweight
candidate the severity-only selector selects. Its control condition,
``random_selection_control``, runs the same workflow condition with the
selection's lightweight candidates replaced by a seeded uniform sample of
the *same size* drawn from every authorable lightweight candidate of the
corpus (the ranked, deduplicated list before the budget cut). The size is
the number of lightweight candidates the severity selection selected in
that same run, so the dose is matched by construction, not by a configured
number; the other families' candidates are untouched (the lane never authors
them). Signal generation, the policy, the budgets, the lane, the prompts and
the model are unchanged; the control is a selection rule, never an
authoring rule. Every artifact the control writes is labelled ``control:
true`` with the rule id, the seed, the pool and the sample size
(``SelectionControl.identity``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from docspectra_capstone.artifacts import read_jsonl, sha256_jsonl, stable_id
from docspectra_capstone.contracts import (
    CandidateFindingProvenance,
    DocNode,
    FindingRule,
    ImprovementCandidate,
    NodeType,
    TextUnit,
    TextUnitType,
)
from docspectra_capstone.contracts.core import CandidateStatus, Severity, SignalFamily, TargetType
from docspectra_capstone.metrics.provenance import document_target_provenance
from docspectra_capstone.rules.engine import load_rule_catalog

CONTROL_RULE = "seeded_random_lane_v1"
CONTROL_RECORD_FILE = "selection_control.v1.json"
CONTROL_RECORD_SCHEMA = "docspectra.selection_control.v1"
CONTROL_SENTENCE = ("Random-selection control (S023c): random_selection_control ran the lightweight lane on a "
                    "seeded uniform sample of the corpus's lightweight candidates of the same size as the "
                    "severity selection (rule seeded_random_lane_v1); its rows are the dose reference, "
                    "never a signal result.")


class SelectionControlError(ValueError):
    pass


@dataclass(frozen=True)
class SelectionControl:
    """The control rule for one slot: the lane it samples and the seed it samples with."""

    seed: int
    lane: SignalFamily = SignalFamily.LIGHTWEIGHT
    rule: str = CONTROL_RULE

    def __post_init__(self) -> None:
        if self.rule != CONTROL_RULE:
            raise SelectionControlError(f"selection-control-rule:{self.rule}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise SelectionControlError("selection-control-seed")

    @property
    def identity(self) -> dict:
        return {"control": True, "selection_control_rule": self.rule,
                "selection_control_lane": self.lane.value, "selection_control_seed": self.seed}


@dataclass(frozen=True)
class SelectionControlResult:
    selected: list[ImprovementCandidate]
    pool_size: int
    sample_size: int
    replaced_ids: tuple[str, ...]
    sampled_ids: tuple[str, ...]
    overlap: int

    def record(self, control: SelectionControl) -> dict:
        return {"schema_version": CONTROL_RECORD_SCHEMA, **control.identity,
                "pool_size": self.pool_size, "sample_size": self.sample_size,
                "replaced_candidate_ids": list(self.replaced_ids),
                "sampled_candidate_ids": list(self.sampled_ids), "overlap_with_severity_selection": self.overlap}


def apply_selection_control(control: SelectionControl, *, ranked: Sequence[ImprovementCandidate],
                            selected: Sequence[ImprovementCandidate]) -> SelectionControlResult:
    """Replace the selected candidates of the control's lane by a seeded sample of the same size.

    ``ranked`` is the deduplicated, authorable candidate list before the
    budget cut (the pool); ``selected`` the severity selection. The sample is
    ``random.Random(seed).sample`` over the pool's candidate ids in sorted
    order, so it depends on the seed and the pool's membership only, never
    on the ranking. A pool smaller than the sample size is impossible (the
    selection is drawn from the pool) and is refused.
    """
    pool = sorted((item for item in ranked if item.lane is control.lane), key=lambda item: item.candidate_id)
    replaced = [item for item in selected if item.lane is control.lane]
    kept = [item for item in selected if item.lane is not control.lane]
    size = len(replaced)
    if size > len(pool):
        raise SelectionControlError("selection-control-pool")
    sampled_ids = random.Random(control.seed).sample([item.candidate_id for item in pool], size)
    by_id = {item.candidate_id: item for item in pool}
    sampled = [by_id[candidate_id] for candidate_id in sampled_ids]
    replaced_ids = tuple(item.candidate_id for item in replaced)
    return SelectionControlResult(selected=kept + sampled, pool_size=len(pool), sample_size=size,
                                  replaced_ids=replaced_ids, sampled_ids=tuple(sampled_ids),
                                  overlap=len(set(replaced_ids) & set(sampled_ids)))


# ---------------------------------------------------------------------------
# S051: seeded_random_lane_v2 -- per lane, per rule, unit-scoped, two frames
# ---------------------------------------------------------------------------

CONTROL_RULE_V2 = "seeded_random_lane_v2"
CONTROL_RECORD_FILE_V2 = "selection_control.v2.json"
CONTROL_RECORD_SCHEMA_V2 = "docspectra.selection_control.v2"
CONTROL_FRAME_CORPUS = "corpus"
CONTROL_FRAME_RULE_POOL = "rule_pool"
CONTROL_FRAMES = (CONTROL_FRAME_CORPUS, CONTROL_FRAME_RULE_POOL)
CONTROL_FRAME_QUESTIONS = {
    CONTROL_FRAME_CORPUS: "metrics vs no metrics at natural dose",
    CONTROL_FRAME_RULE_POOL: "ranking vs gate at matched eligibility",
}
CONTROL_SAMPLE_KEY = "control_sample"
CONTROL_SENTENCE_V2 = (
    "Random-selection control v2 (S051): the control condition ran its lane on, per rule with a non-zero quota, a "
    "seeded uniform sample of the rule's quota size drawn from the corpus's objects of the rule's target type "
    "(frame corpus: paragraph and list-item units, sections, pages; no metric condition) or from the objects "
    "passing the rule's conditions, rank-blind (frame rule_pool); rule seeded_random_lane_v2. Its rows are the "
    "no-metric (corpus) or no-ranking (rule_pool) reference, never a signal result."
)
CONTROL_SYNTHETIC_RATIONALE = "seeded random sample"


@dataclass(frozen=True)
class SelectionControlV2:
    """The v2 control rule for one slot: the lane, the seed, the frame and where the frame's objects come from.

    ``frame_source`` is the ingestion directory (``doc_nodes.jsonl``,
    ``text_units.jsonl``) the ``corpus`` frame samples from;
    ``rule_catalog_path`` is the catalog the rules stood in for are cited
    from (their identity enters every synthetic finding's provenance).
    """

    seed: int
    lane: SignalFamily
    frame: str
    # Bound by the workflow once the slot's ingestion exists (``bind``); the
    # direct lane constructs the rule from the seed, the lane and the frame only.
    rule_catalog_path: Path | None = None
    frame_source: Path | None = None
    rule: str = CONTROL_RULE_V2

    def __post_init__(self) -> None:
        if self.rule != CONTROL_RULE_V2:
            raise SelectionControlError(f"selection-control-rule:{self.rule}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise SelectionControlError("selection-control-seed")
        if self.frame not in CONTROL_FRAMES:
            raise SelectionControlError(f"selection-control-frame:{self.frame}")
        if self.lane not in (SignalFamily.DOCSTYLE, SignalFamily.STRUCTURAL):
            raise SelectionControlError(f"selection-control-lane:{self.lane.value}")

    def bind(self, *, rule_catalog_path: Path, frame_source: Path) -> "SelectionControlV2":
        """The same rule with its catalog and frame source resolved (refused when either is unreadable)."""
        if not Path(rule_catalog_path).is_file():
            raise SelectionControlError("selection-control-rule-catalog")
        for name in ("doc_nodes.jsonl", "text_units.jsonl"):
            if not (Path(frame_source) / name).is_file():
                raise SelectionControlError(f"selection-control-frame-source:{name}")
        return replace(self, rule_catalog_path=Path(rule_catalog_path), frame_source=Path(frame_source))

    @property
    def bound(self) -> bool:
        return self.rule_catalog_path is not None and self.frame_source is not None

    @property
    def identity(self) -> dict:
        return {"control": True, "selection_control_rule": self.rule, "selection_control_lane": self.lane.value,
                "selection_control_seed": self.seed, "selection_control_frame": self.frame,
                "selection_control_question": CONTROL_FRAME_QUESTIONS[self.frame]}


@dataclass(frozen=True)
class ControlRuleSample:
    rule_id: str
    quota: int
    frame_size: int
    sample_size: int
    sampled_object_ids: tuple[str, ...]
    sampled_candidate_ids: tuple[str, ...]
    replaced_candidate_ids: tuple[str, ...]
    overlap: int


@dataclass(frozen=True)
class SelectionControlV2Result:
    selected: list[ImprovementCandidate]
    per_rule: tuple[ControlRuleSample, ...]

    def record(self, control: SelectionControlV2) -> dict:
        return {
            "schema_version": CONTROL_RECORD_SCHEMA_V2, **control.identity,
            "rule_catalog_path": Path(control.rule_catalog_path).name,
            "rules": [
                {"rule_id": item.rule_id, "quota": item.quota, "frame_size": item.frame_size,
                 "sample_size": item.sample_size, "sampled_object_ids": list(item.sampled_object_ids),
                 "sampled_candidate_ids": list(item.sampled_candidate_ids),
                 "replaced_candidate_ids": list(item.replaced_candidate_ids),
                 "overlap_with_severity_selection": item.overlap}
                for item in self.per_rule
            ],
            "frame_size": sum(item.frame_size for item in self.per_rule),
            "sample_size": sum(item.sample_size for item in self.per_rule),
            "replaced_candidate_ids": [cid for item in self.per_rule for cid in item.replaced_candidate_ids],
            "sampled_candidate_ids": [cid for item in self.per_rule for cid in item.sampled_candidate_ids],
            "overlap_with_severity_selection": sum(item.overlap for item in self.per_rule),
        }


def control_rng(seed: int, rule_id: str) -> random.Random:
    """One generator per (seed, rule): ``random.Random`` seeded by the string ``"<seed>:<rule_id>"``."""
    return random.Random(f"{seed}:{rule_id}")


def corpus_frame_objects(frame_source: Path, target_type: TargetType) -> list[tuple[str, str]]:
    """The ``corpus`` frame: (object id, path) of every object of ``target_type`` in the ingestion.

    Text units are the paragraph and list-item units (headings and code
    blocks are never sampled); sections and pages are the ingestion's nodes.
    Sorted by id so the sample depends on the seed and the membership only.
    """
    if target_type == TargetType.TEXT_UNIT:
        units = read_jsonl(Path(frame_source) / "text_units.jsonl", TextUnit)
        objects = [(unit.text_unit_id, unit.path) for unit in units
                   if unit.unit_type in (TextUnitType.PARAGRAPH, TextUnitType.LIST_ITEM)]
    elif target_type in (TargetType.SECTION, TargetType.PAGE):
        node_type = NodeType.SECTION if target_type == TargetType.SECTION else NodeType.PAGE
        nodes = read_jsonl(Path(frame_source) / "doc_nodes.jsonl", DocNode)
        objects = [(node.node_id, node.path) for node in nodes if node.node_type == node_type]
    else:
        raise SelectionControlError(f"selection-control-target-type:{target_type.value}")
    return sorted(objects)


def _synthetic_candidate(
    *, control: SelectionControlV2, rule: FindingRule, rule_hash: str, catalog_identity, object_id: str, path: str,
    rank: int, quota: int, policy, finding_set, metrics_artifact_hash: str, corpus_id: str, source_artifact_hash: str,
    engine_version: str,
) -> ImprovementCandidate:
    """One control candidate for a sampled object: one synthetic finding with full provenance, no metric."""
    artifact = "text_units.jsonl" if rule.target_type == TargetType.TEXT_UNIT else "doc_nodes.jsonl"
    provenance = document_target_provenance(
        target_type=rule.target_type, target_id=object_id, path=path, corpus_snapshot_id=finding_set.corpus_snapshot_id,
        graph_snapshot_id=finding_set.graph_snapshot_id, source_artifact_name=artifact,
        source_artifact_hash=source_artifact_hash)
    finding_id = stable_id("control_finding", {
        "corpus_id": corpus_id, "finding_set_id": finding_set.set_id, "rule_id": rule.rule_id,
        "rule_content_hash": rule_hash, "target_type": rule.target_type.value, "target_id": object_id,
        "selection_control_rule": control.rule, "frame": control.frame, "seed": control.seed})
    issue_type = policy.source.candidate_type_by_finding_type.get(rule.finding_type)
    if issue_type is None:
        raise SelectionControlError(f"selection-control-candidate-type:{rule.finding_type}")
    identity = {
        "corpus_id": corpus_id, "selection_policy_id": policy.identity.policy_id, "finding_set_id": finding_set.set_id,
        "lane": control.lane.value, "scope": path, "finding_ids": [finding_id],
        "selection_control": {"rule": control.rule, "frame": control.frame, "seed": control.seed},
    }
    return ImprovementCandidate(
        candidate_id=stable_id("candidate", identity),
        finding_ids=[finding_id],
        finding_provenance=[CandidateFindingProvenance(
            finding_id=finding_id, rule_id=rule.rule_id, rule_version=rule.rule_version,
            finding_type=rule.finding_type, target_type=rule.target_type, target_id=object_id, source_metric_ids=[],
            rule_catalog_id=catalog_identity.catalog_id, rule_catalog_content_hash=catalog_identity.content_hash,
            rule_content_hash=rule_hash, metrics_artifact_hash=metrics_artifact_hash,
            metric_observation_set_id=finding_set.metric_observation_set_id, finding_set_id=finding_set.set_id,
            target_provenance=provenance,
            metadata={"severity": Severity.INFO.value, "rationale": CONTROL_SYNTHETIC_RATIONALE,
                      CONTROL_SAMPLE_KEY: True})],
        corpus_id=corpus_id, lane=control.lane, path=path, target_id=object_id, issue_type=issue_type,
        objective=policy.source.objective_by_candidate_type[issue_type],
        required_evidence=policy.source.required_evidence_by_candidate_type[issue_type],
        priority=max(quota - rank, 0),
        selection_reason=(f"Seeded random sample standing in for {rule.rule_id} "
                          f"({control.rule}, frame {control.frame}); no metric was consulted."),
        selection_policy_id=policy.identity.policy_id, selection_policy_content_hash=policy.identity.content_hash,
        finding_set_id=finding_set.set_id, selection_set_input_id=finding_set.set_id,
        all_target_ids=[object_id],
        all_target_binding_ids=[provenance.target_binding_id] if provenance.target_binding_id else [],
        status=CandidateStatus.PENDING, target_provenance=provenance,
        metadata={"selection_engine_version": engine_version, "deduplication_scope": policy.source.deduplication_scope,
                  "primary_finding_id": finding_id, "rule_id": rule.rule_id, "target_type": rule.target_type.value,
                  "rank_within_rule": rank, "rule_quota": quota, CONTROL_SAMPLE_KEY: True, "control": True,
                  "selection_control_rule": control.rule, "selection_control_frame": control.frame},
    )


def apply_selection_control_v2(
    control: SelectionControlV2, *, ranked: Sequence[ImprovementCandidate], selected: Sequence[ImprovementCandidate],
    policy, finding_set, quotas: dict[str, int | None], metrics_artifact_hash: str, corpus_id: str, engine_version: str,
) -> SelectionControlV2Result:
    """Replace the control lane's selected candidates, rule by rule, by a seeded sample of the rule's quota size.

    A rule with quota ``null`` (no quota) samples as many objects as the lane
    selected for that rule in this run, so the control's dose matches the
    lane's by construction (the v1 rule's same-size principle).

    ``rule_pool``: the sample is drawn from the lane's ranked candidates of
    that rule (every object passing the rule's conditions after
    deduplication), by candidate id order, rank-blind; a pool smaller than
    the quota yields the whole pool. ``corpus``: the sample is drawn from the
    corpus objects of the rule's target type (``corpus_frame_objects``) and
    each sampled object gets a synthetic candidate with one synthetic finding
    citing the rule. The other lanes' candidates are untouched.
    """
    if not control.bound:
        raise SelectionControlError("selection-control-unbound")
    assert control.rule_catalog_path is not None and control.frame_source is not None
    catalog = load_rule_catalog(control.rule_catalog_path)
    rules = {rule.rule_id: rule for rule in catalog.source.rules if rule.signal_family is control.lane}
    kept = [item for item in selected if item.lane is not control.lane]
    replaced_by_rule: dict[str, list[ImprovementCandidate]] = {}
    for item in selected:
        if item.lane is control.lane:
            replaced_by_rule.setdefault(str(item.metadata.get("rule_id", "")), []).append(item)
    pool_by_rule: dict[str, list[ImprovementCandidate]] = {}
    for item in ranked:
        if item.lane is control.lane:
            pool_by_rule.setdefault(str(item.metadata.get("rule_id", "")), []).append(item)
    artifact_hashes = {name: sha256_jsonl(Path(control.frame_source) / name) for name in ("doc_nodes.jsonl", "text_units.jsonl")}
    sampled_all: list[ImprovementCandidate] = []
    per_rule: list[ControlRuleSample] = []
    for rule_id in sorted(rules):
        rule = rules[rule_id]
        replaced = replaced_by_rule.get(rule_id, [])
        replaced_ids = tuple(item.candidate_id for item in replaced)
        configured = quotas.get(rule_id, 0)
        quota = len(replaced) if configured is None else configured
        if quota <= 0:
            per_rule.append(ControlRuleSample(rule_id, quota, 0, 0, (), (), replaced_ids, 0))
            continue
        rng = control_rng(control.seed, rule_id)
        if control.frame == CONTROL_FRAME_RULE_POOL:
            pool = sorted(pool_by_rule.get(rule_id, []), key=lambda item: item.candidate_id)
            size = min(quota, len(pool))
            chosen_ids = rng.sample([item.candidate_id for item in pool], size)
            by_id = {item.candidate_id: item for item in pool}
            sampled = [
                ImprovementCandidate.model_validate({
                    **by_id[cid].model_dump(), "priority": max(quota - rank, 0),
                    "selection_reason": (f"Seeded random sample of the objects passing {rule_id} "
                                         f"({control.rule}, frame {control.frame}); the rank was not consulted."),
                    "metadata": {**by_id[cid].metadata, "rank_within_rule": rank, CONTROL_SAMPLE_KEY: True, "control": True,
                                 "selection_control_rule": control.rule, "selection_control_frame": control.frame}})
                for rank, cid in enumerate(chosen_ids)
            ]
            object_ids = tuple(by_id[cid].target_id for cid in chosen_ids)
        else:
            objects = corpus_frame_objects(Path(control.frame_source), rule.target_type)
            size = min(quota, len(objects))
            chosen = rng.sample(objects, size)
            artifact = "text_units.jsonl" if rule.target_type == TargetType.TEXT_UNIT else "doc_nodes.jsonl"
            sampled = [
                _synthetic_candidate(
                    control=control, rule=rule, rule_hash=catalog.rule_hashes[(rule.rule_id, rule.rule_version)],
                    catalog_identity=catalog.identity, object_id=object_id, path=path, rank=rank, quota=quota,
                    policy=policy, finding_set=finding_set, metrics_artifact_hash=metrics_artifact_hash,
                    corpus_id=corpus_id, source_artifact_hash=artifact_hashes[artifact], engine_version=engine_version)
                for rank, (object_id, path) in enumerate(chosen)
            ]
            object_ids = tuple(object_id for object_id, _path in chosen)
            pool = objects
        sampled_ids = tuple(item.candidate_id for item in sampled)
        per_rule.append(ControlRuleSample(rule_id, quota, len(pool), len(sampled), object_ids, sampled_ids,
                                          replaced_ids, len(set(replaced_ids) & set(sampled_ids))))
        sampled_all.extend(sampled)
    return SelectionControlV2Result(selected=kept + sampled_all, per_rule=tuple(per_rule))
