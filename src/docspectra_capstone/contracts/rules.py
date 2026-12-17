"""Typed contracts for deterministic metric-to-finding execution."""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import Field, model_validator

from .base import ContractModel
from .core import FindingRule, TargetType


class RuleCatalogSource(ContractModel):
    """Validated author-authored content of ``rule_catalog.yaml``."""

    schema_version: str
    catalog_name: str
    catalog_version: str
    rules: list[FindingRule]

    @model_validator(mode="after")
    def validate_rules(self) -> "RuleCatalogSource":
        keys = [(rule.rule_id, rule.rule_version) for rule in self.rules]
        if not keys:
            raise ValueError("rule catalog must contain at least one rule")
        if keys != sorted(keys):
            raise ValueError("rule catalog rules must be sorted by ID and version")
        if len(keys) != len(set(keys)):
            raise ValueError("rule catalog rule ID/version pairs must be unique")
        return self


class RuleCatalogIdentity(ContractModel):
    """Content-addressed identity of the effective validated rule catalog."""

    schema_version: str
    catalog_id: str
    catalog_name: str
    catalog_version: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    rule_count: int = Field(ge=1)


class RuleExecutionLog(ContractModel):
    """One deterministic rule/target execution record."""

    rule_execution_id: str
    corpus_id: str
    rule_catalog_id: str
    rule_catalog_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    rule_id: str
    rule_version: str
    rule_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_type: TargetType
    target_id: str
    enabled: bool
    matched: bool
    source_metric_ids: list[str]
    missing_metric_names: list[str]
    execution_time_ms: float = Field(ge=0.0)
    generated_finding_ids: list[str]
    created_at: datetime

    @model_validator(mode="after")
    def validate_execution(self) -> "RuleExecutionLog":
        if self.source_metric_ids != sorted(self.source_metric_ids):
            raise ValueError("source_metric_ids must be sorted")
        if self.missing_metric_names != sorted(self.missing_metric_names):
            raise ValueError("missing_metric_names must be sorted")
        if self.generated_finding_ids != sorted(self.generated_finding_ids):
            raise ValueError("generated_finding_ids must be sorted")
        if not self.enabled and (self.matched or self.generated_finding_ids):
            raise ValueError("disabled rules cannot match or generate findings")
        if self.matched and self.missing_metric_names:
            raise ValueError("matched executions cannot have missing metrics")
        if len(self.generated_finding_ids) > 1:
            raise ValueError("one rule/target execution generates at most one finding")
        for digest in (
            self.rule_catalog_content_hash,
            self.metrics_artifact_hash,
            self.rule_content_hash,
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("execution provenance hashes must be SHA-256")
        return self
