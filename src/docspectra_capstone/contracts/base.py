"""Shared behavior for persisted DocSpectra contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class ContractModel(BaseModel):
    """Strict base model with a backward-compatible metadata extension point."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_assignment=True,
    )

    metadata: dict[str, JsonValue] = Field(default_factory=dict)


def omit_default_fields(data: Any, model: BaseModel, fields: tuple[str, ...]) -> Any:
    """Drop ``fields`` from a serialized contract while they hold their defaults.

    Fields added to a persisted contract after its artifacts exist (S027:
    ``patch_type``, ``edit_target``, ``action_space``, …) serialize only when
    set, so every pre-existing artifact, config hash, and content identity
    stays byte-identical and a new-field consumer reads the default.
    """
    if not isinstance(data, dict):
        return data
    for name in fields:
        if name in data and getattr(model, name) == model.model_fields[name].default:
            del data[name]
    return data
