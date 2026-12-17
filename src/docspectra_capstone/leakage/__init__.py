"""Fail-closed authoring and governance role-payload validation."""

from .engine import (
    ROLE_LEAKAGE_VALIDATOR_VERSION,
    RoleLeakageError,
    default_policy_identity,
    validate_authoring_artifact_path,
    validate_authoring_role_payload,
    validate_no_evaluation_leakage,
    validate_role_artifact,
)

__all__ = [
    "ROLE_LEAKAGE_VALIDATOR_VERSION",
    "RoleLeakageError",
    "default_policy_identity",
    "validate_authoring_artifact_path",
    "validate_authoring_role_payload",
    "validate_no_evaluation_leakage",
    "validate_role_artifact",
]
