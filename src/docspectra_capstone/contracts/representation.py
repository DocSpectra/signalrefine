"""Typed representation-portability contracts."""

from __future__ import annotations

from pydantic import Field, model_validator

from docspectra_capstone.artifacts import sha256_json

from .base import ContractModel


class CanonicalGitBlobIdentity(ContractModel):
    """One tracked artifact as exact bytes in one pinned Git commit."""

    schema_version: str = "docspectra.canonical_git_blob_identity.v1"
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    path: str
    git_object_id: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    git_mode: str = Field(pattern=r"^100(644|755)$")
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_identity_hash(self) -> "CanonicalGitBlobIdentity":
        payload = self.model_dump(
            mode="json", exclude={"identity_hash", "metadata"}
        )
        if self.identity_hash != sha256_json(payload):
            raise ValueError("canonical Git blob identity hash mismatch")
        return self


class OperationalFileObservation(ContractModel):
    """Physical file evidence that is audited but never canonical science."""

    schema_version: str = "docspectra.operational_file_observation.v1"
    canonical_identity_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    path: str
    exists: bool
    size_bytes: int | None = Field(default=None, ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    eol_classification: str
    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_observation_hash(self) -> "OperationalFileObservation":
        payload = self.model_dump(
            mode="json", exclude={"observation_hash", "metadata"}
        )
        if self.observation_hash != sha256_json(payload):
            raise ValueError("operational file observation hash mismatch")
        if self.exists != (self.size_bytes is not None and self.sha256 is not None):
            raise ValueError("operational observation presence fields disagree")
        return self
