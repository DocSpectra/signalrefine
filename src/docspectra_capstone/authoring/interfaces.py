"""Provider-neutral author and editor invocation boundaries."""

from __future__ import annotations

from typing import Any, Protocol

from docspectra_capstone.contracts import (
    AuthorRolePayload,
    EditorRolePayload,
    RevisionRolePayload,
)


class AuthorEditorAdapter(Protocol):
    """An adapter may be deterministic, local-model, or remote-model backed."""

    provider: str
    model_name: str

    def author(self, payload: AuthorRolePayload) -> Any: ...

    def edit(self, payload: EditorRolePayload) -> Any: ...

    def revise(self, payload: RevisionRolePayload) -> Any: ...
