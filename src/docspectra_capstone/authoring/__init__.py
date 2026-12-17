"""Bounded evidence-backed author/editor workflow."""

from .engine import (
    AUTHORING_ENGINE_VERSION,
    AuthoringError,
    AuthorOutputRejected,
    DeterministicAuthorEditor,
    LoadedAuthoringPolicy,
    NegotiationResult,
    Negotiator,
    PersonalOllamaAuthorEditor,
    load_authoring_policy,
    parse_author_response,
    validate_role_payload,
)
from .interfaces import AuthorEditorAdapter
from .provenance import (
    AUTHOR_RESPONSE_PARSER_POLICY,
    finalize_patch_proposal,
    revise_patch_proposal,
    verify_author_transformation,
)

__all__ = [
    "AUTHORING_ENGINE_VERSION",
    "AuthorEditorAdapter",
    "AuthoringError",
    "AuthorOutputRejected",
    "DeterministicAuthorEditor",
    "LoadedAuthoringPolicy",
    "NegotiationResult",
    "Negotiator",
    "PersonalOllamaAuthorEditor",
    "AUTHOR_RESPONSE_PARSER_POLICY",
    "finalize_patch_proposal",
    "load_authoring_policy",
    "parse_author_response",
    "revise_patch_proposal",
    "verify_author_transformation",
    "validate_role_payload",
]
