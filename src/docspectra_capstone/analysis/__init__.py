"""Deterministic post-report analysis over per-query score tables (S034)."""

from .paired_contrasts import (
    DECLARATION_SCHEMA,
    INTERVAL_METHODS,
    OUTPUT_SCHEMA,
    PairedContrastError,
    build_contrasts,
    contrast_statistics,
    d_z,
    exact_sign_test,
    exact_wilcoxon,
    paired_deltas,
    read_declaration,
    read_table,
    render_markdown,
)

__all__ = [
    "DECLARATION_SCHEMA",
    "INTERVAL_METHODS",
    "OUTPUT_SCHEMA",
    "PairedContrastError",
    "build_contrasts",
    "contrast_statistics",
    "d_z",
    "exact_sign_test",
    "exact_wilcoxon",
    "paired_deltas",
    "read_declaration",
    "read_table",
    "render_markdown",
]
