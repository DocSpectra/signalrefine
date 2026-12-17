"""S052 R1 page metrics and S061's severity-preserving lightweight ranking."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from math import isfinite
from pathlib import Path
import re
from typing import Any

from docspectra_capstone.contracts.core import CorpusSnapshot, ImprovementCandidate, SignalFamily

POLICY = "lightweight_density_midranks_v1"
DIAGNOSTICS_FILE = "lightweight_density_selection.json"
SPACY_VERSION = "3.8.16"
MODEL_NAME = "en_core_web_sm"
MODEL_VERSION = "3.8.0"
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_CODE = re.compile(r"`[^`]*`")
_SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj", "expl"}


def prose_view(text: str) -> str:
    """Apply the S052 R1 Markdown view before tokenization."""
    lines = []
    fence_char = None
    for line in text.splitlines():
        fence = _FENCE.match(line)
        if fence_char is not None:
            if fence and fence.group(1)[0] == fence_char:
                fence_char = None
        elif fence:
            fence_char = fence.group(1)[0]
        else:
            lines.append(line)
    return _INLINE_CODE.sub("", "\n".join(lines))


@dataclass(frozen=True)
class PageDensity:
    entity_density: float
    imperative_verb_ratio: float
    token_count: int
    verb_count: int


def measure_density(doc: Any) -> PageDensity:
    tokens = [token for token in doc if not token.is_space]
    verbs = [token for token in tokens if token.pos_ == "VERB"]
    imperatives = sum(
        token.tag_ == "VB"
        and token.dep_ == "ROOT"
        and not any(child.dep_ in _SUBJECT_DEPS for child in token.children)
        for token in verbs
    )
    return PageDensity(
        entity_density=len(doc.ents) / len(tokens) if tokens else 0.0,
        imperative_verb_ratio=imperatives / len(verbs) if verbs else 0.0,
        token_count=len(tokens),
        verb_count=len(verbs),
    )


def load_density_pipeline() -> Any:
    import spacy

    if spacy.__version__ != SPACY_VERSION:
        raise ValueError("lightweight-density-spacy-version")
    nlp = spacy.load(MODEL_NAME, exclude=[])
    if (nlp.meta.get("lang"), nlp.meta.get("name"), nlp.meta.get("version")) != (
        "en", "core_web_sm", MODEL_VERSION
    ):
        raise ValueError("lightweight-density-model-identity")
    return nlp


@dataclass(frozen=True)
class DensitySource:
    """Prepared source whose pages are checked against the finding snapshot."""

    root: Path
    snapshot: CorpusSnapshot

    def score(self, paths: set[str]) -> dict[str, PageDensity]:
        inventory = {row.path: row for row in self.snapshot.file_inventory}
        if len(inventory) != len(self.snapshot.file_inventory):
            raise ValueError("lightweight-density-duplicate-page")
        docs_root = (self.root / self.snapshot.docs_root).resolve(strict=True)
        nlp = load_density_pipeline()
        scores = {}
        for path in sorted(paths):
            source = (docs_root / path).resolve(strict=True)
            if not source.is_relative_to(docs_root) or path not in inventory:
                raise ValueError(f"lightweight-density-missing-page:{path}")
            raw = source.read_bytes()
            if sha256(raw).hexdigest() != inventory[path].sha256:
                raise ValueError(f"lightweight-density-snapshot-page:{path}")
            scores[path] = measure_density(nlp(prose_view(raw.decode("utf-8"))))
        return scores


def _midranks(values: list[float]) -> list[float]:
    result = [0.0] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    for _, group in groupby(order, key=values.__getitem__):
        tied = list(group)
        end = start + len(tied)
        rank = (start + 1 + end) / 2
        for index in tied:
            result[index] = rank
        start = end
    return result


def rank_lightweight(
    candidates: list[ImprovementCandidate],
    scores: dict[str, PageDensity],
) -> tuple[list[ImprovementCandidate], list[dict[str, Any]]]:
    """Replace only the lightweight positions in each historical priority band."""
    ranked = list(candidates)
    bands: dict[int, list[int]] = {}
    for index, candidate in enumerate(candidates):
        if candidate.lane == SignalFamily.LIGHTWEIGHT:
            bands.setdefault(candidate.priority, []).append(index)
    diagnostics = []
    for indices in bands.values():
        pages = []
        for index in indices:
            path = candidates[index].path
            score = scores.get(path)
            if score is None:
                raise ValueError(f"lightweight-density-missing-score:{path}")
            if not all(isfinite(value) and 0 <= value <= 1 for value in (
                score.entity_density, score.imperative_verb_ratio
            )):
                raise ValueError(f"lightweight-density-invalid-score:{path}")
            pages.append(score)
        entity_ranks = _midranks([page.entity_density for page in pages])
        imperative_ranks = _midranks([-page.imperative_verb_ratio for page in pages])
        sums = [entity + imperative for entity, imperative in zip(entity_ranks, imperative_ranks)]
        # Python's stable sort preserves the historical order when rank sums tie.
        order = sorted(range(len(indices)), key=sums.__getitem__)
        for position, offset in zip(indices, order):
            original = indices[offset]
            candidate = candidates[original]
            ranked[position] = candidate
            diagnostics.append({
                "candidate_id": candidate.candidate_id,
                "path": candidate.path,
                "severity_weight": candidate.priority,
                "entity_density": pages[offset].entity_density,
                "imperative_verb_ratio": pages[offset].imperative_verb_ratio,
                "entity_density_rank": entity_ranks[offset],
                "imperative_verb_ratio_rank": imperative_ranks[offset],
                "rank_sum": sums[offset],
                "historical_position": original + 1,
                "augmented_position": position + 1,
            })
    return ranked, diagnostics
