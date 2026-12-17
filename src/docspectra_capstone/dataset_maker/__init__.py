"""S053: the dataset maker -- question sets mined from documentation interventions.

Specification: ``git/context/specs/dataset_maker/github_doc_dataset_maker_spec.md``
(v0.1.0); prompt ``git/context/prompts/S053-dataset-maker-question-sets.md``.
The host only fetches (``acquire_github``, standard library only); every
decision is a capsule stage over the cache and a bare mirror (``discover``,
``fetch_plan``, ``link_graph``, ``classify``, ``snapshots``/``pair``,
``validate``, ``export``, ``adapter_capstone``). ``_io`` and ``config`` are
importable on the Codex-bundled host interpreter: nothing under this package
that the host runs imports ``contracts`` or ``pydantic``.
"""

SCHEMA_VERSION = "0.1.0"
RUN_MANIFEST_SCHEMA = "docspectra.dataset_maker_run.v1"
PILOT_SCHEMA = "docspectra.dataset_maker_pilot.v1"
LEDGER_SCHEMA = "docspectra.dataset_maker_candidate_ledger.v1"
