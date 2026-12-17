# SignalRefine

SignalRefine analyzes Markdown documentation in a Git repository. It uses page
and link hygiene, navigation structure, and procedural specificity to select
pages for revision. The workflow gathers repository evidence, reviews proposed
patches, and applies approved edits in a separate candidate worktree.

## Quickstart

Run these commands from the extracted SignalRefine source archive or source
checkout. You need Git and Python 3.11 or newer.

```sh
python -m pip install .
signalrefine run-workflow --config configs/workflow_conformance.yaml --condition combined --output-dir dist/signalrefine-example
```

The bundled Markdown example exercises all three refinement paths with a
deterministic authoring stub. It runs without a model service, Docker, or
Retrieval Arena. The workflow writes `workflow_conformance_manifest.json` to
the output directory. Review the candidate edits with Git.

```sh
git -C dist/signalrefine-example/conditions/combined/candidate-worktree diff main HEAD
```

## Use your own documentation

Use a clean local Git checkout. Replace the path and commit placeholder with
the path to your repository and the commit printed by the first command.

```sh
git -C "/path/to/docs-repo" rev-parse HEAD
signalrefine run-workflow --config configs/workflow_conformance.yaml --condition combined --source-repo "/path/to/docs-repo" --expected-source-commit COMMIT_FROM_PREVIOUS_COMMAND --output-dir dist/signalrefine-local
```

This workflow uses the deterministic authoring stub. It copies the committed
source into the output directory and creates the candidate worktree there.
Choose `lightweight_only`, `structural_full`, or `specificity_only` to run
one path alone.

## Inspect findings and candidates

The command-line stages can also run without authoring. The example below
reads Markdown from a `docs/` directory in the source repository. Use
`--docs-root .` for a repository whose documentation is at the root.

```sh
signalrefine ingest --repo-path "/path/to/docs-repo" --docs-root docs --output-dir dist/findings/ingestion
signalrefine metrics --input-dir dist/findings/ingestion --output-dir dist/findings/metrics --config configs/metric_config.example.yaml
signalrefine rules --input-dir dist/findings/metrics --output-dir dist/findings/rules --catalog configs/rule_catalog.yaml
signalrefine select --input-dir dist/findings/rules --output-dir dist/findings/selection --config configs/selection_config.yaml
```

Read `dist/findings/rules/signal_findings.jsonl` for the findings and
`dist/findings/selection/improvement_candidates.jsonl` for the ranked
candidates. Use `signalrefine --help` or `signalrefine COMMAND --help` for
command options.

## License

SignalRefine is licensed under the [MIT License](LICENSE). See
[Third-Party Notices](THIRD_PARTY_NOTICES.md) for attribution and license terms.
