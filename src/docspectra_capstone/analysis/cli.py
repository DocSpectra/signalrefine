"""``analyze-paired-contrasts``: run one declaration over per-query score tables.

Capsule command (no subprocess, no model call, no RA access). The declaration
names each table by its campaign root and campaign-relative path; the host
starter mounts every named root read-only and passes the mapping with
``--campaign-root <declared>=<mounted>``. Output goes to
``<output-root>/analysis/<declaration name>/`` and nothing is written unless
every input was admitted and every contrast computed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

from docspectra_capstone.analysis.paired_contrasts import (
    OUTPUT_JSON,
    OUTPUT_MARKDOWN,
    PairedContrastError,
    build_contrasts,
    read_declaration,
    read_table,
    render_json,
    render_markdown,
)


def _mapping(values: Sequence[str]) -> dict[str, Path]:
    mapping = {}
    for value in values:
        declared, separator, local = value.partition("=")
        if not separator or not declared or not local:
            raise PairedContrastError("paired-contrasts-campaign-root-mapping", value)
        mapping[declared] = Path(local)
    return mapping


def analyze(declaration_path: Path, campaign_roots: dict[str, Path], output_root: Path) -> dict:
    declaration, declaration_sha256 = read_declaration(declaration_path)
    tables = []
    for entry in declaration["tables"]:
        if entry["campaign_root"] not in campaign_roots:
            raise PairedContrastError("paired-contrasts-campaign-root-unmapped", entry["campaign_root"])
        table_path = campaign_roots[entry["campaign_root"]] / entry["path"]
        if not table_path.is_file():
            raise PairedContrastError("paired-contrasts-table-missing", str(table_path))
        tables.append((entry, read_table(table_path, entry["sha256"])))
    result = build_contrasts(declaration, declaration_sha256, tables)
    json_text, markdown_text = render_json(result), render_markdown(result)
    target = Path(output_root) / "analysis" / declaration["name"]
    target.mkdir(parents=True, exist_ok=True)
    (target / OUTPUT_JSON).write_text(json_text, encoding="utf-8", newline="\n")
    (target / OUTPUT_MARKDOWN).write_text(markdown_text, encoding="utf-8", newline="\n")
    return {"status": "analyzed", "declaration": declaration["name"], "output": str(target),
            "contrast_count": result["contrast_count"], "rows": len(result["rows"]),
            "sha256": {OUTPUT_JSON: hashlib.sha256(json_text.encode("utf-8")).hexdigest(),
                       OUTPUT_MARKDOWN: hashlib.sha256(markdown_text.encode("utf-8")).hexdigest()}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="analyze-paired-contrasts", allow_abbrev=False)
    parser.add_argument("--declaration", type=Path, required=True)
    parser.add_argument("--campaign-root", action="append", default=[], metavar="DECLARED=LOCAL",
                        help="map a campaign root named in the declaration to a local directory (repeatable)")
    parser.add_argument("--output-root", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        result = analyze(arguments.declaration, _mapping(arguments.campaign_root), arguments.output_root)
    except PairedContrastError as error:
        print(json.dumps({"status": "refused", "code": error.code, "detail": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
