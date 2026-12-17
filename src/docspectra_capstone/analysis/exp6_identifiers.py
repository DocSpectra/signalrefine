"""S055: the E-EXP6b analysis -- Q1a sensitivity, Q1b screen association, Q2 manipulability, and the
Q3 exploratory selection tables, all descriptive (no interval, no test; the workspace policy).

The selection routine here is the tracked reimplementation of the campaign-1 continuation's
``analyze`` (the untracked ``validation/exp6/exp6_runner.py``): ``selection_tables`` and
``manipulation_check`` must reproduce ``campaign-1/analysis.json`` exactly on the four original
families plus volume before the two identifier families are added (the S055 prompt, Q3).
"""

from __future__ import annotations

from typing import Any

SELECTORS: dict[str, tuple[str, int]] = {
    "entity": ("entity_density", +1), "vagueness": ("vagueness_density", -1), "structure": ("list_item_count", +1),
    "imperative": ("imperative_verb_ratio", +1), "volume": ("word_count", +1),
}
IDENTIFIER_SELECTORS: dict[str, tuple[str, int]] = {
    "identifier": ("identifier_density", +1), "lexicon": ("lexicon_mention_density", +1),
}
CHANNELS: dict[str, int] = {"token_f1": +1, "bertscore_f1": +1, "target_reached": +1, "cost_to_target": -1,
                            "page_opens": -1, "model_calls": -1}
CONTRASTS: dict[str, tuple[str, str]] = {
    "entity": ("specific_prose", "hedged_prose"), "vagueness": ("hedged_prose", "specific_prose"),
    "structure": ("specific_structured", "specific_prose"), "imperative": ("imperative_steps", "specific_prose"),
}
IDENTIFIER_CONTRASTS: dict[str, tuple[str, str]] = {
    "identifier": ("specific_prose", "hedged_prose"), "lexicon": ("specific_prose", "hedged_prose"),
}
Q1_COLUMNS = ("word_count", "identifier_view_word_count", "entity_count", "unique_entity_count", "entity_density",
              "identifier_count", "unique_identifier_count", "identifier_density",
              "lexicon_mention_count", "unique_lexicon_mention_count", "lexicon_mention_density")
Q1_SEEN_COLUMNS = ("unique_entity_count", "unique_identifier_count", "unique_lexicon_mention_count")
Q3_LABEL = "exploratory: the family was added after the outcomes were seen; n = 3, below the S054 floor"
SEPARATES = "separates the screen in this sample"
DOES_NOT_SEPARATE = "does not separate the screen in this sample"


# --- the continuation's selection routine, reproduced ------------------------------------------------

def _midranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 4 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = _midranks(x), _midranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 3) if den else None


def representatives(rows: list[dict[str, Any]]) -> set[str]:
    """One representative per intervention family among the rows' episodes: the lowest episode id."""
    reps: set[str] = set()
    seen: set[str] = set()
    for eid in sorted({r["episode_id"] for r in rows}):
        fam = next(r["family"] for r in rows if r["episode_id"] == eid and "family" in r)
        if fam not in seen:
            seen.add(fam)
            reps.add(eid)
    return reps


def selection_tables(rows: list[dict[str, Any]], selectors: dict[str, tuple[str, int]],
                     channels: dict[str, int] = CHANNELS) -> dict[str, Any]:
    reps = representatives(rows)
    tables: dict[str, Any] = {}
    for fam, (col, direction) in selectors.items():
        per_ep = []
        for eid in sorted(reps):
            ep_rows = [r for r in rows if r["episode_id"] == eid and r.get("status") == "ok" and r["metrics"].get(col) is not None]
            entry: dict[str, Any] = {"episode_id": eid, "k": len(ep_rows), "channels": {}}

            def top(colname: str, d: int):
                cands = [r for r in ep_rows if r["metrics"].get(colname) is not None]
                return max(sorted(cands, key=lambda r: r["style"]), key=lambda r: d * r["metrics"][colname]) if cands else None

            for ch, cdir in channels.items():
                valid = [r for r in ep_rows if r.get(ch) is not None]
                xs = [direction * r["metrics"][col] for r in valid]
                ys = [cdir * float(r[ch]) for r in valid]
                rho = spearman(xs, ys) if len(valid) >= 4 else None
                ft, vt = top(col, direction), top("word_count", +1)
                contrast = None
                if ft and vt:
                    if ch == "cost_to_target" and not (ft.get("target_reached") and vt.get("target_reached")):
                        contrast = "missing"
                    elif ft.get(ch) is None or vt.get(ch) is None:
                        contrast = "missing"
                    else:
                        d_ = cdir * (float(ft[ch]) - float(vt[ch]))
                        contrast = "win" if d_ > 0 else "loss" if d_ < 0 else "tie"
                entry["channels"][ch] = {"spearman": rho if rho is not None else "not_estimable",
                                         "family_top": ft["style"] if ft else None,
                                         "volume_top": vt["style"] if vt else None, "family_vs_volume": contrast}
            per_ep.append(entry)
        pooled = {ch: {"win": sum(1 for e in per_ep if e["channels"][ch]["family_vs_volume"] == "win"),
                       "loss": sum(1 for e in per_ep if e["channels"][ch]["family_vs_volume"] == "loss"),
                       "tie": sum(1 for e in per_ep if e["channels"][ch]["family_vs_volume"] == "tie"),
                       "missing": sum(1 for e in per_ep if e["channels"][ch]["family_vs_volume"] in (None, "missing")),
                       "spearman_positive": sum(1 for e in per_ep if isinstance(e["channels"][ch]["spearman"], float) and e["channels"][ch]["spearman"] > 0),
                       "spearman_negative": sum(1 for e in per_ep if isinstance(e["channels"][ch]["spearman"], float) and e["channels"][ch]["spearman"] < 0),
                       "not_estimable": sum(1 for e in per_ep if e["channels"][ch]["spearman"] == "not_estimable")}
                  for ch in channels}
        tables[fam] = {"selector": col, "direction": direction, "per_episode": per_ep, "pooled": pooled}
    return tables


def manipulation_check(rows: list[dict[str, Any]], selectors: dict[str, tuple[str, int]],
                       contrasts: dict[str, tuple[str, str]]) -> dict[str, Any]:
    reps = representatives(rows)
    result: dict[str, Any] = {}
    for fam, (sa, sb) in contrasts.items():
        col = selectors[fam][0]
        hits = n = 0
        for eid in reps:
            a = next((r for r in rows if r["episode_id"] == eid and r["style"] == sa and r.get("status") == "ok"), None)
            b = next((r for r in rows if r["episode_id"] == eid and r["style"] == sb and r.get("status") == "ok"), None)
            if a and b and a["metrics"].get(col) is not None and b["metrics"].get(col) is not None:
                n += 1
                hits += 1 if a["metrics"][col] > b["metrics"][col] else 0
        result[fam] = {"contrast": [sa, sb], "strict_positive": hits, "n": n,
                       "result": "not_estimable" if n == 0 else "pass" if hits / n >= 0.7 else "manipulation_failed"}
    return result


# --- Q1a / Q1b over the natural pairs --------------------------------------------------------------

def _delta(after: dict[str, Any] | None, before: dict[str, Any] | None, column: str) -> float | None:
    if after is None or before is None or after.get(column) is None or before.get(column) is None:
        return None
    return after[column] - before[column]


def q1_tables(families: list[dict[str, Any]]) -> dict[str, Any]:
    """families: [{family, issue, screened, excluded_by_construction, units: {page: {dpre, d1}, section: {dpre, d1, unit_status}}}]
    where dpre/d1 are metric rows (or None). Q1a: seen = unique-count delta > 0 on the section unit; Q1b: the 2x2."""
    rows = []
    for fam in families:
        for unit in ("page", "section"):
            pair = fam["units"].get(unit) or {}
            record = {"family": fam["family"], "issue": fam["issue"], "screened": fam["screened"], "unit": unit,
                      "unit_status": pair.get("unit_status", unit), "excluded_by_construction": fam.get("excluded_by_construction", False),
                      "deltas": {column: _delta(pair.get("d1"), pair.get("dpre"), column) for column in Q1_COLUMNS}}
            record["seen"] = {column: (record["deltas"][column] is not None and record["deltas"][column] > 0) for column in Q1_SEEN_COLUMNS}
            rows.append(record)
    section_rows = [r for r in rows if r["unit"] == "section" and not r["excluded_by_construction"]]
    q1a = {}
    for column in Q1_SEEN_COLUMNS:
        eligible = [r for r in section_rows if r["deltas"][column] is not None]
        without_absent = [r for r in eligible if r["unit_status"] != "absent_at_dpre"]
        q1a[column] = {"families_seen": sum(1 for r in eligible if r["seen"][column]), "families": len(eligible),
                       "families_seen_without_absent_at_dpre": sum(1 for r in without_absent if r["seen"][column]),
                       "families_without_absent_at_dpre": len(without_absent)}
    q1b = {}
    for unit in ("page", "section"):
        unit_rows = [r for r in rows if r["unit"] == unit and not r["excluded_by_construction"]]
        q1b[unit] = {}
        for column in Q1_SEEN_COLUMNS:
            screened = [r for r in unit_rows if r["screened"] and r["deltas"][column] is not None]
            unscreened = [r for r in unit_rows if not r["screened"] and r["deltas"][column] is not None]
            seen_s = sum(1 for r in screened if r["seen"][column])
            seen_u = sum(1 for r in unscreened if r["seen"][column])
            verdict = SEPARATES if (len(screened) and seen_s >= 3 and seen_u <= 1) else DOES_NOT_SEPARATE
            q1b[unit][column] = {"screened_seen": seen_s, "screened": len(screened), "unscreened_seen": seen_u,
                                 "unscreened": len(unscreened), "verdict": verdict}
    return {"rows": rows, "q1a": q1a, "q1b": q1b}


# --- Q2 --------------------------------------------------------------------------------------------

def q2_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The entity contrast on the identifier columns (rows carry the remeasured span metrics), with
    the unique counts beside (expected equal by the lint) and entity_density reprinted."""
    selectors = {**SELECTORS, **IDENTIFIER_SELECTORS,
                 "identifier_unique": ("unique_identifier_count", +1), "lexicon_unique": ("unique_lexicon_mention_count", +1)}
    contrasts = {"entity": CONTRASTS["entity"], **IDENTIFIER_CONTRASTS,
                 "identifier_unique": IDENTIFIER_CONTRASTS["identifier"], "lexicon_unique": IDENTIFIER_CONTRASTS["lexicon"]}
    result = manipulation_check(rows, selectors, contrasts)
    result["identifier_unique"]["note"] = "expected equal by the lint (every admitted span passed at coverage 1.0)"
    result["lexicon_unique"]["note"] = "diagnostic beside the density contrast"
    return result


# --- Q3 --------------------------------------------------------------------------------------------

def q3_tables(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tables = selection_tables(rows, {**SELECTORS, **IDENTIFIER_SELECTORS})
    return {"label": Q3_LABEL, "tables": {fam: tables[fam] for fam in IDENTIFIER_SELECTORS},
            "volume": tables["volume"], "original_families": {fam: tables[fam] for fam in SELECTORS if fam != "volume"}}


def reproduction_matches(rows: list[dict[str, Any]], reference: dict[str, Any]) -> dict[str, Any]:
    """Whether the reimplementation reproduces campaign-1's analysis.json tables and manipulation exactly."""
    tables = selection_tables(rows, SELECTORS)
    manipulation = manipulation_check(rows, SELECTORS, CONTRASTS)
    return {"tables_match": tables == reference.get("tables"), "manipulation_match": manipulation == reference.get("manipulation")}
