"""S058b step 2: routing, the seeded samples, the bound and the per-judge statistics.

Per stratum (one repository-year on the PR route, one product on the forum route):

- **Routes** from judge A (with search) and judge B under the decision schema's ``agreement_rule``:
  ``agree_positive`` (both approve), ``agree_negative`` (both reject), ``disagree`` (the rule fails,
  or either decision is invalid). Disagreements go to the user in full.
- **The approval census:** every ``agree_positive`` item is labelled by the user.
- **The calibration batch:** every judge-A approval up to ``approvals_max`` (a seeded draw beyond it)
  plus ``rejections`` seeded judge-A rejections. With 25 approvals or fewer, the approval stratum and
  the census share their items; nothing is labelled twice.
- **The rejection-route audit:** ``fraction`` of the ``agree_negative`` route, at least ``minimum``,
  drawn by seed from the route's items outside the calibration batch.
- **The bound** is on the rejection route only: the yield error (user approvals) on the union of the
  calibration rejections both judges rejected and the audit draw; the one-sided Clopper-Pearson upper
  bound at the configured confidence, a conservative approximation for sampling without replacement.

Every draw is ``random.Random(<seed from the config and the stratum key>)`` over sorted item ids.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from docspectra_capstone.dataset_maker.review.envelope import ReviewError

ROUTES = ("agree_positive", "agree_negative", "disagree")


def rng(seed: int, stratum_key: str, purpose: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{stratum_key}:{purpose}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def draw(population: list[str], k: int, seed: int, stratum_key: str, purpose: str) -> list[str]:
    ordered = sorted(population)
    if k >= len(ordered):
        return ordered
    return sorted(rng(seed, stratum_key, purpose).sample(ordered, k))


def route(schema, first: dict[str, Any] | None, second: dict[str, Any] | None) -> str:
    """One item's route; ``first`` / ``second`` are judge rows (``valid``, ``decision``)."""
    if not first or not second or not first.get("valid") or not second.get("valid"):
        return "disagree"
    if not schema.agree(first["decision"], second["decision"]):
        return "disagree"
    return "agree_positive" if schema.verdict_of(first["decision"]) else "agree_negative"


def plan_stratum(schema, stratum_key: str, item_ids: list[str], judge_a: dict[str, dict[str, Any]],
                 judge_b: dict[str, dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """The routes, the calibration batch, the census, the audit and the page items of one stratum."""
    missing = [item for item in item_ids if item not in judge_a or item not in judge_b]
    if missing:
        raise ReviewError(f"judge-rows-missing:{stratum_key}:{len(missing)}")
    routes = {item: route(schema, judge_a[item], judge_b[item]) for item in item_ids}
    a_positive = sorted(i for i in item_ids if judge_a[i]["valid"] and schema.verdict_of(judge_a[i]["decision"]))
    a_negative = sorted(i for i in item_ids if judge_a[i]["valid"] and not schema.verdict_of(judge_a[i]["decision"]))
    calibration = config["calibration"]
    cal_positive = draw(a_positive, calibration["approvals_max"], calibration["seed"], stratum_key, "calibration_positive")
    cal_negative = draw(a_negative, calibration["rejections"], calibration["seed"], stratum_key, "calibration_negative")
    census = sorted(i for i, r in routes.items() if r == "agree_positive")
    negative_route = sorted(i for i, r in routes.items() if r == "agree_negative")
    audit_cfg = config["rejection_audit"]
    size = max(audit_cfg["minimum"], math.ceil(audit_cfg["fraction"] * len(negative_route)))
    pool = sorted(set(negative_route) - set(cal_positive) - set(cal_negative))
    audit = draw(pool, size, audit_cfg["seed"], stratum_key, "rejection_audit")
    disagreements = sorted(i for i, r in routes.items() if r == "disagree")
    page = sorted(set(cal_positive) | set(cal_negative) | set(census) | set(audit) | set(disagreements))
    return {"stratum_key": stratum_key, "items": len(item_ids), "routes": routes,
            "route_counts": {name: sum(1 for r in routes.values() if r == name) for name in ROUTES},
            "judge_a_positive": len(a_positive), "judge_a_negative": len(a_negative), "judge_a_positive_items": a_positive,
            "judge_a_invalid": sum(1 for i in item_ids if not judge_a[i]["valid"]),
            "judge_b_invalid": sum(1 for i in item_ids if not judge_b[i]["valid"]),
            "calibration_positive": cal_positive, "calibration_negative": cal_negative, "census": census,
            "audit": audit, "audit_size_target": size, "disagreements": disagreements, "page_items": page,
            "bound_sample": sorted((set(cal_negative) & set(negative_route)) | set(audit))}


def shuffled(items: list[str], seed: int, stratum_key: str) -> list[str]:
    ordered = sorted(items)
    rng(seed, stratum_key, "blind_page").shuffle(ordered)
    return ordered


# --- the bound -----------------------------------------------------------------------------------------

def binomial_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """The one-sided upper bound: the p at which P(X <= k | n, p) = 1 - confidence (1.0 when k = n)."""
    if n <= 0:
        raise ReviewError("bound-empty-sample")
    if k >= n:
        return 1.0
    alpha = 1.0 - confidence
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = (low + high) / 2
        if binomial_cdf(k, n, middle) > alpha:
            low = middle
        else:
            high = middle
    return high


# --- statistics against the user ------------------------------------------------------------------------

def confusion(pairs: list[tuple[bool, bool, float]]) -> dict[str, float]:
    """``(judge positive, user positive, weight)`` rows -> weighted TP/FP/FN/TN."""
    cells = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
    for judge, user, weight in pairs:
        cells[("t" if judge == user else "f") + ("p" if judge else "n")] += weight
    return cells


def summary(cells: dict[str, float]) -> dict[str, float | None]:
    tp, fp, fn, tn = (cells[k] for k in ("tp", "fp", "fn", "tn"))
    total = tp + fp + fn + tn
    if not total:
        return {"n_weighted": 0.0, "agreement": None, "kappa": None, "precision": None, "recall": None}
    observed = (tp + tn) / total
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / total ** 2
    return {"n_weighted": round(total, 3), "agreement": round(observed, 4),
            "kappa": None if expected == 1 else round((observed - expected) / (1 - expected), 4),
            "precision": None if tp + fp == 0 else round(tp / (tp + fp), 4),
            "recall": None if tp + fn == 0 else round(tp / (tp + fn), 4)}


def calibration_stats(schema, plan: dict[str, Any], labels: dict[str, dict[str, Any]],
                      judges: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Each judge against the user on the calibration batch, raw and reweighted to judge A's strata.

    An invalid judge decision counts as the negative verdict (it never routes to approval)."""
    positive, negative = plan["calibration_positive"], plan["calibration_negative"]
    weights = {**{i: plan["judge_a_positive"] / len(positive) for i in positive if positive},
               **{i: plan["judge_a_negative"] / len(negative) for i in negative if negative}}
    batch = [i for i in positive + negative if i in labels]
    result = {"batch": len(positive) + len(negative), "labelled": len(batch)}
    for name, rows in judges.items():
        pairs_raw, pairs_weighted, scored = [], [], 0
        for item in batch:
            row = rows.get(item)
            if row is None:
                continue
            scored += 1
            judged = bool(row.get("valid")) and schema.verdict_of(row["decision"])
            user = labels[item]["verdict"] == schema.positive
            pairs_raw.append((judged, user, 1.0))
            pairs_weighted.append((judged, user, weights[item]))
        result[name] = {"scored": scored, "raw": summary(confusion(pairs_raw)), "reweighted": summary(confusion(pairs_weighted))}
    user_pos_in_negative = sum(1 for i in negative if i in labels and labels[i]["verdict"] == schema.positive)
    labelled_negative = [i for i in negative if i in labels]
    # every judge-A approval is labelled (census or disagreement), so TP is exact; FN is reweighted
    tp_exact = sum(1 for i in plan["judge_a_positive_items"] if i in labels and labels[i]["verdict"] == schema.positive)
    if labelled_negative:
        fn_estimate = user_pos_in_negative / len(labelled_negative) * plan["judge_a_negative"]
        result["judge_a_recall_estimate"] = {
            "tp": tp_exact, "fn_estimate": round(fn_estimate, 3), "n_rejection_sample": len(labelled_negative),
            "recall": None if tp_exact + fn_estimate == 0 else round(tp_exact / (tp_exact + fn_estimate), 4)}
    return result


def census_precision(schema, plan: dict[str, Any], labels: dict[str, dict[str, Any]],
                     judge_a: dict[str, dict[str, Any]], judge_b: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Approval precision measured (not bounded): every judge-A and judge-B approval is labelled."""
    def measured(items: list[str]) -> dict[str, Any]:
        unlabelled = [i for i in items if i not in labels]
        good = sum(1 for i in items if i in labels and labels[i]["verdict"] == schema.positive)
        done = len(items) - len(unlabelled)
        return {"approvals": len(items), "labelled": done, "user_approved": good,
                "precision": None if not done else round(good / done, 4), "unlabelled": unlabelled}
    a_pos = [i for i in plan["routes"] if judge_a[i]["valid"] and schema.verdict_of(judge_a[i]["decision"])]
    b_pos = [i for i in plan["routes"] if judge_b[i]["valid"] and schema.verdict_of(judge_b[i]["decision"])]
    return {"judge_a": measured(sorted(a_pos)), "judge_b": measured(sorted(b_pos)), "agreement": measured(plan["census"])}


def bound(schema, plan: dict[str, Any], labels: dict[str, dict[str, Any]], confidence: float) -> dict[str, Any]:
    sample = [i for i in plan["bound_sample"] if i in labels]
    errors = sum(1 for i in sample if labels[i]["verdict"] == schema.positive)
    return {"route": "agree_negative", "n": len(sample), "yield_errors": errors, "confidence": confidence,
            "upper_bound": clopper_pearson_upper(errors, len(sample), confidence) if sample else None,
            "route_size": plan["route_counts"]["agree_negative"],
            "unlabelled": [i for i in plan["bound_sample"] if i not in labels]}


def stop_rule(precision: dict[str, Any], threshold: float) -> dict[str, Any]:
    value = precision["agreement"]["precision"]
    fired = value is not None and value < threshold
    return {"threshold": threshold, "agreement_precision": value, "fired": fired,
            "action": "full_review_of_the_rejection_route" if fired else "sampled_rejection_route"}


def graduation(strata: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Report only (not active in S058b): the strata meeting the prespecified criterion."""
    rule = config["graduation"]
    meeting = [s["stratum_key"] for s in strata
               if (s["precision"]["agreement"]["precision"] or 0) >= rule["approval_precision"]
               and s["precision"]["agreement"]["labelled"] >= rule["min_approvals_per_year"]]
    return {"active": rule["active"], "strata_meeting": meeting, "required": rule["repository_years"],
            "criterion_met": len(meeting) >= rule["repository_years"]}
