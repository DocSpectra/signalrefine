"""S058b step 1: ``pr_validity_v1``, the PR route's decision schema.

The question a judge answers about one mined episode: is the issue a task a documentation reader
could have asked (``approve``), or not (``reject``, with the reason from the S053c validity-pass
vocabulary)? ``applies_to_pair`` says whether the D1 documentation change answers that task (the
code-change confound is a flag in the bundle; the judges and the user decide this field). The
verdict is binary (approve / reject); the ``agreement_rule`` is verdict equality; the fields hidden
on the blind page are verdict, reason, ``applies_to_pair`` and the checklist.
"""

from __future__ import annotations

from typing import Any

from docspectra_capstone.dataset_maker.review.envelope import DecisionSchema

APPROVE_REASON = "task"
REJECT_REASONS = ("feature_request", "bug_needing_code", "housekeeping", "no_recoverable_task",
                  "answer_in_question", "uncertain")
EVIDENCE_SOURCES = ("task", "pr", "thread", "d1_diff", "d0_text", "landing", "mirror_search")

# The property order is the order a structured-output model fills the fields in (the request keeps it):
# evidence, then the judgement, then the conclusions -- reasoning before the verdict (dry-run finding,
# E-EXP9 deviation D2). ``minLength`` on the judgement asks for a stated deciding fact.
JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["evidence", "judgement", "reason", "applies_to_pair", "verdict"],
    "properties": {
        "evidence": {
            "type": "array", "maxItems": 6,
            "items": {"type": "object", "additionalProperties": False, "required": ["source", "quote", "where"],
                      "properties": {"source": {"type": "string", "enum": list(EVIDENCE_SOURCES)},
                                     "quote": {"type": "string", "maxLength": 400},
                                     "where": {"type": "string", "maxLength": 200}}},
        },
        "judgement": {"type": "string", "minLength": 80, "maxLength": 1200},
        "reason": {"type": "string", "enum": [APPROVE_REASON, *REJECT_REASONS]},
        "applies_to_pair": {"type": "boolean"},
        "verdict": {"type": "string", "enum": ["approve", "reject"]},
    },
}

INSTRUCTIONS = """\
Decide whether this mined episode is a valid documentation task.

- approve (reason "task"): the task text carries a question or need that a reader of the
  documentation could have had at the cutoff, about behaviour or configuration that existed then,
  and a documentation page could answer it.
- reject, with exactly one reason:
  - feature_request: it asks for behaviour that did not exist at the cutoff;
  - bug_needing_code: the remedy is a code fix, not knowledge a page could give;
  - housekeeping: the change is maintenance (typos, links, formatting, release notes, generated
    reference pages) with no reader task behind it;
  - no_recoverable_task: no reader question can be recovered from the text;
  - answer_in_question: the task text already states its own answer;
  - uncertain: the evidence does not let you decide.
- applies_to_pair: true when the D1 documentation change answers the task you approved (or would
  answer it, if you reject for another reason); false when the fix lives elsewhere, for example in
  code shipped alongside (see the code_change_confound check).

Use the D0 page text and the landing pages to judge what the documentation said at the cutoff.
Quote evidence exactly and say where each quote comes from."""


def _verdict(decision: dict[str, Any]) -> bool:
    return decision["verdict"] == "approve"


def _agree(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first["verdict"] == second["verdict"]


def _semantic(decision: dict[str, Any]) -> list[str]:
    if (decision["verdict"] == "approve") != (decision["reason"] == APPROVE_REASON):
        return ["semantic:reason-does-not-match-verdict"]
    return []


PR_VALIDITY_V1 = DecisionSchema(
    schema_id="pr_validity_v1",
    json_schema=JSON_SCHEMA,
    positive="approve",
    negative="reject",
    agreement_rule="verdict_equality",
    hidden_fields=("verdict", "reason", "applies_to_pair", "checklist"),
    instructions=INSTRUCTIONS,
    verdict_of=_verdict,
    agree=_agree,
    semantic_check=_semantic,
)
