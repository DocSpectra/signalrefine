"""S058b (PLAN row 14b): the calibrated review stage between ``export`` and approval.

Design: ``git/context/docs/design/llm_review_calibration.md`` as superseded by the fixed decisions of
``git/context/prompts/S058b-calibrated-import-and-growth.md``. Every module here serves row 14b's step
"review of mined episodes becomes calibrated and mostly automatic":

- ``envelope``: the ``review_bundle.v1`` envelope and the decision-schema interface (step 1, shared
  with S058a's ``forum_adjudication_v1``);
- ``pr_validity``: the ``pr_validity_v1`` decision schema of the PR route (step 1);
- ``bundle``: the PR bundle writer and the checks that need no model (step 2);
- ``judges``: judge A's export and import, judge B's ``review-judge`` call (step 2);
- ``routing``: the router, the seeded samplers, the bound and the blind page (step 2);
- ``stage``: the stage's outputs ``exp7-project`` reads (step 2).
"""

REVIEW_STAGE_SCHEMA = "docspectra.review_stage.v1"
