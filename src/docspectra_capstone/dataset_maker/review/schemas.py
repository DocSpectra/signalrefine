"""S058b step 1: the registry of decision schemas the review stage admits (by ``schema_id``).

S058a adds ``forum_adjudication_v1`` here (a static import of its module under
``dataset_maker/forum/``); an unknown id is refused.
"""

from __future__ import annotations

from docspectra_capstone.dataset_maker.review.envelope import DecisionSchema, ReviewError
from docspectra_capstone.dataset_maker.review.pr_validity import PR_VALIDITY_V1

SCHEMAS: dict[str, DecisionSchema] = {schema.schema_id: schema for schema in (PR_VALIDITY_V1,)}


def schema_for(schema_id: str) -> DecisionSchema:
    if schema_id not in SCHEMAS:
        raise ReviewError(f"decision-schema-unknown:{schema_id}")
    return SCHEMAS[schema_id]
