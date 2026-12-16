# src/app/shared/infra/consents.py
"""
The user's privacy choices in user_related.consent. Rows are only added: a new
choice is a new row, and the latest row of a purpose is the choice in force.
"""

import uuid

from sqlalchemy import func, select
from welearn_database.data.models import Consent

from src.app.shared.infra.db import session_maker


def add_consents_sync(
    user_id: uuid.UUID,
    choices: list[tuple[str, bool]],
    policy_version: str,
    source: str,
) -> None:
    """Record each (purpose, granted) choice; one transaction, one timestamp."""
    with session_maker() as s:
        s.add_all(
            Consent(
                inferred_user_id=user_id,
                purpose=purpose,
                granted=granted,
                policy_version=policy_version,
                source=source,
            )
            for purpose, granted in choices
        )
        s.commit()


def get_latest_consents_sync(user_id: uuid.UUID) -> list[Consent]:
    """The latest choice of each purpose the user has chosen for."""
    rank = (
        func.row_number()
        .over(
            partition_by=Consent.purpose,
            order_by=(Consent.created_at.desc(), Consent.id.desc()),
        )
        .label("rank")
    )
    ranked = (
        select(Consent.id, rank).where(Consent.inferred_user_id == user_id).subquery()
    )
    with session_maker() as s:
        return list(
            s.scalars(
                select(Consent)
                .join(ranked, ranked.c.id == Consent.id)
                .where(ranked.c.rank == 1)
            )
        )


def has_granted_consent_sync(user_id: uuid.UUID, purpose: str) -> bool:
    """Whether the user's latest choice for `purpose` is a yes (no choice: no)."""
    with session_maker() as s:
        granted = s.scalar(
            select(Consent.granted)
            .where((Consent.inferred_user_id == user_id) & (Consent.purpose == purpose))
            .order_by(Consent.created_at.desc(), Consent.id.desc())
            .limit(1)
        )
    return bool(granted)
