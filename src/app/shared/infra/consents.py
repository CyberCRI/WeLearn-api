# src/app/shared/infra/consents.py
"""
The user's privacy choices in user_related.consent. Rows are only added: a new
choice is a new row, and the latest row of a purpose is the choice in force.
"""

import uuid

from sqlalchemy import func, select
from welearn_database.data.enumeration import ConsentPurpose
from welearn_database.data.models import (
    Consent,
    DataCollectionCampaignManagement,
    ResearchCohort,
)

from src.app.shared.infra.db import session_maker


def add_consents_sync(
    user_id: uuid.UUID,
    choices: list[tuple[str, bool]],
    policy_version: str,
    source: str,
    research_cohort_id: uuid.UUID | None = None,
) -> None:
    """
    Record each (purpose, granted) choice; one transaction, one timestamp.
    `research_cohort_id` goes on the research row only.
    """
    with session_maker() as s:
        s.add_all(
            Consent(
                inferred_user_id=user_id,
                purpose=purpose,
                granted=granted,
                policy_version=policy_version,
                source=source,
                research_cohort_id=(
                    research_cohort_id if purpose == ConsentPurpose.RESEARCH else None
                ),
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


def get_latest_research_cohort_id_sync(user_id: uuid.UUID) -> uuid.UUID | None:
    """The research cohort of the user's latest research choice, if it has one."""
    with session_maker() as s:
        return s.scalar(
            select(Consent.research_cohort_id)
            .where(
                (Consent.inferred_user_id == user_id)
                & (Consent.purpose == ConsentPurpose.RESEARCH)
            )
            .order_by(Consent.created_at.desc(), Consent.id.desc())
            .limit(1)
        )


def has_research_choice_for_campaign_sync(
    user_id: uuid.UUID, campaign_id: uuid.UUID
) -> bool:
    """Whether the user has made a research choice (yes or no) for this study."""
    with session_maker() as s:
        return (
            s.scalar(
                select(Consent.id)
                .join(ResearchCohort, ResearchCohort.id == Consent.research_cohort_id)
                .where(
                    (Consent.inferred_user_id == user_id)
                    & (Consent.purpose == ConsentPurpose.RESEARCH)
                    & (ResearchCohort.campaign_id == campaign_id)
                )
                .limit(1)
            )
            is not None
        )


def get_open_study_choices_sync(user_id: uuid.UUID) -> list[bool]:
    """
    The user's latest research choice for each open study (active campaign,
    not ended) they answered through an invitation; empty when they take
    part in none.
    """
    campaign = DataCollectionCampaignManagement
    rank = (
        func.row_number()
        .over(
            partition_by=ResearchCohort.campaign_id,
            order_by=(Consent.created_at.desc(), Consent.id.desc()),
        )
        .label("rank")
    )
    ranked = (
        select(Consent.granted, rank)
        .join(ResearchCohort, ResearchCohort.id == Consent.research_cohort_id)
        .join(campaign, campaign.id == ResearchCohort.campaign_id)
        .where(
            (Consent.inferred_user_id == user_id)
            & (Consent.purpose == ConsentPurpose.RESEARCH)
            & campaign.is_active.is_(True)
            & (campaign.end_at > func.now())
        )
        .subquery()
    )
    with session_maker() as s:
        return list(s.scalars(select(ranked.c.granted).where(ranked.c.rank == 1)))
