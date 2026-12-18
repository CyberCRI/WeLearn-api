# src/app/user/services/consents.py

import uuid

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from welearn_database.data.enumeration import ConsentPurpose

from src.app.data_collection.domain.models import ResearchInviteRefusal
from src.app.data_collection.services.data_collection import get_data_collection_service
from src.app.data_collection.services.research_invites import check_research_invite
from src.app.shared.domain.exceptions import ConsentRequiredError, ResearchInviteError
from src.app.shared.infra.consents import (
    add_consents_sync,
    get_latest_consents_sync,
    get_latest_research_cohort_id_sync,
    has_granted_consent_sync,
    has_research_choice_for_campaign_sync,
)
from src.app.shared.utils.dependencies import get_settings
from src.app.user.domain.models import (
    ConsentPurposes,
    ConsentsRequest,
    ConsentsResponse,
    ConsentState,
    ResearchInviteResponse,
)
from src.app.user.infra.keycloak import KeycloakUser
from src.app.user.services.account import account_required

settings = get_settings()


async def require_consent(user_id: uuid.UUID, purpose: ConsentPurpose) -> None:
    """
    403 CONSENT_REQUIRED unless the user's latest choice for `purpose` is a yes.
    Does nothing while CONSENT_CHECKS_ENABLED is off.
    """
    if not settings.CONSENT_CHECKS_ENABLED:
        return
    if not await run_in_threadpool(has_granted_consent_sync, user_id, purpose):
        raise ConsentRequiredError()


async def get_research_invite(
    code: str, account: KeycloakUser | None, user_id: uuid.UUID | None
) -> ResearchInviteResponse:
    """
    Whether the caller can join the study of `code`, and whether they have
    already answered it. `user_id` is the account's user, None for a guest.
    """
    check = await check_research_invite(
        code,
        is_account=account is not None,
        identity_provider=account.identity_provider if account else None,
    )
    answered = False
    if check.eligible and user_id is not None:
        answered = await run_in_threadpool(
            has_research_choice_for_campaign_sync, user_id, check.campaign_id
        )
    return ResearchInviteResponse(
        eligible=check.eligible,
        reason=check.refusal,
        label=check.label,
        identity_providers=list(check.identity_providers),
        answered=answered,
    )


async def research_cohort_of_choice(
    user_id: uuid.UUID, data: ConsentsRequest, account: KeycloakUser | None
) -> uuid.UUID | None:
    """
    The study cohort the research choice answers. With an invitation code, the
    code's cohort, once the caller may join it (else 401 ACCOUNT_REQUIRED or
    403 with the refusal as code). Without one, the cohort of the user's latest
    research choice, so a withdrawal from the preferences stays with its study.
    """
    if data.research_choice is None:
        return None
    if data.invite_code is None:
        return await run_in_threadpool(get_latest_research_cohort_id_sync, user_id)

    check = await check_research_invite(
        data.invite_code,
        is_account=account is not None,
        identity_provider=account.identity_provider if account else None,
    )
    if check.refusal == ResearchInviteRefusal.ACCOUNT_REQUIRED:
        raise account_required()
    if check.refusal is not None:
        raise ResearchInviteError(msg_code=check.refusal.value)
    return check.cohort_id


async def save_consents(
    user_id: uuid.UUID, data: ConsentsRequest, account: KeycloakUser | None = None
) -> None:
    """
    Record the choices. `account` is the caller's verified Keycloak account,
    needed to check an invitation code.
    """
    research_cohort_id = await research_cohort_of_choice(user_id, data, account)
    await run_in_threadpool(
        add_consents_sync,
        user_id,
        [(choice.purpose.value, choice.granted) for choice in data.choices],
        data.policy_version,
        data.source.value,
        research_cohort_id,
    )


async def get_consents(request: Request, user_id: uuid.UUID) -> ConsentsResponse:
    """The choice in force of each purpose, and whether research data is collected."""
    latest = await run_in_threadpool(get_latest_consents_sync, user_id)
    purposes = ConsentPurposes(
        **{
            consent.purpose: ConsentState(
                granted=consent.granted,
                policy_version=consent.policy_version,
                source=consent.source,
                created_at=consent.created_at,
            )
            for consent in latest
        }
    )
    # the campaign lookup is a sync query (cached)
    data_collection = await run_in_threadpool(get_data_collection_service, request)
    return ConsentsResponse(
        purposes=purposes,
        research_collection_active=await data_collection.research_collection_active(
            user_id
        ),
    )
