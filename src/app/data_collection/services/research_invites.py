"""
Invitation links of research studies. A researcher hands a group of
participants a link with its cohort's code; only an account that logged in
through one of the study's identity providers, while the study's campaign is
open, can then answer the research consent for that study.
"""

from fastapi.concurrency import run_in_threadpool

from src.app.data_collection.domain.models import (
    ResearchInviteCheck,
    ResearchInviteRefusal,
)
from src.app.data_collection.infra.queries import get_research_invite_sync


def identity_provider_allowed(
    identity_provider: str | None, study_providers: tuple[str, ...]
) -> bool:
    """
    No listed provider: any login. Otherwise the login's IdP alias must be one
    of them, whatever its case (Keycloak aliases differ between realms).
    """
    if not study_providers:
        return True
    if identity_provider is None:
        return False
    return identity_provider.lower() in {p.lower() for p in study_providers}


async def check_research_invite(
    code: str, *, is_account: bool, identity_provider: str | None
) -> ResearchInviteCheck:
    """
    Whether the caller can join the study of `code`. `identity_provider` is the
    alias of the login's IdP, None for an email and password login.
    """
    found = await run_in_threadpool(get_research_invite_sync, code)
    if found is None:
        return ResearchInviteCheck(ResearchInviteRefusal.INVITE_NOT_FOUND)
    cohort, campaign, is_open = found
    if not is_open:
        return ResearchInviteCheck(ResearchInviteRefusal.STUDY_OVER)

    study_providers = tuple(campaign.identity_providers or ())
    refusal = None
    if not is_account:
        refusal = ResearchInviteRefusal.ACCOUNT_REQUIRED
    elif not identity_provider_allowed(identity_provider, study_providers):
        refusal = ResearchInviteRefusal.WRONG_IDENTITY_PROVIDER
    return ResearchInviteCheck(
        refusal=refusal,
        cohort_id=cohort.id,
        campaign_id=campaign.id,
        label=cohort.label,
        identity_providers=study_providers,
    )
