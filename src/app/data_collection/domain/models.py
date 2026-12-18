import uuid
from dataclasses import dataclass
from enum import StrEnum


class ResearchInviteRefusal(StrEnum):
    """Why an invitation link cannot enrol the caller in its study."""

    # no cohort has this code
    INVITE_NOT_FOUND = "INVITE_NOT_FOUND"
    # the study's campaign is inactive or has ended
    STUDY_OVER = "STUDY_OVER"
    # a guest: only accounts take part in a study
    ACCOUNT_REQUIRED = "ACCOUNT_REQUIRED"
    # the login did not go through one of the study's identity providers
    WRONG_IDENTITY_PROVIDER = "WRONG_IDENTITY_PROVIDER"


@dataclass(frozen=True)
class ResearchInviteCheck:
    """
    The result of checking an invitation code for the caller. The cohort and
    the study are known once the code exists and its campaign is open.
    """

    refusal: ResearchInviteRefusal | None
    cohort_id: uuid.UUID | None = None
    campaign_id: uuid.UUID | None = None
    label: str | None = None
    identity_providers: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return self.refusal is None
