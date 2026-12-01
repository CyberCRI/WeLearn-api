# src/app/user/services/consents.py

import uuid

from fastapi import Request
from fastapi.concurrency import run_in_threadpool

from src.app.data_collection.services.data_collection import get_data_collection_service
from src.app.user.domain.models import (
    ConsentPurposes,
    ConsentsRequest,
    ConsentsResponse,
    ConsentState,
)
from src.app.user.infra.consents import add_consents_sync, get_latest_consents_sync


async def save_consents(user_id: uuid.UUID, data: ConsentsRequest) -> None:
    await run_in_threadpool(
        add_consents_sync,
        user_id,
        [(choice.purpose.value, choice.granted) for choice in data.choices],
        data.policy_version,
        data.source.value,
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
        research_collection_active=data_collection.should_collect,
    )
