import re
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, Literal

from fastapi import HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from qdrant_client.models import ScoredPoint
from welearn_database.data.enumeration import ConsentPurpose
from welearn_database.data.models import QuestionType

from src.app.data_collection.infra.queries import (
    get_current_data_collection_campaign,
    get_last_syllabus_conversation_id,
    get_last_syllabus_id_for_user,
    register_form_answers_sync,
    update_returned_document_click,
    update_syllabus_retrieved_status,
    write_chat_answer,
    write_filters_search,
    write_returned_docs,
    write_user_query,
)
from src.app.shared.domain.documents import EnhancedDocumentSlice
from src.app.shared.domain.exceptions import SessionNotFoundError
from src.app.shared.infra.consents import (
    get_open_study_choices_sync,
    has_granted_consent_sync,
)
from src.app.shared.infra.sessions import get_user_from_session_id
from src.app.shared.utils.dependencies import get_settings
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)

_cache: dict[str, Any] = {"is_campaign_active": None, "expires": None}

# get from setting the starts with string
settings = get_settings()


class DataCollection:
    """
    Records research data while a campaign is active, for two kinds of users:
    - every user of a workshop origin (`DATA_COLLECTION_ORIGIN_PREFIX`), with
      their research yes while CONSENT_CHECKS_ENABLED is on;
    - on any origin, the participants of a study: users who joined it through
      its invitation link and whose latest research choice for it is a yes,
      whatever CONSENT_CHECKS_ENABLED says.
    """

    def __init__(self, origin: str):
        self.is_campaign_active = self.get_campaign_state()
        origin_settings = settings.DATA_COLLECTION_ORIGIN_PREFIX.strip()

        self.collects_by_origin = (
            origin.startswith(origin_settings) and self.is_campaign_active
        )
        logger.info(
            "data_collection: origin=%s, origin_settings=%s, is_campaign=%s, collects_by_origin=%s",
            origin,
            origin_settings,
            self.is_campaign_active,
            self.collects_by_origin,
        )

    def get_campaign_state(self) -> bool:
        """Return True if a data-collection campaign is active, False otherwise.

        The state is cached as a bool for 6 hours. A missing or inactive campaign is
        cached as False.
        """

        now = datetime.now()
        if _cache["expires"] and now < _cache["expires"]:
            return _cache["is_campaign_active"]

        campaign = get_current_data_collection_campaign()

        _cache["is_campaign_active"] = bool(campaign and campaign.is_active)
        _cache["expires"] = now + timedelta(hours=6)

        return _cache["is_campaign_active"]

    async def _session_user(self, session_id: uuid.UUID | None) -> uuid.UUID:
        """The user of the session; 401 without a session or a user."""
        if not session_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "message": "Session ID not found",
                    "code": "SESSION_ID_NOT_FOUND",
                },
            )

        user_id = await run_in_threadpool(get_user_from_session_id, session_id)

        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "message": "User not found",
                    "code": "USER_NOT_FOUND",
                },
            )
        return user_id

    async def _open_study_choices(self, user_id: uuid.UUID) -> list[bool]:
        """The user's latest research choice for each open study they joined."""
        if not self.is_campaign_active:
            # no campaign at all (cached): skip the query
            return []
        return await run_in_threadpool(get_open_study_choices_sync, user_id)

    async def research_collection_active(self, user_id: uuid.UUID) -> bool:
        """
        Whether research data can be collected for the user now: a workshop
        origin, or a study they joined (whatever their choice), so they can
        change their research choice.
        """
        if self.collects_by_origin:
            return True
        return bool(await self._open_study_choices(user_id))

    async def _participant(self, session_id: uuid.UUID | None) -> uuid.UUID | None:
        """
        The user of the session when they take part in an open study with a
        yes; None otherwise, never a 401: most requests come from other users.
        """
        if not self.is_campaign_active or not session_id:
            return None
        try:
            user_id = await run_in_threadpool(get_user_from_session_id, session_id)
        except SessionNotFoundError:
            return None
        if user_id is None or not any(await self._open_study_choices(user_id)):
            return None
        return user_id

    async def _collected_user(self, session_id: uuid.UUID | None) -> uuid.UUID | None:
        """
        The user to record data for, or None to record nothing. A workshop
        origin needs a session (401 without one).
        """
        if self.collects_by_origin:
            user_id = await self._session_user(session_id)
            if not await self._research_consent_given(user_id):
                return None
            return user_id
        return await self._participant(session_id)

    async def _research_consent_given(self, user_id: uuid.UUID) -> bool:
        """
        Whether the user's latest research choice is a yes. Always true while
        CONSENT_CHECKS_ENABLED is off.
        """
        if not settings.CONSENT_CHECKS_ENABLED:
            return True
        granted = await run_in_threadpool(
            has_granted_consent_sync, user_id, ConsentPurpose.RESEARCH
        )
        if not granted:
            logger.info("data_collection: no research consent, nothing recorded.")
        return granted

    async def register_search_data(
        self,
        session_id: uuid.UUID | None,
        query: str,
        search_results: list[EnhancedDocumentSlice | ScoredPoint],
        sdg_filter: list[int] | None = None,
        corpora: list[str] | None = None,
        feature: str | None = "search",
    ) -> uuid.UUID | None:
        user_id = await self._collected_user(session_id)
        if user_id is None:
            logger.info("data_collection: nothing recorded for this request.")
            return None

        logger.info("data_collection is enabled. Registering search data.")

        conversation_id, chat_msg_id = await run_in_threadpool(
            write_user_query, user_id, query, None, feature
        )

        await run_in_threadpool(write_returned_docs, chat_msg_id, search_results)

        if sdg_filter or corpora:
            await run_in_threadpool(
                write_filters_search, chat_msg_id, sdg_filter, corpora
            )

        return chat_msg_id

    async def register_syllabus_data(
        self,
        session_id: uuid.UUID | None,
        user_data: str,
        documents: list[EnhancedDocumentSlice],
        agent_answer: str,
        feature: Literal["syllabus_creation", "syllabus_feedback"],
    ) -> uuid.UUID | None:
        """
        `user_data` is what the user sent, as the text stored in the chat_message
        row; `documents` are the sources the syllabus was built from.
        """
        user_id = await self._collected_user(session_id)
        if user_id is None:
            logger.info("data_collection: nothing recorded for this request.")
            return None

        logger.info("data_collection is enabled. Registering syllabus search data.")

        conversation_id = None

        if feature == "syllabus_feedback":
            # get conversation id from the last syllabus creation message of the user
            conversation_id = await run_in_threadpool(
                get_last_syllabus_conversation_id, user_id
            )

        conversation_id, chat_msg_id = await run_in_threadpool(
            write_user_query, user_id, user_data, conversation_id, feature
        )

        chat_msg_id = await run_in_threadpool(
            write_chat_answer,
            user_id,
            agent_answer,
            None,
            conversation_id,
            feature,
        )

        if documents:
            await run_in_threadpool(
                write_returned_docs,
                chat_msg_id,
                list(documents),
                True,
            )

        return chat_msg_id

    async def register_syllabus_update(
        self, session_id: uuid.UUID | None, syllabus_content: str
    ) -> None:
        user_id = await self._collected_user(session_id)
        if user_id is None:
            logger.info("data_collection: nothing recorded for this request.")
            return None

        logger.info("data_collection is enabled. Registering syllabus update data.")

        conversation_id = await run_in_threadpool(
            get_last_syllabus_conversation_id, user_id
        )

        if not conversation_id:
            logger.warning(
                f"No conversation found for user {user_id} when registering syllabus update"
            )
            return None

        await run_in_threadpool(
            write_user_query,
            user_id,
            syllabus_content,
            conversation_id,
            "syllabus_user_update",
        )

    async def register_chat_data(
        self,
        session_id: uuid.UUID | None,
        user_query: str,
        conversation_id: uuid.UUID | None,
        answer_content: str,
        sources: list[EnhancedDocumentSlice],
        feature: str | None = "chat",
        asked_at: datetime | None = None,
        sdg_filter: Sequence[int] | None = None,
        corpora: Sequence[str] | None = None,
        cited_doc_numbers: set[int] | None = None,
    ) -> tuple[uuid.UUID | None, uuid.UUID | None]:
        """
        `asked_at` is when the request arrived: this runs once the answer is
        ready, so without it the question would get the answer's time.
        `cited_doc_numbers` are the `sources` the answer cites, counting from
        1: the ones the user sees among all the search returned.
        """
        user_id = await self._collected_user(session_id)
        if user_id is None:
            logger.info("data_collection: nothing recorded for this request.")
            return None, None

        logger.info("data_collection is enabled. Registering chat data.")

        conversation_id, chat_msg_id = await run_in_threadpool(
            write_user_query, user_id, user_query, conversation_id, feature, asked_at
        )

        if sdg_filter or corpora:
            await run_in_threadpool(
                write_filters_search, chat_msg_id, sdg_filter, corpora
            )

        message_id = await run_in_threadpool(
            write_chat_answer,
            user_id,
            answer_content,
            sources,  # type: ignore
            conversation_id,
            feature,
            cited_doc_numbers,
        )

        return conversation_id, message_id

    async def register_document_click(
        self,
        doc_id: uuid.UUID,
        message_id: uuid.UUID | None,
        session_id: uuid.UUID | None = None,
        thread_id: uuid.UUID | None = None,
    ) -> None:
        if self.collects_by_origin:
            if settings.CONSENT_CHECKS_ENABLED:
                # no 401 here, as before: a click without a session is just not
                # recorded
                user_id = await run_in_threadpool(get_user_from_session_id, session_id)
                if not user_id or not await self._research_consent_given(user_id):
                    return
        elif await self._participant(session_id) is None:
            return

        logger.info("data_collection is enabled. Registering document click.")

        marked = await run_in_threadpool(
            update_returned_document_click, doc_id, message_id, thread_id
        )
        if not marked:
            logger.info("data_collection: no returned document matches the click.")

    async def register_syllabus_download(self, session_id: uuid.UUID | None) -> None:
        user_id = await self._collected_user(session_id)
        if user_id is None:
            logger.info("data_collection: nothing recorded for this request.")
            return

        logger.info("data_collection is enabled. Registering syllabus download.")

        # get last syllabus from the user and update it with the is retrieved event
        syllabus_id = await run_in_threadpool(get_last_syllabus_id_for_user, user_id)

        if not syllabus_id:
            logger.warning(
                f"No syllabus found for user {user_id} when registering download event"
            )
            return

        await run_in_threadpool(update_syllabus_retrieved_status, syllabus_id)

    async def register_form_answer(
        self,
        form_name: str,
        question: str,
        answer: str,
        answer_type: QuestionType,
        session_id: uuid.UUID,
    ):

        logger.info("collecting data from form  {form_name}")

        await run_in_threadpool(
            register_form_answers_sync,
            form_name,
            question,
            answer,
            answer_type,
            session_id,
        )


def get_data_collection_service(request: Request) -> DataCollection:
    origin = request.headers.get("origin", "")
    stripped_origin = re.sub(r"https?://www\.|https?://", "", origin).strip("/")

    return DataCollection(origin=stripped_origin)
