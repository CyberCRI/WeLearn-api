# src/app/data_collection/infra/queries.py
import uuid
from collections.abc import Sequence
from datetime import datetime
from enum import Enum
from uuid import UUID

from qdrant_client.http.models import ScoredPoint
from sqlalchemy import and_, func, select
from welearn_database.data.models import (
    AnalyticForm,
    ChatMessage,
    DataCollectionCampaignManagement,
    FilterType,
    FilterUsedInQuery,
    QuestionType,
    ResearchCohort,
    ReturnedDocument,
)

from src.app.shared.domain.documents import (
    EnhancedDocumentSlice,
    EnhancedDocumentSlicePayloadModel,
)
from src.app.shared.infra.db import session_maker


class Role(Enum):
    """The role column of the chat_message rows written here."""

    USER = "user"
    SYSTEM = "system"
    ASSISTANT = "assistant"


def register_form_answers_sync(
    form_name: str,
    question: str,
    answer: str,
    answer_type: QuestionType,
    session_id: UUID,
):
    with session_maker() as session:
        form_ans = AnalyticForm(
            form_name=form_name,
            question=question,
            answer=answer,
            answer_type=answer_type,
            session_id=session_id,
        )
        session.add(form_ans)
        session.commit()


def write_user_query(
    user_id: UUID,
    query_content: str,
    conversation_id: UUID | None,
    feature: str | None = None,
    created_at: datetime | None = None,
) -> tuple[UUID, UUID]:
    """
    Write a user query to the chat in the database.
    Args:
        user_id:  The ID of the user.
        query_content: The content of the user query.
        conversation_id: Key used for aggregated messages together, if None a new is generated in the API
        created_at: When the user asked; defaults to the time of the insert,
            which for a chat is after the answer

    Returns:
        The ID of the new chat message entry.
    """
    if not conversation_id:
        conversation_id = uuid.uuid4()
    chat_msg = ChatMessage(
        inferred_user_id=user_id,
        role=Role.USER.value,
        textual_content=query_content,
        conversation_id=conversation_id,
        original_feature_name=feature,
    )
    if created_at:
        chat_msg.created_at = created_at
    with session_maker() as session:
        session.add(chat_msg)
        session.commit()
        return conversation_id, chat_msg.id


def write_chat_answer(
    user_id: UUID,
    answer: str,
    docs: list[EnhancedDocumentSlice | ScoredPoint] | None,
    conversation_id: UUID,
    feature: str | None = None,
    cited: set[int] | None = None,
) -> UUID:
    """
    Write a chat answer to the database along with the referenced documents.
    Args:
        user_id: The ID of the user.
        answer: The content of the chat answer.
        docs: The list of documents referenced in the answer.
        conversation_id: Key used for aggregated messages together
        cited: The numbers (from 1) of the docs the answer cites; see
            `write_returned_docs`.

    Returns:
        The ID of the new chat message entry and the list of returned document IDs.
    """
    chat_msg_id = uuid.uuid4()

    chat_msg = ChatMessage(
        id=chat_msg_id,
        inferred_user_id=user_id,
        role=Role.ASSISTANT.value,
        textual_content=answer,
        conversation_id=conversation_id,
        original_feature_name=feature,
    )

    with session_maker() as session:
        session.add(chat_msg)
        session.commit()

    if docs:
        write_returned_docs(chat_msg_id, docs, cited=cited)

    return chat_msg_id


def get_last_syllabus_conversation_id(user_id: UUID) -> UUID | None:
    """
    Get the conversation ID of the last syllabus creation message of the user.

    Args:
        user_id: The ID of the user.

    Returns:
        The conversation ID if found, otherwise None.
    """
    with session_maker() as session:
        last_message = (
            session.query(ChatMessage)
            .filter(
                ChatMessage.inferred_user_id == user_id,
                ChatMessage.original_feature_name == "syllabus_creation",
            )
            .order_by(ChatMessage.created_at.desc())
            .first()
        )
        return last_message.conversation_id if last_message else None


def get_last_syllabus_id_for_user(user_id: UUID) -> UUID | None:
    with session_maker() as session:
        last_message = (
            session.query(ChatMessage)
            .filter(
                ChatMessage.inferred_user_id == user_id,
                ChatMessage.original_feature_name.in_(
                    ["syllabus_creation", "syllabus_feedback", "syllabus_user_update"]
                ),
            )
            .order_by(ChatMessage.created_at.desc())
            .first()
        )
        return last_message.id if last_message else None


def update_syllabus_retrieved_status(syllabus_id: UUID) -> None:
    with session_maker() as session:
        syllabus_message = (
            session.query(ChatMessage).filter(ChatMessage.id == syllabus_id).first()
        )
        if syllabus_message:
            syllabus_message.is_retrieved_by_user = True
            session.commit()


def write_returned_docs(
    message_id: UUID,
    docs: list[EnhancedDocumentSlice | ScoredPoint],
    is_clicked: bool = False,
    cited: set[int] | None = None,
) -> None:
    """
    Register the returned documents for a chat message in the database.
    Args:
        message_id: The ID of the chat message.
        docs: The list of documents to register.
        cited: For a chat answer, the numbers of the docs it cites, counting
            from 1 in `docs` order: those are the ones the user sees. None
            leaves `is_cited` empty, as for a search or a syllabus.
    """
    returned_docs = []
    for number, doc in enumerate(docs, start=1):
        if isinstance(doc, ScoredPoint):
            doc = EnhancedDocumentSlice(
                score=0.0,
                payload=EnhancedDocumentSlicePayloadModel(**doc.payload),
            )

        returned_doc = ReturnedDocument(
            message_id=message_id,
            document_id=doc.payload.document_id,
            is_clicked=is_clicked,
            is_cited=None if cited is None else number in cited,
        )
        returned_docs.append(returned_doc)

    with session_maker() as session:
        session.add_all(returned_docs)
        session.commit()


def write_filters_search(
    message_id: UUID, sdg_filter: Sequence[int] | None, corpora: Sequence[str] | None
) -> None:
    filter_entries = []
    for sdg in sdg_filter or []:
        filter_entry = FilterUsedInQuery(
            message_id=message_id,
            filter_type=FilterType.SDG.value,
            filter_value=str(sdg),
        )
        filter_entries.append(filter_entry)
    for corpus in corpora or []:
        filter_entry = FilterUsedInQuery(
            message_id=message_id,
            filter_type=FilterType.SOURCE.value,
            filter_value=corpus,
        )
        filter_entries.append(filter_entry)

    with session_maker() as session:
        session.add_all(filter_entries)
        session.commit()


def update_returned_document_click(
    document_id: UUID,
    message_id: UUID | None = None,
    thread_id: UUID | None = None,
) -> bool:
    """
    Mark a returned document as clicked, with the time of its first click.

    The row of `message_id` comes first. When it is missing or stale (the
    document came from an earlier answer), the click goes to the latest
    answer of the conversation that returned the document: `thread_id`, or
    else the conversation of `message_id`.

    Returns:
        Whether a row was marked.
    """
    with session_maker() as session:
        returned_doc = None
        if message_id:
            returned_doc = session.scalars(
                select(ReturnedDocument).where(
                    ReturnedDocument.document_id == document_id,
                    ReturnedDocument.message_id == message_id,
                )
            ).first()

        if returned_doc is None:
            conversation_id = thread_id
            if conversation_id is None and message_id:
                conversation_id = session.scalar(
                    select(ChatMessage.conversation_id).where(
                        ChatMessage.id == message_id
                    )
                )
            if conversation_id:
                returned_doc = session.scalars(
                    select(ReturnedDocument)
                    .join(ChatMessage, ReturnedDocument.message_id == ChatMessage.id)
                    .where(
                        ChatMessage.conversation_id == conversation_id,
                        ReturnedDocument.document_id == document_id,
                    )
                    .order_by(ChatMessage.created_at.desc())
                    .limit(1)
                ).first()

        if returned_doc is None:
            return False

        returned_doc.is_clicked = True
        if returned_doc.clicked_at is None:
            returned_doc.clicked_at = func.now()
        session.commit()
        return True


def get_research_invite_sync(
    code: str,
) -> tuple[ResearchCohort, DataCollectionCampaignManagement, bool] | None:
    """
    The cohort of an invitation code, its campaign, and whether the campaign is
    open (active and not ended); None for an unknown code.
    """
    campaign = DataCollectionCampaignManagement
    with session_maker() as session:
        row = session.execute(
            select(
                ResearchCohort,
                campaign,
                and_(campaign.is_active, campaign.end_at > func.now()),
            )
            .join(campaign, campaign.id == ResearchCohort.campaign_id)
            .where(ResearchCohort.code == code)
        ).first()
    if row is None:
        return None
    cohort, cohort_campaign, is_open = row
    return cohort, cohort_campaign, bool(is_open)


def get_current_data_collection_campaign() -> DataCollectionCampaignManagement | None:
    """The active campaign that ends first, among those not ended."""
    with session_maker() as session:
        campaign = (
            session.query(DataCollectionCampaignManagement)
            .filter(
                DataCollectionCampaignManagement.is_active.is_(True),
                DataCollectionCampaignManagement.end_at > func.now(),
            )
            .order_by(DataCollectionCampaignManagement.end_at)
            .first()
        )
        return campaign
