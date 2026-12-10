import uuid
from datetime import datetime
from enum import Enum
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from src.app.search.domain.models import MAX_USER_QUERY_CHARS, SDGFilter
from src.app.shared.domain.documents import EnhancedDocumentSlice


class Role(Enum):
    USER = "user"
    SYSTEM = "system"
    ASSISTANT = "assistant"


class AgentContext(SDGFilter):
    query: str | None = Field(
        default=None,
        max_length=MAX_USER_QUERY_CHARS,
        description="User message for the agent to answer.",
        examples=["How can communities improve clean water access?"],
    )
    thread_id: uuid.UUID | None = Field(
        default=None,
        description="Optional conversation thread id. If omitted, a new thread id is generated.",
        examples=["6fca8d02-0bc2-48a5-9c95-4942ca57e651"],
    )
    corpora: tuple[str, ...] | None = Field(
        default=None,
        description="Optional list of corpus names used by retrieval tools during agent execution.",
        examples=[["conversation"]],
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "How can communities improve clean water access?",
                    "corpora": ["conversation"],
                    "sdg_filter": [6],
                },
                {
                    "query": "Give me practical school-level actions for SDG 4 and SDG 6.",
                    "thread_id": "6fca8d02-0bc2-48a5-9c95-4942ca57e651",
                    "corpora": ["conversation", "wikipedia"],
                    "sdg_filter": [4, 6],
                },
            ]
        }
    )


class TraceContext(TypedDict):
    endpoint: str
    feature: str
    environment: str
    session_id: str | None
    thread_id: str
    query_length: int
    sdg_filter: list[int] | None
    corpora: list[str] | None


class AgentResponse(BaseModel):
    content: str | None = None
    status: str | None = None
    step: str | None = None
    docs: list[EnhancedDocumentSlice] | None = None
    thread_id: uuid.UUID | None = None
    message_id: uuid.UUID | None = Field(
        default=None,
        description="Id of the stored answer, null when data collection did not record it.",
    )
    citations_removed: int = Field(
        default=0,
        description="Citations taken out of the answer because they pointed to no document the model was given.",
    )


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    citations_removed: int = Field(
        default=0,
        description="Citations taken out of this answer because they pointed to no document the model was given.",
    )


class LatestChatThreadResponse(BaseModel):
    thread_id: uuid.UUID | None = Field(
        default=None,
        description="Thread of the caller's most recent message, null when the caller has no session or no thread.",
        examples=["6fca8d02-0bc2-48a5-9c95-4942ca57e651"],
    )


class ChatThreadDeletedResponse(BaseModel):
    thread_id: uuid.UUID = Field(
        description="Id of the deleted thread.",
        examples=["6fca8d02-0bc2-48a5-9c95-4942ca57e651"],
    )


class ChatThreadsDeletedResponse(BaseModel):
    deleted: int = Field(
        description="Number of chats taken off the caller's list.", examples=[3]
    )


class ChatThreadRead(BaseModel):
    thread_id: uuid.UUID = Field(
        description="Id of the thread, to reopen it with /chat/history or delete it.",
        examples=["6fca8d02-0bc2-48a5-9c95-4942ca57e651"],
    )
    title: str | None = Field(
        default=None,
        description="The first question of the chat, on one line and cut to 80 characters.",
        examples=["How can communities improve clean water access?"],
    )
    created_at: datetime = Field(description="When the chat started.")
    updated_at: datetime = Field(description="When its last message was sent.")


class ChatThreadsResponse(BaseModel):
    threads: list[ChatThreadRead] = Field(
        description="The caller's chats, most recently used first."
    )


class ChatThreadDocsResponse(BaseModel):
    thread_id: uuid.UUID = Field(
        description="Id of the thread the documents come from.",
        examples=["6fca8d02-0bc2-48a5-9c95-4942ca57e651"],
    )
    docs: list[EnhancedDocumentSlice] = Field(
        description="Documents of the chat's last search, empty when it had none."
    )
