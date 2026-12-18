from uuid import UUID

from pydantic import BaseModel, Field, model_validator
from welearn_database.data.models import QuestionType


class RowCorpusQtyDocInfo(BaseModel):
    corpus: str
    url: str
    qty_total: int
    qty_in_qdrant: int


class DocumentClickUpdateResponse(BaseModel):
    message_id: UUID | None = Field(
        default=None, description="The answer or search that returned the document."
    )
    doc_id: UUID
    thread_id: UUID | None = Field(
        default=None,
        description=(
            "The chat thread of the click. Used when message_id is missing or is"
            " not the message that returned the document: the click then goes to"
            " the latest answer of the thread that returned it."
        ),
    )

    @model_validator(mode="after")
    def needs_a_message_or_a_thread(self) -> "DocumentClickUpdateResponse":
        if self.message_id is None and self.thread_id is None:
            raise ValueError("message_id or thread_id is required")
        return self


class RegisterFormAnswerBody(BaseModel):
    form_name: str
    question: str
    answer: str
    answer_type: QuestionType
