import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from src.app.search.domain.models import MAX_SEARCH_INPUTS
from src.app.shared.domain.documents import EnhancedDocumentSlice

# languages the tutor writes in; the value goes into the system prompts
TutorLang = Literal["en", "fr"]


class SummariesList(BaseModel):
    # each summary is one parallel search
    summaries: list[str] = Field(max_length=MAX_SEARCH_INPUTS)


class ExtractorOutput(BaseModel):
    summary: str
    themes: list[Dict]


class ExtractorOutputList(BaseModel):
    extracts: list[ExtractorOutput]


class TutorSearchResponse(BaseModel):
    extracts: list[ExtractorOutput]
    nb_results: int
    documents: list[EnhancedDocumentSlice]


class TutorSyllabusRequest(TutorSearchResponse):
    course_title: str | None = None
    discipline: int | None = None
    level: str | None = None
    duration: str | None = None
    description: str | None = None


class SyllabusResponseAgent(BaseModel):
    content: str
    source: str = "default"


class SyllabusResponse(BaseModel):
    syllabus: list[SyllabusResponseAgent]
    documents: list[EnhancedDocumentSlice]
    extracts: list[ExtractorOutput]
    syllabus_message_id: uuid.UUID | None = None


class SyllabusFeedback(SyllabusResponse):
    feedback: str
    lang: TutorLang = "en"


class SyllabusUserUpdate(BaseModel):
    syllabus: str


@dataclass
class Limits:
    """Target counts for a syllabus, derived from the course duration."""

    sessions: int | None
    objectives: int
    outcomes: int
    competencies: int


@dataclass
class RenderedCompetency:
    """A competency line of the syllabus; code and name are set for GreenComp only."""

    text: str
    los: str
    code: str = ""
    name: str = ""


class DraftOutcome(BaseModel):
    text: str = Field(
        description="Student-centred, measurable outcome starting with an action verb, "
        "including how it is demonstrated (the class activity or assessment)."
    )
    objective_numbers: list[int] = Field(
        description="1-based numbers of the learning objectives this outcome serves."
    )


class DraftCompetency(BaseModel):
    text: str = Field(description="Transferable competency developed by the course.")
    greencomp_code: str | None = Field(
        default=None,
        description="Code of the GreenComp competency this corresponds to, like '2.1'; "
        "null only if it has no GreenComp equivalent.",
    )
    outcome_numbers: list[int] = Field(
        description="1-based numbers of the learning outcomes that develop it."
    )


class DraftAssessment(BaseModel):
    method: str = Field(description="Assessment method and what students produce.")
    weight: str = Field(description="Share of the final grade, e.g. '40%'.")
    outcome_numbers: list[int] = Field(
        description="1-based numbers of the learning outcomes it evaluates."
    )


class DraftSession(BaseModel):
    topics: str = Field(description="Topics covered in this session.")
    outcome_numbers: list[int] = Field(
        description="1-based numbers of the learning outcomes targeted."
    )
    class_plan: str = Field(
        description="Student-centred plan for the session: the active-learning "
        "activities students do, with timing; teacher input kept short. Never a "
        "placeholder or ellipsis."
    )


class DraftSyllabus(BaseModel):
    """Structured syllabus returned by the LLM; references are added in code."""

    course_title: str
    description: str = Field(
        description="Course overview addressed to students: content, relevance to the "
        "academic program and to sustainability challenges. No comments about how the "
        "syllabus was designed."
    )
    objectives: list[str] = Field(
        description="Broad, teacher-centred learning objectives."
    )
    outcomes: list[DraftOutcome]
    competencies: list[DraftCompetency]
    assessment: list[DraftAssessment]
    schedule: list[DraftSession]


class MessageWithAnalysis(BaseModel):
    content: Dict
    source: str = "default"


class MessageWithResources(BaseModel):
    lang: str = "en"
    content: list[ExtractorOutput] | str
    course_title: str | None = None
    discipline: int | None = None
    level: str | None = None
    duration: str | None = None
    description: str | None = None
    themes: list[Dict]
    summary: list[str]
    resources: List[Dict]
    source: str = "default"


class MessageWithFeedback(BaseModel):
    content: str
    feedback: str
    source: str = "default"


@dataclass
class TaskResponse:
    task_id: str
    result: str


class CourseLevel(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    M1 = "M1"
    M2 = "M2"


class ValidationIssue(BaseModel):
    """Single validation issue with fix applied"""

    description: str
    fix_applied: Optional[str] = None  # What was done to fix it
