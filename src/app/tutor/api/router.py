import json
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool

from src.app.core.config import Settings
from src.app.data_collection.services.data_collection import get_data_collection_service
from src.app.search.domain.models import EnhancedSearchQuery
from src.app.search.infra.queries import get_collections_info_sync
from src.app.search.services.search import SearchService, get_search_service
from src.app.search.services.search_helpers import search_multi_inputs
from src.app.shared.api.ai_generated import mark_ai_generated
from src.app.shared.domain.exceptions import NoResultsError
from src.app.shared.domain.responses import ErrorResponse, MessageResponse
from src.app.shared.utils.db_errors import describe_error
from src.app.shared.utils.dependencies import get_settings
from src.app.shared.utils.logger import logger as utils_logger
from src.app.shared.utils.requests import extract_session_cookie
from src.app.shared.utils.utils import check_upload_limits, get_files_content
from src.app.tutor.domain.adaptation import AdaptationProposal, AdaptationRequest
from src.app.tutor.domain.connections import (
    ConnectionEvidenceRequest,
    ConnectionEvidenceResponse,
    ConnectionIdeasRequest,
    ConnectionIdeasResponse,
)
from src.app.tutor.domain.course import CourseReadResponse
from src.app.tutor.domain.models import (
    ExtractorOutputList,
    SummariesList,
    SyllabusFeedback,
    SyllabusResponse,
    SyllabusResponseAgent,
    SyllabusUserUpdate,
    TutorLang,
    TutorSearchResponse,
    TutorSyllabusRequest,
)
from src.app.tutor.services.adaptation import adapt_course
from src.app.tutor.services.connections import find_connection_ideas
from src.app.tutor.services.course_limits import (
    COURSE_LIMIT_RESPONSES,
    COURSE_TOO_LARGE_RESPONSE,
    course_llm_request,
    ensure_course_fits,
)
from src.app.tutor.services.course_reading import MAX_FOCUS_CHARS, read_course
from src.app.tutor.services.evidence import find_connection_evidence
from src.app.tutor.services.extractor import extract_files_summaries, truncate_documents
from src.app.tutor.services.tutor import apply_feedback, tutor_manager
from src.app.user.services.guest_quota import (
    GUEST_QUOTA_RESPONSES,
    GuestQuota,
    guest_quota,
)

logger = utils_logger(__name__)

router = APIRouter()

# upload limits of the file extraction routes; the client allows 3 files of 5 MB
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_FILE_SIZE = 10 * 1024 * 1024
DOCUMENT_SEPARATOR = "__DOCUMENT_SEPARATOR__"

UPLOAD_ERROR_RESPONSES: dict[int | str, dict] = {
    400: {
        "model": ErrorResponse,
        "description": "Too many files (code TOO_MANY_FILES) or unreadable file",
    },
    413: {
        "model": ErrorResponse,
        "description": "A file is too large (code FILE_TOO_LARGE)",
    },
}


async def _read_documents(files: list[UploadFile]) -> str:
    """Check the upload limits, extract each file's text and fit it to the prompt."""
    await check_upload_limits(files, MAX_UPLOAD_FILES, MAX_UPLOAD_FILE_SIZE)
    files_content = await get_files_content(files)
    return DOCUMENT_SEPARATOR.join(truncate_documents(files_content))


# syllabus v2: one course document, 5 MB (as the client allows)
MAX_COURSE_FILE_SIZE = 5 * 1024 * 1024

COURSE_READ_RESPONSES: dict[int | str, dict] = {
    400: {"model": ErrorResponse, "description": "Unsupported or unreadable file"},
    413: {
        "model": ErrorResponse,
        "description": "The file is too large (code FILE_TOO_LARGE)",
    },
    422: {
        "model": ErrorResponse,
        "description": (
            "No text in the file, e.g. a scanned PDF (code EMPTY_DOCUMENT_TEXT), "
            "or invalid form fields"
        ),
    },
    502: {
        "model": ErrorResponse,
        "description": "The document could not be read (code UNUSABLE_READING)",
    },
}


# syllabus v2: every route below sends the course to the model, under the same limits
course_router = APIRouter(
    prefix="/course",
    dependencies=[Depends(course_llm_request), Depends(mark_ai_generated)],
)


@course_router.post(
    "/read",
    response_model=CourseReadResponse,
    responses={
        **COURSE_READ_RESPONSES,
        **GUEST_QUOTA_RESPONSES,
        **COURSE_LIMIT_RESPONSES,
    },
    summary="Read a course document (syllabus v2)",
)
async def read_course_document(
    file: Annotated[UploadFile, File()],
    lang: Annotated[TutorLang, Form()] = "en",
    focus: Annotated[str | None, Form(max_length=MAX_FOCUS_CHARS)] = None,
    quota: GuestQuota = Depends(guest_quota("syllabus")),
) -> CourseReadResponse:
    """
    The course in the uploaded document: title, objectives, topics, sessions... and the
    extracted text, so the client checks each value word for word. `lang` is the teacher's
    language (the answer's); `focus` reads one course of a document that holds several.

    A guest's reading counts as one of their daily syllabi, refunded if it fails. A
    file rejected before the reading (size, type, no text) costs nothing.
    """
    await check_upload_limits([file], 1, MAX_COURSE_FILE_SIZE)
    # the text goes back to the teacher (checked values, the complete updated syllabus):
    # its paragraphs, line breaks and accents are kept
    [text] = await get_files_content([file], keep_layout=True)
    async with quota.spend():
        return await read_course(text, lang, focus)


UNUSABLE_LLM_OUTPUT_RESPONSE: dict[int | str, dict] = {
    502: {
        "model": ErrorResponse,
        "description": "The model gave no usable answer (code UNUSABLE_LLM_OUTPUT)",
    },
}
# the JSON routes of syllabus v2, which take the course back
COURSE_ROUTE_RESPONSES = {**COURSE_LIMIT_RESPONSES, **COURSE_TOO_LARGE_RESPONSE}


@course_router.post(
    "/connection_ideas",
    response_model=ConnectionIdeasResponse,
    responses={**COURSE_ROUTE_RESPONSES, **UNUSABLE_LLM_OUTPUT_RESPONSE},
    summary="Suggest sustainability connections for a course (syllabus v2)",
)
async def suggest_connection_ideas(
    body: ConnectionIdeasRequest,
) -> ConnectionIdeasResponse:
    """
    At most 4 sustainability connections for the course the teacher confirmed, each tied
    to the part of the course it builds on (`anchor`, as the teacher wrote it), with two
    searches for its resources. No connection at all comes with `none_reason`.
    `lang` is the teacher's language (the answer's).
    """
    ensure_course_fits(body.course)
    return await find_connection_ideas(body.course, body.lang)


@course_router.post(
    "/connection_evidence",
    response_model=ConnectionEvidenceResponse,
    responses=COURSE_ROUTE_RESPONSES,
    summary="Find and judge the WeLearn resources of a connection (syllabus v2)",
)
async def judge_connection_evidence(
    body: ConnectionEvidenceRequest,
    background_tasks: BackgroundTasks,
    sp: SearchService = Depends(get_search_service),
) -> ConnectionEvidenceResponse:
    """
    The resources behind one connection from `connection_ideas`: its two searches on
    WeLearn (every language), then a judgement of the results. A resource is kept only
    when its quoted sentence is found word for word in it; it supports the connection
    directly (`resources`) or only gives background (`background`).

    `status` is `unchecked` when the judgement gave no usable answer: ask again for this
    idea alone. `lang` is the teacher's language (the answer's).
    """
    ensure_course_fits(body.course)
    return await find_connection_evidence(
        body.course, body.idea, body.lang, sp, background_tasks
    )


@course_router.post(
    "/adaptation",
    response_model=AdaptationProposal,
    responses={
        **COURSE_ROUTE_RESPONSES,
        **UNUSABLE_LLM_OUTPUT_RESPONSE,
        **GUEST_QUOTA_RESPONSES,
    },
    summary="Propose one checked change to the course for a connection (syllabus v2)",
)
async def propose_course_adaptation(
    body: AdaptationRequest,
    quota: GuestQuota = Depends(guest_quota("adaptation")),
) -> AdaptationProposal:
    """
    One concrete, limited change to the course for the connection the teacher chose,
    from the resources `connection_evidence` kept for it (sent back as they came). Its
    claims are checked against those resources, and the change is asked again once when
    some are not established or wrong. `support` is capped by what the check found, and
    `checks` lists the problems for the teacher. `lang` is the teacher's language.

    A guest's change counts against their daily adaptations, refunded if it fails.
    """
    ensure_course_fits(body.course)
    async with quota.spend():
        return await adapt_course(body.course, body.connection, body.lang)


# included here, so the routes keep their place in the API contract
router.include_router(course_router)


@router.post(
    "/files/content",
    responses={**UPLOAD_ERROR_RESPONSES, **GUEST_QUOTA_RESPONSES},
    dependencies=[Depends(mark_ai_generated)],
)
async def extract_files_content(
    files: Annotated[list[UploadFile], File()],
    response: Response,
    lang: TutorLang = "en",
    quota: GuestQuota = Depends(guest_quota("files")),
) -> ExtractorOutputList | None:
    """
    Summaries of the uploaded files, the first step towards a syllabus. A guest
    whose syllabus of the day is used is refused (feature `syllabus`), and the
    summaries count against their own daily limit, refunded if they fail.
    """
    files_content_str = await _read_documents(files)
    await quota.require_left("syllabus")

    try:
        async with quota.spend():
            return await extract_files_summaries(files_content_str, lang)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in extractor schema: {e}")
        response.status_code = 204
        raise e


@router.post("/search_extracts", response_model=TutorSearchResponse)
async def tutor_search_extract(
    summaries: SummariesList,
    background_tasks: BackgroundTasks,
    response: Response,
    sp: SearchService = Depends(get_search_service),
    nb_results: int = Query(15, ge=1, le=100),
) -> TutorSearchResponse:
    return await _tutor_search(summaries, background_tasks, response, sp, nb_results)


@router.post("/search_datasets", response_model=TutorSearchResponse)
async def tutor_search_datasets(
    summaries: SummariesList,
    background_tasks: BackgroundTasks,
    response: Response,
    sp: SearchService = Depends(get_search_service),
    nb_results: int = Query(15, ge=1, le=100),
) -> TutorSearchResponse:
    collections = await run_in_threadpool(get_collections_info_sync)
    corpora = tuple(
        source_name
        for source_name, is_active, category_name, _ in collections
        if is_active and category_name == "datasets"
    )
    if not corpora:
        return TutorSearchResponse(extracts=[], nb_results=0, documents=[])

    return await _tutor_search(
        summaries, background_tasks, response, sp, nb_results, corpora=corpora
    )


async def _tutor_search(
    summaries: SummariesList,
    background_tasks: BackgroundTasks,
    response: Response,
    sp: SearchService,
    nb_results: int,
    corpora: tuple[str, ...] | None = None,
) -> TutorSearchResponse:
    try:
        qp = EnhancedSearchQuery(
            query=summaries.summaries,
            nb_results=nb_results,
            sdg_filter=None,
            corpora=corpora,
        )

        search_results = await search_multi_inputs(
            qp=qp,
            background_tasks=background_tasks,
            callback_function=sp.search_handler,
        )

        if search_results:
            search_results = [
                point.model_copy(update={"vector": None}) for point in search_results
            ]

    except NoResultsError as e:
        response.status_code = 404
        logger.error(f"No results found: {e}")
        return TutorSearchResponse(
            extracts=[],
            nb_results=0,
            documents=[],
        )

    if not search_results:
        return TutorSearchResponse(
            extracts=[],
            nb_results=0,
            documents=[],
        )

    resp = TutorSearchResponse(
        extracts=[],
        nb_results=len(search_results),
        documents=search_results,
    )

    return resp


@router.post(
    "/syllabus",
    responses=GUEST_QUOTA_RESPONSES,
    dependencies=[Depends(mark_ai_generated)],
)
async def create_syllabus(
    request: Request,
    body: TutorSyllabusRequest,
    lang: TutorLang = "en",
    data_collection=Depends(get_data_collection_service),
    settings: Settings = Depends(get_settings),
    quota: GuestQuota = Depends(guest_quota("syllabus")),
) -> SyllabusResponse:
    session_id = extract_session_cookie(request)
    trace_context = {
        "endpoint": request.url.path,
        "feature": "syllabus_creation",
        "session_id": str(session_id) if session_id else None,
        "query_extracts_count": len(body.extracts),
        "documents_count": len(body.documents),
    }
    await quota.consume()
    try:
        results = await tutor_manager(body, lang, settings, trace_context=trace_context)
    except Exception as e:
        await quota.refund()
        logger.error(f"Syllabus generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "message": "Syllabus generation failed, please retry",
                "code": "SYLLABUS_GENERATION_FAILED",
            },
        )

    # the final syllabus is the last item: the only one in single-pass mode,
    # the PedagogicalEngineerAgent's in the legacy 3-agent chain
    final_syllabus = results[-1]

    message_id = await data_collection.register_syllabus_data(
        session_id=session_id,
        user_data=json.dumps(
            {
                "course_title": body.course_title,
                "level": body.level,
                "duration": body.duration,
                "description": body.description,
            }
        ),
        documents=body.documents,
        agent_answer=final_syllabus.content,
        feature="syllabus_creation",
    )

    return SyllabusResponse(
        syllabus=results,
        documents=body.documents,
        extracts=body.extracts,
        syllabus_message_id=message_id,
    )


@router.post(
    "/syllabus/feedback",
    dependencies=[Depends(mark_ai_generated)],
    response_model=SyllabusResponse,
    responses=GUEST_QUOTA_RESPONSES,
)
async def handle_syllabus_feedback(
    request: Request,
    body: SyllabusFeedback,
    data_collection=Depends(get_data_collection_service),
    settings: Settings = Depends(get_settings),
    quota: GuestQuota = Depends(guest_quota("feedback")),
):
    """
    The syllabus regenerated with the user's change. A guest gets a few a day,
    and a change that fails is refunded.
    """
    session_id = extract_session_cookie(request)

    try:
        async with quota.spend():
            syllabus = await apply_feedback(
                body,
                settings,
                trace_context={
                    "endpoint": request.url.path,
                    "feature": "syllabus_feedback",
                    "session_id": str(session_id) if session_id else None,
                },
            )

        await data_collection.register_syllabus_data(
            session_id=session_id,
            user_data=body.feedback,
            documents=body.documents,
            agent_answer=syllabus,
            feature="syllabus_feedback",
        )

        return SyllabusResponse(
            syllabus=[SyllabusResponseAgent(content=syllabus)],
            documents=body.documents,
            extracts=body.extracts,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error in chat schema: %s", describe_error(e))
        raise e


@router.post("/syllabus/user_update", response_model=MessageResponse)
async def register_syllabus_user_update(
    request: Request,
    body: SyllabusUserUpdate,
    data_collection=Depends(get_data_collection_service),
):
    session_id = extract_session_cookie(request)

    await data_collection.register_syllabus_update(
        session_id=session_id,
        syllabus_content=body.syllabus,
    )

    return {"message": "user update registered"}
