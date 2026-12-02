# src/app/search/api/router.py
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Body, Depends, Query, Request, Response
from fastapi.concurrency import run_in_threadpool

from src.app.data_collection.services.data_collection import get_data_collection_service
from src.app.search.domain.models import (
    CorpusRead,
    DocumentSearchQuery,
    EnhancedSearchQuery,
    SDGClassification,
    SDGClassifyQuery,
    SDGFilter,
    SearchMethods,
    SearchOutput,
    SearchQuery,
)
from src.app.search.infra.queries import (
    get_collections_info_sync,
    get_documents_payload_by_ids_sync,
    get_nb_docs_sync,
)
from src.app.search.services.sdg_classifier import classify_sdgs
from src.app.search.services.search import (
    SearchService,
    get_search_service,
    resolve_corpora,
)
from src.app.search.services.search_helpers import search_multi_inputs
from src.app.shared.domain.documents import MAX_DOCUMENTS_IDS, EnhancedDocumentSlice
from src.app.shared.domain.exceptions import EmptyQueryError, bad_request
from src.app.shared.utils.logger import logger as logger_utils
from src.app.shared.utils.requests import extract_session_cookie

router = APIRouter()
logger = logger_utils(__name__)


async def get_params(
    body: SearchQuery = Body(
        ...,
        description="Core search payload containing query text and optional corpus/language/SDG filters.",
    ),
    nb_results: int = Query(
        30,
        ge=1,
        le=100,
        description="Maximum number of search results to return.",
    ),
    subject: str | None = Query(
        None,
        description="Optional subject hint to influence semantic ranking.",
    ),
    influence_factor: float = Query(
        2,
        ge=0,
        le=10,
        description="Weight applied to subject influence during flavored embedding.",
    ),
    relevance_factor: float = Query(
        1,
        ge=0,
        le=1,
        description="Weight applied to base relevance scoring, from 0 (diversity only) to 1 (relevance only).",
    ),
    concatenate: bool = Query(
        True,
        description="If true, combines query fragments before embedding.",
    ),
) -> EnhancedSearchQuery:
    resp = EnhancedSearchQuery(
        query=body.query or "",
        nb_results=nb_results,
        lang=body.lang,
        subject=subject,
        influence_factor=influence_factor,
        relevance_factor=relevance_factor,
        concatenate=concatenate,
        sdg_filter=body.sdg_filter,
    )

    if not resp.query:
        e = EmptyQueryError()
        bad_request(message=e.message, msg_code=e.msg_code)

    resp.corpora = await resolve_corpora(body.corpora)

    return resp


async def get_document_search_params(
    body: DocumentSearchQuery = Body(
        ...,
        description="Core search payload containing query text and optional corpus/language/SDG filters.",
    ),
    nb_results: int = Query(30, ge=1, le=100),
    subject: str | None = Query(None),
    influence_factor: float = Query(2, ge=0, le=10),
    relevance_factor: float = Query(1, ge=0, le=1),
    concatenate: bool = Query(True),
) -> EnhancedSearchQuery:
    return await get_params(
        body=body,
        nb_results=nb_results,
        subject=subject,
        influence_factor=influence_factor,
        relevance_factor=relevance_factor,
        concatenate=concatenate,
    )


@router.get(
    "/collections", operation_id="get_corpus_list", response_model=list[CorpusRead]
)
async def get_corpus():
    collections = await run_in_threadpool(get_collections_info_sync)

    return [
        {
            "name": source_name,
            "category": (
                category_name.replace(" ", "_").lower() if category_name else None
            ),
            "is_active": is_active,
            "is_hidden": is_hidden,
        }
        for source_name, is_active, category_name, is_hidden in collections
        if is_active
    ]


@router.get("/nb_docs")
async def get_nb_docs() -> dict[str, int]:
    result = await run_in_threadpool(get_nb_docs_sync)

    if not result:
        return {"nb_docs": 0}
    return {"nb_docs": result.document_in_qdrant}


@router.post(
    "/collections/{collection}",
    summary="search documents in a specific collection",
    description="Search documents in a specific collection",
    response_model=list[EnhancedDocumentSlice] | str | None,
)
async def search_doc_by_collection(
    background_tasks: BackgroundTasks,
    response: Response,
    query: str,
    collection: str = "conversation",
    nb_results: int = Query(10, ge=1, le=100),
    sdg_filter: SDGFilter | None = None,
    sp: SearchService = Depends(get_search_service),
):
    if not query:
        e = EmptyQueryError()
        bad_request(message=e.message, msg_code=e.msg_code)

    qp = EnhancedSearchQuery(
        query=query,
        nb_results=nb_results,
        corpora=(collection,),
        sdg_filter=sdg_filter.sdg_filter if sdg_filter else None,
    )

    res = await sp.search_handler(
        qp=qp, method=SearchMethods.BY_DOCUMENT, background_tasks=background_tasks
    )

    if not res:
        response.status_code = 206
        return []

    return res


@router.post(
    "/by_slices",
    summary="search all slices",
    description="Search slices in all collections or in collections specified",
    response_model=list[EnhancedDocumentSlice] | None | str,
)
async def search_all_slices_by_lang(
    background_tasks: BackgroundTasks,
    response: Response,
    qp: EnhancedSearchQuery = Depends(get_params),
    sp: SearchService = Depends(get_search_service),
):
    res = await sp.search_handler(
        qp=qp, method=SearchMethods.BY_SLICES, background_tasks=background_tasks
    )

    if not res:
        logger.debug("No results found")
        response.status_code = 204
        return []

    return res


@router.post(
    "/multiple_by_slices",
    summary="search all slices",
    description="Search slices in all collections or in collections specified",
    response_model=list[EnhancedDocumentSlice] | None,
)
async def multi_search_all_slices_by_lang(
    background_tasks: BackgroundTasks,
    response: Response,
    qp: EnhancedSearchQuery = Depends(get_params),
    sp: SearchService = Depends(get_search_service),
):
    if isinstance(qp.query, str):
        qp.query = [qp.query]

    results = await search_multi_inputs(
        qp=qp,
        background_tasks=background_tasks,
        callback_function=sp.search_handler,
    )
    if not results:
        logger.error("No results found")
        response.status_code = 204
        return []

    return results


@router.post(
    "/by_document",
    operation_id="search_by_document",
    summary="search all documents",
    description="Search by documents, returns only one result by document id",
    response_model=SearchOutput,
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "single_query": {
                            "summary": "Single query with one corpus",
                            "value": {
                                "query": "How can communities improve clean water access?",
                                "corpora": ["conversation"],
                                "lang": ["en"],
                                "sdg_filter": [6],
                            },
                        },
                    }
                }
            }
        }
    },
)
async def search_all(
    request: Request,
    background_tasks: BackgroundTasks,
    response: Response,
    qp: EnhancedSearchQuery = Depends(get_document_search_params),
    sp: SearchService = Depends(get_search_service),
    data_collection=Depends(get_data_collection_service),
):
    session_id = extract_session_cookie(request)

    res = await sp.search_handler(
        qp=qp,
        method=SearchMethods.BY_DOCUMENT,
        background_tasks=background_tasks,
        without_vectors=True,
    )

    if not res:
        logger.error("No results found")
        response.status_code = 204
        return SearchOutput(search_message_id=None, docs=[])

    response.status_code = 200

    search_message_id = await data_collection.register_search_data(
        session_id=session_id,
        query=qp.query,
        sdg_filter=qp.sdg_filter,
        corpora=qp.corpora,
        search_results=res,
        feature="search",
    )

    return SearchOutput(search_message_id=search_message_id, docs=res)


@router.post(
    "/documents/by_ids",
    summary="Get documents payload by ids",
    description="Get documents payload by list of document ids",
)
async def get_documents_payload_by_ids(
    documents_ids: Annotated[list[UUID], Body(max_length=MAX_DOCUMENTS_IDS)],
) -> list[EnhancedDocumentSlice]:
    docs = await run_in_threadpool(
        get_documents_payload_by_ids_sync, [str(u) for u in documents_ids]
    )
    return docs


@router.post(
    "/sdg_classify",
    summary="SDGs of a text",
    description=(
        "The SDGs a text is about, from the Aurora SDG classifier (VU Amsterdam), "
        "called by the API so the classifier does not get the user's IP address or "
        "browser. 503 SDG_CLASSIFIER_UNAVAILABLE when the classifier fails or is slow. "
        "An empty list, without calling the classifier, when SDG_CLASSIFIER_ENABLED is off."
    ),
    response_model=SDGClassification,
)
async def sdg_classify(body: SDGClassifyQuery) -> SDGClassification:
    return SDGClassification(sdgs=await classify_sdgs(body.query))
