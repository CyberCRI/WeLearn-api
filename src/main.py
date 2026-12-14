# /src/app/main.py

import logging
import time

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi_mcp import FastApiMCP
from qdrant_client.http import exceptions as qdrant_exceptions
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.app.core.config import settings
from src.app.core.lifespan import lifespan
from src.app.router import api_router, api_tags_metadata
from src.app.shared.api import health, version
from src.app.shared.api.ai_generated import AI_GENERATED_HEADER, AiGeneratedMiddleware
from src.app.shared.api.errors import (
    UnhandledErrorMiddleware,
    note_error_code,
    register_exception_handlers,
)
from src.app.shared.api.monitor_requests import MonitorRequestsMiddleware
from src.app.shared.api.no_store import NoStoreMiddleware
from src.app.shared.api.openapi import generate_operation_id
from src.app.shared.domain.responses import ERROR_RESPONSES
from src.app.shared.infra.security import get_user
from src.app.shared.utils.db_errors import install_db_error_redaction
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)

# uvicorn logs the traceback of any exception no handler caught ("Exception in
# ASGI application"): keep a database error message out of it (C-9)
install_db_error_redaction(logging.getLogger("uvicorn.error"))

app = FastAPI(
    openapi_tags=api_tags_metadata,
    description=settings.DESCRIPTION,
    title=settings.PROJECT_NAME,
    version=settings.APP_VERSION,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
    generate_unique_id_function=generate_operation_id,
)

register_exception_handlers(app)


@app.exception_handler(ResponseValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"detail": exc.errors(), "body": exc.body}),
    )


@app.exception_handler(qdrant_exceptions.UnexpectedResponse)
async def qdrant_unexpected(
    request: Request, exc: qdrant_exceptions.UnexpectedResponse
):
    """
    Custom exception handler for qdrant_client.http.exceptions.UnexpectedResponse
    """
    logger.error(
        "QDrant_unexpected error_details=%s status_code=%s",
        exc.reason_phrase,
        exc.status_code,
    )
    return JSONResponse(
        content=jsonable_encoder(
            {"message": exc.reason_phrase, "headers": exc.headers}
        ),
        status_code=exc.status_code or status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    logger.error(
        "HTTPException endpoint=%s status=%s detail=%s",
        request.url.path,
        exc.status_code,
        exc.detail,
    )
    note_error_code(request, exc.detail)
    return await http_exception_handler(request, exc)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    try:
        logger.debug("starting request=%s", request.url.path)
        start_time = time.time()

        response = await call_next(request)
        process_time = time.time() - start_time

        response.headers["X-Process-Time"] = str(process_time)
        logger.info(
            "add_process_time_header=%s endpoint=%s origin=%s status=%s",
            process_time,
            request.scope["path"],
            request.headers.get("origin"),
            response.status_code,
        )
        return response
    except RuntimeError as exc:
        if str(exc) == "No response returned." and await request.is_disconnected():
            return Response(status_code=status.HTTP_204_NO_CONTENT)
        raise


app.add_middleware(AiGeneratedMiddleware)

# added before CORSMiddleware, so it runs inside it: a 500 the client can read
app.add_middleware(UnhandledErrorMiddleware)

app.add_middleware(
    NoStoreMiddleware,
    paths={f"{settings.API_V1_STR}/user/environmental-impact"},
)

# outside UnhandledErrorMiddleware, so an unhandled error is recorded as the 500
# it becomes; inside CORSMiddleware, so preflight requests are not recorded
app.add_middleware(MonitorRequestsMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=settings.BACKEND_CORS_ORIGINS_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # read by the client to show the guest quotas left and when to retry
    expose_headers=["X-Guest-Remaining", "Retry-After", AI_GENERATED_HEADER],
)

app.api_route(
    path="/", tags=["root"], methods=["GET"], response_model=version.ApiVersion
)(version.get_api_version)
app.include_router(health.router, prefix="/health", tags=["healthcheck"])
app.include_router(
    api_router,
    prefix=settings.API_V1_STR,
    dependencies=[Depends(get_user)],
    responses=ERROR_RESPONSES,
)

if settings.MCP_ENABLED:
    mcp = FastApiMCP(
        app,
        name="WeLearn API",
        description="MCP interface for WeLearn API",
        describe_all_responses=False,
        describe_full_response_schema=True,
        include_operations=[
            "get_corpus_list",
            "search_by_document",
        ],
        headers=["authorization", "x-api-key"],
    )

    # "chat_agent_response" is currently disabled in the MCP interface

    mcp.mount_http(app, mount_path="/mcp")
    mcp.setup_server()
else:
    logger.info("MCP interface disabled (MCP_ENABLED=false)")
