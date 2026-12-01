import asyncio
import os
from functools import lru_cache

import welearn_database
from alembic.script import ScriptDirectory
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.app.shared.infra.db import session_maker
from src.app.shared.utils.db_errors import describe_error
from src.app.shared.utils.dependencies import get_settings
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)

# the root route answers without the database: past this, db_version is null
DB_VERSION_TIMEOUT_SECONDS = 3


class ApiVersion(BaseModel):
    title: str
    api_version: str
    semver: str
    # migration the database is at (public.alembic_version), null when it cannot be read
    db_version: str | None
    # latest migration of the welearn-database package the image was built with
    db_version_expected: str | None


@lru_cache
def expected_db_version() -> str | None:
    scripts = ScriptDirectory(
        os.path.join(os.path.dirname(welearn_database.__file__), "alembic")
    )
    heads = scripts.get_heads()
    return heads[0] if len(heads) == 1 else None


def _read_db_version() -> str | None:
    with session_maker() as session:
        return session.execute(
            text("SELECT version_num FROM public.alembic_version")
        ).scalar_one_or_none()


async def db_version() -> str | None:
    try:
        return await asyncio.wait_for(
            run_in_threadpool(_read_db_version), DB_VERSION_TIMEOUT_SECONDS
        )
    except (SQLAlchemyError, OSError, TimeoutError) as e:
        logger.warning("Could not read the database version: %s", describe_error(e))
        return None


async def get_api_version() -> ApiVersion:
    """
    ## API and database versions
    `db_version` differs from `db_version_expected` when a migration is missing on the
    database, or when the image is older than the database.
    """
    return ApiVersion(
        **get_settings().get_api_version(),
        db_version=await db_version(),
        db_version_expected=expected_db_version(),
    )
