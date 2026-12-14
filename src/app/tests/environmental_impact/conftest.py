import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import make_url


@pytest.fixture
def database_engine():
    raw_url = os.getenv("WELEARN_TEST_POSTGRES_URL")
    if not raw_url:
        pytest.skip(
            "Set WELEARN_TEST_POSTGRES_URL to a disposable server with CREATEDB"
        )
    url = make_url(raw_url)
    admin = sa.create_engine(url, isolation_level="AUTOCOMMIT")
    name = f"welearn_impact_test_{uuid4().hex}"
    with admin.connect() as connection:
        connection.execute(sa.text(f'CREATE DATABASE "{name}"'))
    engine = sa.create_engine(url.set(database=name))
    try:
        with engine.begin() as connection:
            connection.execute(sa.text("CREATE SCHEMA user_related"))
            connection.execute(
                sa.text("CREATE TABLE user_related.inferred_user (id UUID PRIMARY KEY)")
            )
            schema = Path(__file__).with_name("fixtures") / "impact_schema_1_7_0.sql"
            for statement in schema.read_text().split(";"):
                if statement.strip():
                    connection.execute(sa.text(statement))
            connection.execute(
                sa.text("INSERT INTO user_related.inferred_user VALUES (:id)"),
                {"id": UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")},
            )
        yield engine
    finally:
        engine.dispose()
        try:
            with admin.connect() as connection:
                connection.execute(sa.text(f'DROP DATABASE "{name}"'))
        finally:
            admin.dispose()
