# src/app/shared/infra/queries.py
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session
from welearn_database.data.models import EmbeddingModel, EndpointRequest, Feature

from src.app.shared.infra.db import session_maker


def register_endpoint(endpoint, session_id, http_code, message=None):
    with session_maker() as session:
        endpoint_request = EndpointRequest(
            endpoint_name=endpoint,
            session_id=session_id,
            http_code=http_code,
            message=message,
        )
        session.add(endpoint_request)
        session.commit()


def get_feature_id(s: Session, title: str) -> uuid.UUID:
    """Id of the user_related.feature row named `title`, seeded by the migrations."""
    feature_id = s.execute(
        select(Feature.id).where(Feature.title == title)
    ).scalar_one_or_none()
    if feature_id is None:
        raise LookupError(f"Feature {title!r} is missing from user_related.feature")
    return feature_id


def get_embeddings_model_id_according_name(
    model_name: str,
) -> list[EmbeddingModel | None]:
    """
    Get the embeddings model ID according to its name.

    Args:
        model_name: The name of the embeddings model.

    Returns:
        The ID of the embeddings model if found, otherwise None.
    """
    with session_maker() as session:
        return (
            session.query(EmbeddingModel)
            .filter(EmbeddingModel.title == model_name)
            .all()
        )
