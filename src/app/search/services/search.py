# src/app/search/services/search.py

import os
import threading
import time
from typing import Iterable, Tuple, cast

import numpy as np
import torch
from fastapi import BackgroundTasks, Depends, Request
from fastapi.concurrency import run_in_threadpool
from numpy import ndarray
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qdrant_models
from qdrant_client.http import exceptions as qdrant_exceptions
from qdrant_client.http import models as http_models
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer

from src.app.search.domain.models import (
    EnhancedSearchQuery,
    FilterDefinition,
    SearchFilters,
    SearchMethods,
)
from src.app.search.infra.queries import (
    batch_fetch_sdgs,
    get_corpus_and_sub_corpus_repartition,
    get_documents_according_slice_ids,
    get_subject,
    get_visible_corpora_sync,
)
from src.app.search.services.data_quality import DataQualityChecker
from src.app.shared.domain.collections import Collection
from src.app.shared.domain.documents import EnhancedDocumentSlice, FullContainer
from src.app.shared.domain.exceptions import CollectionNotFoundError, ModelNotFoundError
from src.app.shared.infra.queries import get_embeddings_model_id_according_name
from src.app.shared.utils.decorators import log_time_and_error
from src.app.shared.utils.embeddings import convert_embedding_bytes
from src.app.shared.utils.logger import logger as logger_utils

logger = logger_utils(__name__)


async def resolve_corpora(requested: Iterable[str] | None) -> tuple[str, ...]:
    """Return the corpora a search should run on.

    No selection (None or empty) means every visible corpus. An explicit
    selection is searched as given, hidden corpora included.
    """
    if requested:
        return tuple(requested)
    return tuple(await run_in_threadpool(get_visible_corpora_sync))


async def get_qdrant(request: Request) -> AsyncQdrantClient:
    return request.app.state.qdrant


class SearchService:
    # embedding models, loaded once per process and shared by every instance
    model: dict[str, dict] = {}
    _model_lock = threading.Lock()
    # one lock per cached tokenizer (see _compute_embeddings)
    _embedding_locks: dict[int, threading.Lock] = {}

    def __init__(self, client):
        logger.debug("SearchService=init_searchService")
        self.client = client
        self.collections = None

        self.payload_keys = [
            "document_title",
            "document_id",
            "document_url",
            "document_lang",
            "document_corpus",
            "document_sub_corpus",
            "document_desc",
            "document_sdg",
            "document_external_id",
            "slice_content",
            "slice_sdg",
            "document_scrape_date",
            "document_details.authors",
            "document_details.author",
            "document_details.publisher",
            "document_details.journal",
            "document_details.duration",
            "document_details.readability",
            "document_details.source",
        ]
        self.col_prefix = "collection_welearn_"

    @staticmethod
    def flavored_with_subject(
        sdg_emb: ndarray, subject_emb: ndarray, discipline_factor: int | float = 2
    ) -> ndarray:
        embedding = sdg_emb + (discipline_factor * subject_emb)

        return embedding

    @log_time_and_error
    async def get_collections(self) -> Tuple[str, ...]:
        collections = await self.client.get_collections()
        self.collections = tuple(
            collection.name for collection in collections.collections
        )
        logger.info("collections=%s", self.collections)
        return self.collections

    @log_time_and_error
    async def get_collection_by_language(self, lang: str = "mul") -> Collection:
        collections = self.collections or await self.get_collections()

        collection = next(
            (
                collection
                for collection in collections
                if collection.startswith(f"{self.col_prefix}{lang}")
            ),
            None,
        )

        if not collection:
            raise CollectionNotFoundError(
                message=f"No collection found for this language {lang}"
            )

        return self._get_info_from_collection_name(collection)

    @log_time_and_error
    def _get_info_from_collection_name(self, collection_name: str) -> Collection:
        lang, model = collection_name.replace(self.col_prefix, "").split("_")
        return Collection(lang=lang, model=model, name=collection_name)

    @log_time_and_error
    async def get_query_embed(
        self,
        model: str,
        query: str,
        subject_vector: np.ndarray | None = None,
        subject_influence_factor: float = 1.0,
    ) -> np.ndarray:
        embedding = await self._embed_query(query, model)

        # `if subject_vector:` would raise on an ndarray (ambiguous truth value)
        if subject_vector is not None:
            embedding = self.flavored_with_subject(
                sdg_emb=embedding,
                subject_emb=subject_vector,
                discipline_factor=subject_influence_factor,
            )

            logger.debug(
                "Adding subject vector influence_factor=%s",
                subject_influence_factor,
            )

        return embedding

    @classmethod
    @log_time_and_error
    def _get_model(cls, curr_model: str) -> dict:
        """Return the cached model, loading it on the first call.

        The models are usually preloaded at startup (see
        preload_embedding_models); a model that was not is loaded here, by the
        first search that needs it.
        """
        if curr_model in cls.model:
            return cls.model[curr_model]
        # concurrent first calls must not each load the model: check again
        # once the lock is held
        with cls._model_lock:
            if curr_model not in cls.model:
                cls.model[curr_model] = cls._load_model(curr_model)
        return cls.model[curr_model]

    @staticmethod
    def _load_model(curr_model: str) -> dict:
        # TODO: path should be an env variable
        model_path = f"../models/embedding/{curr_model}/"
        if not os.path.isdir(model_path):
            # the path is relative to the working directory: log both resolved
            logger.error(
                "api_error=MODEL_NOT_FOUND model=%s path=%s cwd=%s "
                "reason=directory not found",
                curr_model,
                os.path.abspath(model_path),
                os.getcwd(),
            )
            # no path in the message: it is returned to the client
            raise ModelNotFoundError(f"Embedding model '{curr_model}' is not available")
        try:
            time_start = time.time()
            # transformers 5 loads the dtype of the model's config (bfloat16 for
            # granite), which .numpy() cannot convert: keep float32, as in 4.x
            model = AutoModel.from_pretrained(model_path, dtype=torch.float32)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model.eval()
            loaded = {
                "max_seq_length": tokenizer.model_max_length,
                "instance": model,
                "tokenizer": tokenizer,
            }
            time_end = time.time()

            logger.info(
                "method=get_model latency=%s model=%s",
                round(time_end - time_start, 2),
                curr_model,
            )
        except (OSError, ValueError) as e:
            logger.error(
                "api_error=MODEL_NOT_FOUND model=%s path=%s reason=%s: %s",
                curr_model,
                os.path.abspath(model_path),
                type(e).__name__,
                e,
            )
            raise ModelNotFoundError(
                f"Embedding model '{curr_model}' could not be loaded"
            ) from e
        return loaded

    @log_time_and_error
    def _split_input_seq_len(self, seq_len: int, input: str) -> list[str]:
        if not seq_len:
            raise ValueError("Sequence length value is not valid")

        if len(input) <= seq_len:
            return [input]

        input_words = input.split()
        inputs = []
        curr_seq: str = input_words[0]
        for word in input_words[1:]:
            if len(curr_seq) + len(word) <= seq_len:
                curr_seq = curr_seq + f" {word}"
            else:
                inputs.append(curr_seq.strip())
                curr_seq = word

        if curr_seq:
            inputs.append(curr_seq.strip())

        return inputs

    @classmethod
    def _embedding_lock(cls, tokenizer) -> threading.Lock:
        """The lock of one tokenizer and its model, created on first use."""
        with cls._model_lock:
            return cls._embedding_locks.setdefault(id(tokenizer), threading.Lock())

    @log_time_and_error
    def _compute_embeddings(self, model, tokenizer, inputs: list[str]) -> np.ndarray:
        """
        Run in a worker thread. A fast tokenizer is not thread-safe: called with
        padding, it changes its own settings, and two threads at once fail with
        "RuntimeError: Already borrowed". Every request shares the cached
        tokenizer, so one embedding at a time per model; the searches around it
        stay parallel.
        """
        with self._embedding_lock(tokenizer), torch.no_grad():
            tokenized_inputs = tokenizer(
                inputs, padding=True, truncation=True, return_tensors="pt"
            )
            model_output = model(**tokenized_inputs)
            embeddings = model_output[0][:, 0]
            embeddings = torch.nn.functional.normalize(embeddings, dim=1).numpy()
        return embeddings

    @log_time_and_error
    async def _embed_query(self, search_input: str, curr_model: str) -> np.ndarray:
        logger.debug("Creating embeddings model=%s", curr_model)
        time_start = time.time()
        if curr_model not in self.model:
            # loading a model that was not preloaded reads it from disk, under a lock
            await run_in_threadpool(self._get_model, curr_model)

        seq_len = self.model[curr_model]["max_seq_length"]
        model = self.model[curr_model]["instance"]
        tokenizer = self.model[curr_model]["tokenizer"]
        inputs = self._split_input_seq_len(seq_len, search_input)

        try:
            embeddings = await run_in_threadpool(
                self._compute_embeddings, model, tokenizer, inputs
            )
            embeddings = np.mean(embeddings, axis=0)
        except Exception as ex:
            logger.error("api_error=EMBED_ERROR model=%s", curr_model)
            raise RuntimeError("Not able to create embed", "EMBED_ERROR") from ex
        time_end = time.time()
        logger.debug(
            "Creating embeddings time_elapsed=%s query_length=%s model=%s",
            round(time_end - time_start, 2),
            len(search_input),
            curr_model,
        )
        return cast(np.ndarray, embeddings)

    async def simple_search_handler(self, qp: EnhancedSearchQuery):
        model = await run_in_threadpool(
            self._get_model, curr_model="granite-embedding-107m-multilingual"
        )

        model_instance = model["instance"]
        tokenizer = model["tokenizer"]
        embedding_input = qp.query if isinstance(qp.query, list) else [qp.query]
        embedding = await run_in_threadpool(
            self._compute_embeddings, model_instance, tokenizer, embedding_input
        )
        result = await self.search(
            collection_info="collection_welearn_mul_granite-embedding-107m-multilingual",
            embedding=embedding,
            nb_results=30,
        )

        return result

    @log_time_and_error
    async def search_handler(
        self,
        background_tasks: BackgroundTasks,
        qp: EnhancedSearchQuery,
        method: SearchMethods = SearchMethods.BY_SLICES,
        without_vectors: bool = False,
    ) -> list[EnhancedDocumentSlice]:
        assert isinstance(qp.query, str)

        if qp.corpora == ():
            return []

        collection = await self.get_collection_by_language(lang="mul")
        subject_vector = await run_in_threadpool(
            get_subject_vector, qp.subject, collection.model
        )
        embedding = await self.get_query_embed(
            model=collection.model,
            query=qp.query,
            subject_vector=subject_vector,
            subject_influence_factor=qp.influence_factor,
        )

        filter_content = [
            FilterDefinition(key="document_lang", value=qp.lang),
            FilterDefinition(key="document_corpus", value=qp.corpora),
            FilterDefinition(key="document_details.readability", value=qp.readability),
            FilterDefinition(
                key=(
                    "slice_sdg" if method == SearchMethods.BY_SLICES else "document_sdg"
                ),
                value=qp.sdg_filter,
            ),
        ]

        filters = SearchFilters(filters=filter_content).build_filters()

        data: list[http_models.ScoredPoint]
        if method == "by_slices":
            data = await self.search(
                collection_info=collection.name,
                embedding=embedding,
                filters=filters,
                nb_results=qp.nb_results,
            )
        elif method == "by_document":
            data = await self.search_group_by_document(
                collection_info=collection.name,
                embedding=embedding,
                filters=filters,
                nb_results=qp.nb_results,
            )
        else:
            raise ValueError(f"Unknown search method: {method}")

        slice_ids = [d.id for d in data]
        db_ret = await run_in_threadpool(get_documents_according_slice_ids, slice_ids)
        wl_slices = []
        for s in db_ret.values():
            wl_slices.extend(s)

        wl_sdgs = await run_in_threadpool(batch_fetch_sdgs, [s.id for s in wl_slices])
        containers: list[FullContainer] = []
        for db_document in db_ret:
            containers.append(
                FullContainer(
                    wl_document=db_document,
                    wl_slices=db_ret[db_document],
                    sdg_map=wl_sdgs,
                    scored_points=data,
                    corpus_relation=get_corpus_and_sub_corpus_repartition(
                        corpus=db_document.corpus
                    ),
                )
            )

        try:
            dqc = DataQualityChecker(log_background_task=background_tasks)
            containers = sorted(
                dqc.remove_duplicates(containers_to_check=containers),
                key=lambda container: container.mean_score,
                reverse=True,
            )
        except Exception as ex:
            logger.exception(
                "Error during duplicate removal: %s, ignore it for letting the user see results",
                ex,
            )

        enhance_with_rank_data = sort_using_mmr(containers, theta=qp.relevance_factor)

        ret = []
        for d in sorted(enhance_with_rank_data, key=lambda d: d.mmr_rank):
            ret.append(d.to_enhanced_document_slice())

        return ret

    @log_time_and_error
    async def search_group_by_document(
        self,
        collection_info: str,
        embedding: np.ndarray,
        filters: qdrant_models.Filter | None = None,
        nb_results: int = 100,
    ) -> list[http_models.ScoredPoint]:
        logger.debug("search_group_by_document collection=%s", collection_info)
        try:
            resp = await self.client.query_points_groups(
                query_filter=filters,
                collection_name=collection_info,
                query=embedding,
                limit=nb_results,
                with_vectors=True,
                group_size=1,
                with_payload=self.payload_keys,
                group_by="document_id",
            )
            return [r.hits[0] for r in resp.groups]
        except (
            qdrant_exceptions.ApiException,
            qdrant_exceptions.ResponseHandlingException,
        ):
            return []

    @log_time_and_error
    async def search(
        self,
        collection_info: str,
        embedding,
        filters: qdrant_models.Filter | None = None,
        nb_results: int = 100,
        with_vectors: bool = True,
    ) -> list[http_models.ScoredPoint]:
        try:
            resp = await self.client.query_points(
                query_filter=filters,
                collection_name=collection_info,
                query=embedding,
                limit=nb_results,
                with_vectors=with_vectors,
                with_payload=self.payload_keys,
                score_threshold=0.5,
                search_params=qdrant_models.SearchParams(indexed_only=True),
            )
            logger.debug(
                "method=search collection=%s nb_results=%s",
                collection_info,
                len(resp.points),
            )
        except qdrant_exceptions.ResponseHandlingException:
            return []
        return resp.points


@log_time_and_error
def sort_using_mmr(
    containers: list[FullContainer],
    theta: float = 1.0,
) -> list[FullContainer]:
    if not containers:
        return []

    logger.debug("sort_slices_using_mmr=start")
    # reward, sim and the indices below must share one order, and MMR starts
    # from the best-scored container: sort here rather than trust the caller
    containers = sorted(containers, key=lambda x: x.mean_score, reverse=True)
    reward = [r.mean_score for r in containers]
    sim = cosine_similarity(np.array([r.mean_vector for r in containers]))

    id_s = [0]
    id_r = list(range(1, len(containers)))

    while id_r:
        marginal_relevance_scores = [
            theta * reward[i] - (1 - theta) * max(sim[i, id_s]) for i in id_r
        ]
        j = np.argmax(marginal_relevance_scores)
        id_s.append(id_r.pop(j))

    for rank, idx in enumerate(id_s):
        containers[idx].mmr_rank = rank

    logger.debug("sort_slices_using_mmr=end")
    return containers


async def get_search_service(
    qdrant: AsyncQdrantClient = Depends(get_qdrant),
) -> SearchService:
    return SearchService(qdrant)


def preload_embedding_models(model_names: Iterable[str]) -> None:
    """Load the embedding models into the shared cache before the first search.

    Called at startup. A model that cannot be loaded is logged and skipped, so
    the API still starts: a search that needs it tries to load it again.
    """
    for model_name in model_names:
        try:
            SearchService._get_model(model_name)
        except ModelNotFoundError:
            # _get_model has already logged the path and the reason
            logger.error("api_error=MODEL_PRELOAD_FAILED model=%s", model_name)


@log_time_and_error
def concatenate_same_doc_id_slices(
    qdrant_results: list[EnhancedDocumentSlice],
) -> list[EnhancedDocumentSlice]:
    """
    Concatenate slices on the same document ID and remove duplicates.

    Args:
        qdrant_results (List[http_models.ScoredPoint]): Qdrant results.

    Returns:
        List[http_models.ScoredPoint]: Qdrant results without duplicates and concatenated slices.
    """
    logger.debug("concatenate_same_doc_id_slices=start")
    doc_id_to_slices = {}

    for qresult in qdrant_results:
        if not qresult.payload:
            continue

        curr_doc_id = qresult.payload.document_id
        if not curr_doc_id:
            continue

        if curr_doc_id not in doc_id_to_slices:
            doc_id_to_slices[curr_doc_id] = qresult
        else:
            existing_result = doc_id_to_slices[curr_doc_id]
            existing_result.payload.slice_content += (
                f"\n\n{qresult.payload.slice_content or ''}"
            )

    new_results = list(doc_id_to_slices.values())

    logger.debug(
        "concatenate_same_doc_id_slices=end nb_results_initial=%s nb_docs_final=%s",
        len(qdrant_results),
        len(new_results),
    )

    return new_results


@log_time_and_error
def get_subject_vector(subject: str | None, model_name: str) -> np.ndarray | None:
    """
    Get the subject vector from the database.
    Args:
        subject: The subject to get. If None, return None.

    Returns: The subject vector as an ndarray, or None if not found. It must stay
    an ndarray: `flavored_with_subject` scales it with `factor * vector`.

    """
    if not subject:
        return None

    emb_models = get_embeddings_model_id_according_name(model_name)
    embedding_model_ids = [m.id for m in emb_models if m is not None]
    if not embedding_model_ids:
        return None

    subject_from_db = get_subject(
        subject=subject,
        embedding_models_ids=embedding_model_ids,
    )
    if not subject_from_db:
        return None

    return convert_embedding_bytes(subject_from_db.embedding)
