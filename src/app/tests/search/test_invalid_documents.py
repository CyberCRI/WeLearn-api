import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase, mock
from unittest.mock import AsyncMock, patch

from qdrant_client.http.models import ScoredPoint

from src.app.search.domain.models import EnhancedSearchQuery, SearchMethods
from src.app.search.services.search import SearchService
from src.app.shared.domain.collections import CorpusRelation

SEARCH_MODULE = "src.app.search.services.search"


# eq=False keeps identity hashing: search_handler keys a dict on the documents
@dataclass(eq=False)
class _Document:
    title: str
    details: object
    corpus: SimpleNamespace
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    external_id: str | None = None
    lang: str = "en"

    @property
    def description(self) -> str:
        return f"{self.title} description"

    @property
    def url(self) -> str:
        return f"https://example.org/{self.title}"


def _document(title: str, corpus: str, details: object) -> _Document:
    return _Document(
        title=title, details=details, corpus=SimpleNamespace(source_name=corpus)
    )


class SearchHandlerInvalidDocumentTests(IsolatedAsyncioTestCase):
    """One document whose payload does not validate must not fail the search."""

    def setUp(self):
        self.valid_a = _document("valid-a", "ipcc", {"author": "a"})
        self.broken = _document("broken", "world-bank", "not a dict")
        self.valid_b = _document("valid-b", "hal", {"author": "b"})

        # one slice and one Qdrant point per document, with different vectors
        self.slices = {}
        self.points = []
        for i, doc in enumerate((self.valid_a, self.broken, self.valid_b)):
            wl_slice = SimpleNamespace(
                id=uuid.uuid4(), body=f"body {i}", order_sequence=0
            )
            self.slices[doc] = [wl_slice]
            self.points.append(
                ScoredPoint(
                    id=str(wl_slice.id),
                    version=1,
                    score=0.9 - i / 10,
                    vector=[1.0, float(i), 0.5],
                    payload={"document_sdg": [1]},
                )
            )

        self.service = SearchService.__new__(SearchService)
        collection = SimpleNamespace(name="collection_welearn_mul_model", model="model")
        for method_name, value in (
            ("get_collection_by_language", collection),
            ("get_query_embed", [0.1, 0.2, 0.3]),
            ("search", self.points),
            ("search_group_by_document", self.points),
        ):
            patcher = patch.object(
                self.service, method_name, new=AsyncMock(return_value=value)
            )
            patcher.start()
            self.addCleanup(patcher.stop)

        db_reads: dict[str, dict[str, Any]] = {
            "get_documents_according_slice_ids": {"return_value": self.slices},
            "batch_fetch_sdgs": {"return_value": {}},
            "get_corpus_and_sub_corpus_repartition": {
                "side_effect": lambda corpus: CorpusRelation(corpus)
            },
        }
        for name, kwargs in db_reads.items():
            patcher = patch(f"{SEARCH_MODULE}.{name}", **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def _search(self, method: SearchMethods):
        return await self.service.search_handler(
            background_tasks=mock.MagicMock(),
            qp=EnhancedSearchQuery(
                query="water",
                corpora=("ipcc", "hal", "world-bank"),
                sdg_filter=None,
            ),
            method=method,
        )

    async def test_returns_the_other_documents(self):
        for method in SearchMethods:
            with self.subTest(method=method):
                result = await self._search(method)

                self.assertCountEqual(
                    [d.payload.document_id for d in result],
                    [self.valid_a.id, self.valid_b.id],
                )

    async def test_logs_the_skipped_document_with_its_corpus(self):
        with self.assertLogs(SEARCH_MODULE, level="WARNING") as logs:
            await self._search(SearchMethods.BY_SLICES)

        output = "\n".join(logs.output)
        self.assertIn(str(self.broken.id), output)
        self.assertIn("world-bank", output)
