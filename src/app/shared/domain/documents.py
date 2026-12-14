import hashlib
import uuid
from statistics import mean
from typing import Counter

from pydantic import BaseModel
from qdrant_client.http.models import ScoredPoint
from welearn_database.data.models import Corpus, DocumentSlice, Sdg, WeLearnDocument

from src.app.shared.domain.collections import CorpusRelation

# most document ids one request may look up (bookmarks, bibliography export)
MAX_DOCUMENTS_IDS = 500


class Collection_schema(BaseModel):
    corpus: str
    name: str
    lang: str
    model: str


class EnhancedDocumentSlicePayloadModel(BaseModel):
    document_corpus: str
    document_sub_corpus: str | None = None
    document_desc: str
    document_details: dict
    document_id: uuid.UUID
    document_lang: str
    document_sdg: list[int]
    document_title: str
    document_url: str
    document_external_id: str | None = None
    slice_content: str | None
    slice_sdg: int | None


class EnhancedDocumentSlice(BaseModel):
    score: float
    id: uuid.UUID | None = None
    payload: EnhancedDocumentSlicePayloadModel


class ContainedSlice:
    def __init__(
        self,
        id_: uuid.UUID,
        content: str,
        order: int,
        vector: list[float],
        score: float,
        sdgs: list[int],
    ):
        self.id = id_
        self.content = content
        self.order = order
        self.vector = vector
        self.score = score
        self.sdgs = sdgs


class FullContainer:
    def __init__(
        self,
        wl_document: WeLearnDocument,
        wl_slices: list[DocumentSlice],
        scored_points: list[ScoredPoint],
        sdg_map: dict[uuid.UUID, list[Sdg]],
        corpus_relation: CorpusRelation,
    ):
        self._mmr_rank = None
        self.id = wl_document.id
        self.title = wl_document.title
        self.description = wl_document.description
        self.external_id = wl_document.external_id
        self.url = wl_document.url
        self.details = wl_document.details
        self.lang = wl_document.lang

        self._corpus_relation: CorpusRelation = corpus_relation

        self.contained_slices: list[ContainedSlice] = []
        # the document SDGs stored in Qdrant, the ones a by-document search filters on
        self.document_sdgs: list[int] | None = None

        slice_id_score_points = {str(s.id): s for s in scored_points}
        for wl_slice in wl_slices:
            related_score_point = slice_id_score_points.get(str(wl_slice.id))
            if not related_score_point:
                continue
            related_sdgs = [s.sdg_number for s in sdg_map.get(wl_slice.id, [])]
            if self.document_sdgs is None and related_score_point.payload:
                self.document_sdgs = related_score_point.payload.get("document_sdg")
            self.contained_slices.append(
                ContainedSlice(
                    id_=wl_slice.id,
                    content=wl_slice.body,
                    order=wl_slice.order_sequence,
                    vector=related_score_point.vector,
                    score=related_score_point.score,
                    sdgs=related_sdgs,
                )
            )

    @property
    def deduplicate_hash(self) -> str:
        local_hash = hashlib.sha256()
        values_to_check = [self.title.encode("utf-8"), self.description.encode("utf-8")]
        for vtc in sorted(values_to_check):
            local_hash.update(vtc)
        return local_hash.hexdigest()

    @property
    def corpus(self) -> Corpus:
        return self._corpus_relation.corpus

    @property
    def sub_corpus(self) -> Corpus | None:
        return self._corpus_relation.sub_corpus

    @property
    def mean_score(self) -> float:
        scores = [x.score for x in self.contained_slices]
        return mean(scores)

    @property
    def mean_vector(self) -> list[float]:
        vectors = [s.vector for s in self.contained_slices]
        len_vector = len(vectors[0])
        ret = []
        for i in range(len_vector):
            ret.append(mean([v[i] for v in vectors]))
        return ret

    @property
    def mmr_rank(self):
        return self._mmr_rank

    @mmr_rank.setter
    def mmr_rank(self, value: int) -> None:
        self._mmr_rank = value

    def n_most_common_sdg(self, n: int) -> list[int]:
        if n <= 0:
            return []

        sdgs = []
        for slice in self.contained_slices:
            sdgs.extend(slice.sdgs)
        ret = Counter(sdgs).most_common(n)
        return [i[0] for i in ret]

    def overview(self):
        ret = []
        for _slice in sorted(self.contained_slices, key=lambda x: x.order):
            _slice: ContainedSlice
            ret.append(_slice.content)
        return "\n\n[...]".join(ret)

    def to_enhanced_document_slice(
        self, indexed_document_sdgs: bool = False
    ) -> EnhancedDocumentSlice:
        """indexed_document_sdgs: show the document SDGs stored in Qdrant (what a
        by-document search filters on) rather than those of the returned slices
        (what a by-slices search filters on)."""
        use_indexed = indexed_document_sdgs and self.document_sdgs is not None
        return EnhancedDocumentSlice(
            score=self.mean_score,
            payload=EnhancedDocumentSlicePayloadModel(
                document_corpus=self.corpus.source_name,
                document_sub_corpus=(
                    self.sub_corpus.source_name if self.sub_corpus else None
                ),
                document_desc=self.description,
                document_id=self.id,
                document_title=self.title,
                document_lang=self.lang,
                document_sdg=(
                    self.document_sdgs if use_indexed else self.n_most_common_sdg(n=2)
                ),
                document_url=self.url,
                document_details=self.details,
                slice_sdg=None,
                slice_content=self.overview(),
                document_external_id=self.external_id,
            ),
        )
