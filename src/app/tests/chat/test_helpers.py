from unittest import TestCase

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.app.chat.services.helpers import (
    citations_removed,
    cited_doc_numbers,
    latest_tool_docs,
    message_text,
    stringify_docs_content,
    validate_citations,
)
from src.app.shared.domain.documents import (
    EnhancedDocumentSlice,
    EnhancedDocumentSlicePayloadModel,
)


class ChatHelpersTests(TestCase):
    def test_stringify_docs_content(self):
        docs = [
            EnhancedDocumentSlice(
                score=0.5,
                payload=EnhancedDocumentSlicePayloadModel(
                    document_corpus="test",
                    document_sub_corpus="subtest",
                    document_desc="desc",
                    document_details={},
                    document_id="12345678-1234-5678-1234-567812345678",
                    document_lang="en",
                    document_sdg=[],
                    document_title="title",
                    document_url="url",
                    slice_content="content",
                    slice_sdg=None,
                ),
            ),
            EnhancedDocumentSlice(
                score=0.7,
                payload=EnhancedDocumentSlicePayloadModel(
                    document_corpus="test",
                    document_sub_corpus="subtest",
                    document_desc="desc",
                    document_details={},
                    document_id="12345677-1234-5678-1234-567812345678",
                    document_lang="en",
                    document_sdg=[],
                    document_title="title 2",
                    document_url="url 2",
                    slice_content="content 2",
                    slice_sdg=None,
                ),
            ),
        ]

        expected = """<article>\nDoc 1: title\ncontent\n\nurl:url</article>

<article>\nDoc 2: title 2\ncontent 2\n\nurl:url 2</article>"""

        self.assertEqual(stringify_docs_content(docs), expected)

    def test_stringify_docs_content_error(self):
        docs = [
            {"score": 0.5, "payload": {"document_corpus": "test"}},
            {"score": 0.7, "payload": {"document_corpus": "test"}},
        ]

        self.assertEqual(stringify_docs_content(docs), "")

    def _make_doc(self, url: str) -> EnhancedDocumentSlice:
        return EnhancedDocumentSlice(
            score=0.5,
            payload=EnhancedDocumentSlicePayloadModel(
                document_corpus="test",
                document_sub_corpus="subtest",
                document_desc="desc",
                document_details={},
                document_id="12345678-1234-5678-1234-567812345678",
                document_lang="en",
                document_sdg=[],
                document_title="title",
                document_url=url,
                slice_content="content",
                slice_sdg=None,
            ),
        )

    def _docs(self, *urls: str) -> list[EnhancedDocumentSlice]:
        return [self._make_doc(url) for url in urls]

    def _check(self, text: str, docs) -> tuple[str, int]:  # noqa: ANN001
        validation = validate_citations(text, docs)
        return validation.text, validation.removed

    def test_validate_links_a_bare_marker(self):
        docs = self._docs("https://example.org/1")
        for text in ("See [Doc 1].", "See [[Doc 1]]."):
            self.assertEqual(
                self._check(text, docs), ("See [[Doc 1]](https://example.org/1).", 0)
            )

    def test_validate_keeps_a_valid_citation_unchanged(self):
        docs = self._docs("https://example.org/1")
        text = "Already linked [[Doc 1]](https://example.org/1)."
        self.assertEqual(self._check(text, docs), (text, 0))

    def test_validate_writes_every_valid_form_as_a_double_bracket_link(self):
        docs = self._docs("https://example.org/1")
        expected = ("Linked [[Doc 1]](https://example.org/1).", 0)
        self.assertEqual(
            self._check("Linked [Doc 1](https://example.org/1).", docs), expected
        )
        self.assertEqual(
            self._check(
                'Linked <a href="https://example.org/1" target="_blank">[Doc 1]</a>.',
                docs,
            ),
            expected,
        )

    def test_validate_removes_a_url_that_is_not_a_retrieved_document(self):
        docs = self._docs("https://example.org/1")
        text = "Invented [[Doc 1]](https://invented.example/report)."
        self.assertEqual(self._check(text, docs), ("Invented.", 1))

    def test_validate_renumbers_a_retrieved_url_cited_under_the_wrong_number(self):
        docs = self._docs("https://example.org/1", "https://example.org/2")
        self.assertEqual(
            self._check("See [[Doc 1]](https://example.org/2).", docs),
            ("See [[Doc 2]](https://example.org/2).", 0),
        )
        self.assertEqual(
            self._check("See [[Doc 9]](https://example.org/1).", docs),
            ("See [[Doc 1]](https://example.org/1).", 0),
        )

    def test_validate_removes_numbers_beyond_the_documents_the_model_saw(self):
        docs = self._docs(*[f"https://example.org/{i}" for i in range(1, 10)])
        text, removed = self._check("A [Doc 7]. B [Doc 8]. C [Doc 12].", docs)
        self.assertEqual(text, "A [[Doc 7]](https://example.org/7). B. C.")
        self.assertEqual(removed, 2)

    def test_validate_removes_every_citation_without_documents(self):
        for docs in (None, []):
            self.assertEqual(
                self._check("CCS works [[Doc 1]](https://iea.example/r).", docs),
                ("CCS works.", 1),
            )

    def test_validate_removes_a_citation_of_a_document_without_url(self):
        self.assertEqual(
            self._check("See [Doc 1].", [{"document_url": ""}]), ("See.", 1)
        )

    def test_validate_accepts_the_same_work_under_another_spelling(self):
        docs = self._docs("https://www.example.org/report")
        for cited in (
            "http://example.org/report/",
            "https://WWW.EXAMPLE.ORG/report#part",
            "https://example.org/%72eport",
        ):
            self.assertEqual(
                self._check(f"See [[Doc 1]]({cited}).", docs),
                ("See [[Doc 1]](https://www.example.org/report).", 0),
            )

    def test_validate_accepts_the_same_doi(self):
        docs = [
            {"document_url": "https://doi.org/10.1234/abc"},
            {
                "document_url": "https://openalex.org/W1",
                "document_details": {"doi": "https://doi.org/10.5678/XYZ"},
            },
        ]
        text = (
            "A [[Doc 1]](https://dx.doi.org/10.1234/ABC). "
            "B [[Doc 2]](https://publisher.example/10.5678/xyz)."
        )
        self.assertEqual(
            self._check(text, docs),
            (
                "A [[Doc 1]](https://doi.org/10.1234/abc). "
                "B [[Doc 2]](https://openalex.org/W1).",
                0,
            ),
        )

    def test_validate_removes_a_run_of_invalid_citations_and_its_brackets(self):
        docs = self._docs("https://example.org/1")
        cases = {
            "X [Doc 8], [Doc 9] et [Doc 10].": ("X.", 3),
            "X (source : [Doc 9]).": ("X.", 1),
            "X (see [Doc 8] and [Doc 9]) and Y.": ("X and Y.", 2),
            "- [Doc 9] point": ("- point", 1),
        }
        for text, expected in cases.items():
            self.assertEqual(self._check(text, docs), expected, text)

    def test_validate_keeps_the_valid_citations_of_a_run(self):
        docs = self._docs("https://example.org/1", "https://example.org/2")
        self.assertEqual(
            self._check("X [Doc 1], [Doc 2].", docs),
            (
                "X [[Doc 1]](https://example.org/1), [[Doc 2]](https://example.org/2).",
                0,
            ),
        )
        self.assertEqual(
            self._check("X ([Doc 9], [Doc 1]).", docs),
            ("X ([[Doc 1]](https://example.org/1)).", 1),
        )

    def test_validate_leaves_ordinary_links_and_combined_markers_alone(self):
        docs = self._docs("https://example.org/1")
        for text in (
            "Read [the report](https://other.example/r) and [Docs 3 et 5].",
            "See [Paris](https://en.wikipedia.org/wiki/Paris_(France)).",
        ):
            self.assertEqual(self._check(text, docs), (text, 0))

    def test_validate_reads_a_url_with_parentheses(self):
        docs = self._docs("https://en.wikipedia.org/wiki/Paris_(France)")
        text = "See [[Doc 1]](https://en.wikipedia.org/wiki/Paris_(France))."
        self.assertEqual(self._check(text, docs), (text, 0))

    def test_validate_is_idempotent(self):
        docs = self._docs("https://example.org/1")
        once, _ = self._check("A [Doc 1]. B [[Doc 2]](https://x.example).", docs)
        self.assertEqual(self._check(once, docs), (once, 0))

    def test_validate_accepts_every_document_shape(self):
        expected = ("See [[Doc 1]](https://example.org/1).", 0)
        for doc in (
            {"document_url": "https://example.org/1"},
            {"score": 0.5, "payload": {"document_url": "https://example.org/1"}},
            self._make_doc("https://example.org/1"),
        ):
            self.assertEqual(self._check("See [Doc 1].", [doc]), expected)

    def test_validate_empty_text(self):
        self.assertEqual(self._check("", self._docs("https://example.org/1")), ("", 0))

    def test_message_text_joins_content_blocks(self):
        self.assertEqual(message_text("plain"), "plain")
        self.assertEqual(
            message_text([{"type": "text", "text": "a"}, "b", {"type": "image"}]), "ab"
        )
        self.assertEqual(message_text(None), "")

    def test_citations_removed_reads_the_answer_metadata(self):
        self.assertEqual(citations_removed(AIMessage(content="x")), 0)
        self.assertEqual(
            citations_removed(
                AIMessage(content="x", response_metadata={"citations_removed": 2})
            ),
            2,
        )

    def test_latest_tool_docs_returns_most_recent_call_only(self):
        earlier_docs = [self._make_doc("https://example.org/earlier")]
        latest_docs = [self._make_doc("https://example.org/latest")]
        messages = [
            HumanMessage(content="first question"),
            AIMessage(content=""),
            ToolMessage(content="...", tool_call_id="1", artifact=earlier_docs),
            AIMessage(content="answer using earlier docs"),
            HumanMessage(content="follow-up question"),
            AIMessage(content=""),
            ToolMessage(content="...", tool_call_id="2", artifact=latest_docs),
            AIMessage(content="answer using latest docs"),
        ]
        self.assertEqual(latest_tool_docs(messages), latest_docs)

    def test_latest_tool_docs_no_new_call_falls_back_to_last_one(self):
        docs = [self._make_doc("https://example.org/only")]
        messages = [
            HumanMessage(content="first question"),
            AIMessage(content=""),
            ToolMessage(content="...", tool_call_id="1", artifact=docs),
            AIMessage(content="answer"),
            HumanMessage(content="follow-up that needs no new search"),
            AIMessage(content="answer reusing the same docs"),
        ]
        self.assertEqual(latest_tool_docs(messages), docs)

    def test_latest_tool_docs_no_tool_calls_returns_none(self):
        messages = [
            HumanMessage(content="hello"),
            AIMessage(content="hi there"),
        ]
        self.assertIsNone(latest_tool_docs(messages))

    def test_cited_doc_numbers_of_an_answer_without_citation(self):
        self.assertEqual(cited_doc_numbers(""), set())
        self.assertEqual(cited_doc_numbers("No source here, see example.org."), set())

    def test_cited_doc_numbers_reads_each_checked_citation_once(self):
        text = (
            "Growth [[Doc 3]](https://example.org/3), degrowth "
            "[[Doc 1]](https://example.org/1); growth again [[Doc 3]](https://example.org/3)."
        )
        self.assertEqual(cited_doc_numbers(text), {1, 3})

    def test_cited_doc_numbers_skips_the_citations_the_check_removed(self):
        docs = self._docs("https://example.org/1", "https://example.org/2")
        checked = validate_citations(
            "Kept [Doc 2]. Invented [[Doc 1]](https://invented.example/x).", docs
        ).text

        self.assertEqual(cited_doc_numbers(checked), {2})
