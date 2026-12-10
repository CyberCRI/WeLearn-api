from unittest import TestCase

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.app.chat.services.helpers import (
    CITATION_REMOVED_MARKER,
    CITATION_REMOVED_NOTICE,
    MAX_DOCS_FOR_MODEL,
    guess_answer_language,
    latest_tool_docs,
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

    # --- FIX01: citation provenance (validate_citations) ---------------------

    def _docs(self, *urls):
        return [self._make_doc(u) for u in urls]

    def test_validate_keeps_valid_citation_unchanged(self):
        text = "Clean water matters [[Doc 1]](https://example.org/1)."
        res = validate_citations(text, self._docs("https://example.org/1"))
        self.assertEqual(res.text, text)
        self.assertEqual(res.stats["kept_valid"], 1)
        self.assertEqual(res.removed, 0)

    def test_validate_links_bare_markers_in_both_forms(self):
        docs = self._docs("https://example.org/1", "https://example.org/2")
        res = validate_citations("See [Doc 1] and [[Doc 2]].", docs)
        self.assertEqual(
            res.text,
            "See [[Doc 1]](https://example.org/1) and [[Doc 2]](https://example.org/2).",
        )
        self.assertEqual(res.stats["linked_bare_marker"], 2)

    def test_validate_single_bracket_link_is_normalised_to_double_bracket(self):
        res = validate_citations(
            "See [Doc 1](https://example.org/1).", self._docs("https://example.org/1")
        )
        self.assertEqual(res.text, "See [[Doc 1]](https://example.org/1).")

    def test_validate_removes_model_invented_url_instead_of_swapping_it(self):
        docs = self._docs("https://example.org/1")
        res = validate_citations(
            "Prices fell [[Doc 1]](https://invented.example/report.pdf).", docs
        )
        self.assertNotIn("invented.example", res.text)
        # the claim is NOT re-attached to the retrieved document
        self.assertNotIn("https://example.org/1", res.text)
        # the statement visibly loses its source instead of reading as sourced
        self.assertTrue(res.text.startswith("Prices fell _(reference removed)_."))
        self.assertEqual(res.stats["removed_url_mismatch"], 1)

    def test_validate_wrong_number_for_a_retrieved_url_is_renumbered(self):
        # FIX01c (live A/B): the URL the model wrote is a document retrieved this
        # turn, under the wrong number: keep that link, with its own number
        docs = self._docs("https://example.org/1", "https://example.org/2")
        res = validate_citations("Claim [[Doc 1]](https://example.org/2).", docs)
        self.assertEqual(res.text, "Claim [[Doc 2]](https://example.org/2).")
        self.assertEqual(res.stats["renumbered_same_turn_document"], 1)
        self.assertEqual(res.removed, 0)
        self.assertEqual(validate_citations(res.text, docs).text, res.text)

    def test_validate_out_of_range_number_for_a_retrieved_url_is_renumbered(self):
        docs = self._docs("https://example.org/1", "https://example.org/2")
        res = validate_citations("Claim [[Doc 9]](https://example.org/2).", docs)
        self.assertEqual(res.text, "Claim [[Doc 2]](https://example.org/2).")
        self.assertEqual(res.removed, 0)

    def test_validate_wrong_number_for_an_unretrieved_url_is_still_removed(self):
        docs = self._docs("https://example.org/1", "https://example.org/2")
        res = validate_citations("Claim [[Doc 1]](https://example.org/3).", docs)
        self.assertNotIn("example.org/3", res.text)
        self.assertEqual(res.stats["removed_url_mismatch"], 1)

    def test_validate_removes_all_citations_when_no_documents(self):
        for docs in (None, []):
            res = validate_citations(
                "CCS works [[Doc 1]](https://www.iea.org/reports/x) [Doc 2].", docs
            )
            self.assertNotIn("[Doc", res.text)
            self.assertNotIn("iea.org", res.text)
            self.assertEqual(res.stats["removed_no_documents"], 2)

    def test_validate_removes_out_of_range_and_beyond_model_visible_docs(self):
        urls = [f"https://example.org/{i}" for i in range(1, 11)]
        docs = self._docs(*urls)
        # Doc 8 exists in the retrieved list, but the model only saw the first 7
        res = validate_citations(
            "A [[Doc 8]](https://example.org/8) B [Doc 12] C [[Doc 7]].", docs
        )
        self.assertEqual(res.stats["removed_out_of_range"], 2)
        self.assertIn("[[Doc 7]](https://example.org/7)", res.text)
        self.assertEqual(MAX_DOCS_FOR_MODEL, 7)

    def test_validate_keeps_same_work_url_variants_and_normalises_them(self):
        doc = self._make_doc("https://openalex.org/W123")
        doc.payload.document_details = {"doi": "https://doi.org/10.1234/ABC.5"}
        wiki = self._make_doc(
            "https://fr.wikipedia.org/wiki/Transition_%C3%A9cologique"
        )
        res = validate_citations(
            "X [[Doc 1]](https://doi.org/10.1234/abc.5) "
            "Y [[Doc 2]](http://www.fr.wikipedia.org/wiki/Transition_\u00e9cologique/).",
            [doc, wiki],
        )
        self.assertIn("[[Doc 1]](https://openalex.org/W123)", res.text)
        self.assertIn(
            "[[Doc 2]](https://fr.wikipedia.org/wiki/Transition_%C3%A9cologique)",
            res.text,
        )
        self.assertEqual(res.stats["normalised_same_work"], 2)
        self.assertEqual(res.removed, 0)

    def test_validate_handles_duplicate_citations(self):
        docs = self._docs("https://example.org/1")
        res = validate_citations(
            "A [[Doc 1]](https://example.org/1) B [[Doc 1]](https://example.org/1) "
            "C [[Doc 1]](https://fake.example/x).",
            docs,
        )
        self.assertEqual(res.stats["kept_valid"], 2)
        self.assertEqual(res.stats["removed_url_mismatch"], 1)

    def test_validate_preserves_user_and_ordinary_links(self):
        text = (
            "Read [the IPCC report](https://www.ipcc.ch/report/ar6/) or "
            "https://example.com/page and [Docs 3 et 5]."
        )
        res = validate_citations(text, self._docs("https://example.org/1"))
        self.assertEqual(res.text, text)
        self.assertEqual(sum(res.stats.values()), 0)

    def test_validate_handles_urls_with_parentheses(self):
        url = "https://en.wikipedia.org/wiki/Paris_(France)"
        res = validate_citations(f"See [[Doc 1]]({url}).", self._docs(url))
        self.assertEqual(res.text, f"See [[Doc 1]]({url}).")

    def test_validate_html_citation_link(self):
        docs = self._docs("https://example.org/1")
        ok = validate_citations(
            'A <a href="https://example.org/1" target="_blank">[Doc 1]</a>.', docs
        )
        self.assertEqual(ok.text, "A [[Doc 1]](https://example.org/1).")
        bad = validate_citations(
            'A <a href="https://fake.example" target="_blank">[Doc 1]</a>.', docs
        )
        self.assertNotIn("fake.example", bad.text)

    def test_validate_is_idempotent(self):
        docs = self._docs("https://example.org/1")
        once = validate_citations(
            "Valid [Doc 1] and invented [[Doc 2]](https://fake.example). Fin ?",
            docs,
            "pourquoi ?",
        )
        twice = validate_citations(once.text, docs, "pourquoi ?")
        self.assertEqual(once.text, twice.text)
        self.assertEqual(twice.removed, 0)
        self.assertEqual(once.text.count("_Note"), 1)

    def test_validate_adds_notice_in_user_language_only_when_something_removed(self):
        docs = self._docs("https://example.org/1")
        fr = validate_citations(
            "Texte [[Doc 3]](https://x.example).", docs, "c'est quoi ?"
        )
        en = validate_citations(
            "Text [[Doc 3]](https://x.example).", docs, "what is it?"
        )
        none = validate_citations(
            "Text [[Doc 1]](https://example.org/1).", docs, "what?"
        )
        self.assertIn(CITATION_REMOVED_NOTICE["fr"], fr.text)
        self.assertIn(CITATION_REMOVED_NOTICE["en"], en.text)
        self.assertNotIn("_Note", none.text)

    def test_validate_minimal_changes_around_removed_citations(self):
        docs = self._docs("https://example.org/1")
        text = (
            "- Point un : important [[Doc 9]](https://x.example) ?\n"
            "- Point deux (source : [[Doc 8]](https://y.example)) reste.\n\n"
            "Fin du texte [[Doc 1]](https://example.org/1)."
        )
        res = validate_citations(text, docs, "que faire ?")
        body = res.text.split("\n\n_Note")[0]
        self.assertEqual(
            body,
            "- Point un : important _(référence retirée)_ ?\n"
            "- Point deux _(référence retirée)_ reste.\n\n"
            "Fin du texte [[Doc 1]](https://example.org/1).",
        )

    # A2: removing a citation leaves a readable sentence that visibly lost its
    # source, never a broken phrase or a claim that still reads as sourced
    def _body(self, text, query):
        res = validate_citations(text, self._docs("https://example.org/1"), query)
        return res.text.split("\n\n_Note")[0], res

    def test_removal_in_attribution_phrases_english(self):
        cases = {
            "According to [Doc 9], warming is real.": (
                "According to _(reference removed)_, warming is real."
            ),
            "As shown in [[Doc 9]](https://fake.example/a), costs fell.": (
                "As shown in _(reference removed)_, costs fell."
            ),
            "Costs fell (see [Doc 9]).": "Costs fell _(reference removed)_.",
            "Costs fell (source: [Doc 9], [Doc 10]).": (
                "Costs fell _(reference removed)_."
            ),
        }
        for text, expected in cases.items():
            body, res = self._body(text, "What happened?")
            self.assertEqual(body, expected, text)
            self.assertIn(CITATION_REMOVED_NOTICE["en"], res.text)

    def test_removal_in_attribution_phrases_french(self):
        cases = {
            "Selon [Doc 9], le climat change.": (
                "Selon _(référence retirée)_, le climat change."
            ),
            "D'après [[Doc 9]](https://faux.example/r), les coûts baissent.": (
                "D'après _(référence retirée)_, les coûts baissent."
            ),
            "Les coûts baissent (source : [Doc 9], [Doc 10]).": (
                "Les coûts baissent _(référence retirée)_."
            ),
            "Les coûts baissent (voir [Doc 9]) nettement.": (
                "Les coûts baissent _(référence retirée)_ nettement."
            ),
        }
        for text, expected in cases.items():
            body, res = self._body(text, "Que dit la science ?")
            self.assertEqual(body, expected, text)
            self.assertIn(CITATION_REMOVED_NOTICE["fr"], res.text)

    def test_adjacent_removed_citations_become_one_marker(self):
        for text, expected in {
            "Claim [Doc 9], [Doc 10].": "Claim _(reference removed)_.",
            "Claim [Doc 9] [Doc 10] and more.": (
                "Claim _(reference removed)_ and more."
            ),
            "Claim [Doc 9] and [Doc 10].": "Claim _(reference removed)_.",
            "Affirmation [Doc 9] et [Doc 10].": "Affirmation _(reference removed)_.",
        }.items():
            body, _ = self._body(text, "why?")
            self.assertEqual(body, expected, text)

    def test_removal_next_to_a_valid_citation_keeps_the_valid_one(self):
        body, res = self._body(
            "Water access improved [Doc 1], [Doc 9].", "what changed?"
        )
        self.assertEqual(
            body,
            "Water access improved [[Doc 1]](https://example.org/1), "
            "_(reference removed)_.",
        )
        self.assertEqual(res.stats["linked_bare_marker"], 1)

    def test_removal_in_every_citation_form(self):
        forms = [
            "[Doc 9]",
            "[[Doc 9]]",
            "[Doc 9](https://fake.example/x)",
            "[[Doc 9]](https://fake.example/x)",
            '<a href="https://fake.example/x">[Doc 9]</a>',
        ]
        for form in forms:
            body, _ = self._body(f"Sea level rises {form}. Next sentence.", "why?")
            self.assertEqual(
                body, "Sea level rises _(reference removed)_. Next sentence.", form
            )

    def test_removal_at_line_start_bullets_and_glued_text(self):
        body, _ = self._body(
            "[Doc 9] opens the line.\n- [Doc 9]\n- Item [Doc 9]: detail\nX[Doc 9]y",
            "why?",
        )
        self.assertEqual(
            body,
            "_(reference removed)_ opens the line.\n"
            "- _(reference removed)_\n"
            "- Item _(reference removed)_: detail\n"
            "X _(reference removed)_ y",
        )

    def test_removal_never_produces_broken_punctuation(self):
        texts = [
            "According to [Doc 9], X.",
            "Claim [Doc 9], [Doc 10].",
            "Claim (source : [Doc 9], [Doc 10]).",
            "Claim ([Doc 9]).",
            "Claim [Doc 9]; other [Doc 10].",
        ]
        for text in texts:
            body, _ = self._body(text, "why?")
            for broken in (" ,", ",.", "(,", ",)", "()", "( )", ":,", "to,"):
                self.assertNotIn(broken, body, text)

    def test_marked_answer_is_idempotent_and_has_one_notice(self):
        docs = self._docs("https://example.org/1")
        once = validate_citations(
            "Selon [Doc 9], X [Doc 1]. Puis (source : [Doc 8]).", docs, "pourquoi ?"
        )
        twice = validate_citations(once.text, docs, "pourquoi ?")
        self.assertEqual(once.text, twice.text)
        self.assertEqual(once.text.count("_Note"), 1)
        self.assertEqual(once.text.count(CITATION_REMOVED_MARKER["fr"]), 2)

    def test_user_links_and_plain_text_are_untouched_around_removals(self):
        body, _ = self._body(
            "Voir [le rapport](https://www.ipcc.ch/report/ar6/syr/) et [Doc 9]. "
            "Question : pourquoi ?",
            "pourquoi ?",
        )
        self.assertEqual(
            body,
            "Voir [le rapport](https://www.ipcc.ch/report/ar6/syr/) et "
            "_(référence retirée)_. Question : pourquoi ?",
        )

    def test_validate_answer_made_only_of_invalid_citations_is_never_empty(self):
        res = validate_citations("[[Doc 1]](https://fake.example)", [], "why?")
        self.assertTrue(res.text.strip())
        self.assertIn(CITATION_REMOVED_NOTICE["en"], res.text)

    def test_validate_empty_text_and_dict_payload(self):
        self.assertEqual(validate_citations("", self._docs("https://e.org/1")).text, "")
        res = validate_citations("See [Doc 1].", [{"document_url": "https://e.org/1"}])
        self.assertEqual(res.text, "See [[Doc 1]](https://e.org/1).")

    def test_validate_accepts_serialised_documents_with_nested_payload(self):
        # shape of artifacts restored from a checkpoint / returned by the API
        docs = [{"score": 0.6, "payload": {"document_url": "https://e.org/1"}}]
        res = validate_citations("See [Doc 1] and [[Doc 1]](https://e.org/1).", docs)
        self.assertEqual(
            res.text, "See [[Doc 1]](https://e.org/1) and [[Doc 1]](https://e.org/1)."
        )
        self.assertEqual(res.removed, 0)

    def test_validate_document_without_url_removes_citation(self):
        res = validate_citations("See [Doc 1].", [{"document_url": ""}])
        self.assertEqual(res.stats["removed_document_without_url"], 1)

    def test_guess_answer_language(self):
        self.assertEqual(guess_answer_language("Pourquoi le nucl\u00e9aire ?"), "fr")
        self.assertEqual(guess_answer_language("What about nuclear power?"), "en")
        self.assertEqual(guess_answer_language(None), "en")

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
