import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, List, Optional, cast
from urllib.parse import unquote

from langchain_core.messages import BaseMessage, ToolMessage

from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)


def normalize_payload(payload: Any) -> dict:
    # Normalize payload to a dict
    if payload is None:
        return {}

    if isinstance(payload, dict):
        return payload

    for method_name in ("model_dump", "dict"):
        method = getattr(payload, method_name, None)
        if not callable(method):
            continue
        try:
            data = method()
            if isinstance(data, dict):
                return data
            return dict(cast(Any, data))
        except Exception:
            continue

    try:
        return dict(payload)
    except Exception:
        return {}


def stringify_docs_content(docs: List[Any]) -> str:
    """
    Creates a string from a list of documents.
    If document_title and slice_content are present,
    it is used to create a prompt.

    Args:
        docs (List[Document]): List of documents from search.

    Returns:
        str: A formatted string containing document details.
    """

    base_article = (
        """<article>\nDoc {number}: {title}\n{content}\n\nurl:{url}</article>"""
    )
    try:
        articles: list[str] = []
        for i, doc in enumerate(docs):
            payload = getattr(doc, "payload", {})

            payload = normalize_payload(payload)

            title = str(payload.get("document_title", "")).strip()
            content = str(payload.get("slice_content", "")).strip()
            url = str(payload.get("document_url", "")).strip()

            # Only add article if at least one field is non-empty
            if title or content or url:
                articles.append(
                    base_article.format(
                        number=i + 1, title=title, content=content, url=url
                    )
                )

        documents = "\n\n".join(articles)
    except Exception as e:
        logger.exception("Error in stringify_docs_content: %s", e)
        return ""

    return documents.strip()


# number of retrieved documents actually shown to the model (agent.py builds its
# tool message from docs[:MAX_DOCS_FOR_MODEL]); a citation can only refer to these
MAX_DOCS_FOR_MODEL = 7

# a URL inside a markdown link, allowing one level of balanced parentheses
# (e.g. Wikipedia titles such as ".../Paris_(France)")
_LINK_URL = r"(?:[^()\s]|\([^()\s]*\))+"

# one citation marker, in any form the model or the old linkifier produces:
# <a href="url" ...>[Doc N]</a> | [[Doc N]](url) | [[Doc N]] | [Doc N](url) | [Doc N]
# combined markers such as "[Docs 3 et 5]" are deliberately not matched: they name
# no single document, so they are left as plain text, as before
_CITATION_MARKER_RE = re.compile(
    r'<a\s[^>]*?href="(?P<html_url>[^"]*)"[^>]*>\s*\[Doc\s*(?P<html_n>\d+)\]\s*</a>'
    rf"|\[\[Doc\s*(?P<dbl_n>\d+)\]\](?:\((?P<dbl_url>{_LINK_URL})\))?"
    rf"|(?<!\[)\[Doc\s*(?P<sgl_n>\d+)\](?:\((?P<sgl_url>{_LINK_URL})\))?",
    re.IGNORECASE,
)

_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s?#]+", re.IGNORECASE)

# left in place of a removed citation: the statement stays readable and visibly
# loses its source, instead of reading as if it were still sourced
CITATION_REMOVED_MARKER = {
    "fr": "_(référence retirée)_",
    "en": "_(reference removed)_",
}

CITATION_REMOVED_NOTICE = {
    "fr": (
        "_Note : les mentions « référence retirée » remplacent des références qui "
        "ne correspondaient pas aux documents consultés pour cette réponse. Les "
        "affirmations concernées n'ont pas de source vérifiée ici._"
    ),
    "en": (
        "_Note: “reference removed” replaces references that did not match the "
        "documents retrieved for this answer. The statements concerned have no "
        "verified source here._"
    ),
}

_FRENCH_HINT_RE = re.compile(
    r"[àâçéèêëîïôûùüÿœ]|\b(le|la|les|des|une|est|pour|que|qui|je|tu|vous|"
    r"c'est|quoi|comment|pourquoi|dans|avec|sur)\b",
    re.IGNORECASE,
)


@dataclass
class CitationValidation:
    """Result of validate_citations: the cleaned text and what was done."""

    text: str
    stats: Counter = field(default_factory=Counter)

    @property
    def removed(self) -> int:
        return sum(v for k, v in self.stats.items() if k.startswith("removed_"))


def _normalize_url(url: str) -> str:
    """Compare URLs on what identifies the resource, not on its spelling."""
    url = unquote(url.strip()).split("#", 1)[0]
    url = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    host, _, rest = url.partition("/")
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    return f"{host}/{rest}".rstrip("/")


def _doi(value: Any) -> Optional[str]:
    match = _DOI_RE.search(unquote(str(value or "")))
    return match.group(0).rstrip(".,;)").lower() if match else None


def _is_same_work(cited_url: str, payload: dict) -> bool:
    """
    True when cited_url opens the retrieved document itself: same URL up to
    scheme, "www.", percent-encoding, fragment or trailing slash, or the same DOI
    (from the document URL or, for OpenAlex records, document_details["doi"]).
    """
    doc_url = str(payload.get("document_url") or "").strip()
    if not doc_url or not cited_url:
        return False
    if _normalize_url(cited_url) == _normalize_url(doc_url):
        return True
    cited_doi = _doi(cited_url)
    if not cited_doi:
        return False
    details = payload.get("document_details") or {}
    known = {
        _doi(doc_url),
        _doi(details.get("doi") if isinstance(details, dict) else None),
    }
    return cited_doi in known


def _same_turn_document(cited_url: Optional[str], payloads: list[dict]) -> str:
    """FIX01c: when the URL the model wrote is one of the documents retrieved this
    turn but under the wrong number, the citation is relinked to that document's
    own number and URL. The link the student opens is the one the model wrote,
    and it is a retrieved document, so nothing is reattached to another source.
    Returns the corrected citation, or "" when the URL is not a retrieved
    document."""
    if not cited_url:
        return ""
    for m, payload in enumerate(payloads, start=1):
        if _is_same_work(cited_url, payload):
            return f"[[Doc {m}]]({str(payload.get('document_url')).strip()})"
    return ""


def _has_marker(text: str, markers: dict) -> bool:
    """A marker in any emphasis style (_..._, *...*, none) or apostrophe form:
    the model sometimes copies one from the history in its own style."""
    flat = text.replace("’", "'")
    return any(m.strip("_*").replace("’", "'") in flat for m in markers.values())


def guess_answer_language(query: Optional[str]) -> str:
    """Language of the notice: the agent replies in the user's language."""
    return "fr" if query and _FRENCH_HINT_RE.search(query) else "en"


# placeholder left where a citation was removed, so only those spots are tidied
_REMOVED = "\x00"


# removed citations next to each other, separated only by spaces, commas,
# semicolons, "et", "and" or "&": "[Doc 8], [Doc 9] et [Doc 10]" -> one marker
_REMOVED_GROUP_RE = re.compile(
    rf"{_REMOVED}(?:[ \t]*(?:[,;&]|\bet\b|\band\b)?[ \t]*{_REMOVED})+", re.I
)
# brackets that held only removed citations, with an optional lead-in:
# "([Doc 9])", "(source : [Doc 9])", "(voir [Doc 9])", "(see [Doc 9], [Doc 10])"
_REMOVED_BRACKET_RE = re.compile(
    rf"\([ \t]*(?:(?:sources?|voir|see|cf\.?|réf\.?|ref\.?)[ \t]*:?[ \t]*)?"
    rf"{_REMOVED}[ \t]*\)",
    re.I,
)


def _mark_removed_spots(text: str, marker: str) -> str:
    """
    Puts `marker` where citations were removed, once per group of adjacent
    citations, without touching the rest of the answer (French spacing before
    ":" or "?", markdown layout, user links).

    "According to [Doc 9], X." -> "According to _(reference removed)_, X."
    "X [Doc 8], [Doc 9]."     -> "X _(reference removed)_."
    "X (source : [Doc 9])."   -> "X _(reference removed)_."
    """
    text = _REMOVED_GROUP_RE.sub(_REMOVED, text)
    text = _REMOVED_BRACKET_RE.sub(_REMOVED, text)
    # one space before the marker, none at the start of a line or after "(" / "["
    text = re.sub(rf"[ \t]*{_REMOVED}", f" {marker}", text)
    text = re.sub(rf"(^|[(\[]) {re.escape(marker)}", rf"\1{marker}", text, flags=re.M)
    # a word glued to the citation keeps a space after the marker
    return re.sub(rf"{re.escape(marker)}(?=\w)", f"{marker} ", text)


def _doc_payload(doc: Any) -> dict:
    """
    The payload of a retrieved document, whatever its shape: an
    EnhancedDocumentSlice, a serialised one ({"score", "payload": {...}}, as
    restored from a checkpoint or returned by the API) or a bare payload dict.
    """
    payload = getattr(doc, "payload", None)
    if (
        payload is None
        and isinstance(doc, dict)
        and isinstance(doc.get("payload"), dict)
    ):
        payload = doc["payload"]
    return normalize_payload(payload if payload is not None else doc)


# ---------------------------------------------------------------------------
def validate_citations(
    text: str,
    docs: Optional[List[Any]],
    query: Optional[str] = None,
) -> CitationValidation:
    """
    Enforces citation PROVENANCE: every [Doc N] citation left in `text` points to
    document N of the documents the model was actually given this turn
    (docs[:MAX_DOCS_FOR_MODEL]), with that document's own URL.

    - A bare marker ([Doc N] or [[Doc N]]) for a valid N is linked to the
      retrieved document's URL.
    - A link whose URL opens the same retrieved document (scheme, encoding, DOI)
      is normalised to the retrieved URL.
    - Any other citation is removed: no documents this turn, N out of range, or a
      URL the model wrote that is not the retrieved document. A mismatched URL is
      never swapped for the retrieved one, because the sentence was written about
      something else and its claim would then be attached to a document that may
      not support it.
    - When something was removed, a short notice in the user's language says so.

    This checks where a citation points, not whether the cited document supports
    the sentence: a citation that survives is traceable, not fact-checked.
    Ordinary links whose text is not "[Doc N]" are never touched.
    Idempotent: validating an already validated answer changes nothing.
    """
    result = CitationValidation(text=text or "")
    if not text:
        return result

    visible = list(docs or [])[:MAX_DOCS_FOR_MODEL]
    payloads = [_doc_payload(d) for d in visible]

    def _replace(match: "re.Match[str]") -> str:
        n = int(match.group("html_n") or match.group("dbl_n") or match.group("sgl_n"))
        cited = (
            match.group("html_url") or match.group("dbl_url") or match.group("sgl_url")
        )
        if not payloads:
            result.stats["removed_no_documents"] += 1
            return _REMOVED
        if not 1 <= n <= len(payloads):
            other = _same_turn_document(cited, payloads)
            if other:
                result.stats["renumbered_same_turn_document"] += 1
                return other
            result.stats["removed_out_of_range"] += 1
            return _REMOVED
        doc_url = str(payloads[n - 1].get("document_url") or "").strip()
        if not doc_url:
            result.stats["removed_document_without_url"] += 1
            return _REMOVED
        if cited is None:
            result.stats["linked_bare_marker"] += 1
        elif _is_same_work(cited, payloads[n - 1]):
            key = "kept_valid" if cited.strip() == doc_url else "normalised_same_work"
            result.stats[key] += 1
        else:
            other = _same_turn_document(cited, payloads)
            if other:
                result.stats["renumbered_same_turn_document"] += 1
                return other
            result.stats["removed_url_mismatch"] += 1
            return _REMOVED
        return f"[[Doc {n}]]({doc_url})"

    cleaned = _CITATION_MARKER_RE.sub(_replace, text)
    language = guess_answer_language(query)
    if result.removed:
        cleaned = _mark_removed_spots(cleaned, CITATION_REMOVED_MARKER[language])
    # the notice also covers a marker the model copied from the corrected
    # history into its own answer (seen in the live A/B run)
    if (result.removed or _has_marker(cleaned, CITATION_REMOVED_MARKER)) and not any(
        n in cleaned for n in CITATION_REMOVED_NOTICE.values()
    ):
        cleaned = f"{cleaned.rstrip()}\n\n{CITATION_REMOVED_NOTICE[language]}"
    result.text = cleaned
    return result


def latest_tool_docs(messages: List[BaseMessage]) -> Optional[List[Any]]:
    """
    Finds the most recent tool call's retrieved documents in a message list.

    Walks `messages` from the end, so a turn that made no new tool call still
    resolves to the last tool call's results instead of nothing, and a turn
    that did call the tool never picks up a stale, older call's results.

    Args:
        messages: The full conversation message list (may span many turns).

    Returns:
        The `artifact` of the most recent `ToolMessage` that has one, or
        None if no tool call with results is found.
    """
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and getattr(msg, "artifact", None):
            return msg.artifact
    return None


def enforce_citation_provenance(
    text: str, docs: Optional[List[Any]], query: Optional[str], thread_id: Any
) -> str:
    """validate_citations for a final answer, logging what was changed (counts only)."""
    validation = validate_citations(text, docs, query=query)
    if validation.stats:
        logger.info(
            "Citation validation thread_id=%s stats=%s",
            thread_id,
            dict(validation.stats),
        )
    return validation.text
