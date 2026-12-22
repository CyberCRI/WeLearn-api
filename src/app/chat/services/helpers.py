import re
from dataclasses import dataclass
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


# documents of a search shown to the model (agent.py); only these can be cited
MAX_DOCS_FOR_MODEL = 7

# a URL in a markdown link, with one level of balanced parentheses allowed
# (e.g. Wikipedia titles such as ".../Paris_(France)")
_LINK_URL = r"(?:[^()\s]|\([^()\s]*\))+"

# one citation, in every form the model writes:
# <a href="url">[Doc N]</a> | [[Doc N]](url) | [[Doc N]] | [Doc N](url) | [Doc N]
# A combined marker such as "[Docs 3 et 5]" names no single document and is left
# as plain text.
_CITATION = (
    r'<a\s[^>]*?href="(?P<html_url>[^"]*)"[^>]*>\s*\[Doc\s*(?P<html_n>\d+)\]\s*</a>'
    rf"|\[\[Doc\s*(?P<dbl_n>\d+)\]\](?:\((?P<dbl_url>{_LINK_URL})\))?"
    rf"|(?<!\[)\[Doc\s*(?P<sgl_n>\d+)\](?:\((?P<sgl_url>{_LINK_URL})\))?"
)
_CITATION_RE = re.compile(_CITATION, re.IGNORECASE)

# citations next to each other: "[Doc 8], [Doc 9] et [Doc 10]"
_ANY_CITATION = re.sub(r"\?P<\w+>", "?:", _CITATION)
_SEPARATOR = r"[ \t]*(?:[,;&]|\bet\b|\band\b)?[ \t]*"
_RUN = rf"(?:{_ANY_CITATION})(?:{_SEPARATOR}(?:{_ANY_CITATION}))*"
# a run of citations, alone or in parentheses with a lead-in such as "(see ...)"
_CITATION_RUN_RE = re.compile(
    r"[ \t]*(?:\([ \t]*(?:(?:sources?|voir|see|cf\.?|réf\.?|ref\.?)[ \t]*:?[ \t]*)?"
    rf"(?P<in_brackets>{_RUN})[ \t]*\)|(?P<run>{_RUN}))",
    re.IGNORECASE,
)

_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s?#]+", re.IGNORECASE)


@dataclass
class CitationValidation:
    """The answer with only valid citations, and how many were removed."""

    text: str
    removed: int = 0


def message_text(content: Any) -> str:
    """The text of a message, whose content is a string or a list of blocks."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "".join(text_parts)

    return ""


def _doc_payload(doc: Any) -> dict:
    """The payload of a retrieved document: an EnhancedDocumentSlice, the same
    serialised ({"score", "payload": {...}}) or a bare payload dict."""
    payload = getattr(doc, "payload", None)
    if payload is None and isinstance(doc, dict):
        payload = doc.get("payload") if isinstance(doc.get("payload"), dict) else doc
    return normalize_payload(payload)


def _normalize_url(url: str) -> str:
    """A URL without what does not change the resource: scheme, "www.",
    percent-encoding, fragment and trailing slash."""
    url = unquote(url.strip()).split("#", 1)[0]
    url = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    host, _, rest = url.partition("/")
    host = host.lower().removeprefix("www.")
    return f"{host}/{rest}".rstrip("/")


def _doi(value: Any) -> Optional[str]:
    match = _DOI_RE.search(unquote(str(value or "")))
    return match.group(0).rstrip(".,;)").lower() if match else None


def _is_same_work(cited_url: str, payload: dict) -> bool:
    """True when `cited_url` opens the retrieved document: the same URL once
    normalised, or the same DOI (from the document URL or its details)."""
    doc_url = str(payload.get("document_url") or "").strip()
    if not doc_url or not cited_url:
        return False
    if _normalize_url(cited_url) == _normalize_url(doc_url):
        return True
    cited_doi = _doi(cited_url)
    if not cited_doi:
        return False
    details = payload.get("document_details")
    details_doi = details.get("doi") if isinstance(details, dict) else None
    return cited_doi in {_doi(doc_url), _doi(details_doi)}


def _link(n: int, payload: dict) -> str:
    return f"[[Doc {n}]]({str(payload.get('document_url')).strip()})"


def _checked_citation(match: "re.Match[str]", payloads: list[dict]) -> str:
    """The citation linked to its retrieved document, or "" when it points to
    none of the documents the model was given.

    - A bare [Doc N] is linked to document N.
    - A link that opens document N, or another document of the same search
      under the wrong number, is linked to that document.
    - A URL that is not a retrieved document is never swapped for one: the
      sentence was written about something else, and the retrieved document may
      not support it.
    """
    n = int(match.group("html_n") or match.group("dbl_n") or match.group("sgl_n"))
    cited_url = (
        match.group("html_url") or match.group("dbl_url") or match.group("sgl_url")
    )
    numbered = payloads[n - 1] if 1 <= n <= len(payloads) else None
    if cited_url is None:
        return _link(n, numbered) if numbered and numbered.get("document_url") else ""
    for m, payload in [(n, numbered)] + list(enumerate(payloads, start=1)):
        if payload and _is_same_work(cited_url, payload):
            return _link(m, payload)
    return ""


def validate_citations(text: str, docs: Optional[List[Any]]) -> CitationValidation:
    """
    Keeps the [Doc N] citations of `text` that point to one of the documents the
    model was given (`docs[:MAX_DOCS_FOR_MODEL]`), each linked to that document's
    own URL as `[[Doc N]](url)`; removes the others.

    The double bracket is intentional: a plain Markdown link `[Doc N](URL)`
    renders without its brackets, so the label itself contains "[Doc N]".

    This checks where a citation points, not whether the document supports the
    sentence. Ordinary links are never touched. Validating a validated text
    changes nothing.
    """
    if not text:
        return CitationValidation(text=text or "")

    payloads = [_doc_payload(d) for d in (docs or [])[:MAX_DOCS_FOR_MODEL]]
    removed = 0

    def _check_run(match: "re.Match[str]") -> str:
        nonlocal removed
        group = "in_brackets" if match.group("in_brackets") else "run"
        citations = list(_CITATION_RE.finditer(match.group(group)))
        checked = [_checked_citation(c, payloads) for c in citations]
        kept = [c for c in checked if c]
        removed += len(checked) - len(kept)
        if not kept:
            return ""
        if len(kept) == len(checked):
            fixed = iter(checked)
            run = _CITATION_RE.sub(lambda _: next(fixed), match.group(group))
        else:
            run = " ".join(kept)
        start, end = match.span(group)
        whole = match.group(0)
        return whole[: start - match.start()] + run + whole[end - match.start() :]

    cleaned = _CITATION_RUN_RE.sub(_check_run, text)
    return CitationValidation(text=cleaned, removed=removed)


def cited_doc_numbers(text: str) -> set[int]:
    """
    The numbers of the documents an answer cites, `[[Doc N]](url)` counting
    from 1 in the search's order. Read it on an answer already checked by
    `validate_citations`, where every N points to the document it links to.
    """
    return {
        int(match.group("html_n") or match.group("dbl_n") or match.group("sgl_n"))
        for match in _CITATION_RE.finditer(text or "")
    }


# key of a checked answer's `response_metadata` holding the citations removed
CITATIONS_REMOVED_KEY = "citations_removed"


def citations_removed(message: BaseMessage) -> int:
    """Number of citations removed from a stored answer (0 when none)."""
    metadata = getattr(message, "response_metadata", None) or {}
    return int(metadata.get(CITATIONS_REMOVED_KEY, 0))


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
