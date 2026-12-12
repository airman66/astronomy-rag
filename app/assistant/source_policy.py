# --- app/assistant/source_policy.py ---
"""Resolve explicit article sources and glossary permission from the question."""

import re
from dataclasses import dataclass

from app.catalog import storage
from app.catalog.corpus import Catalogue

ARTICLE_REQUEST = re.compile(r"\b(?:articles?|стать\w*)\b", re.IGNORECASE)
ARTICLE_ID = re.compile(r"\barticle:[a-z0-9_:-]+(?:\.[a-z0-9_:-]+)*\b", re.IGNORECASE)
ARTICLE_LABEL = r"(?:articles?|стать\w*|mini[- ]review|мини[- ]обзор\w*)"
TITLE_PREFIX = rf"\b(?P<kind>{ARTICLE_LABEL})\s+(?:OAE\s+)?(?:(?P<named>named|titled|called)\s+)?"
QUOTED_TEXT = r"""«[^«»]*»|“[^“”]*”|"[^"]*"|‘[^‘’]*’|(?<!\w)'[^'\n]+'(?!\w)"""
QUOTED_TITLE = re.compile(TITLE_PREFIX + rf"(?P<title>{QUOTED_TEXT})", re.IGNORECASE)
QUOTES = re.compile(QUOTED_TEXT)
MINI_REVIEW = re.compile(r"\b(?:mini review|мини обзор\w*)\b")
OPEN_ARTICLE = re.compile(r"\b(?:this article|эт[аоуй]\s+стать\w*)\b", re.IGNORECASE)
ARTICLE_TOPIC = re.compile(r"\b(?:articles?\s+(?:on|about)|стать\w*\s+(?:о|об|про))\s+", re.IGNORECASE)
GENERIC_ARTICLE = re.compile(r"(?:(?:the |an? )?article|(?:по |из )?стать\w*)", re.IGNORECASE)
TITLE_CUE = re.compile(
    rf"(?P<counted>\b(?:(?:use|using|cite|consult)\s+)?(?:the\s+|these\s+|two\s+|three\s+)?{ARTICLE_LABEL}\s*:\s*)"
    rf"|{TITLE_PREFIX}"
    rf"|(?P<implicit>\b(?:use|using|compare)\s+)(?={QUOTED_TEXT})"
    r"|\b(?:according to|согласно)\s+",
    re.IGNORECASE,
)
TITLE_END = re.compile(
    r"^\s*(?:$|[,.!?;]|(?:and|и|compare|explain|summari[sz]e|сравни\w*|объясни\w*)\b)", re.IGNORECASE
)

# Separators that continue the same citation list: comma, "и", "and", "vs".
SEPARATOR = re.compile(
    r"(?:\s*(?:[,;]|and|и|versus|vs\.?)\s*)+"
    r"|\s+(?:for|для)\s+[^.!?;«»“”\"]{1,80}?\s+(?:and|и)\s+",
    re.IGNORECASE,
)
LEADING_FILLER = re.compile(r"^\s*[:：]?\s*")
# "do not use the article “A”" / "не цитируй статью «A»" / "don't cite article:x":
# one captured reference, evaluated only for the title after the negative command.
EXCLUDED_SOURCE = re.compile(
    r"\b(?:(?:do\s+not|don['’]t)\s+(?:use|cite)|не\s+(?:используй|цитируй)(?:те)?)\b"
    r"\s*(?:(?:the\s+)?(?:articles?|стать\w*)\s*)?"
    rf"(?P<reference>{ARTICLE_ID.pattern}|{QUOTED_TEXT})",
    re.IGNORECASE,
)

ARTICLE_ONLY = re.compile(
    r"\b(?:(?:only|exclusively)\s+(?:(?:use|cite|from)\s+)?(?:(?:the|an?|this|that)\s+)?"
    r"(?:(?:named|specified|requested|dedicated|cited|given|linked|specific)\s+)?articles?"
    r"|(?:the\s+)?article\b[^.!?;,]{0,120}\b(?:only|sole)\s+source"
    r"|только\s+(?:(?:по|из)\s+)?стать\w*|исключительно\s+(?:(?:по|из)\s+)?стать\w*)\b",
    re.IGNORECASE,
)
GLOSSARY = r"(?:the\s+)?(?:glossary|справочни\w*|глоссари\w*)"
GLOSSARY_ACTION = (
    rf"(?:(?:use|consult|cite|fall back to|rely on|turn to)\s+{GLOSSARY}"
    rf"|(?:answer|explain|give|summari[sz]e)\b[^.!?;]{{0,160}}?\b(?:from|using|based on)\s+{GLOSSARY}"
    rf"|(?:можешь|можете)\s+(?:взять|использовать)\s+{GLOSSARY}"
    rf"|(?:используй\w*|использовать|возьми\w*)\s+{GLOSSARY}"
    rf"|(?:ответь\w*|отвечай\w*|ответить|объясни\w*|объяснить|расскажи\w*)\b[^.!?;]{{0,160}}?\b(?:по|из)\s+{GLOSSARY})"
)
GLOSSARY_FORBIDDEN = re.compile(
    rf"\b(?:do\s+not|don['’]t|never|не)\s+{GLOSSARY_ACTION}\b"
    r"(?![\s,]+(?:unless|except|кроме|если\s+только)\b)",
    re.IGNORECASE,
)
MISSING_ARTICLE = (
    rf"(?:(?:there\s+(?:is|are)\s+)?no\b[^.!?;,]{{0,70}}\b{ARTICLE_LABEL}\b"
    rf"|(?:the\s+|a\s+)?(?:[^\W_]+\s+){{0,3}}{ARTICLE_LABEL}\b"
    r"[^.!?;,]{0,80}?\b(?:unavailable|missing|not\s+(?:available|found)|can(?:not|['’]t)\s+be\s+(?:found|used)"
    r"|(?:does\s+not|doesn['’]t)\s+(?:cover|address))"
    rf"|(?:you\s+)?(?:can(?:not|['’]t)|don['’]t)\s+find\b[^.!?;,]{{0,60}}\b{ARTICLE_LABEL}\b"
    r"|(?=[^.!?;,]{0,100}\bстать\w*\b)[^.!?;,]{0,90}?\b(?:нет|не\s+(?:найд[её]тся|нашл\w*|найд[её]шь|найден\w*|доступ\w*)|недоступ\w*|отсутств\w*)"
    r"[^.!?;,]{0,70}?)"
)
FALLBACK_CONDITION = re.compile(
    r"\b(?:(?P<relative>otherwise|if\s+not|if\s+it\s+is\s+(?:unavailable|missing|not\s+available)"
    r"|if\s+(?:you\s+)?can(?:not|['’]t)\s+find\s+it|иначе|в\s+противном\s+случае)"
    r"|при\s+отсутствии\s+(?:\w+\s+){0,3}статьи"
    rf"|(?:if|если)\s+{MISSING_ARTICLE}(?:[^.!?;,:—]{{0,100}}(?=[,;:—]))?)(?=\s*[,;:—]|\s)",
    re.IGNORECASE,
)
GLOSSARY_DIRECTIVE = re.compile(
    rf"^[\s,;:—-]*(?:(?:then|то)\s+)?(?:(?:please|you\s+(?:may|can)|feel\s+free\s+to|пожалуйста|можно)\s+)?"
    rf"{GLOSSARY_ACTION}\b",
    re.IGNORECASE,
)
GLOSSARY_EXCEPTION = re.compile(
    rf"\b(?:do\s+not|don['’]t|never|не)\s+{GLOSSARY_ACTION}\b[\s,]+"
    rf"(?:unless|except\s+(?:if|when)|если\s+только|кроме\s+случая,?\s+когда)\s+{MISSING_ARTICLE}",
    re.IGNORECASE,
)
# "Only/exclusively the glossary" — a self-contained rule, no allows_glossary call.
GLOSSARY_ONLY = re.compile(
    r"\b(?:(?:only|exclusively)\s+(?:(?:use|cite|from|consult)\s+)?(?:the\s+)?(?:glossary|справочник\w*|глоссари\w*)"
    r"|(?:glossary|справочник\w*|глоссари\w*)\s+(?:only|sole\s+source|exclusively)"
    r"|только\s+(?:(?:по|из)\s+)?(?:справочнику|глоссарию|справочник\w*|глоссари\w*)"
    r"|исключительно\s+(?:(?:по|из)\s+)?(?:справочнику|глоссарию|справочник\w*|глоссари\w*))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ArticleScope:
    """Explicit article IDs and any unresolved reference in a question."""

    record_ids: tuple[str, ...] = ()
    unresolved: bool = False
    excluded_ids: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """Report whether the question asked for article sources."""
        return bool(self.record_ids or self.unresolved)


def _plain(question: str) -> str:
    return QUOTES.sub(" ", question)


def allows_glossary(question: str) -> bool:
    """Detect explicit permission to fall back to glossary evidence."""
    plain = _plain(question)
    if GLOSSARY_FORBIDDEN.search(plain):
        return False
    return bool(
        GLOSSARY_EXCEPTION.search(plain)
        or any(
            GLOSSARY_DIRECTIVE.match(plain[condition.end() :])
            and (not condition["relative"] or ARTICLE_REQUEST.search(plain, 0, condition.start()))
            for condition in FALLBACK_CONDITION.finditer(plain)
        )
    )


def glossary_only(question: str, *, requested_article: bool) -> bool:
    """Report whether the question asks for the glossary alone, without article evidence."""
    if requested_article:
        return False
    return bool(GLOSSARY_ONLY.search(_plain(question)))


def requires_article(question: str, *, requested_article: bool) -> bool:
    """Decide whether the requested answer needs article evidence."""
    plain = _plain(question)
    return bool(
        ARTICLE_ONLY.search(plain)
        or ((requested_article or ARTICLE_REQUEST.search(plain)) and GLOSSARY_FORBIDDEN.search(plain))
    )


def _title_key(text: str) -> tuple[str, bool]:
    title = " ".join(word for word in storage.normalized_words(text) if word != "oae")
    return " ".join(MINI_REVIEW.sub("", title).split()), MINI_REVIEW.search(title) is not None


def explicit_articles(question: str, page: str | None, snapshot: Catalogue | None = None) -> ArticleScope:
    """Resolve explicit IDs, quoted names, and catalogue titles after a citation cue.

    ``snapshot`` is the catalogue connection the caller already owns. When it
    is omitted, a short-lived reader snapshot is opened for this call.
    """
    if snapshot is None:
        with storage.snapshot() as opened:
            return explicit_articles(question, page, opened)
    # Each allowed ID keeps its first position in the question; conflicts (the
    # same span matching several records) stay unresolved, as before.
    positions: dict[str, int] = {}
    explicit_ids: set[str] = set()
    unresolved = False

    def remember(record_id: str, position: int) -> None:
        positions[record_id] = min(positions.get(record_id, position), position)

    # A negative command outside any quote forbids exactly the reference it names.
    spans = [match.span() for match in QUOTES.finditer(question)]
    excluded: dict[str, int] = {}
    excluded_spans: set[tuple[int, int]] = set()
    for match in EXCLUDED_SOURCE.finditer(question):
        if any(start <= match.start() < end for start, end in spans):
            continue
        span, raw = match.span("reference"), match["reference"]
        excluded_spans.add(span)
        if raw.casefold().startswith("article:"):
            excluded[raw.casefold()] = span[0]

    for match in ARTICLE_ID.finditer(question):
        record_id = match[0].casefold()
        explicit_ids.add(record_id)
        if match.span() not in excluded_spans:
            remember(record_id, match.start())

    quoted = list(QUOTED_TITLE.finditer(question))
    cues = [
        match for match in TITLE_CUE.finditer(question) if not ARTICLE_TOPIC.match(question, match.start())
    ]
    if quoted or cues:
        titles: dict[tuple[str, bool], set[str]] = {}
        for record_id, en, ru in snapshot.article_titles():
            for title in (en, ru):
                titles.setdefault(_title_key(title), set()).add(record_id)
        # Each excluded title becomes its first canonical ID as soon as a catalogue exists.
        for match in EXCLUDED_SOURCE.finditer(question):
            span = match.span("reference")
            if span in excluded_spans:
                matches = titles.get(_title_key(match["reference"][1:-1]), set())
                if len(matches) == 1:
                    excluded.setdefault(next(iter(matches)), span[0])

        def resolve(span: tuple[int, int], raw: str, mini: bool) -> bool:
            nonlocal unresolved
            if span in excluded_spans:
                # A forbidden title is quoted text, not a source.
                return False
            title, detected = _title_key(raw)
            matches = titles.get((title, mini or detected), set())
            matches = matches & explicit_ids or matches
            if len(matches) == 1:
                remember(next(iter(matches)), span[0])
                return True
            unresolved = True
            return False

        for match in quoted:
            resolve(match.span("title"), match["title"][1:-1], _title_key(match["kind"])[1])
        # One cue governs only its own contiguous list of directly quoted titles.
        for cue in cues:
            tail = question[cue.end() :]
            if not tail:
                continue
            mini_review = _title_key(cue["kind"] or "")[1]
            cursor = LEADING_FILLER.match(tail)
            cursor_pos = cursor.end() if cursor else 0
            quote = QUOTES.match(tail, cursor_pos)
            if quote is not None and (cue.end() + quote.start(), cue.end() + quote.end()) in excluded_spans:
                # The negative command names the title right after the cue.
                continue
            if quote is not None:
                span = (cue.end() + quote.start(), cue.end() + quote.end())
                was_unresolved = unresolved
                if not resolve(span, quote[0][1:-1], mini_review) and cue["implicit"]:
                    unresolved = was_unresolved
                    continue
                cursor_pos = quote.end()
                while True:
                    separator = SEPARATOR.match(tail, cursor_pos)
                    if separator is None:
                        break
                    cursor_pos = separator.end()
                    quote = QUOTES.match(tail, cursor_pos)
                    if quote is None:
                        cursor_pos = separator.start()
                        break
                    span = (cue.end() + quote.start(), cue.end() + quote.end())
                    resolve(span, quote[0][1:-1], mini_review)
                    cursor_pos = quote.end()
                continue
            # No directly quoted title: fall back to the old unquoted branch.
            words = list(storage.WORD.finditer(tail, cursor_pos))
            hit = False
            for word in reversed(words[:40]):
                if not TITLE_END.match(tail[word.end() :]):
                    continue
                key = _title_key(tail[cursor_pos : word.end()])
                if mini_review:
                    key = (key[0], True)
                if matches := titles.get(key):
                    matches = matches & explicit_ids or matches
                    if len(matches) == 1:
                        remember(next(iter(matches)), cue.end() + cursor_pos)
                    else:
                        unresolved = True
                    hit = True
                    break
            if not hit and cue["named"]:
                unresolved = True
    if OPEN_ARTICLE.search(_plain(question)):
        if page and ARTICLE_ID.fullmatch(page):
            remember(page.casefold(), len(question))
        else:
            unresolved = True
    ordered = tuple(sorted(positions, key=lambda record_id: positions[record_id]))
    return ArticleScope(
        ordered, unresolved, excluded_ids=tuple(sorted(excluded, key=lambda key: excluded[key]))
    )


def proposed_article(
    question: str,
    reference: str,
    titles: list[tuple[str, str]],
    *,
    require_match: bool,
) -> ArticleScope | None:
    """Accept a model-extracted title only if it is a non-topical span in the question."""
    if GENERIC_ARTICLE.fullmatch(reference) or ARTICLE_TOPIC.search(reference):
        return None
    pattern = re.compile(
        r"(?<!\w)" + r"\s+".join(map(re.escape, reference.split())) + r"(?!\w)", re.IGNORECASE
    )
    topic_starts = {match.end() for match in ARTICLE_TOPIC.finditer(question)}
    occurrences = list(pattern.finditer(question))
    if any(match.start() in topic_starts for match in occurrences):
        return None
    if not occurrences:
        return ArticleScope(unresolved=True) if require_match and not topic_starts else None
    key = _title_key(reference)
    matches = {record_id for record_id, title in titles if _title_key(title) == key}
    return ArticleScope(tuple(matches)) if len(matches) == 1 else ArticleScope(unresolved=True)
