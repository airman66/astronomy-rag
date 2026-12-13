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
QUOTES = re.compile(QUOTED_TEXT)
MINI_REVIEW = re.compile(r"\b(?:mini review|мини обзор\w*)\b")
OPEN_ARTICLE = re.compile(r"\b(?:this article|эт(?:а|у|ой|ою)\s+стать\w*)\b", re.IGNORECASE)
READ_TITLE = re.compile(
    r"(?:^|[.!?]\s+)\s*(?:(?:I|we)\s+(?:(?:am|was|were|are|have)\s+)?(?:just\s+)?read(?:ing)?"
    r"|(?:just\s+)?finished reading|(?:я\s+|мы\s+)?(?:чита(?:ю|ем|л[аи]?)|прочита(?:л[аи]?)|проч[её]л))\s+$",
    re.IGNORECASE,
)
ARTICLE_TOPIC = re.compile(r"\b(?:articles?\s+(?:on|about)|стать\w*\s+(?:о|об|про))\s+", re.IGNORECASE)
GENERIC_ARTICLE = re.compile(r"(?:(?:the |an? )?article|(?:по |из )?стать\w*)", re.IGNORECASE)
TITLE_CUE = re.compile(
    rf"(?P<counted>\b(?:(?:use|using|cite|consult)\s+)?(?:the\s+|these\s+|two\s+|three\s+)?{ARTICLE_LABEL}\s*:\s*)"
    rf"|{TITLE_PREFIX}"
    rf"|\b(?:based on|as stated in|(?:из|по|в)\s+(?:материал[аеу]|публикации|работ[ые])|"
    rf"(?:from|in) (?:the )?(?:publication|paper))\s+(?={QUOTED_TEXT})"
    rf"|(?P<implicit>\b(?:use|using|compare|сравни(?:те)?|сопоставь(?:те)?|in|в)\s+)(?={QUOTED_TEXT})"
    r"|\b(?:according to|согласно)\s+",
    re.IGNORECASE,
)
TITLE_END = re.compile(
    r"^\s*(?:$|[,.!?;]|(?:and|и|compare|explain|summari[sz]e|сравни\w*|объясни\w*)\b)", re.IGNORECASE
)

# Separators that continue the same citation list: comma, "и", "and", "vs".
SEPARATOR = re.compile(
    r"\s*(?:[,;]\s*)?(?:and\b|и\b|versus\b|with\b|с\b|vs\.?)\s*|\s*[,;]\s*"
    r"|\s+(?:for|для)\s+[^.!?;«»“”\"]{1,80}?\s+(?:and|и)\s+",
    re.IGNORECASE,
)
LEADING_FILLER = re.compile(r"^\s*[:：]?\s*")
# "do not use the article “A”" / "не цитируй статью «A»" / "don't cite article:x":
# Match the first item, then consume only adjacent references in the same list.
EXCLUDED_SOURCE = re.compile(
    r"\b(?:(?:do\s+not|don['’]t)\s+(?:use|cite)|не\s+(?:используй|цитируй)(?:те)?)\b"
    r"\s*(?:(?:the\s+)?(?:articles?|стать\w*)\s*)?"
    rf"(?P<reference>{ARTICLE_ID.pattern}|{QUOTED_TEXT})",
    re.IGNORECASE,
)

NEXT_EXCLUSION = re.compile(
    r"\s*(?:,\s*(?:(?:and|и)\s+)?|(?:and|or|и|или)\s+)"
    rf"(?:(?:the\s+)?{ARTICLE_LABEL}\s+)?(?P<reference>{ARTICLE_ID.pattern}|{QUOTED_TEXT})",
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
RU_ANSWER_VERB = (
    r"(?:ответь(?:те)?|отвечай(?:те)?|ответить|объясн(?:и(?:те|ть)?|яй(?:те)?|ять)|расскажи(?:те)?)"
)
GLOSSARY_ACTION = (
    rf"(?:(?:use|consult|cite|fall back (?:to|on)|rely on|turn to|refer to)\s+{GLOSSARY}"
    rf"|(?:answer|explain|give|summari[sz]e) (?:it |this |the answer )?(?:from|using|based on)\s+{GLOSSARY}"
    rf"|(?:можешь|можете)\s+(?:взять|использовать)\s+{GLOSSARY}"
    rf"|(?:используй\w*|использовать|возьми\w*|открой\w*|пользуй\w*|бери\w*|(?:обрати\w*|переходи\w*) к)\s+{GLOSSARY}"
    rf"|{RU_ANSWER_VERB} (?:это |всё |все )?(?:по|из)\s+{GLOSSARY})"
)
# Prohibitions may include an arbitrary object ("don't explain this figure
# using the glossary"). Grants require a more specific affirmative directive.
GLOSSARY_FORBIDDEN = re.compile(
    rf"\b(?:do\s+not|don['’]t|never|не)\s+(?:{GLOSSARY_ACTION}"
    rf"|(?:answer|explain|give|summari[sz]e)\b[^.!?;]{{0,160}}?\b(?:from|using|based on)\s+{GLOSSARY}"
    rf"|{RU_ANSWER_VERB}\b[^.!?;]{{0,160}}?\b(?:по|из)\s+{GLOSSARY})\b"
    r"(?![\s,]+(?:unless|except|кроме|если\s+только)\b)",
    re.IGNORECASE,
)
# Match absence of a document, not a missing figure, date or another attribute.
MISSING_ARTICLE = (
    rf"(?:(?:there (?:is|are) )?no (?:dedicated |separate )?{ARTICLE_LABEL}(?: is available)?"
    rf"|(?:(?:the|that|this|an?) )?(?:(?:requested|dedicated|named|separate) )?{ARTICLE_LABEL}"
    r"(?: (?:on|about) [^.!?;,]{1,60}?)? (?:is |are |be )?"
    r"(?:unavailable|missing|absent|isn['’]t available|nowhere to be found|not (?:available|found|accessible|present)"
    r"|can(?:not|['’]t) be (?:found|used|located)|(?:does not|doesn['’]t) (?:cover|address) (?:it|this|the topic))"
    r"(?: right now| in the catalogue)?"
    rf"|(?:you )?(?:(?:can(?:not|['’]t)|don['’]t|fail to|be unable to) (?:find|locate)|don['’]t have) "
    rf"(?:(?:the|an?|that) )?{ARTICLE_LABEL}"
    r"|(?:в (?:справочнике|глоссарии) )?(?:нет|не найд[её]тся|не нашлось|не найд[её]шь|не удалось найти) "
    r"(?:(?:отдельной|такой|нужной|нужную|эту|такую) )?стать(?:и|ю)"
    r"|(?:(?:отдельной|такой|этой|эта|такая|нужная|нужной|запрошенная|запрошенной) )?стать(?:я|и|ю) "
    r"(?:(?:по|о|об) (?:[^\W_]+ ){1,4})?(?:в (?:нашем |нашей )?(?:базе|каталоге|справочнике|подборке) )?"
    r"(?:нет|недоступна|отсутствует|не находится|не будет|не окажется|не нашлось|не найдена|не найдено"
    r"|не найд[её]тся|не удалось найти|найти не удалось))"
)
CONDITION_LINK = r"(?:if|when(?:ever)?|in case|should|если|когда)"
ARTICLE_ANTECEDENT = re.compile(
    r"\b(?:articles?|стать\w*)[.!?;, ]+(?:(?:и|а|но|лишь|только|and|but|only) ){0,2}$", re.I
)
FALLBACK_CONDITION = re.compile(
    r"\b(?:(?P<relative>otherwise|if not|иначе|в противном случае)"
    r"|(?P<pronoun>(?:if|when) it(?: is|['’]s) (?:unavailable|missing|not available)"
    r"|(?:if|should|when) (?:you )?(?:can(?:not|['’]t)|be unable to) (?:find|locate) it"
    r"|(?:если|когда) (?:она|е[её]|таковой) (?:нет|недоступна|не найд[её]тся|не удастся найти|не окажется)"
    r"|при е[её] отсутствии|в случае е[её] отсутствия)"
    r"|при\s+отсутствии\s+(?:(?:этой|такой|нужной|отдельной|запрошенной) )?статьи"
    rf"|{CONDITION_LINK} {MISSING_ARTICLE})(?=$|[.!?\s,;:—])",
    re.IGNORECASE,
)
DIRECTIVE = (
    r"(?:(?:then|то|тогда) )?"
    r"(?:(?:please|kindly|just|you (?:may|can)|feel free to|пожалуйста|можно|допускается) )?"
    rf"(?:{GLOSSARY_ACTION}|{GLOSSARY}\s+(?:is\s+(?:fine|ok|allowed)|(?:can|may) be used)|подойд[её]т\s+{GLOSSARY})\b"
    r"(?: instead| for the answer| to answer(?: instead)?| as the source| для ответа)?"
)
# A follow-up question can be part of the same sentence. A qualification such
# as "only after approval" cannot be discarded as if it were the question.
QUESTION_CONTINUATION = (
    r"(?:[,:] ?| )(?:to (?:explain|answer|describe) )?"
    r"(?:why|how|what|where|which|почему|зачем|где|что|как(?:ие|ой|ая|ово|ое)?)\b"
)
GLOSSARY_DIRECTIVE = re.compile(
    rf"^[\s,;:—-]*{DIRECTIVE}(?=[.!?;]|$|: (?:when|когда) |{QUESTION_CONTINUATION})", re.IGNORECASE
)
REVERSE_FALLBACK = re.compile(
    rf"(?:^|[.!?;:]\s*){DIRECTIVE},? {CONDITION_LINK} {MISSING_ARTICLE}(?=[.!?;]|$)", re.IGNORECASE
)
GLOSSARY_EXCEPTION = re.compile(
    rf"\b(?:do\s+not|don['’]t|never|не)\s+{GLOSSARY_ACTION}\b[\s,]+"
    rf"(?:unless|except\s+(?:if|when)|если\s+только|кроме\s+случая,?\s+когда)\s+{MISSING_ARTICLE}(?=$|[.!?;,])",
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
    return QUOTES.sub(lambda m: " " * len(m[0]), question)


def forbids_glossary(question: str) -> bool:
    """An unconditional prohibition outside quoted text."""
    return bool(GLOSSARY_FORBIDDEN.search(_plain(question)))


def allows_glossary(question: str) -> bool:
    """Detect explicit permission to fall back to glossary evidence."""
    plain = " ".join(_plain(question).split())
    plain = re.sub(r" (?=[,.;:!?])", "", plain)
    if GLOSSARY_FORBIDDEN.search(plain):
        return False
    return bool(
        GLOSSARY_EXCEPTION.search(plain)
        or REVERSE_FALLBACK.search(plain)
        or any(
            GLOSSARY_DIRECTIVE.match(plain[condition.end() :])
            and (not condition["relative"] or ARTICLE_REQUEST.search(plain, 0, condition.start()))
            and (not condition["pronoun"] or ARTICLE_ANTECEDENT.search(plain, 0, condition.start()))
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


TERM_CUE = re.compile(r"\b(?:term|термин(?:а|у|ом|е)?)\s*$", re.I)


def requested_term(question: str) -> str | None:
    """Identify a single explicitly quoted term without treating a title as a term."""
    quotes = list(QUOTES.finditer(question))
    terms = [quote[0][1:-1] for quote in quotes if TERM_CUE.search(question[: quote.start()])]
    return terms[0] if len(terms) == 1 and len(quotes) <= 2 else None


def question_parts(question: str) -> tuple[str, ...]:
    """Split explicit questions only. Quoted titles may themselves contain '?'."""
    masked = QUOTES.sub(lambda m: "x" * len(m[0]), question)
    # Consume each punctuation run once, even when it is followed by a letter.
    ends = [
        mark
        for mark in re.finditer(r"[?!]+", masked)
        if "?" in mark[0] and (mark.end() == len(masked) or masked[mark.end()].isspace())
    ]
    if not 2 <= len(ends) <= 4:
        return ()
    start = 0
    parts: list[str] = []
    for end in ends:
        # Drop a separate introductory sentence naming the sources.
        if start == 0:
            boundaries = list(re.finditer(r"[.!]\s+(?=[A-ZА-ЯЁ])", masked[: end.start()]))
            if boundaries:
                start = boundaries[-1].end()
        part = question[start : end.end()].strip()
        if not any(c.isalpha() for c in part):
            return ()
        parts.append(part)
        start = end.end()
    return tuple(parts)


def ordered_pair(question: str, scope: ArticleScope) -> bool:
    """Match explicit first/second assignments, never infer them from two titles alone."""
    if scope.unresolved or len(scope.record_ids) != 2 or len(question_parts(question)) != 2:
        return False
    prefix = _plain(question).split("?", 1)[0].casefold()
    markers = re.findall(r"\b(?:first|second|перв\w*|втор\w*)\b", prefix)
    return (
        len(markers) == 2
        and markers[0].startswith(("first", "перв"))
        and markers[1].startswith(("second", "втор"))
        and bool(re.search(r"\b(?:first|second|перв\w*|втор\w*)\s+(?:question|вопрос\w*)\b", prefix))
    )


def passage_query(question: str, targets: list[str], catalogue: Catalogue) -> str:
    """Remove catalogue identifiers and quoted source names from the passage search."""
    query = ARTICLE_ID.sub(" ", question)
    if targets and QUOTES.search(query):
        names = {
            _title_key(title)
            for record_id, en, ru in catalogue.article_titles()
            if record_id in targets
            for title in (en, ru)
        }
        query = QUOTES.sub(lambda m: " " if _title_key(m[0][1:-1]) in names else m[0], query)
    return " ".join(query.split()) or question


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

    spans = [match.span() for match in QUOTES.finditer(question)]

    def inside_quote(position: int) -> bool:
        return any(start < position < end for start, end in spans)

    excluded: dict[str, int] = {}
    excluded_spans: dict[tuple[int, int], str] = {}
    for command in EXCLUDED_SOURCE.finditer(question):
        if inside_quote(command.start()):
            continue
        item: re.Match[str] | None = command
        while item is not None:
            span, raw = item.span("reference"), item["reference"]
            excluded_spans[span] = raw
            value = raw[1:-1] if QUOTES.fullmatch(raw) else raw
            if ARTICLE_ID.fullmatch(value):
                excluded.setdefault(value.casefold(), span[0])
            item = NEXT_EXCLUSION.match(question, item.end())

    for match in ARTICLE_ID.finditer(question):
        quoted_id = (match.start() - 1, match.end() + 1)
        if inside_quote(match.start()) and (quoted_id not in spans or quoted_id in excluded_spans):
            continue
        if match.span() in excluded_spans:
            continue
        record_id = match[0].casefold()
        explicit_ids.add(record_id)
        remember(record_id, match.start())

    cues = [
        match
        for match in TITLE_CUE.finditer(question)
        if not inside_quote(match.start()) and not ARTICLE_TOPIC.match(question, match.start())
    ]
    if excluded_spans or cues:
        titles: dict[tuple[str, bool], set[str]] = {}
        for record_id, en, ru in snapshot.article_titles():
            for title in (en, ru):
                titles.setdefault(_title_key(title), set()).add(record_id)
        for span, raw in excluded_spans.items():
            if QUOTES.fullmatch(raw):
                matches = titles.get(_title_key(raw[1:-1]), set())
                if len(matches) == 1:
                    excluded.setdefault(next(iter(matches)), span[0])

        def resolve(span: tuple[int, int], raw: str, mini: bool) -> bool:
            nonlocal unresolved
            if span in excluded_spans:
                # A forbidden title is quoted text, not a source.
                return False
            if ARTICLE_ID.fullmatch(raw):
                remember(raw.casefold(), span[0])
                return True
            title, detected = _title_key(raw)
            matches = titles.get((title, mini or detected), set())
            matches = matches & explicit_ids or matches
            if len(matches) == 1:
                remember(next(iter(matches)), span[0])
                return True
            unresolved = True
            return False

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
                implicit = (cue["implicit"] or "").strip().casefold()
                if implicit in {"in", "в"}:
                    # An isolated quoted term is not a request for a topic page.
                    title, mini = _title_key(quote[0][1:-1])
                    if not mini and (
                        len(title.split()) < 2
                        or (title, mini) not in titles
                        or glossary_only(question, requested_article=False)
                    ):
                        continue
                if implicit.startswith(("compare", "сравни", "сопоставь")):
                    sep = SEPARATOR.match(tail, quote.end())
                    other = QUOTES.match(tail, sep.end()) if sep else None
                    if not other or re.match(r"\s*(?:as terms|как термин)", tail[other.end() :], re.I):
                        continue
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
    if opened := OPEN_ARTICLE.search(_plain(question)):
        if page and ARTICLE_ID.fullmatch(page):
            remember(page.casefold(), opened.start())
        else:
            # Without a page, "this article" can refer back to a single
            # named work. Never substitute a topical or excluded match.
            earlier = [span for span in spans if span[1] <= opened.start()]
            if not positions and not unresolved and len(earlier) == 1 and not excluded_spans:
                start, end = earlier[0]
                if READ_TITLE.search(question[:start]) and not glossary_only(
                    question, requested_article=False
                ):
                    name = _title_key(question[start + 1 : end - 1])
                    matches = {
                        rid
                        for rid, en, ru in snapshot.article_titles()
                        if name in {_title_key(en), _title_key(ru)}
                    }
                    if len(matches) == 1:
                        remember(next(iter(matches)), start)
            # In "compare X with this article" the second source is missing.
            # Only link back across a sentence boundary outside the title.
            if len(positions) == 1 and len(earlier) <= 1 and positions.keys().isdisjoint(excluded):
                position = next(iter(positions.values()))
                if not re.search(r"[.!?]", _plain(question)[position : opened.start()]):
                    unresolved = True
            else:
                unresolved = True
    ordered = tuple(sorted(positions, key=lambda record_id: positions[record_id]))
    return ArticleScope(
        ordered, unresolved, excluded_ids=tuple(sorted(excluded, key=lambda key: excluded[key]))
    )


REVIEW_LABEL = re.compile(r"\b(?:(?:mini[- ])?review|(?:мини[- ])?обзор\w*)\b", re.I)
NAMED_CUE = re.compile(r"\b(?:named|titled|called|according to|согласно|под названием)\b", re.I)


def _review_topics(text: str) -> set[str]:
    """Compare topic words conservatively, allowing only a regular English plural."""
    words = storage.normalized_words(REVIEW_LABEL.sub(" ", text))
    return {
        word.removesuffix("s") if len(word) > 4 and word.isascii() else word
        for word in words
        if word not in {"on", "of", "the", "по", "о", "об"}
    }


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
    if (
        not matches
        and not require_match
        and REVIEW_LABEL.search(reference)
        and not NAMED_CUE.search(question)
        and not QUOTES.search(question)
        and not ARTICLE_ID.search(question)
        and (topics := _review_topics(reference))
    ):
        matches = {
            record_id
            for record_id, title in titles
            if REVIEW_LABEL.search(title)
            and (not key[1] or _title_key(title)[1])
            and topics <= _review_topics(title)
        }
    return ArticleScope(tuple(matches)) if len(matches) == 1 else ArticleScope(unresolved=True)
