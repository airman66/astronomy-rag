"""Request and response bodies of the assistant endpoint."""

from typing import Any, Literal

from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict


class AnswerDiagnostics(TypedDict):
    """Prompt and model provenance attached to every answer."""

    prompt_version: str
    model: str
    provider: NotRequired[str]
    api_type: NotRequired[str]


class AnswerRequest(BaseModel):
    """Client question with an optional mode, locale and follow-up context."""

    question: str = Field(min_length=2, max_length=2000)
    mode: Literal["auto", "term", "article", "explain", "general"] = "auto"
    locale: Literal["ru", "en"] = "ru"
    context: dict[str, Any] | None = None


class AnswerSource(BaseModel):
    """One catalogue record or chunk that supports the answer."""

    record_id: str
    section_id: str
    url: str
    review_status: str
    chunk_id: str | None = Field(default=None, description="ID целиком использованного индексного фрагмента")


class AnswerImage(BaseModel):
    """Illustration or source media returned with the cited records."""

    record_id: str
    url: str
    alt: str
    caption: str
    kind: Literal["illustration", "source_media"]
    credit: str | None = None
    credit_url: str | None = None
    license: str | None = None
    license_url: str | None = None
    modified: str | None = None


class AnswerBlock(BaseModel):
    """Answer paragraph together with the indices of its sources."""

    text: str
    source_indices: list[int] = Field(description="Нулевые индексы источников в массиве sources")


class AnswerResponse(BaseModel):
    """Answer in the selected mode, its grounding and the material it cites."""

    mode: Literal["term", "article", "explain", "general", "out_of_scope"]
    grounding: Literal["knowledge_base", "model", "mixed", "policy"]
    answer: str
    primary_url: str | None
    sources: list[AnswerSource]
    images: list[AnswerImage] = Field(default_factory=list)
    review_status: str | None
    diagnostics: AnswerDiagnostics
    coverage: Literal["complete", "partial", "insufficient"] = Field(
        default="complete",
        description="Полнота ответа в запрошенном режиме",
    )
    blocks: list[AnswerBlock] = Field(default_factory=list)
