from typing import Any, Literal

from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict


class AnswerDiagnostics(TypedDict):
    prompt_version: str
    model: str
    provider: NotRequired[str]
    api_type: NotRequired[str]


class AnswerRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    mode: Literal["auto", "term", "article", "explain", "general"] = "auto"
    locale: Literal["ru", "en"] = "ru"
    context: dict[str, Any] | None = None


class AnswerSource(BaseModel):
    record_id: str
    section_id: str
    url: str
    review_status: str
    chunk_id: str | None = Field(default=None, description="ID целиком использованного индексного фрагмента")


class AnswerImage(BaseModel):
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
    text: str
    source_indices: list[int] = Field(description="Нулевые индексы источников в массиве sources")


class AnswerResponse(BaseModel):
    mode: Literal["term", "article", "explain", "general", "out_of_scope"]
    grounding: Literal["knowledge_base", "model", "mixed", "policy"]
    answer: str
    primary_url: str | None
    sources: list[AnswerSource]
    images: list[AnswerImage] = Field(default_factory=list)
    review_status: str | None
    diagnostics: AnswerDiagnostics
    coverage: Literal["complete", "partial", "insufficient"] = Field(
        default="complete", description="Полнота ответа в запрошенном режиме",
    )
    blocks: list[AnswerBlock] = Field(default_factory=list)
