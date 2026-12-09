"""Search result page returned by the search endpoint."""

from typing import Literal

from pydantic import BaseModel


class SearchItem(BaseModel):
    """One matching section with its excerpt and relevance score."""

    record_id: str
    section_id: str
    kind: str
    title: str
    excerpt: str
    url: str
    review_status: str
    score: float


class SearchResponse(BaseModel):
    """Paginated search results plus the total number of matches."""

    items: list[SearchItem]
    total: int
    page: int
    page_size: int
    mode: Literal["hybrid"] = "hybrid"
