"""Public hybrid search over the current catalogue and index."""

from typing import Literal

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from app.api.errors import error
from app.api.responses import RATE_LIMITED
from app.api.schemas.common import ErrorResponse
from app.api.schemas.search import SearchResponse
from app.catalog.bge import SemanticUnavailable
from app.catalog.search import paged_search

router = APIRouter()
SEARCH_POOL = 200


@router.get(
    "/search",
    response_model=SearchResponse,
    responses={
        **RATE_LIMITED,
        503: {
            "model": ErrorResponse,
            "description": "Семантический поиск временно недоступен",
        },
    },
)
def search(
    q: str = Query(min_length=1, max_length=200),
    locale: Literal["ru", "en"] = "ru",
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
) -> SearchResponse | JSONResponse:
    """Гибридный поиск (FTS5 со стеммингом + векторный индекс). `total` — размер пула релевантных результатов (не больше 200)."""
    if not q.strip():
        return error(422, "validation_error", "Введите поисковый запрос")
    try:
        matches, mode = paged_search(q, locale, limit=SEARCH_POOL)
    except SemanticUnavailable:
        return error(503, "search_unavailable", "Семантический поиск временно недоступен")
    return SearchResponse.model_validate(
        {
            "items": matches[(page - 1) * page_size : page * page_size],
            "total": len(matches),
            "page": page,
            "page_size": page_size,
            "mode": mode,
        }
    )
