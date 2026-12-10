"""Validate assistant requests and translate provider failures to HTTP responses."""

import asyncio
import sqlite3

import redis
from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from app.api.errors import error
from app.api.paths import ASSISTANT_ANSWER_PATH
from app.api.responses import RETRY_HEADER
from app.api.schemas.assistant import AnswerRequest, AnswerResponse
from app.api.schemas.common import ErrorResponse
from app.assistant.service import AssistantOverloaded, run_answer
from app.catalog.bge import SemanticUnavailable
from app.catalog.reader import CatalogueUnavailable
from app.infra.metrics import count
from app.llm.errors import LLMNotConfigured, LLMUnavailable

router = APIRouter()


@router.post(
    ASSISTANT_ANSWER_PATH,
    response_model=AnswerResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Некорректный Content-Length или тело запроса"},
        413: {"model": ErrorResponse, "description": "Тело запроса превышает 16 КиБ"},
        429: {
            "model": ErrorResponse,
            "headers": RETRY_HEADER,
            "content": {
                "application/json": {
                    "example": {"code": "rate_limited", "message": "Лимит запросов превышен", "details": None}
                }
            },
        },
        503: {
            "model": ErrorResponse,
            "headers": RETRY_HEADER,
            "description": "Помощник, семантический поиск или ограничитель временно недоступен",
            "content": {
                "application/json": {
                    "examples": {
                        "missing_key": {
                            "value": {
                                "code": "assistant_unavailable",
                                "message": "Ключ LLM не настроен",
                                "details": None,
                            }
                        },
                        "search_unavailable": {
                            "value": {
                                "code": "search_unavailable",
                                "message": "Семантический поиск временно недоступен",
                                "details": None,
                            }
                        },
                    }
                }
            },
        },
        502: {
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "example": {"code": "assistant_error", "message": "Сбой запроса LLM", "details": None}
                }
            },
        },
        504: {
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "example": {
                        "code": "assistant_timeout",
                        "message": "Помощник не уложился во время ответа",
                        "details": None,
                    }
                }
            },
        },
    },
)
async def assistant_answer(
    request: Request,
    body: AnswerRequest = Body(
        openapi_examples={
            "auto": {
                "summary": "Автоматический выбор",
                "value": {"question": "Что такое звезда?", "mode": "auto", "locale": "ru"},
            },
            "term": {
                "summary": "Краткое определение",
                "value": {"question": "Что такое звезда?", "mode": "term", "locale": "ru"},
            },
            "article": {
                "summary": "Статья, если доступна",
                "value": {"question": "Расскажи подробно о звёздах", "mode": "article", "locale": "ru"},
            },
            "explain": {
                "summary": "Составное объяснение",
                "value": {"question": "Чем звезда отличается от планеты?", "mode": "explain", "locale": "ru"},
            },
            "general": {
                "summary": "Общий ответ по астрономии без справочника",
                "value": {
                    "question": "Почему планеты вращаются вокруг звёзд?",
                    "mode": "general",
                    "locale": "ru",
                },
            },
        }
    ),
) -> AnswerResponse | JSONResponse:
    """Return the assistant answer for the current assistant operation."""
    try:
        result = await run_answer(
            body.question,
            body.mode,
            body.locale,
            body.context,
            request.app.state.llm_client,
            request.app.state.rate_limiter,
        )
    except AssistantOverloaded as exc:
        return error(503, "assistant_overloaded", str(exc), headers={"Retry-After": "10"})
    except asyncio.TimeoutError:
        count("astronomy_assistant_errors_total")
        return error(504, "assistant_timeout", "Помощник не уложился во время ответа")
    except LLMNotConfigured as exc:
        count("astronomy_assistant_errors_total")
        details = {"upstream_status": exc.status} if exc.status is not None else None
        return error(503, "assistant_unavailable", str(exc), details)
    except (CatalogueUnavailable, SemanticUnavailable, sqlite3.Error):
        count("astronomy_assistant_errors_total")
        return error(503, "search_unavailable", "Семантический поиск временно недоступен")
    except LLMUnavailable as exc:
        count("astronomy_assistant_errors_total")
        return error(502, "assistant_error", str(exc))
    except redis.RedisError:
        return error(
            503, "assistant_overloaded", "Помощник временно недоступен", headers={"Retry-After": "10"}
        )
    return AnswerResponse.model_validate(result)
