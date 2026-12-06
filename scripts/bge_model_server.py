"""Internal CPU inference service for the pinned BGE models."""

# pyright: reportMissingImports=false

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Event, Lock, Thread
from typing import Annotated, Any

import torch
import transformers
from fastapi import FastAPI, HTTPException
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from pydantic import BaseModel, Field, StringConstraints

from app.catalog.embedding import ENCODING, RERANKER, RERANKER_REVISION
from app.infra.files import checksum

RERANKER_WEIGHTS_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
RERANKER_ENABLED = os.getenv("BGE_RERANK") == "1"
Text = Annotated[str, StringConstraints(min_length=1, max_length=32768)]
log = logging.getLogger("uvicorn.error")


class EmbeddingRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=32)


class RerankRequest(BaseModel):
    query: Text
    passages: list[Text] = Field(min_length=1, max_length=20)


def verified_snapshot(model: str, revision: str, filename: str, sha: str) -> Path:
    patterns = [filename, "config.json", "tokenizer*.json", "sentencepiece.bpe.model", "special_tokens_map.json"]
    try:
        cached = Path(snapshot_download(model, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and all((cached / name).is_file() for name in (filename, "config.json", "tokenizer.json")):
        directory = cached
    else:
        directory = Path(snapshot_download(model, revision=revision, allow_patterns=patterns))
    if checksum(directory / filename) != sha:
        raise ValueError(f"{model} weights do not match the pinned SHA-256")
    return directory


def load_encoder() -> tuple[Any, Any]:
    directory = verified_snapshot(
        str(ENCODING["model"]), str(ENCODING["revision"]),
        "pytorch_model.bin", str(ENCODING["weights_sha256"]),
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory)
    model = transformers.AutoModel.from_pretrained(
        directory, dtype=torch.float32, use_safetensors=False, weights_only=True,
    ).eval()
    if model.config.hidden_size != ENCODING["dimension"]:
        raise ValueError("Unexpected BGE encoder dimension")
    return tokenizer, model


def load_reranker() -> tuple[Any, Any]:
    directory = verified_snapshot(RERANKER, RERANKER_REVISION, "model.safetensors", RERANKER_WEIGHTS_SHA256)
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        directory, dtype=torch.float32, use_safetensors=True,
    ).eval()
    return tokenizer, model


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    if torch.__version__.partition("+")[0] != ENCODING["torch"] or transformers.__version__ != ENCODING["transformers"]:
        raise RuntimeError("Unexpected BGE runtime versions")
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    application.state.encoder = None
    application.state.reranker = None

    stop = Event()

    def initialize(attribute: str, load: Callable[[], tuple[Any, Any]]) -> None:
        while not stop.is_set():
            try:
                setattr(application.state, attribute, load())
                return
            except Exception:
                log.exception("BGE %s initialization failed", attribute)
                stop.wait(15)

    Thread(target=initialize, args=("encoder", load_encoder), name="load-bge-encoder", daemon=True).start()
    if RERANKER_ENABLED:
        Thread(target=initialize, args=("reranker", load_reranker), name="load-bge-reranker", daemon=True).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
embedding_lock = Lock()
embedding_queue = BoundedSemaphore(4)
rerank_lock = Lock()


@app.get("/health")
def health() -> dict:
    if app.state.encoder is None:
        raise HTTPException(503, "BGE encoder is loading")
    return {"embedding": "ready", "reranker": "ready" if app.state.reranker is not None else "unavailable"}


@app.post("/embeddings")
@torch.inference_mode()
def embeddings(request: EmbeddingRequest) -> dict:
    encoder = app.state.encoder
    if encoder is None:
        raise HTTPException(503, "BGE encoder is loading")
    if not embedding_queue.acquire(blocking=False):
        raise HTTPException(429, "BGE encoder is busy")
    try:
        if not embedding_lock.acquire(timeout=5):
            raise HTTPException(429, "BGE encoder is busy")
        try:
            tokenizer, model = encoder
            inputs = tokenizer(
                request.texts, padding=True, truncation=True, max_length=int(ENCODING["max_tokens"]), return_tensors="pt",
            )
            cls = model(**inputs).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(cls, p=2, dim=1)
            return {"encoding": ENCODING, "vectors": vectors.tolist()}
        finally:
            embedding_lock.release()
    finally:
        embedding_queue.release()


@app.post("/rerank")
@torch.inference_mode()
def rerank(request: RerankRequest) -> dict:
    reranker = app.state.reranker
    if reranker is None or not rerank_lock.acquire(blocking=False):
        raise HTTPException(503, "BGE reranker is unavailable or busy")
    try:
        tokenizer, model = reranker
        scores = []
        for offset in range(0, len(request.passages), 4):
            passages = request.passages[offset:offset + 4]
            inputs = tokenizer(
                [request.query] * len(passages), passages, padding=True,
                truncation=True, max_length=512, return_tensors="pt",
            )
            scores.extend(model(**inputs).logits.flatten().tolist())
        return {"model": RERANKER, "revision": RERANKER_REVISION, "scores": scores}
    finally:
        rerank_lock.release()
