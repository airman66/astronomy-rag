"""Internal CPU inference service for the pinned BGE models.

The service runs only inside the Linux CPU model image. Torch and transformers
are installed there without type information and are absent on development
hosts, so their surface is described by the narrow protocols below: only the
calls this service actually makes are typed, and the few values crossing the
boundary are converted at that point instead of leaking ``Unknown`` inward.
"""

# pyright: reportMissingImports=false

import logging
import os
from collections.abc import AsyncGenerator, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Event, Lock, Thread
from typing import Annotated, Any, Protocol, cast

import torch
import transformers
from fastapi import FastAPI, HTTPException
from huggingface_hub import snapshot_download  # type: ignore[reportUnknownVariableType]
from huggingface_hub.errors import LocalEntryNotFoundError
from pydantic import BaseModel, Field, StringConstraints

from app.catalog.embedding import ENCODING, RERANKER, RERANKER_REVISION
from app.infra.files import checksum

RERANKER_WEIGHTS_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
RERANKER_ENABLED = os.getenv("BGE_RERANK") == "1"
Text = Annotated[str, StringConstraints(min_length=1, max_length=32768)]
log = logging.getLogger("uvicorn.error")


class EmbeddingRequest(BaseModel):
    """Batch of texts to encode into unit-length BGE vectors."""

    texts: list[Text] = Field(min_length=1, max_length=32)


class RerankRequest(BaseModel):
    """One query paired with the passages that should be scored against it."""

    query: Text
    passages: list[Text] = Field(min_length=1, max_length=20)


class TokenGroup(Protocol):
    """One tensor-shaped token group; the service only passes it into the model."""


class TokenizerInputs(Protocol):
    """Keyword inputs accepted by ``model(**inputs)``: token IDs and attention mask."""

    def keys(self) -> Iterable[str]:
        """Names of the prepared token groups."""
        ...

    def __getitem__(self, key: str) -> TokenGroup:
        """Return one prepared token group."""
        ...


class Tokenizer(Protocol):
    """The subset of a Hugging Face tokenizer used for encoding and reranking."""

    def __call__(
        self,
        text: str | list[str],
        text_pair: str | list[str] | None = None,
        *,
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> TokenizerInputs:
        """Tokenize one text or a batch of texts into model inputs."""
        ...


class EncoderOutput(Protocol):
    """Encoder result; only the CLS token states are consumed."""

    @property
    def last_hidden_state(self) -> Any:
        """Contextual token states of shape ``(batch, tokens, hidden)``."""
        ...


class RerankOutput(Protocol):
    """Classifier result; only the scalar logits are consumed."""

    @property
    def logits(self) -> Any:
        """Scores of shape ``(batch, 1)``."""
        ...


class EncoderModel(Protocol):
    """Sequence encoder loaded from the pinned BGE checkpoint."""

    config: Any

    def __call__(self, **inputs: TokenGroup) -> EncoderOutput:
        """Run the encoder on prepared token inputs."""
        ...

    def eval(self) -> "EncoderModel":
        """Switch to inference mode and return the model."""
        ...


class RerankModel(Protocol):
    """Sequence-classification reranker loaded from the pinned checkpoint."""

    def __call__(self, **inputs: TokenGroup) -> RerankOutput:
        """Score query/passage pairs."""
        ...

    def eval(self) -> "RerankModel":
        """Switch to inference mode and return the model."""
        ...


Encoder = tuple[Tokenizer, EncoderModel]
Reranker = tuple[Tokenizer, RerankModel]


def verified_snapshot(model: str, revision: str, filename: str, sha: str) -> Path:
    """Return the local snapshot directory whose weight file matches ``sha``."""
    patterns = [
        filename,
        "config.json",
        "tokenizer*.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
    ]
    cached: Path | None
    try:
        cached = Path(str(snapshot_download(model, revision=revision, local_files_only=True)))
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and all(
        (cached / name).is_file() for name in (filename, "config.json", "tokenizer.json")
    ):
        directory = cached
    else:
        directory = Path(str(snapshot_download(model, revision=revision, allow_patterns=patterns)))
    if checksum(directory / filename) != sha:
        raise ValueError(f"{model} weights do not match the pinned SHA-256")
    return directory


def load_encoder() -> Encoder:
    """Download (or reuse) the pinned encoder and load it in float32 inference mode."""
    directory = verified_snapshot(
        str(ENCODING["model"]),
        str(ENCODING["revision"]),
        "pytorch_model.bin",
        str(ENCODING["weights_sha256"]),
    )
    # Transformers is untyped on the model image; the narrow protocols above describe
    # exactly the calls made here, so the import objects are cast at this boundary.
    auto_tokenizer = cast("Any", transformers.AutoTokenizer)
    auto_model = cast("Any", transformers.AutoModel)
    tokenizer = cast("Tokenizer", auto_tokenizer.from_pretrained(directory))
    model = cast(
        "EncoderModel",
        auto_model.from_pretrained(
            directory,
            dtype=cast("Any", torch).float32,
            use_safetensors=False,
            weights_only=True,
        ).eval(),
    )
    if model.config.hidden_size != ENCODING["dimension"]:
        raise ValueError("Unexpected BGE encoder dimension")
    return tokenizer, model


def load_reranker() -> Reranker:
    """Download (or reuse) the pinned reranker and load it in float32 inference mode."""
    directory = verified_snapshot(RERANKER, RERANKER_REVISION, "model.safetensors", RERANKER_WEIGHTS_SHA256)
    auto_tokenizer = cast("Any", transformers.AutoTokenizer)
    auto_classifier = cast("Any", transformers.AutoModelForSequenceClassification)
    tokenizer = cast("Tokenizer", auto_tokenizer.from_pretrained(directory))
    model = cast(
        "RerankModel",
        auto_classifier.from_pretrained(
            directory,
            dtype=cast("Any", torch).float32,
            use_safetensors=True,
        ).eval(),
    )
    return tokenizer, model


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Validate runtime versions, fix thread counts and load models in background threads."""
    # Torch and transformers ship without stubs on the model image; their version and
    # thread-pool attributes are read through one casted handle.
    torch_runtime = cast("Any", torch)
    transformers_runtime = cast("Any", transformers)
    if (
        torch_runtime.__version__.partition("+")[0] != ENCODING["torch"]
        or transformers_runtime.__version__ != ENCODING["transformers"]
    ):
        raise RuntimeError("Unexpected BGE runtime versions")
    torch_runtime.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    torch_runtime.set_num_interop_threads(1)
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
        Thread(
            target=initialize, args=("reranker", load_reranker), name="load-bge-reranker", daemon=True
        ).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
embedding_lock = Lock()
embedding_queue = BoundedSemaphore(4)
rerank_lock = Lock()


@app.get("/health")
def health() -> dict[str, str]:
    """Report whether the encoder and reranker threads have finished loading."""
    if app.state.encoder is None:
        raise HTTPException(503, "BGE encoder is loading")
    return {"embedding": "ready", "reranker": "ready" if app.state.reranker is not None else "unavailable"}


def _inference_mode() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Typed view of ``torch.inference_mode``, which ships without stubs on the model image."""
    return cast("Any", torch).inference_mode()


@app.post("/embeddings")
@_inference_mode()
def embeddings(request: EmbeddingRequest) -> dict[str, Any]:
    """Encode a batch of texts into L2-normalized CLS embeddings."""
    encoder = cast("Encoder | None", app.state.encoder)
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
                request.texts,
                padding=True,
                truncation=True,
                max_length=int(ENCODING["max_tokens"]),
                return_tensors="pt",
            )
            cls = model(**inputs).last_hidden_state[:, 0]
            functional = cast("Any", torch).nn.functional
            vectors = functional.normalize(cls, p=2, dim=1)
            return {"encoding": ENCODING, "vectors": vectors.tolist()}
        finally:
            embedding_lock.release()
    finally:
        embedding_queue.release()


@app.post("/rerank")
@_inference_mode()
def rerank(request: RerankRequest) -> dict[str, Any]:
    """Score each passage against the query in small batches under a single lock."""
    reranker = cast("Reranker | None", app.state.reranker)
    if reranker is None or not rerank_lock.acquire(blocking=False):
        raise HTTPException(503, "BGE reranker is unavailable or busy")
    try:
        tokenizer, model = reranker
        scores: list[float] = []
        for offset in range(0, len(request.passages), 4):
            passages = request.passages[offset : offset + 4]
            inputs = tokenizer(
                [request.query] * len(passages),
                passages,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            scores.extend(model(**inputs).logits.flatten().tolist())
        return {"model": RERANKER, "revision": RERANKER_REVISION, "scores": scores}
    finally:
        rerank_lock.release()
