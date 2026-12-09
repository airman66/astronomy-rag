"""Start and close the catalogue and outbound clients of the live API."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from app.catalog import storage
from app.catalog.release import verify_release
from app.runtime.readiness import SemanticReadiness

CLIENT_CLOSE_TIMEOUT = 5.0
log = logging.getLogger("uvicorn.error")


def _method(instance: object, name: str) -> Callable[..., Any] | None:
    # Type lookup avoids treating fabricated Mock attributes as lifecycle hooks.
    method: object = getattr(type(instance), name, None)
    return method if callable(method) else None


@asynccontextmanager
async def service_lifetime(release: Path | None, client: object) -> AsyncGenerator[SemanticReadiness, None]:
    """Verify the pinned release, start readiness, and close the active generation."""
    index_allowed = True
    if release is not None:
        index_allowed = await asyncio.to_thread(verify_release, release, allow_unavailable_index=True)
        if not index_allowed:
            log.warning("Published index is unavailable; catalogue reads remain enabled")
    started = time.perf_counter()
    cold_start = not storage.DB.exists()
    await asyncio.to_thread(storage.ensure_database, True)
    action = "verification" if storage.READ_ONLY else "initial build" if cold_start else "check/rebuild"
    log.info("Catalogue %s completed in %.2f seconds", action, time.perf_counter() - started)
    readiness = SemanticReadiness(index_allowed=index_allowed)
    try:
        prepare = _method(client, "prepare")
        if prepare is not None:
            prepare(client)
        readiness.start()
        yield readiness
    finally:
        await asyncio.to_thread(readiness.close)
        close = _method(client, "aclose")
        if close is not None:
            try:
                await asyncio.wait_for(close(client), timeout=CLIENT_CLOSE_TIMEOUT)
            except TimeoutError:
                log.warning("LLM client did not close within %.1f seconds", CLIENT_CLOSE_TIMEOUT)
