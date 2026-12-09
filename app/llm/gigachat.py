"""GigaChat OAuth token cache shared by the service and experiments."""

import asyncio
import threading
import time
from uuid import uuid4

from httpx import Response

from app.llm.profiles import GIGACHAT_OAUTH_URL, GIGACHAT_SCOPE
from app.llm.transport import LLMTransport

OAUTH_URL = GIGACHAT_OAUTH_URL
SCOPE = GIGACHAT_SCOPE
REFRESH_MARGIN = 30.0


def _read_token(response: Response) -> tuple[str, float]:
    response.raise_for_status()
    body = response.json()
    token, expires_at = body["access_token"], body["expires_at"]
    if not isinstance(token, str) or not token or type(expires_at) is not int:
        raise ValueError("Invalid GigaChat OAuth response")
    # The API reports milliseconds in production and seconds in fixtures.
    return token, expires_at / 1000 if expires_at > 10**11 else expires_at


def _usable(token: tuple[str, float] | None) -> str | None:
    return token[0] if token and token[1] > time.time() + REFRESH_MARGIN else None


class GigaChatOAuth:
    """Cached GigaChat access token, refreshed once for concurrent callers."""

    def __init__(
        self,
        transport: LLMTransport,
        key: str,
        *,
        scope: str = SCOPE,
        url: str = OAUTH_URL,
    ) -> None:
        """Initialize the giga chat oauth with its configured dependencies."""
        self.transport = transport
        self.key = key
        self.scope = scope
        self.url = url or OAUTH_URL
        self._async_token: tuple[str, float] | None = None
        self._sync_token: tuple[str, float] | None = None
        self._async_lock = asyncio.Lock()
        self._sync_lock = threading.Lock()

    async def access_token(self) -> str:
        """Return a cached access token or refresh it under the async lock."""
        async with self._async_lock:
            if token := _usable(self._async_token):
                return token
            response = await self.transport.post(
                self.url, headers=self._headers(), data={"scope": self.scope}
            )
            self._async_token = _read_token(response)
            return self._async_token[0]

    def access_token_sync(self) -> str:
        """Refresh through the synchronous HTTP pool and share the token across workers."""
        with self._sync_lock:
            if token := _usable(self._sync_token):
                return token
            response = self.transport.post_sync(self.url, headers=self._headers(), data={"scope": self.scope})
            self._sync_token = _read_token(response)
            return self._sync_token[0]

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Basic {self.key}",
            "RqUID": str(uuid4()),
            "Accept": "application/json",
        }
