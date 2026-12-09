"""GigaChat OAuth token cache shared by the service and experiments."""

import asyncio
import time
from uuid import uuid4

from app.llm.profiles import GIGACHAT_OAUTH_URL, GIGACHAT_SCOPE
from app.llm.transport import LLMTransport

OAUTH_URL = GIGACHAT_OAUTH_URL
SCOPE = GIGACHAT_SCOPE
REFRESH_MARGIN = 30.0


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
        self._token = ""
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    async def access_token(self) -> str:
        """Return a cached access token or refresh it under the async lock."""
        if self._token and self._expires_at > time.time() + REFRESH_MARGIN:
            return self._token
        async with self._lock:
            # A concurrent caller may have refreshed while this one waited.
            if self._token and self._expires_at > time.time() + REFRESH_MARGIN:
                return self._token
            response = await self.transport.post(
                self.url,
                headers={
                    "Authorization": f"Basic {self.key}",
                    "RqUID": str(uuid4()),
                    "Accept": "application/json",
                },
                data={"scope": self.scope},
            )
            response.raise_for_status()
            body = response.json()
            token, expires_at = body["access_token"], body["expires_at"]
            if not isinstance(token, str) or not token or type(expires_at) is not int:
                raise ValueError("Invalid GigaChat OAuth response")
            self._token = token
            # The API reports milliseconds in production and seconds in fixtures.
            self._expires_at = expires_at / 1000 if expires_at > 10**11 else expires_at
            return token
