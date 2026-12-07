"""GigaChat OAuth token cache shared by the service and experiments."""

import asyncio
import time
from uuid import uuid4

from app.llm.transport import LLMTransport

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
SCOPE = "GIGACHAT_API_PERS"
REFRESH_MARGIN = 30.0


class GigaChatOAuth:
    def __init__(self, transport: LLMTransport, key: str, *, scope: str = SCOPE) -> None:
        self.transport = transport
        self.key = key
        self.scope = scope
        self._token = ""
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    async def access_token(self) -> str:
        if self._token and self._expires_at > time.time() + REFRESH_MARGIN:
            return self._token
        async with self._lock:
            # A concurrent caller may have refreshed while this one waited.
            if self._token and self._expires_at > time.time() + REFRESH_MARGIN:
                return self._token
            response = await self.transport.post(
                OAUTH_URL,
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
