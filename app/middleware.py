import time
from threading import Lock

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .gateway import Decision, Policy, event


class RequestLimits:
    """Bound streamed bodies and per-peer requests before FastAPI parses JSON."""

    def __init__(self, app: ASGIApp, policy: Policy):
        self.app = app
        self.policy = policy
        self.clients: dict[str, int] = {}
        self.window = 0
        self.lock = Lock()

    def _admit(self, peer: str) -> bool:
        with self.lock:
            window = int(time.monotonic() // 60)
            if self.window != window:
                self.clients.clear()
                self.window = window
            if peer not in self.clients and len(self.clients) >= 4096:
                return False
            self.clients[peer] = self.clients.get(peer, 0) + 1
            return self.clients[peer] <= self.policy.requests_per_minute

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope, receive)
        body = bytearray()
        if not self._admit(request.client.host if request.client else "unknown"):
            status, reason = 429, "rate"
        else:
            async for piece in request.stream():
                if len(body) + len(piece) > self.policy.body_bytes:
                    break
                body.extend(piece)
            else:
                delivered = False

                async def replay() -> dict:
                    nonlocal delivered
                    if delivered:
                        return await receive()
                    delivered = True
                    return {"type": "http.request", "body": bytes(body)}

                return await self.app(scope, replay, send)
            status, reason = 413, "size"
        event("http", Decision("block", "", reason, "high"), self.policy)
        await JSONResponse({"detail": reason}, status_code=status)(scope, receive, send)
