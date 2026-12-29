"""Bound the request envelope for URL analysis before JSON decoding."""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# A 2,048-character URL takes at most 24,576 bytes as ASCII JSON escapes
# (12 bytes per non-BMP character). Allow that representation plus envelope.
MAX_ANALYSIS_BODY_BYTES = 32 * 1024
INVALID_ANALYSIS_DETAIL = "Invalid URL or incompatible model configuration."


def is_analysis_request(scope: Scope) -> bool:
    if scope["type"] != "http" or scope["method"] != "POST":
        return False
    path = scope["path"]
    root = scope.get("root_path", "").rstrip("/")
    if root and path.startswith(root + "/"):
        path = path[len(root):]
    return path in ("/api/v1/analyze", "/api/v1/analyze/")


class AnalysisBodyLimit:
    """ASGI middleware; enforce the actual bytes, including streamed bodies.

    This is not a request-rate limit or a cap on server/transport memory.
    Only the analysis POST is bounded; CORS remains outside this middleware.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not is_analysis_request(scope):
            await self.app(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_ANALYSIS_BODY_BYTES:
                response = JSONResponse({"detail": "Request body too large."}, status_code=413)
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)
