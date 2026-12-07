"""Optional API key authentication (`METEO_API_KEY`).

Authentication is opt-in: if `METEO_API_KEY` is unset, empty, or whitespace-only,
all routes remain open so private/local callers (such as `vigie-api`) can connect
without credentials. When `METEO_API_KEY` is configured, protected routes accept
`X-API-Key: <key>` or `Authorization: Bearer <key>`, while `PUBLIC_PATHS`
(`/v1/health`, `/metrics`, `/docs`, `/redoc`, `/openapi.json`) and `OPTIONS` preflight
requests stay exempt. Missing or invalid credentials return an RFC 9457 `401`
response with `redact_secret` applied to `instance`.
"""

import hmac

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import Settings, redact_secret
from app.models import ProblemDetail

PUBLIC_PATHS = {"/v1/health", "/metrics", "/docs", "/redoc", "/openapi.json"}


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Validate API keys on protected routes when `METEO_API_KEY` is non-empty."""

    def __init__(self, app, settings: Settings) -> None:
        super().__init__(app)
        self._settings = settings

    async def dispatch(self, request: Request, call_next):
        if self._settings.api_key is None:
            return await call_next(request)

        expected = self._settings.api_key.get_secret_value().strip()
        if not expected or request.url.path in PUBLIC_PATHS or request.method == "OPTIONS":
            return await call_next(request)

        provided = request.headers.get("X-API-Key")
        if not provided:
            auth = request.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()

        if not provided or not hmac.compare_digest(provided, expected):
            problem = ProblemDetail(
                type="https://httpstatuses.com/401",
                title="Unauthorized",
                status=401,
                detail="Clé API manquante ou invalide (X-API-Key ou Authorization: Bearer).",
                instance=redact_secret(str(request.url.path), self._settings),
            )
            return JSONResponse(
                status_code=401,
                content=problem.model_dump(),
                media_type="application/problem+json",
            )

        return await call_next(request)
