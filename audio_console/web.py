"""HTTP layer of the test console: a sign-in page, the console page, and the JSON API behind it.

Signing in sets a session cookie: an expiry time signed with a key derived from the console
password, so changing the password ends every session. The cookie is ``SameSite=Strict`` and every
POST must also carry the ``X-Console`` header, which another site cannot add without a CORS
preflight the app never grants.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import time
from collections import deque
from collections.abc import Callable
from importlib import resources
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from audio_console.console import DEFAULT_WINDOW, BackendError, Console, ConsoleError

log = logging.getLogger(__name__)

MIN_PASSWORD_LENGTH = 12
POST_HEADER = "X-Console"
NO_STORE = {"Cache-Control": "no-store"}
SESSION_COOKIE = "console_session"
SESSION_SECONDS = 7 * 86400
# Failed sign-ins allowed per window before sign-in pauses; one owner, so the count is app-wide
MAX_FAILURES = 5
FAILURE_WINDOW_SECONDS = 300


class _AuthError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class _SignInThrottle:
    """Counts recent failed sign-ins and pauses sign-in after too many."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._failures: deque[float] = deque()

    def _prune(self) -> None:
        cutoff = self._clock() - FAILURE_WINDOW_SECONDS
        while self._failures and self._failures[0] <= cutoff:
            self._failures.popleft()

    def retry_after(self) -> int:
        """Seconds until sign-in is allowed again, 0 when it is allowed now."""
        self._prune()
        if len(self._failures) < MAX_FAILURES:
            return 0
        return max(1, int(self._failures[0] + FAILURE_WINDOW_SECONDS - self._clock()) + 1)

    def fail(self) -> None:
        self._failures.append(self._clock())

    def reset(self) -> None:
        self._failures.clear()


def _asset(name: str) -> str:
    return resources.files("audio_console").joinpath(name).read_text(encoding="utf-8")


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status, headers={**NO_STORE, **(headers or {})})


async def _json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except ValueError as err:
        raise ConsoleError("Request body must be a JSON object") from err
    if not isinstance(payload, dict):
        raise ConsoleError("Request body must be a JSON object")
    return payload


def create_console_app(
    console: Console, username: str, password: str | None, clock: Callable[[], float] = time.time
) -> FastAPI:
    """Return the console app. Without a password of at least 12 characters sign-in fails closed."""
    app = FastAPI(title="Audio Engine console", docs_url=None, redoc_url=None, openapi_url=None)
    configured = bool(password) and len(password) >= MIN_PASSWORD_LENGTH
    if not configured:
        log.error(
            "Console password missing or shorter than %d characters; refusing sign-in", MIN_PASSWORD_LENGTH
        )
    key = hashlib.sha256(b"console-session\0" + (password or "").encode()).digest()
    throttle = _SignInThrottle(clock)

    def sign(expires: int) -> str:
        return hmac.new(key, f"{username}\0{expires}".encode(), hashlib.sha256).hexdigest()

    def session_valid(token: str | None) -> bool:
        if not (configured and token):
            return False
        expires_text, _, signature = token.partition(".")
        if not expires_text.isdigit() or int(expires_text) <= clock():
            return False
        return secrets.compare_digest(signature, sign(int(expires_text)))

    def check_post_header(request: Request) -> None:
        if request.method == "POST" and request.headers.get(POST_HEADER) != "1":
            raise _AuthError(403, f"Missing {POST_HEADER} header")

    def actor(request: Request) -> str:
        if not configured:
            raise _AuthError(503, "Console password is not configured")
        if not session_valid(request.cookies.get(SESSION_COOKIE)):
            raise _AuthError(401, "Sign in required")
        check_post_header(request)
        return username

    @app.exception_handler(_AuthError)
    async def _auth_error(_: Request, err: _AuthError) -> JSONResponse:
        return _error(err.status, err.message)

    @app.exception_handler(ConsoleError)
    async def _console_error(_: Request, err: ConsoleError) -> JSONResponse:
        return _error(400, str(err))

    @app.exception_handler(BackendError)
    async def _backend_error(_: Request, err: BackendError) -> JSONResponse:
        return _error(502, str(err))

    @app.get("/", response_class=HTMLResponse)
    async def page(request: Request) -> HTMLResponse:
        signed_in = session_valid(request.cookies.get(SESSION_COOKIE))
        return HTMLResponse(_asset("page.html" if signed_in else "login.html"), headers=NO_STORE)

    @app.post("/api/login")
    async def login(request: Request) -> JSONResponse:
        check_post_header(request)
        if not configured:
            raise _AuthError(503, "Console password is not configured")
        wait = throttle.retry_after()
        if wait:
            return _error(429, f"Too many failed sign-ins; try again in {wait} s", {"Retry-After": str(wait)})
        body = await _json_object(request)
        given_user, given_password = body.get("username"), body.get("password")
        if not (isinstance(given_user, str) and isinstance(given_password, str)):
            raise ConsoleError("username and password are required")
        user_ok = secrets.compare_digest(given_user.encode(), username.encode())
        pass_ok = secrets.compare_digest(given_password.encode(), (password or "").encode())
        if not (user_ok and pass_ok):
            throttle.fail()
            log.warning("Rejected console sign-in")
            raise _AuthError(401, "Wrong username or password")
        throttle.reset()
        expires = int(clock()) + SESSION_SECONDS
        response = JSONResponse({"signed_in": True}, headers=NO_STORE)
        response.set_cookie(
            SESSION_COOKIE,
            f"{expires}.{sign(expires)}",
            max_age=SESSION_SECONDS,
            httponly=True,
            secure=True,
            samesite="strict",
        )
        log.info("Console sign-in")
        return response

    @app.post("/api/logout")
    async def logout(request: Request) -> JSONResponse:
        check_post_header(request)
        response = JSONResponse({"signed_in": False}, headers=NO_STORE)
        response.delete_cookie(SESSION_COOKIE, httponly=True, secure=True, samesite="strict")
        return response

    @app.get("/api/status")
    async def status(window: str = DEFAULT_WINDOW, _: str = Depends(actor)) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(console.status, window), headers=NO_STORE)

    @app.post("/api/warm")
    async def warm(request: Request, who: str = Depends(actor)) -> JSONResponse:
        body = await _json_object(request)
        settings = await run_in_threadpool(console.warm, body.get("minutes"), who, body.get("containers", 1))
        return JSONResponse({"settings": settings}, headers=NO_STORE)

    @app.post("/api/extend")
    async def extend(request: Request, who: str = Depends(actor)) -> JSONResponse:
        body = await _json_object(request)
        warm_state = await run_in_threadpool(console.extend, body.get("minutes"), who)
        return JSONResponse({"warm": warm_state}, headers=NO_STORE)

    @app.post("/api/turn-off")
    async def turn_off(who: str = Depends(actor)) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(console.turn_off, who), headers=NO_STORE)

    @app.post("/api/autoscaler")
    async def autoscaler(request: Request, who: str = Depends(actor)) -> JSONResponse:
        body = await _json_object(request)
        changes = body.get("settings")
        if not isinstance(changes, dict):
            raise ConsoleError("settings must be an object")
        settings = await run_in_threadpool(console.apply, changes, who, body.get("minutes"))
        return JSONResponse({"settings": settings}, headers=NO_STORE)

    @app.post("/api/health")
    async def health(who: str = Depends(actor)) -> JSONResponse:
        result = await run_in_threadpool(console.health, who)
        if result is None:
            return _error(404, "Endpoint URL is not configured (AUDIO_ENGINE_URL)")
        return JSONResponse(result, headers=NO_STORE)

    return app
