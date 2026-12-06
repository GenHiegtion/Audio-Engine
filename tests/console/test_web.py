"""Tests for the console HTTP layer: sign-in, sessions, the POST header guard, routes and errors."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.console.fakes import DEPLOY_DEFAULTS, FakeBackend, FakeClock
from audio_console import Console, create_console_app
from audio_console.web import MAX_FAILURES, SESSION_COOKIE, SESSION_SECONDS

USER = "tester"
PASSWORD = "correct-horse-battery"  # Synthetic test credential
POST_HEADERS = {"X-Console": "1"}
BASE_URL = "https://testserver"  # The session cookie is Secure


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _client(backend: FakeBackend, clock: FakeClock, password: str | None = PASSWORD) -> TestClient:
    console = Console(backend, {}, deploy_defaults=DEPLOY_DEFAULTS, gpu_hourly_usd=2.0, clock=clock)
    return TestClient(create_console_app(console, USER, password, clock=clock), base_url=BASE_URL)


def _login(client: TestClient, user: str = USER, password: str = PASSWORD) -> Any:
    return client.post("/api/login", json={"username": user, "password": password}, headers=POST_HEADERS)


@pytest.fixture
def guest(backend: FakeBackend, clock: FakeClock) -> TestClient:
    return _client(backend, clock)


@pytest.fixture
def client(guest: TestClient) -> TestClient:
    assert _login(guest).status_code == 200
    return guest


def _post(client: TestClient, path: str, body: Any) -> Any:
    return client.post(path, json=body, headers=POST_HEADERS)


def test_page_without_session_shows_sign_in_form(guest: TestClient) -> None:
    response = guest.get("/")
    assert response.status_code == 200
    assert 'id="form"' in response.text
    assert "www-authenticate" not in response.headers
    assert response.headers["cache-control"] == "no-store"


def test_api_without_session_is_refused(guest: TestClient) -> None:
    assert guest.get("/api/status").status_code == 401


def test_sign_in_sets_strict_http_only_cookie(guest: TestClient) -> None:
    cookie = _login(guest).headers["set-cookie"].lower()
    assert cookie.startswith(SESSION_COOKIE)
    assert "httponly" in cookie
    assert "secure" in cookie
    assert "samesite=strict" in cookie


def test_page_is_served_after_sign_in(client: TestClient) -> None:
    response = client.get("/")
    assert "<title>Audio Engine Console</title>" in response.text
    assert 'id="strip"' in response.text


@pytest.mark.parametrize(("user", "password"), [(USER, "wrong-password-123"), ("someone", PASSWORD)])
def test_wrong_credentials_are_rejected(guest: TestClient, user: str, password: str) -> None:
    assert _login(guest, user, password).status_code == 401
    assert guest.get("/api/status").status_code == 401


def test_sign_in_pauses_after_repeated_failures(guest: TestClient, clock: FakeClock) -> None:
    for _ in range(MAX_FAILURES):
        _login(guest, password="wrong-password-123")

    blocked = _login(guest)
    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers

    clock.advance(6)
    assert _login(guest).status_code == 200


def test_session_expires(client: TestClient, clock: FakeClock) -> None:
    clock.advance(SESSION_SECONDS // 60 + 1)
    assert client.get("/api/status").status_code == 401


def test_forged_cookie_is_rejected(guest: TestClient, clock: FakeClock) -> None:
    guest.cookies.set(SESSION_COOKIE, f"{int(clock()) + 3600}.{'0' * 64}")
    assert guest.get("/api/status").status_code == 401


def test_changing_password_ends_sessions(client: TestClient, backend: FakeBackend, clock: FakeClock) -> None:
    other = _client(backend, clock, password="another-long-password")
    other.cookies = client.cookies
    assert other.get("/api/status").status_code == 401


def test_logout_clears_session(client: TestClient) -> None:
    assert _post(client, "/api/logout", {}).status_code == 200
    assert client.get("/api/status").status_code == 401


@pytest.mark.parametrize("password", [None, "", "short"])
def test_missing_or_short_password_fails_closed(
    backend: FakeBackend, clock: FakeClock, password: str | None
) -> None:
    client = _client(backend, clock, password)
    assert _login(client, password=password or "").status_code == 503
    assert client.get("/api/status").status_code == 503


def test_login_without_console_header_is_refused(guest: TestClient) -> None:
    response = guest.post("/api/login", json={"username": USER, "password": PASSWORD})
    assert response.status_code == 403


def test_post_without_console_header_is_refused(client: TestClient, backend: FakeBackend) -> None:
    response = client.post("/api/warm", json={"minutes": 30})
    assert response.status_code == 403
    assert backend.updates == []


def test_status_returns_snapshot(client: TestClient) -> None:
    response = client.get("/api/status", params={"window": "1h"})
    assert response.status_code == 200
    body = response.json()
    assert body["phase"] == "off"
    assert body["window"] == "1h"
    assert body["stats"]["seconds"] == 3600


def test_warm_then_turn_off(client: TestClient, backend: FakeBackend) -> None:
    assert _post(client, "/api/warm", {"minutes": 30}).json()["settings"]["min_containers"] == 1
    assert client.get("/api/status").json()["warm"]["by"] == USER
    assert _post(client, "/api/turn-off", {}).json()["settings"]["min_containers"] == 0
    assert backend.updates == [{"min_containers": 1}, {"min_containers": 0}]


def test_autoscaler_change(client: TestClient, backend: FakeBackend) -> None:
    response = _post(client, "/api/autoscaler", {"settings": {"scaledown_window": 120}})
    assert response.status_code == 200
    assert backend.current["scaledown_window"] == 120


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/warm", {"minutes": 0}),
        ("/api/warm", [1, 2]),
        ("/api/extend", {"minutes": 10}),
        ("/api/autoscaler", {"settings": {"min_containers": 1}}),
        ("/api/autoscaler", {"settings": "min=1"}),
    ],
)
def test_invalid_requests_return_400(client: TestClient, path: str, body: Any) -> None:
    response = _post(client, path, body)
    assert response.status_code == 400
    assert "error" in response.json()


def test_backend_failure_returns_502(client: TestClient, backend: FakeBackend) -> None:
    backend.fail = True
    response = client.get("/api/status")
    assert response.status_code == 502
    assert response.json() == {"error": "Could not reach Modal: NotFoundError"}


def test_health_not_configured_returns_404(client: TestClient) -> None:
    assert _post(client, "/api/health", {}).status_code == 404


def test_health_returns_endpoint_body(client: TestClient, backend: FakeBackend) -> None:
    backend.health_result = {"status": "ok", "runtime": {"gpu_name": "NVIDIA L40S"}, "elapsed_seconds": 0.2}
    assert _post(client, "/api/health", {}).json()["runtime"]["gpu_name"] == "NVIDIA L40S"
