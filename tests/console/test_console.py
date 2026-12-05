"""Tests for the console logic: warm-up timer, override limits, status view and cost summary."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from tests.console.fakes import DEPLOY_DEFAULTS, START, FakeBackend, FakeClock
from audio_console import BackendError, Console, ConsoleError
from audio_console.console import (
    GUARD_MINUTES,
    LOG_LIMIT,
    MAX_WARM_MINUTES,
    PHASE_BUSY,
    PHASE_OFF,
    PHASE_READY,
    PHASE_STARTING,
    phase_of,
    summarize_costs,
)

GPU_HOURLY_USD = 2.0


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def state() -> dict[str, Any]:
    return {}


@pytest.fixture
def console(backend: FakeBackend, state: dict[str, Any], clock: FakeClock) -> Console:
    return Console(
        backend, state, deploy_defaults=DEPLOY_DEFAULTS, gpu_hourly_usd=GPU_HOURLY_USD, clock=clock
    )


def test_warm_sets_min_containers_and_records_end_time(
    console: Console, backend: FakeBackend, state: dict[str, Any]
) -> None:
    settings = console.warm(30, "alice")

    assert settings["min_containers"] == 1
    assert backend.updates == [{"min_containers": 1}]
    assert state["warm"]["until"] == START + 30 * 60
    assert state["warm"]["by"] == "alice"
    assert state["log"][0]["action"] == "Warm up 1 GPU for 30 min"


def test_warm_above_max_raises_max_to_match(console: Console, backend: FakeBackend) -> None:
    settings = console.warm(30, "alice", containers=3)

    assert backend.updates == [{"min_containers": 3, "max_containers": 3}]
    assert settings["max_containers"] == 3


def test_warm_within_max_leaves_max_alone(console: Console, backend: FakeBackend) -> None:
    console.warm(30, "alice", containers=2)

    assert backend.updates == [{"min_containers": 2}]


@pytest.mark.parametrize("minutes", [0, MAX_WARM_MINUTES + 1, "30", None, True, 1.5])
def test_warm_rejects_bad_minutes(console: Console, backend: FakeBackend, minutes: Any) -> None:
    with pytest.raises(ConsoleError):
        console.warm(minutes, "alice")
    assert backend.updates == []


def test_reconcile_turns_off_after_the_timer_ends(
    console: Console, backend: FakeBackend, state: dict[str, Any], clock: FakeClock
) -> None:
    console.warm(15, "alice")
    clock.advance(14)
    assert console.reconcile()["min_containers"] == 1

    clock.advance(1)
    assert console.reconcile()["min_containers"] == 0
    assert backend.updates[-1] == {"min_containers": 0}
    assert "warm" not in state
    assert state["log"][0]["by"] == "timer"


def test_reconcile_adds_auto_off_to_override_set_elsewhere(
    console: Console, backend: FakeBackend, state: dict[str, Any], clock: FakeClock
) -> None:
    backend.current["min_containers"] = 1  # e.g. set with the CLI

    console.reconcile()
    assert state["warm"]["until"] == START + GUARD_MINUTES * 60

    clock.advance(GUARD_MINUTES)
    assert console.reconcile()["min_containers"] == 0


def test_reconcile_drops_timer_when_min_already_zero(
    console: Console, backend: FakeBackend, state: dict[str, Any]
) -> None:
    console.warm(30, "alice")
    backend.current["min_containers"] = None  # A deploy restored the default

    console.reconcile()
    assert "warm" not in state
    assert backend.updates == [{"min_containers": 1}]


def test_extend_moves_end_time_capped_at_maximum(
    console: Console, state: dict[str, Any], clock: FakeClock
) -> None:
    console.warm(MAX_WARM_MINUTES - 10, "alice")
    console.extend(30, "bob")
    assert state["warm"]["until"] == START + MAX_WARM_MINUTES * 60


def test_extend_without_warm_up_is_refused(console: Console) -> None:
    with pytest.raises(ConsoleError, match="No warm-up"):
        console.extend(30, "alice")


def test_turn_off_scales_to_zero_then_stops_running_gpus(
    console: Console, backend: FakeBackend, state: dict[str, Any]
) -> None:
    console.warm(30, "alice")
    backend.live_state["runners"] = 1

    result = console.turn_off("alice")

    assert result["settings"]["min_containers"] == 0
    assert result["stopped"] == 1
    assert backend.updates[-1] == {"min_containers": 0}  # Before the stop, so Modal does not replace it
    assert "warm" not in state
    assert state["log"][0]["action"] == "Turn off: stopped 1 GPU"


def test_turn_off_stops_gpu_started_by_a_request(console: Console, backend: FakeBackend) -> None:
    backend.live_state["runners"] = 2

    assert console.turn_off("alice")["stopped"] == 2
    assert backend.stopped == [2]


def test_turn_off_records_a_failed_stop(
    console: Console, backend: FakeBackend, state: dict[str, Any]
) -> None:
    console.warm(30, "alice")
    backend.fail_stop = True

    with pytest.raises(BackendError):
        console.turn_off("alice")
    assert backend.current["min_containers"] == 0
    assert "could not stop" in state["log"][0]["action"]


def test_turn_off_restores_max_raised_by_warm_up(console: Console, backend: FakeBackend) -> None:
    console.warm(30, "alice", containers=3)
    console.turn_off("alice")
    assert backend.current["max_containers"] == 2


def test_expired_warm_up_restores_max(console: Console, backend: FakeBackend, clock: FakeClock) -> None:
    console.warm(30, "alice", containers=3)
    clock.advance(31)
    console.reconcile()
    assert backend.current == {**backend.current, "min_containers": 0, "max_containers": 2}


def test_max_set_by_hand_during_warm_up_is_kept(console: Console, backend: FakeBackend) -> None:
    console.warm(30, "alice", containers=3)
    console.apply({"max_containers": 3}, "alice")
    console.turn_off("alice")
    assert backend.current["max_containers"] == 3


def test_health_failure_is_recorded(console: Console, backend: FakeBackend, state: dict[str, Any]) -> None:
    backend.fail = True
    with pytest.raises(BackendError):
        console.health("alice")
    assert state["log"][0]["action"].startswith("Endpoint check failed")


def test_apply_with_positive_min_requires_minutes(console: Console, backend: FakeBackend) -> None:
    with pytest.raises(ConsoleError, match="how long"):
        console.apply({"min_containers": 1}, "alice")
    assert backend.updates == []


def test_apply_positive_min_starts_timer(console: Console, state: dict[str, Any]) -> None:
    console.apply({"min_containers": 2, "scaledown_window": 120}, "alice", minutes=20)
    assert state["warm"]["containers"] == 2
    assert state["warm"]["until"] == START + 20 * 60


def test_apply_keeps_start_of_running_warm_up(
    console: Console, state: dict[str, Any], clock: FakeClock
) -> None:
    console.warm(30, "alice")
    clock.advance(10)
    console.apply({"min_containers": 2}, "alice", minutes=30)
    assert state["warm"]["since"] == START


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"min_containers": 4}, "between"),
        ({"max_containers": 0}, "between"),
        ({"scaledown_window": 5}, "between"),
        ({"gpu": 2}, "Unknown setting"),
        ({}, "No setting"),
        ({"min_containers": 2, "max_containers": 1}, "cannot exceed"),
    ],
)
def test_apply_rejects_invalid_changes(
    console: Console, backend: FakeBackend, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConsoleError, match=message):
        console.apply(changes, "alice", minutes=10)
    assert backend.updates == []


def test_status_reports_settings_warm_estimate_and_log(console: Console, clock: FakeClock) -> None:
    console.warm(60, "alice")
    clock.advance(30)

    status = console.status()

    assert status["phase"] == PHASE_STARTING
    assert status["settings"]["min_containers"] == 1
    assert status["deploy_defaults"] == DEPLOY_DEFAULTS
    assert status["warm"]["remaining_seconds"] == 30 * 60
    assert status["warm"]["estimated_cost_so_far"] == pytest.approx(GPU_HOURLY_USD / 2)
    assert status["warm"]["estimated_cost_to_end"] == pytest.approx(GPU_HOURLY_USD / 2)
    assert status["log"][0]["by"] == "alice"


def test_status_caches_stats_and_costs(console: Console, backend: FakeBackend, clock: FakeClock) -> None:
    console.status()
    console.status()
    assert (backend.stats_calls, backend.cost_calls) == (1, 2)  # Daily and hourly report

    clock.advance(2)  # Past the stats cache, inside the cost cache
    console.status()
    assert (backend.stats_calls, backend.cost_calls) == (2, 2)


def test_status_rejects_unknown_window(console: Console) -> None:
    with pytest.raises(ConsoleError, match="window"):
        console.status("30d")


def test_log_keeps_most_recent_entries(console: Console, state: dict[str, Any]) -> None:
    for _ in range(LOG_LIMIT + 5):
        console.turn_off("alice")
    assert len(state["log"]) == LOG_LIMIT


@pytest.mark.parametrize(
    ("min_containers", "live", "phase"),
    [
        (0, {"runners": 0, "starting": 0, "running_inputs": 0, "backlog": 0}, PHASE_OFF),
        (1, {"runners": 0, "starting": 0, "running_inputs": 0, "backlog": 0}, PHASE_STARTING),
        (0, {"runners": 0, "starting": 0, "running_inputs": 0, "backlog": 1}, PHASE_STARTING),
        (1, {"runners": 1, "starting": 1, "running_inputs": 0, "backlog": 0}, PHASE_STARTING),
        (1, {"runners": 1, "starting": 0, "running_inputs": 0, "backlog": 0}, PHASE_READY),
        (0, {"runners": 1, "starting": 0, "running_inputs": 1, "backlog": 0}, PHASE_BUSY),
    ],
)
def test_phase_of(min_containers: int, live: dict[str, int], phase: str) -> None:
    assert phase_of({"min_containers": min_containers}, live) == phase


def _row(start: float, cost: float, resource: str = "L40S") -> dict[str, Any]:
    return {"app": "audio-engine", "start": start, "cost": cost, "by_resource": {resource: cost}}


def test_summarize_costs_combines_days_and_todays_hours() -> None:
    now = datetime(2026, 11, 20, 6, 30, tzinfo=UTC).timestamp()
    today = datetime(2026, 11, 20, tzinfo=UTC).timestamp()
    daily = [
        _row(datetime(2026, 10, 31, tzinfo=UTC).timestamp(), 9.0),  # Last month
        _row(datetime(2026, 11, 3, tzinfo=UTC).timestamp(), 2.0),
        _row(datetime(2026, 11, 19, tzinfo=UTC).timestamp(), 1.0),
    ]
    hourly = [
        _row(today - 2 * 3600, 0.5),  # Yesterday evening: last 24 h, already in the daily row
        _row(today + 3600, 0.25, "CPU"),
    ]

    summary = summarize_costs(daily, hourly, now)

    entry = summary["apps"]["audio-engine"]
    assert entry["last_day"] == pytest.approx(0.75)
    assert entry["month"] == pytest.approx(3.25)
    assert entry["by_resource"] == pytest.approx({"L40S": 3.0, "CPU": 0.25})
    assert summary["total_month"] == pytest.approx(3.25)


def test_status_reads_costs_through_daily_and_hourly_reports(console: Console, backend: FakeBackend) -> None:
    backend.cost_rows["h"].append(_row(START - 3600, 0.4))
    costs = console.status()["costs"]
    assert costs["total_last_day"] == pytest.approx(0.4)


def test_status_reports_cost_error_without_failing(
    console: Console, backend: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(since: datetime, resolution: str) -> list[dict[str, Any]]:
        raise BackendError("Could not read the billing report: PermissionDeniedError")

    monkeypatch.setattr(backend, "costs", failing)
    status = console.status()
    assert status["costs"] == {"error": "Could not read the billing report: PermissionDeniedError"}
    assert status["phase"] == PHASE_OFF


# ----- GPU cap (MAX_GPUS) -----


@pytest.fixture
def one_gpu_console(backend: FakeBackend, state: dict[str, Any], clock: FakeClock) -> Console:
    return Console(
        backend, state, deploy_defaults=DEPLOY_DEFAULTS, gpu_hourly_usd=GPU_HOURLY_USD, max_gpus=1, clock=clock
    )


def test_max_gpus_caps_the_limits_in_status(one_gpu_console: Console) -> None:
    limits = one_gpu_console.status()["limits"]

    assert limits["min_containers"] == [0, 1]
    assert limits["max_containers"] == [1, 1]
    assert limits["scaledown_window"] == [10, 1800]


def test_max_gpus_refuses_a_bigger_warm_up(one_gpu_console: Console, backend: FakeBackend) -> None:
    with pytest.raises(ConsoleError, match="between 1 and 1"):
        one_gpu_console.warm(30, "alice", containers=2)
    assert backend.updates == []


def test_max_gpus_refuses_a_higher_ceiling(one_gpu_console: Console, backend: FakeBackend) -> None:
    with pytest.raises(ConsoleError, match="max_containers must be between 1 and 1"):
        one_gpu_console.apply({"max_containers": 2}, "alice")
    assert backend.updates == []


def test_max_gpus_allows_one_gpu(one_gpu_console: Console, backend: FakeBackend) -> None:
    one_gpu_console.warm(30, "alice")

    assert backend.updates == [{"min_containers": 1}]


@pytest.mark.parametrize("value", [0, 4, True, "1"])
def test_max_gpus_must_be_in_range(
    backend: FakeBackend, state: dict[str, Any], clock: FakeClock, value: Any
) -> None:
    with pytest.raises(ValueError, match="max_gpus"):
        Console(backend, state, deploy_defaults=DEPLOY_DEFAULTS, gpu_hourly_usd=1.0, max_gpus=value, clock=clock)
