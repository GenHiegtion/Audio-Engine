"""In-memory stand-ins for the deployed GPU app and the clock, shared by the console tests."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from audio_console import BackendError

DEPLOY_DEFAULTS = {"min_containers": 0, "max_containers": 2, "scaledown_window": 30, "buffer_containers": 0}
START = 1_800_000_000.0


class FakeClock:
    """A clock the test moves forward by hand."""

    def __init__(self, now: float = START) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, minutes: float) -> None:
        self.now += minutes * 60


class FakeBackend:
    """A GPU app whose autoscaler settings live in memory. ``fail`` makes every call raise."""

    def __init__(self) -> None:
        self.current: dict[str, int | None] = {
            "min_containers": None,
            "max_containers": 2,
            "scaledown_window": 30,
            "buffer_containers": None,
        }
        self.updates: list[dict[str, int]] = []
        self.live_state = {"runners": 0, "starting": 0, "running_inputs": 0, "backlog": 0}
        self.cost_rows: dict[str, list[dict[str, Any]]] = {"d": [], "h": []}
        self.stats_calls = 0
        self.cost_calls = 0
        self.health_result: dict[str, Any] | None = None
        self.stopped: list[int] = []
        self.fail = False
        self.fail_stop = False

    def _check(self) -> None:
        if self.fail:
            raise BackendError("Could not reach Modal: NotFoundError")

    def settings(self) -> dict[str, int | None]:
        self._check()
        return dict(self.current)

    def update(self, **changes: int) -> dict[str, int | None]:
        self._check()
        self.updates.append(changes)
        self.current.update(changes)
        return dict(self.current)

    def live(self) -> dict[str, int]:
        self._check()
        return dict(self.live_state)

    def stats(self, seconds: int) -> dict[str, Any]:
        self._check()
        self.stats_calls += 1
        return {
            "inputs": {"success": 3, "failure": 0, "timeout": 0, "running": 0},
            "containers": {"started": 1, "errors": 0, "creating": 0, "total": 1},
            "input_percentiles": {},
            "container_percentiles": {},
            "seconds": seconds,
        }

    def costs(self, since: datetime, resolution: str) -> list[dict[str, Any]]:
        self._check()
        self.cost_calls += 1
        return [row for row in self.cost_rows[resolution] if row["start"] >= since.timestamp()]

    def health(self) -> dict[str, Any] | None:
        self._check()
        return self.health_result

    def stop_containers(self) -> int:
        self._check()
        if self.fail_stop:
            raise BackendError("Could not stop the GPU containers: GRPCError")
        count = self.live_state["runners"]
        self.stopped.append(count)
        self.live_state = {**self.live_state, "runners": 0, "starting": 0}
        return count
