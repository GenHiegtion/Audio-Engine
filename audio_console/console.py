"""Console logic: the warm-up timer, checked autoscaler overrides and the status snapshot.

A warm-up raises ``min_containers`` on the GPU app and records when it must end. ``reconcile``
returns the app to zero once that time passes; ``modal_console`` calls it on a schedule and on
every status read, so a forgotten warm-up cannot keep a GPU running.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Protocol

log = logging.getLogger(__name__)

WARM_KEY = "warm"
LOG_KEY = "log"
LOG_LIMIT = 30

MAX_WARM_MINUTES = 240
# Auto-off for a min_containers override set outside the console (CLI, SDK)
GUARD_MINUTES = 60
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600

# Bounds for manual overrides: a cost guard, tighter than what Modal accepts
LIMITS: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "min_containers": (0, 3),
        "max_containers": (1, 3),
        "scaledown_window": (10, 1800),
        "buffer_containers": (0, 1),
    }
)
SETTING_NAMES = tuple(LIMITS)

# Modal rejects stats ranges of 7 days or more
STATS_WINDOWS: Mapping[str, int] = MappingProxyType({"1h": 3600, "24h": 86400, "7d": 7 * 86400 - 3600})
DEFAULT_WINDOW = "24h"
STATS_CACHE_SECONDS = 60
COST_CACHE_SECONDS = 15 * 60
COST_DAY_SECONDS = 86400

PHASE_OFF = "off"
PHASE_STARTING = "starting"
PHASE_READY = "ready"
PHASE_BUSY = "busy"


class ConsoleError(ValueError):
    """A request the console refuses: out-of-range value, unknown setting, nothing to extend."""


class BackendError(RuntimeError):
    """The deployed app could not be read or changed."""


class StateStore(Protocol):
    """The subset of ``dict`` (and ``modal.Dict``) the console uses for shared state."""

    def get(self, key: str, default: Any = None) -> Any: ...

    def __setitem__(self, key: str, value: Any) -> None: ...

    def pop(self, key: str, default: Any = None) -> Any: ...


class ScalingBackend(Protocol):
    """Access to the deployed GPU app. Every method raises ``BackendError`` on failure."""

    def settings(self) -> dict[str, int | None]:
        """Current autoscaler settings, overrides included."""
        ...

    def update(self, **changes: int) -> dict[str, int | None]:
        """Override autoscaler settings; return the settings in effect afterwards."""
        ...

    def live(self) -> dict[str, int]:
        """Containers and inputs right now: ``runners``, ``starting``, ``running_inputs``, ``backlog``."""
        ...

    def stats(self, seconds: int) -> dict[str, Any]:
        """Request and container counts and percentiles over the last ``seconds``."""
        ...

    def costs(self, since: datetime, resolution: str) -> list[dict[str, Any]]:
        """Billed rows since ``since`` per day (``"d"``) or hour (``"h"``, at most 7 days back).

        Each row has ``app``, ``start`` (epoch seconds), ``cost`` and ``by_resource``. A partial
        last interval is left out.
        """
        ...

    def health(self) -> dict[str, Any] | None:
        """``GET /health`` on the endpoint, or ``None`` when no endpoint is configured."""
        ...

    def stop_containers(self) -> int:
        """Stop every running GPU container, letting each finish its current request; return the count."""
        ...


def limits_for(max_gpus: int) -> dict[str, tuple[int, int]]:
    """``LIMITS`` with both container counts capped at ``max_gpus``."""
    top = LIMITS["max_containers"][1]
    if isinstance(max_gpus, bool) or not isinstance(max_gpus, int) or not 1 <= max_gpus <= top:
        raise ValueError(f"max_gpus must be an integer between 1 and {top}")
    capped = ("min_containers", "max_containers")
    return {
        name: (low, min(high, max_gpus) if name in capped else high) for name, (low, high) in LIMITS.items()
    }


def normalize_settings(settings: Mapping[str, int | None]) -> dict[str, int | None]:
    """Modal reports an unset minimum or buffer as ``None``; both mean 0."""
    result = dict(settings)
    for name in ("min_containers", "buffer_containers"):
        if result.get(name) is None:
            result[name] = 0
    return result


def _gpus(count: int) -> str:
    return f"{count} GPU" if count == 1 else f"{count} GPUs"


def _check_int(name: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConsoleError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ConsoleError(f"{name} must be between {low} and {high}")
    return value


def phase_of(settings: Mapping[str, int | None], live: Mapping[str, int]) -> str:
    """One word for the app's state: off, starting, ready (idle and warm) or busy."""
    ready = live["runners"] - live["starting"]
    if ready > 0:
        return PHASE_BUSY if live["running_inputs"] > 0 else PHASE_READY
    wants_container = (settings.get("min_containers") or 0) > 0 or live["backlog"] > 0
    if live["runners"] > 0 or wants_container:
        return PHASE_STARTING
    return PHASE_OFF


def _month_and_day_start(now: float) -> tuple[datetime, datetime]:
    today = datetime.fromtimestamp(now, UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return today.replace(day=1), today


def summarize_costs(
    daily_rows: list[dict[str, Any]], hourly_rows: list[dict[str, Any]], now: float
) -> dict[str, Any]:
    """Cost per app over the last 24 hours and this month (UTC), with the month's resource breakdown.

    The month adds complete days before today to today's complete hours, since Modal caps hourly
    reports at 7 days and leaves today out of a daily one.
    """
    month_start, today_start = (moment.timestamp() for moment in _month_and_day_start(now))
    apps: dict[str, dict[str, Any]] = {}

    def entry(app: str) -> dict[str, Any]:
        return apps.setdefault(app, {"last_day": 0.0, "month": 0.0, "by_resource": {}})

    def add_to_month(row: dict[str, Any]) -> None:
        target = entry(row["app"])
        target["month"] += row["cost"]
        for resource, cost in row["by_resource"].items():
            target["by_resource"][resource] = target["by_resource"].get(resource, 0.0) + cost

    for row in daily_rows:
        if month_start <= row["start"] < today_start:
            add_to_month(row)
    for row in hourly_rows:
        if row["start"] >= now - COST_DAY_SECONDS:
            entry(row["app"])["last_day"] += row["cost"]
        if row["start"] >= max(today_start, month_start):
            add_to_month(row)
    return {
        "apps": apps,
        "total_last_day": sum(a["last_day"] for a in apps.values()),
        "total_month": sum(a["month"] for a in apps.values()),
    }


class Console:
    """Warm-up timer, autoscaler overrides and the status view, over a backend and shared state."""

    def __init__(
        self,
        backend: ScalingBackend,
        state: StateStore,
        *,
        deploy_defaults: Mapping[str, int],
        gpu_hourly_usd: float,
        max_gpus: int = LIMITS["max_containers"][1],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._backend = backend
        self._state = state
        self._deploy_defaults = dict(deploy_defaults)
        self._gpu_hourly_usd = gpu_hourly_usd
        self._limits = limits_for(max_gpus)
        self._clock = clock
        self._stats_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._cost_cache: tuple[float, dict[str, Any]] | None = None

    # ----- actions -----

    def warm(self, minutes: Any, actor: str, containers: Any = 1) -> dict[str, Any]:
        """Keep ``containers`` GPU containers running for ``minutes``, starting them now."""
        minutes = _check_int("minutes", minutes, 1, MAX_WARM_MINUTES)
        containers = _check_int("containers", containers, 1, self._limits["min_containers"][1])
        changes = {"min_containers": containers}
        ceiling = normalize_settings(self._backend.settings())["max_containers"]
        restore_max = None
        if ceiling is not None and containers > ceiling:
            changes["max_containers"] = containers  # Modal rejects a minimum above the maximum
            restore_max = ceiling  # Put back when the warm-up ends
        settings = self._update(**changes)
        self._start_timer(minutes, actor, containers, restore_max)
        self._record(actor, f"Warm up {_gpus(containers)} for {minutes} min")
        return settings

    def extend(self, minutes: Any, actor: str) -> dict[str, Any]:
        """Push the running warm-up's end back by ``minutes``, up to the maximum from now."""
        minutes = _check_int("minutes", minutes, 1, MAX_WARM_MINUTES)
        warm = self._state.get(WARM_KEY)
        if not warm:
            raise ConsoleError("No warm-up is running")
        now = self._clock()
        until = min(warm["until"] + minutes * SECONDS_PER_MINUTE, now + MAX_WARM_MINUTES * SECONDS_PER_MINUTE)
        self._state[WARM_KEY] = {**warm, "until": until}
        self._record(actor, f"Extend warm-up by {minutes} min")
        return warm | {"until": until}

    def turn_off(self, actor: str) -> dict[str, Any]:
        """End any warm-up and stop the running GPU containers now, after their current requests.

        The minimum drops to 0 first, so Modal does not replace the stopped containers.
        """
        settings = self._end_warm_up()
        try:
            stopped = self._backend.stop_containers()
        except BackendError:
            self._record(actor, "Turn off: scaled to zero, but could not stop the running GPUs")
            raise
        action = f"Turn off: stopped {_gpus(stopped)}" if stopped else "Turn off: no GPU was running"
        self._record(actor, action)
        return {"settings": settings, "stopped": stopped}

    def apply(self, changes: Mapping[str, Any], actor: str, minutes: Any = None) -> dict[str, Any]:
        """Override autoscaler settings. A minimum above zero needs ``minutes`` for its auto-off."""
        unknown = set(changes) - set(SETTING_NAMES)
        if unknown:
            raise ConsoleError(f"Unknown setting: {', '.join(sorted(unknown))}")
        if not changes:
            raise ConsoleError("No setting to change")
        checked = {name: _check_int(name, value, *self._limits[name]) for name, value in changes.items()}

        current = normalize_settings(self._backend.settings())
        merged = current | checked
        if merged["max_containers"] is not None and merged["min_containers"] > merged["max_containers"]:
            raise ConsoleError("min_containers cannot exceed max_containers")
        warm_minutes = None
        if "min_containers" in checked and checked["min_containers"] > 0:
            if minutes is None:
                raise ConsoleError("Choose how long to keep containers running (minutes)")
            warm_minutes = _check_int("minutes", minutes, 1, MAX_WARM_MINUTES)

        settings = self._update(**checked)
        warm = self._state.get(WARM_KEY)
        if warm_minutes is not None:
            self._start_timer(warm_minutes, actor, checked["min_containers"])
        elif checked.get("min_containers") == 0:
            self._state.pop(WARM_KEY, None)
        elif "max_containers" in checked and warm and warm.get("restore_max") is not None:
            self._state[WARM_KEY] = {**warm, "restore_max": None}  # A ceiling set by hand stays
        described = ", ".join(f"{name} = {value}" for name, value in checked.items())
        suffix = f" for {warm_minutes} min" if warm_minutes is not None else ""
        self._record(actor, f"Set {described}{suffix}")
        return settings

    def reconcile(self) -> dict[str, int | None]:
        """End an expired warm-up, and give any timer-less minimum above zero an auto-off."""
        settings = normalize_settings(self._backend.settings())
        warm = self._state.get(WARM_KEY)
        now = self._clock()
        if settings["min_containers"] == 0:
            if warm:
                self._state.pop(WARM_KEY, None)  # Turned off elsewhere, or a deploy reset it
            return settings
        if not warm:
            self._start_timer(GUARD_MINUTES, "auto-off guard", settings["min_containers"])
            self._record(
                "auto-off guard", f"Found min_containers > 0 without a timer; off in {GUARD_MINUTES} min"
            )
            return settings
        if now >= warm["until"]:
            settings = self._end_warm_up()
            self._record("timer", "Warm-up ended; the GPUs stop once idle")
            log.info("Warm-up timer expired; min_containers set to 0")
        return settings

    # ----- views -----

    def status(self, window: str = DEFAULT_WINDOW) -> dict[str, Any]:
        """Everything the page shows. A part that cannot be read carries an ``error`` instead."""
        if window not in STATS_WINDOWS:
            raise ConsoleError(f"window must be one of {', '.join(STATS_WINDOWS)}")
        now = self._clock()
        settings = self.reconcile()
        live = self._backend.live()
        warm = self._state.get(WARM_KEY)
        return {
            "now": now,
            "phase": phase_of(settings, live),
            "settings": settings,
            "deploy_defaults": self._deploy_defaults,
            "limits": {name: list(bounds) for name, bounds in self._limits.items()},
            "max_warm_minutes": MAX_WARM_MINUTES,
            "live": live,
            "warm": self._warm_view(warm, now),
            "stats": self._cached_stats(window, now),
            "window": window,
            "windows": list(STATS_WINDOWS),
            "costs": self._cached_costs(now),
            "gpu_hourly_usd": self._gpu_hourly_usd,
            "log": list(self._state.get(LOG_KEY, [])),
        }

    def health(self, actor: str) -> dict[str, Any] | None:
        """Call the endpoint's ``/health``; it counts as a request and wakes a container if none runs."""
        try:
            result = self._backend.health()
        except BackendError as err:
            self._record(actor, f"Endpoint check failed: {err}")
            raise
        if result is not None:
            self._record(actor, f"Endpoint check: answered in {result.get('elapsed_seconds', 0):.1f} s")
        return result

    # ----- helpers -----

    def _update(self, **changes: int) -> dict[str, int | None]:
        return normalize_settings(self._backend.update(**changes))

    def _start_timer(self, minutes: int, actor: str, containers: int, restore_max: int | None = None) -> None:
        now = self._clock()
        warm = self._state.get(WARM_KEY)
        # Changing an active warm-up keeps its start and the ceiling to restore
        since = warm["since"] if warm else now
        if warm and warm.get("restore_max") is not None:
            restore_max = warm["restore_max"]
        self._state[WARM_KEY] = {
            "since": since,
            "until": now + minutes * SECONDS_PER_MINUTE,
            "by": actor,
            "containers": containers,
            "restore_max": restore_max,
        }

    def _end_warm_up(self) -> dict[str, int | None]:
        warm = self._state.pop(WARM_KEY, None)
        changes = {"min_containers": 0}
        if warm and warm.get("restore_max") is not None:
            changes["max_containers"] = warm["restore_max"]
        return self._update(**changes)

    def _warm_view(self, warm: Mapping[str, Any] | None, now: float) -> dict[str, Any] | None:
        if not warm:
            return None
        elapsed_hours = max(0.0, now - warm["since"]) / SECONDS_PER_HOUR
        remaining_hours = max(0.0, warm["until"] - now) / SECONDS_PER_HOUR
        rate = self._gpu_hourly_usd * warm["containers"]
        return {
            **warm,
            "remaining_seconds": math.ceil(max(0.0, warm["until"] - now)),
            "estimated_cost_so_far": rate * elapsed_hours,
            "estimated_cost_to_end": rate * remaining_hours,
        }

    def _record(self, actor: str, action: str) -> None:
        entries = list(self._state.get(LOG_KEY, []))
        entries.insert(0, {"at": self._clock(), "by": actor, "action": action})
        self._state[LOG_KEY] = entries[:LOG_LIMIT]

    def _cached_stats(self, window: str, now: float) -> dict[str, Any]:
        cached = self._stats_cache.get(window)
        if cached and now - cached[0] < STATS_CACHE_SECONDS:
            return cached[1]
        try:
            value = {"fetched_at": now, **self._backend.stats(STATS_WINDOWS[window])}
        except BackendError as err:
            return {"error": str(err)}
        self._stats_cache[window] = (now, value)
        return value

    def _cached_costs(self, now: float) -> dict[str, Any]:
        if self._cost_cache and now - self._cost_cache[0] < COST_CACHE_SECONDS:
            return self._cost_cache[1]
        month_start, today_start = _month_and_day_start(now)
        day_ago = datetime.fromtimestamp(now - COST_DAY_SECONDS, UTC)
        try:
            daily = self._backend.costs(month_start, "d") if month_start < today_start else []
            hourly = self._backend.costs(min(day_ago, today_start), "h")
        except BackendError as err:
            return {"error": str(err)}
        value = {"fetched_at": now, **summarize_costs(daily, hourly, now)}
        self._cost_cache = (now, value)
        return value
