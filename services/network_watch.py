"""Background network status for per-question adaptation: no probe ever runs on a question's critical path.

A daemon thread probes the cloud host every NETWORK_WATCH_INTERVAL_S; every cloud call also reports its outcome
(passive sensing). The status is

- "down": the latest probe failed, or a cloud call failed with no success since;
- "slow": the latest RTT is at or above NETWORK_SLOW_RTT_MS;
- "good": otherwise;
- "unknown": nothing measured yet.

Going down is immediate (one failure). Coming back up needs NETWORK_RECOVER_READINGS successful readings in a row,
so the policy does not flap on a single lucky probe. Recent cloud latencies also set the hedge deadline.
"""
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

STATUSES = ("good", "slow", "down", "unknown")


class NetworkWatch:
    """Thread-safe network status from background probes and passive cloud-call reports."""

    def __init__(self, probe: Callable[[], float], *, interval_s: float, good_rtt_ms: float, slow_rtt_ms: float,
                 recover_readings: int, history: int = 20, confirm_delay_s: float = 1.0) -> None:
        self._probe = probe  # returns RTT in ms, raises on failure
        self.interval_s = interval_s
        self.good_rtt_ms = good_rtt_ms
        self.slow_rtt_ms = slow_rtt_ms
        self.recover_readings = recover_readings
        self.confirm_delay_s = confirm_delay_s  # a failed probe is retried once after this before it counts
        self._last_error: str | None = None  # why the latest probe failed (shown with a switch)
        self._lock = threading.Lock()
        self._down = False
        self._rtt_ms: float | None = None
        self._ok_streak = 0
        self._measured_at: float | None = None
        self._last_probe: tuple[float, float | None] | None = None  # (time, rtt_ms or None) of the latest probe
        self._latencies: deque[float] = deque(maxlen=history)  # recent successful cloud call times (ms)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---- inputs ---------------------------------------------------------------------------------

    def record_probe(self, rtt_ms: float | None) -> None:
        """One RTT reading (None: the probe failed)."""
        with self._lock:
            self._measured_at = time.time()
            self._last_probe = (self._measured_at, rtt_ms)
            if rtt_ms is None:
                self._down, self._ok_streak = True, 0
                return
            self._rtt_ms = rtt_ms
            self._ok_streak += 1
            if self._down and self._ok_streak >= self.recover_readings:
                self._down = False

    def report_call(self, ok: bool, latency_ms: float | None = None) -> None:
        """Outcome of one cloud call: a failure marks the network down at once; a success counts as a reading."""
        with self._lock:
            self._measured_at = time.time()
            if not ok:
                self._down, self._ok_streak = True, 0
                return
            if latency_ms is not None:
                self._latencies.append(latency_ms)
            self._ok_streak += 1
            if self._down and self._ok_streak >= self.recover_readings:
                self._down = False

    def poll(self) -> None:
        """Take one reading now (the background loop calls this; tests call it directly).

        A failed probe is retried once after confirm_delay_s before it counts: a single lost connection while the
        machine is busy (indexing a transcript, loading a model) must not move a session to the local model.
        """
        rtt, error = self._try()
        if rtt is None:
            time.sleep(self.confirm_delay_s)
            rtt, error = self._try()
        with self._lock:
            self._last_error = error
        self.record_probe(rtt)

    def _try(self) -> tuple[float | None, str | None]:
        try:
            return float(self._probe()), None
        except Exception as exc:  # any failure means unreachable
            logger.info("network watch: probe failed (%s)", exc)
            return None, f"{type(exc).__name__}: {exc}"[:200]

    # ---- outputs --------------------------------------------------------------------------------

    def status(self) -> str:
        with self._lock:
            return self._status()

    def _status(self) -> str:
        if self._down:
            return "down"
        if self._rtt_ms is None and not self._latencies:
            return "unknown"
        if self._rtt_ms is not None and self._rtt_ms >= self.slow_rtt_ms:
            return "slow"
        return "good"

    def snapshot(self) -> dict[str, Any]:
        """{status, rtt_ms, ok_streak, measured_at, recent_calls} (a copy; safe to store in the graph state)."""
        with self._lock:
            return {"status": self._status(), "rtt_ms": self._rtt_ms, "ok_streak": self._ok_streak,
                    "measured_at": self._measured_at, "recent_calls": len(self._latencies),
                    "last_error": self._last_error}

    def fresh_probe(self, max_age_s: float) -> tuple[bool, float | None] | None:
        """(reachable, rtt_ms) of the latest probe if it is at most max_age_s old, else None (measure again)."""
        with self._lock:
            if self._last_probe is None or time.time() - self._last_probe[0] > max_age_s:
                return None
            return self._last_probe[1] is not None, self._last_probe[1]

    def recovered(self) -> bool:
        """True when the last NETWORK_RECOVER_READINGS readings all succeeded (switching back is safe)."""
        with self._lock:
            return not self._down and self._ok_streak >= self.recover_readings

    def deadline_s(self, min_s: float, max_s: float) -> float:
        """Hedge deadline: p95 of the recent cloud call times, clipped to [min_s, max_s] (min_s without history)."""
        with self._lock:
            times = sorted(self._latencies)
        if not times:
            return min_s
        p95 = times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))] / 1000.0
        return min(max(p95, min_s), max_s)

    # ---- background thread ----------------------------------------------------------------------

    def start(self) -> None:
        """Start the background probe loop once (daemon: it never keeps the process alive)."""
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._run, name="network-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.poll()


def classify_rtt(rtt_ms: float | None, *, fail_ms: float, slow_rtt_ms: float) -> str:
    """The status a single context RTT stands for (rtt ≥ fail_ms: the probe failed)."""
    if rtt_ms is None:
        return "unknown"
    if rtt_ms >= fail_ms:
        return "down"
    return "slow" if rtt_ms >= slow_rtt_ms else "good"
