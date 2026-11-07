"""System monitoring for the session context: CPU/memory load and network RTT to the cloud LLM."""
import socket
import statistics
import time
from urllib.parse import urlsplit

import httpx
import psutil


class ProbeError(RuntimeError):
    """Raised when the RTT probe cannot reach the cloud host in time."""


class SystemMonitor:
    """Reads device load with psutil and probes the RTT to the cloud host.

    method "tcp" (default): the median of 3 TCP connects, i.e. the round trip itself (the quantity
    scripts/measure_network.py records in network_profiles.csv). Measured on the project laptop: 14-34 ms, while the
    "http" method (one HTTPS HEAD to the API's front page, the original probe) took 0.95-1.7 s and up to 5 s under
    load: it mostly measures the web server and the machine, not the network.
    """

    def __init__(self, method: str = "tcp", samples: int = 3) -> None:
        self.method = method
        self.samples = samples

    def cpu_mem(self) -> tuple[float, float]:
        """Return (cpu, mem) utilisation as fractions in [0, 1]."""
        cpu = psutil.cpu_percent(interval=0.1) / 100.0
        mem = psutil.virtual_memory().percent / 100.0
        return min(max(cpu, 0.0), 1.0), min(max(mem, 0.0), 1.0)

    def net_bytes(self) -> int | None:
        """System-wide bytes sent + received since boot (psutil); None if unavailable."""
        try:
            counters = psutil.net_io_counters()
            return int(counters.bytes_sent + counters.bytes_recv)
        except Exception:
            return None

    def probe_rtt(self, url: str, timeout_s: float) -> float:
        """RTT in ms to the URL's host; raises ProbeError when it cannot be reached within timeout_s (in total)."""
        if self.method == "http":
            return self._http_rtt(url, timeout_s)
        return self._tcp_rtt(url, timeout_s)

    def _tcp_rtt(self, url: str, timeout_s: float) -> float:
        """Median time of up to `samples` TCP connects, all within one total deadline."""
        parts = urlsplit(url)
        host = parts.hostname or url
        port = parts.port or (443 if parts.scheme != "http" else 80)
        deadline = time.perf_counter() + timeout_s
        times: list[float] = []
        error: Exception | None = None
        for _ in range(self.samples):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            start = time.perf_counter()
            try:
                socket.create_connection((host, port), timeout=remaining).close()
            except OSError as exc:  # DNS failure, refused, unreachable, timed out
                error = exc
                break
            times.append((time.perf_counter() - start) * 1000.0)
        if not times:
            reason = f"{type(error).__name__}: {error}" if error else f"no connection within {timeout_s:g} s"
            raise ProbeError(f"RTT probe to {host}:{port} failed: {reason}")
        return statistics.median(times)

    def _http_rtt(self, url: str, timeout_s: float) -> float:
        """Return the time in ms for one HEAD request; any HTTP status counts as reachable.

        The first request includes DNS + TLS setup, which is part of what a learner's
        first cloud call would pay too.
        """
        start = time.perf_counter()
        try:
            httpx.head(url, timeout=timeout_s, follow_redirects=False)
        except httpx.HTTPError as exc:
            raise ProbeError(f"RTT probe to {url} failed: {type(exc).__name__}: {exc}") from exc
        return (time.perf_counter() - start) * 1000.0
