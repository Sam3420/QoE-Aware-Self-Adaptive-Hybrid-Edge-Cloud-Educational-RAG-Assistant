"""Session-context collection used for policy selection."""
import logging
from typing import Any

from agent.deps import Services, get_services
from agent.schemas import SessionContext
from agent.state import AgentState
from config import settings

logger = logging.getLogger(__name__)


def measure_context(services: Services, student_id: str, competency: str) -> tuple[dict[str, Any], list[str]]:
    """Measure the kNN context {rtt_ms, cpu, mem, competency_num, last_qoe}; never raises for monitoring failures."""
    errors: list[str] = []
    try:
        cpu, mem = services.monitor.cpu_mem()
    except Exception as exc:  # monitoring must never stop a session
        cpu, mem = 0.5, 0.5
        errors.append(f"context: cpu/mem unavailable ({exc}); used 0.5")
    rtt_ms = _rtt(services, errors)

    last_qoe = services.app.get_last_qoe(student_id)
    context = SessionContext(
        rtt_ms=rtt_ms,
        cpu=cpu,
        mem=mem,
        competency_num=settings.competency_levels.get(competency, 0.0),
        last_qoe=settings.default_last_qoe if last_qoe is None else min(max(float(last_qoe), 0.0), 1.0),
    )
    for err in errors:
        logger.warning(err)
    return context.model_dump(), errors


def _rtt(services: Services, errors: list[str]) -> float:
    """The RTT for the context: the network watch's latest probe when it is fresh (no wait), else one probe now.

    Only a failed probe gives RTT_FAIL_MS (the v2 guard's "cloud unreachable"); a slow probe that succeeded stays
    just below it, so slowness is never mistaken for an outage.
    """
    watch = services.network_watch()
    fresh = watch.fresh_probe(2 * settings.network_watch_interval_s)
    if fresh is not None:
        reachable, rtt = fresh
        if reachable:
            return min(float(rtt), settings.rtt_fail_ms - 1.0)
        errors.append(f"context: the network watch's latest probe failed ({watch.snapshot()['last_error']}); "
                      f"used RTT_FAIL_MS={settings.rtt_fail_ms:.0f}")
        return settings.rtt_fail_ms
    watch.poll()  # no fresh reading: probe now (a failure is confirmed by one retry)
    reachable, rtt = watch.fresh_probe(float("inf"))
    if not reachable:
        errors.append(f"context: RTT probe to {settings.probe_url} failed ({watch.snapshot()['last_error']}); "
                      f"used RTT_FAIL_MS={settings.rtt_fail_ms:.0f}")
        return settings.rtt_fail_ms
    return min(float(rtt), settings.rtt_fail_ms - 1.0)


def collect_context(state: AgentState) -> dict[str, Any]:
    """Build the context vector: RTT to the cloud LLM, CPU/memory load, competency and last QoE."""
    services = get_services()
    context, errors = measure_context(services, state["student_id"], state["competency"])
    try:
        net_bytes = services.monitor.net_bytes()
    except Exception:  # bandwidth is optional for SRE
        net_bytes = None
    return {"context": context, "session_errors": errors, "resource_start": {"net_bytes": net_bytes}}
