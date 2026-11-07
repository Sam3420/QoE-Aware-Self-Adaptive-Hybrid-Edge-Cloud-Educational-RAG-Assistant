"""Per-question adaptation: which policy answers this question, and how its cloud call is protected.

Roles (docs/adaptive_policy.md, "Per-question adaptation"):

- the kNN engine chooses the session's first policy (select_policy) and, when the network changes, the policy
  for the next questions (choose_for_question, greedy only, local policies while the cloud is unreachable);
- the router delivers one answer under the chosen policy: hedged_generate bounds a slow cloud answer by starting
  the local model at a deadline, and a failed call falls back as before. The router never changes the policy;
- the network watch (services/network_watch.py) senses the network in the background, so no question waits for
  a probe.

The session's first policy stays the action of the stored experience; adaptation_summary describes what happened
after it (segments and drift), which the engine uses to weigh that experience.
"""
import contextvars
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

import httpx

from agent.deps import get_services
from agent.observability import log_event
from agent.policies import POLICIES, runtime_config_from_row
from config import settings
from services.llm_clients import GenerationRequest, GenerationResult, LLMError
from services.network_watch import classify_rtt
from services.streaming import streaming_to

logger = logging.getLogger(__name__)

# The local policy with the same retrieval settings as a cloud one (as in the trace replay's fallback).
LOCAL_COUNTERPART = {"P3": "P1", "P4": "P2", "P5": "P2"}
CLOUD_COUNTERPART = {"P1": "P3", "P2": "P4"}  # when a policy forced local by an outage can use the cloud again
SLOW_ANSWERS_DWELL = 3  # questions on local before a "slow answers" switch may return to the cloud

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hedge")


def engine_label() -> str:
    """The engine POLICY_ENGINE selects, as the report names it."""
    return "QAPS (v2)" if settings.policy_engine == "v2" else "Baseline kNN (v1)"


# ---- the effective policy ------------------------------------------------------------------------

def effective_config(state: dict[str, Any]) -> dict[str, Any]:
    """runtime_config of the policy answering the current question (the session's when nothing switched)."""
    return (state.get("question_policy") or {}).get("runtime_config") or state["runtime_config"]


def effective_policy_id(state: dict[str, Any]) -> str:
    return (state.get("question_policy") or {}).get("policy_id") or state.get("policy_id") or ""


# ---- choosing the policy for a question --------------------------------------------------------------

def choose_for_question(state: dict[str, Any]) -> dict[str, Any]:
    """{"question_policy": ...} for the question just asked. Reads the cached network status: no probe, no wait.

    Each policy remembers the network status it was chosen under (`chosen_under`). The engine decides again,
    greedily, after every confirmed network change:
    - down (or the last two cloud answers needed the hedge or a fallback): the best local policy. A policy that is
      already local stays, but is now marked as running under an outage;
    - back up after any outage seen during the policy (2 good readings): the best policy of all, even when the
      current policy was the engine's own choice. Without evidence, the session's policy if it was chosen on a
      working network, else the cloud counterpart.
    """
    if not state.get("policy_id"):
        return {}
    services = get_services()
    watch = services.network_watch()
    snap = watch.snapshot()
    question_no = len(state["qa_log"]) + 1
    start = start_network(state)
    session = {"policy_id": state["policy_id"], "runtime_config": state["runtime_config"], "chosen_under": start}
    current = dict(state.get("question_policy") or {**session, "reason": "session policy", "since": 1})
    current.setdefault("chosen_under", start)  # a policy stored before chosen_under existed
    keep = {**current, "network": snap["status"]}
    if not settings.per_question_policy:
        return {"question_policy": {**session, "reason": "session policy", "since": 1, "network": snap["status"]}}

    route = current["runtime_config"].get("route")
    slow = _slow_answers(state, since=current.get("since", 1))
    if route != "local" and (snap["status"] == "down" or slow):
        cause = "down" if snap["status"] == "down" else "slow_answers"
        policy_id, why = _local_choice(state, services, current["policy_id"], snap, cause)
        return _to(services, current, policy_id, why, cause, question_no, snap) or {"question_policy": keep}
    if snap["status"] == "down":  # already local: keep it, but decide again once the network is back
        return {"question_policy": {**keep, "chosen_under": "down"}}
    if current["chosen_under"] == "down" and snap["status"] in ("good", "slow") and watch.recovered():
        policy_id, why = _choice_after_recovery(state, services, current["policy_id"], snap, start)
        if policy_id != current["policy_id"]:
            return _to(services, current, policy_id, why, "recovered", question_no, snap) or {"question_policy": keep}
        return {"question_policy": {**keep, "chosen_under": snap["status"]}}  # still the best: decided for this net
    if (current["policy_id"] != state["policy_id"] and current.get("cause") == "slow_answers"
            and _may_return(current, watch, snap, question_no)):
        why = (f"cloud answers should be on time again ({snap['status']}, {watch.recover_readings} good readings) → "
               f"back to the session policy {state['policy_id']}")
        return _to(services, current, state["policy_id"], why, "recovered", question_no, snap) or {"question_policy": keep}
    return {"question_policy": keep}


def start_network(state: dict[str, Any]) -> str:
    """The network status the session's policy was chosen under (from the context's RTT)."""
    return classify_rtt(state["context"].get("rtt_ms"), fail_ms=settings.rtt_fail_ms,
                        slow_rtt_ms=settings.network_slow_rtt_ms)


def _to(services: Any, current: dict[str, Any], policy_id: str, why: str, cause: str, question_no: int,
        snap: dict[str, Any]) -> dict[str, Any] | None:
    row = services.app.get_policy(policy_id)
    if row is None:
        return None
    log_event("policy_switched", from_policy=current["policy_id"], to_policy=policy_id, cause=cause,
              question_no=question_no, network=snap["status"])
    return {"question_policy": {
        "policy_id": policy_id, "runtime_config": runtime_config_from_row(row), "reason": why, "cause": cause,
        "since": question_no, "switched_at": question_no, "from": current["policy_id"], "network": snap["status"],
        "chosen_under": "down" if cause == "down" else snap["status"]}}


def _slow_answers(state: dict[str, Any], *, since: int) -> bool:
    """The last two answers under the current policy both needed the hedge or a fallback."""
    recent = [e for e in state["qa_log"] if e.get("question_no", 0) >= since][-2:]
    return len(recent) == 2 and all(e.get("delivery") in ("hedge", "fallback") for e in recent)


def _may_return(current: dict[str, Any], watch: Any, snap: dict[str, Any], question_no: int) -> bool:
    if snap["status"] not in ("good", "slow") or not watch.recovered():
        return False
    if current.get("cause") == "slow_answers":  # the probe can be fine while answers are slow: wait a little
        return snap["status"] == "good" and question_no - current.get("since", question_no) >= SLOW_ANSWERS_DWELL
    return True


def _local_choice(state: dict[str, Any], services: Any, current_id: str, snap: dict[str, Any],
                  cause: str) -> tuple[str, str]:
    """The engine's best local policy for the network now (greedy), else the current policy's local counterpart."""
    from agent.policy_engine import PolicyEngine

    fallback = LOCAL_COUNTERPART.get(current_id, settings.default_policy_id)
    local = [p["policy_id"] for p in services.app.list_policies()
             if p["policy_id"] in POLICIES and POLICIES[p["policy_id"]].route == "local"]
    if fallback not in local:
        fallback = local[0] if local else settings.default_policy_id
    rtt = settings.rtt_fail_ms if snap["status"] == "down" else (snap.get("rtt_ms") or state["context"].get("rtt_ms"))
    context = {**state["context"], "rtt_ms": rtt}
    what = ("cloud unreachable" + (f" ({snap['last_error']})" if snap.get("last_error") else "")
            if cause == "down" else "the last 2 cloud answers were late or failed")
    try:
        decision = PolicyEngine(services.experience_store(), services.rng).select(context, local, fallback,
                                                                                    explore=False)
        return decision.action_id, f"{what} → {engine_label()}: {decision.action_id} ({decision.reason})"
    except Exception as exc:  # selection must never block an answer
        logger.warning("mid-session policy selection failed: %s", exc)
        return fallback, f"{what} → {fallback} (local counterpart of {current_id})"


def _choice_after_recovery(state: dict[str, Any], services: Any, current_id: str, snap: dict[str, Any],
                           start: str) -> tuple[str, str]:
    """The engine's best policy of all for the network now (greedy). Without evidence: the session's policy when
    it was chosen on a working network, else the cloud counterpart of the current local policy."""
    from agent.policy_engine import PolicyEngine

    if start != "down":
        fallback, basis = state["policy_id"], f"the session policy {state['policy_id']}"
    else:
        fallback = CLOUD_COUNTERPART.get(current_id, current_id)
        basis = f"cloud counterpart of {current_id}"
    candidates = [p["policy_id"] for p in services.app.list_policies() if p["policy_id"] in POLICIES]
    if fallback not in candidates:
        fallback = current_id
    rtt = snap.get("rtt_ms") or state["context"].get("rtt_ms")
    context = {**state["context"], "rtt_ms": min(float(rtt), settings.rtt_fail_ms - 1.0)}
    what = f"network back ({snap['status']}, {snap.get('rtt_ms') or 0:.0f} ms, {services.network_watch().recover_readings} good readings)"
    try:
        decision = PolicyEngine(services.experience_store(), services.rng).select(context, candidates, fallback,
                                                                                    explore=False)
        return decision.action_id, f"{what} → {engine_label()}: {decision.action_id} ({decision.reason})"
    except Exception as exc:  # selection must never block an answer
        logger.warning("mid-session policy selection failed: %s", exc)
        return fallback, f"{what} → {fallback} ({basis})"


# ---- delivering one answer ---------------------------------------------------------------------------

def generate(router: Any, provider: str, request: GenerationRequest) -> tuple[GenerationResult, str, float | None]:
    """(result, delivery, deadline_ms) for one provider. delivery: "normal", or "hedge" when the cloud was later
    than the deadline and the local model answered first. Raises LLMError like router.generate."""
    services = get_services()
    if provider != "cloud":
        return router.generate(provider, request), "normal", None
    watch = services.network_watch()
    if not settings.hedge_enabled or not router.is_available("local"):
        return _cloud_call(router, request, watch), "normal", None
    return _hedged(router, request, watch)


def _hedged(router: Any, request: GenerationRequest, watch: Any) -> tuple[GenerationResult, str, float]:
    deadline_s = watch.deadline_s(settings.hedge_min_s, settings.hedge_max_s)
    cloud = _pool.submit(contextvars.copy_context().run, _cloud_call, router, request, watch)
    try:
        return cloud.result(timeout=deadline_s), "normal", deadline_s * 1000
    except FutureTimeout:
        pass  # still running: start the local model too (a cloud failure before the deadline propagates)
    local = _pool.submit(contextvars.copy_context().run, _quiet_local, router, request)
    pending, errors = {cloud, local}, []
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            try:
                result = future.result()
            except LLMError as exc:
                errors.append(str(exc))
                continue
            return result, ("hedge" if future is local else "normal"), deadline_s * 1000
    raise LLMError("cloud answer late and local answer failed: " + "; ".join(errors))


def _cloud_call(router: Any, request: GenerationRequest, watch: Any) -> GenerationResult:
    """One cloud call that also tells the network watch how it went (passive sensing)."""
    start = time.perf_counter()
    try:
        result = router.generate("cloud", request)
    except LLMError as exc:
        if _network_failure(exc):  # an HTTP error such as a rate limit says nothing about the network
            watch.report_call(False)
        raise
    watch.report_call(True, (time.perf_counter() - start) * 1000)
    return result


def _quiet_local(router: Any, request: GenerationRequest) -> GenerationResult:
    """The local answer without streaming: two answers racing must never interleave on the learner's screen."""
    with streaming_to(None):
        return router.generate("local", request)


def _network_failure(exc: BaseException) -> bool:
    cause = exc.__cause__
    return isinstance(cause, httpx.TransportError) or "Connect" in type(cause).__name__


# ---- what happened after the first policy (stored with the experience) -----------------------------

def adaptation_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Segments (runs of questions with the same policy and network status), switches and drift.

    drift = share of questions answered under a different network status than the session started on. The
    experience's context describes the start, so the engine counts a session with drift d as (1 − d) evidence.
    """
    start = classify_rtt(state["context"].get("rtt_ms"), fail_ms=settings.rtt_fail_ms,
                         slow_rtt_ms=settings.network_slow_rtt_ms)
    qa = state["qa_log"]
    segments: list[dict[str, Any]] = []
    for entry in qa:
        policy = entry.get("policy_id") or state.get("policy_id")
        network = entry.get("network") or "unknown"
        if segments and segments[-1]["policy_id"] == policy and segments[-1]["network"] == network:
            seg = segments[-1]
        else:
            seg = {"policy_id": policy, "network": network, "first_question": entry["question_no"], "questions": 0,
                   "latency_ms_total": 0.0, "hedges": 0, "fallbacks": 0, "retrieval_score_total": 0.0,
                   "switch_reason": entry.get("policy_switch")}
            segments.append(seg)
        seg["questions"] += 1
        seg["last_question"] = entry["question_no"]
        seg["latency_ms_total"] += entry["latency_ms"]
        seg["retrieval_score_total"] += entry["retrieval_score"]
        seg["hedges"] += entry.get("delivery") == "hedge"
        seg["fallbacks"] += entry.get("delivery") == "fallback"
    for seg in segments:  # raw totals are kept; means are for display
        seg["mean_latency_ms"] = round(seg["latency_ms_total"] / seg["questions"], 1)
        seg["mean_retrieval_score"] = round(seg["retrieval_score_total"] / seg["questions"], 4)
    changed = sum(1 for e in qa if (e.get("network") or "unknown") not in ("unknown", start))
    usage: dict[str, int] = {}
    for entry in qa:
        policy = entry.get("policy_id") or state.get("policy_id")
        usage[policy] = usage.get(policy, 0) + 1
    return {"start_policy": state.get("policy_id"), "start_network": start, "segments": segments,
            "policy_usage": usage, "switches": sum(1 for e in qa if e.get("policy_switch")),
            "hedges": sum(1 for e in qa if e.get("delivery") == "hedge"),
            "fallbacks": sum(1 for e in qa if e.get("delivery") == "fallback"),
            "drift": round(changed / len(qa), 4) if qa else 0.0}
