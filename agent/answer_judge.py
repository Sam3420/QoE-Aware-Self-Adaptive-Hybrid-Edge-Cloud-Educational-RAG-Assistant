"""LQ (answer quality) for every answer, without waiting and without Langfuse.

After an answer is shown, the grounding judge (agent/escalation.check_answer: the small cloud model splits the
answer into claims and returns the share supported by the retrieved lesson excerpts) scores it in a background
thread. At the end of the session the scores are collected:

- an answer the judge scored keeps that score; P5's own check of a local answer is reused (no second call);
- an answer that could not be judged (the cloud unreachable, no verifier, a judge error or timeout) gets the
  measured quality of its route: the mean faithfulness on the in-scope doubts benchmark
  (evaluation/results/doubts_matrix.csv: local 0.70 RAG / 0.80 CRAG, cloud 0.99 / 0.98), LQ_PRIOR_LOCAL/CLOUD;
- the extractive fallback gets no LQ.

Without LQ, QoE sees latency and resources but not that the cloud answers better, so the engine would learn that the
local model is as good; with it, a policy's stored utility reflects its answers.
"""
import contextvars
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from agent.deps import get_services
from agent.escalation import check_answer
from config import settings
from telemetry.answer_quality import AnswerQuality

logger = logging.getLogger(__name__)

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lq-judge")
_pending: dict[tuple[str, int], Future] = {}
_lock = threading.Lock()


def prior(provider: str) -> float | None:
    """The measured answer quality of a route, for answers the judge could not score."""
    return {"local": settings.lq_prior_local, "cloud": settings.lq_prior_cloud}.get(provider)


def submit(session_id: str, question_no: int, query: str, chunks: list[str], answer: str, provider: str) -> None:
    """Start judging one answer in the background (never blocks; nothing happens when the cloud is unreachable)."""
    if not settings.lq_judge_enabled or settings.lq_source == "off" or provider not in ("local", "cloud"):
        return
    services = get_services()
    if services.verifier is None or not services.router.is_available("cloud"):
        return  # judged by the route's measured prior at the end of the session
    future = _pool.submit(contextvars.copy_context().run, check_answer, services.verifier, query, chunks, answer)
    with _lock:
        _pending[(session_id, question_no)] = future


def session_quality(session_id: str, qa_log: list[dict[str, Any]], wait_s: float | None = None) -> AnswerQuality:
    """Mean LQ over the session's LLM answers: judge scores where available, else the route's measured prior."""
    deadline = time.monotonic() + (settings.lq_judge_wait_s if wait_s is None else wait_s)
    values, judged, priors = [], 0, 0
    for entry in qa_log:
        provider = entry["model_used"].split(":", 1)[0]
        with _lock:
            future = _pending.pop((session_id, entry["question_no"]), None)
        if provider not in ("local", "cloud"):
            continue
        value = None
        if entry.get("check_score") is not None and provider == "local" and not entry.get("escalated"):
            value = entry["check_score"]  # P5 already checked this very answer
        elif future is not None:
            try:
                result = future.result(timeout=max(0.0, deadline - time.monotonic()))
                value = result.score
            except Exception as exc:  # timed out or failed: the prior below
                logger.info("LQ judge result unavailable for question %s: %s", entry["question_no"], exc)
        if value is not None:
            judged += 1
        else:
            value = prior(provider)
            priors += 1
        values.append(float(value))
    if not values:
        return AnswerQuality(reason="no answer from a language model in this session")
    return AnswerQuality(value=round(sum(values) / len(values), 4), scored=judged, answers=len(values),
                         source=f"grounding judge on {judged}, measured prior of the route on {priors}")
