"""What the browser is allowed to see of an agent session.

The checkpointed state holds the answer keys (test_items, formative items), so it is never sent as it is: only the
fields listed here leave the server. Interrupt payloads are already built for the learner (answers stripped).
"""
from typing import Any

from agent.question_policy import engine_label, start_network
from config import settings
from knowledge_prep.catalog import topic_label, topic_title
from metrics.weights import GROUP_KEYS
from webapi import data
from webapi.backend import AgentBackend
from webapi.serialize import clean

PUBLIC_VALUES = (
    "student_id", "session_id", "topic_id", "competency", "pre_score", "post_score", "post_review", "video",
    "resource_id", "videos_watched", "session_plan", "progress", "context", "similar_exps", "policy_id",
    "runtime_config", "decision_reason", "question_policy", "qa_log", "evaluation", "reflection", "rating",
    "session_errors", "coach_mode",
)
WEIGHTED_METRICS = sorted({k for keys in GROUP_KEYS.values() for k in keys})  # MG/GC/SA are stored, not weighted


def public_values(values: dict[str, Any]) -> dict[str, Any]:
    out = {k: values.get(k) for k in PUBLIC_VALUES}
    pre = values.get("pre_result") or {}
    out["pre_result"] = {k: pre[k] for k in ("correct", "total", "competency") if k in pre}
    out["profile"] = {"language": (values.get("profile") or {}).get("language")}
    return out


def session_view(backend: AgentBackend, thread_id: str) -> dict[str, Any] | None:
    """Everything the learning-session screens render, or None when the id has no checkpoint."""
    snap = backend.get_state(thread_id)
    if snap is None:
        return None
    values = snap["values"]
    factory = backend.services.app.session_factory
    topic = values.get("topic_id") or ""
    return clean({
        "thread_id": thread_id,
        "values": public_values(values),
        "interrupt": snap["interrupt"],
        "next": snap["next"],
        "finished": snap["finished"],
        "topic_label": topic_label(topic) if topic else None,
        "topic_title": topic_title(topic) if topic else None,
        "engine": engine_label(),
        "start_network": start_network(values) if values.get("context") else None,
        "threshold": (values.get("runtime_config") or {}).get("threshold", settings.crag_retrieval_threshold),
        "weighted_metrics": WEIGHTED_METRICS,
        "conversation": backend.conversation(thread_id),
        "experience": data.experience_for_session(factory, thread_id) if snap["finished"] else None,
        "feedback": data.session_feedback(factory, thread_id) if snap["finished"] else [],
    })
