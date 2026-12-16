"""Research data: one row per learning session (who, condition, learning, QoE/SRE, usage, survey) for the teacher's
Research page and its CSV, and the short survey a learner fills in after a session.

Everything is read back from what the app already stores (learning_sessions, the agent checkpoints, experiences,
session_feedback) plus research_responses. Nothing here changes a session.
"""
import csv
import io
from datetime import datetime
from typing import Any

from sqlalchemy import select

from app.db.models.experience import Experience
from app.db.models.learner import LearnerProfile
from app.db.models.learning_session import LearningSession
from app.db.models.research_response import ResearchResponse
from app.db.models.session_feedback import SessionFeedback
from app.db.models.user_account import UserAccount
from webapi import data
from webapi.backend import AgentBackend

# Five-point agreement items (1 = strongly disagree, 5 = strongly agree). `coach_only`: asked only with the coach on.
SURVEY: list[dict[str, Any]] = [
    {"id": "familiarity", "text": "Before this session I already knew this topic well."},
    {"id": "speed", "text": "The answers came fast enough."},
    {"id": "answer_quality", "text": "The answers were correct and easy to understand."},
    {"id": "learned", "text": "This session helped me learn the topic."},
    {"id": "coach_useful", "text": "The coach's suggestions and practice checks were useful.", "coach_only": True},
    {"id": "ease", "text": "The app was easy to use."},
    {"id": "again", "text": "I would use this app again to study."},
]
SURVEY_IDS = [q["id"] for q in SURVEY]

COLUMNS = [
    "participant", "learner_name", "learner_id", "session_id", "session_no", "started_at", "duration_min", "finished",
    "topic", "coach_mode", "pre_score", "post_score", "gain", "normalized_gain", "questions", "mean_latency_ms",
    "local_answers", "cloud_answers", "escalated_answers", "start_policy", "policy_switches", "start_network",
    "qoe_before", "qoe_after", "sre_before", "sre_after", "utility_after", "reward", "lq",
    "suggestions_shown", "suggestions_accepted", "formative_checks", "goal_completion_rate", "rating", "comment",
    *(f"survey_{q}" for q in SURVEY_IDS), "survey_comment", "errors",
]


def _minutes(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return round((end - start).total_seconds() / 60, 1)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def session_rows(backend: AgentBackend) -> list[dict[str, Any]]:
    """Every agent learning session of every learner, oldest first per learner, as flat research rows."""
    factory = backend.services.app.session_factory
    with data.db_session(factory) as db:
        usernames = {a.learner_id: a.username for a in db.scalars(select(UserAccount)) if a.learner_id}
        names = {lp.id: lp.display_name for lp in db.scalars(select(LearnerProfile))}
        sessions = list(db.scalars(select(LearningSession).order_by(LearningSession.learner_id,
                                                                     LearningSession.started_at)))
        feedback = {f.session_id: {"rating": f.rating, "comment": f.comment, "at": f.created_at}
                    for f in db.scalars(select(SessionFeedback))}
        finished_at = {e.session_id: e.created_at for e in db.scalars(select(Experience))}
        surveys = {r.session_id: dict(r.answers) for r in db.scalars(select(ResearchResponse))}
        sessions = [(s.id, s.learner_id, s.started_at) for s in sessions]

    rows: list[dict[str, Any]] = []
    numbers: dict[str, int] = {}
    for session_id, learner_id, started_at in sessions:
        snap = backend.get_state(session_id)
        if snap is None:  # a plain text-question session, not an agent session
            continue
        values = snap["values"]
        numbers[learner_id] = numbers.get(learner_id, 0) + 1
        ev = values.get("evaluation") or {}
        reflection = values.get("reflection") or {}
        adaptation = ev.get("adaptation") or {}
        qa = values.get("qa_log") or []
        pre, post = values.get("pre_score"), values.get("post_score")
        gain = None if pre is None or post is None else round(post - pre, 4)
        fb = feedback.get(session_id) or {}
        ended = fb.get("at") or finished_at.get(session_id)
        answers = surveys.get(session_id) or {}
        rows.append({
            "participant": usernames.get(learner_id) or names.get(learner_id) or learner_id[:8],
            "learner_name": names.get(learner_id),
            "learner_id": learner_id,
            "session_id": session_id,
            "session_no": numbers[learner_id],
            "started_at": started_at,
            "duration_min": _minutes(started_at, ended),
            "finished": snap["finished"],
            "topic": values.get("topic_id") or None,
            "coach_mode": values.get("coach_mode"),
            "pre_score": pre,
            "post_score": post,
            "gain": gain,
            # Hake's normalized gain: the share of the possible improvement achieved (undefined at a perfect warmup)
            "normalized_gain": round((post - pre) / (1 - pre), 4) if gain is not None and pre < 1 else None,
            "questions": len(qa),
            "mean_latency_ms": _mean([e["latency_ms"] for e in qa if e.get("latency_ms") is not None]),
            "local_answers": sum(1 for e in qa if str(e.get("model_used", "")).startswith("local")),
            "cloud_answers": sum(1 for e in qa if str(e.get("model_used", "")).startswith("cloud")),
            "escalated_answers": sum(1 for e in qa if e.get("escalated")),
            "start_policy": values.get("policy_id") or None,
            "policy_switches": adaptation.get("switches"),
            "start_network": adaptation.get("start_network"),
            "qoe_before": ev.get("qoe_before"),
            "qoe_after": ev.get("qoe_after"),
            "sre_before": ev.get("sre_before"),
            "sre_after": ev.get("sre_after"),
            "utility_after": ev.get("utility_after"),
            "reward": ev.get("reward"),
            "lq": (ev.get("lq") or {}).get("value"),
            "suggestions_shown": reflection.get("suggestions_shown"),
            "suggestions_accepted": reflection.get("suggestions_accepted"),
            "formative_checks": reflection.get("formative_checks"),
            "goal_completion_rate": reflection.get("goal_completion_rate"),
            "rating": values.get("rating") or fb.get("rating"),
            "comment": fb.get("comment"),
            **{f"survey_{q}": answers.get(q) for q in SURVEY_IDS},
            "survey_comment": answers.get("comment"),
            "errors": len(values.get("session_errors") or []),
        })
    return rows


def to_csv(rows: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    # Excel runs a cell starting with = + - @ as a formula; student text must stay text (CSV injection)
    writer.writerows({k: f"'{v}" if isinstance(v, str) and v[:1] in "=+-@" else v for k, v in row.items()}
                     for row in rows)
    return out.getvalue()


def get_survey(backend: AgentBackend, session_id: str) -> dict[str, Any] | None:
    with data.db_session(backend.services.app.session_factory) as db:
        row = db.scalar(select(ResearchResponse).where(ResearchResponse.session_id == session_id))
        return dict(row.answers) if row else None


def save_survey(backend: AgentBackend, session_id: str, student_id: str, answers: dict[str, Any]) -> None:
    """Store (or replace) the survey answers of one session."""
    with data.db_session(backend.services.app.session_factory) as db:
        row = db.scalar(select(ResearchResponse).where(ResearchResponse.session_id == session_id))
        if row is None:
            db.add(ResearchResponse(session_id=session_id, student_id=student_id, answers=answers))
        else:
            row.answers = answers
