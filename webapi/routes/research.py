"""Research data for the teacher (all sessions as rows or CSV) and the learner's survey after a session.

Access (webapi/auth.py): /research/sessions* are admin-only (not in STUDENT_ROUTES); a student may read and answer
the survey of their own sessions only.
"""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from webapi import research
from webapi.backend import AgentBackend
from webapi.deps import get_backend
from webapi.serialize import clean

router = APIRouter(prefix="/research", tags=["research"])


class SurveyAnswers(BaseModel):
    answers: dict[str, int] = Field(default_factory=dict)  # question id -> 1..5
    comment: str = Field(default="", max_length=2000)


@router.get("/sessions")
def sessions(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    return clean({"columns": research.COLUMNS, "rows": research.session_rows(backend)})


@router.get("/sessions.csv")
def sessions_csv(backend: AgentBackend = Depends(get_backend)) -> Response:
    return Response(research.to_csv(clean(research.session_rows(backend))), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="research_sessions.csv"'})


def _finished_session(backend: AgentBackend, thread_id: str) -> dict[str, Any]:
    snap = backend.get_state(thread_id)
    if snap is None:
        raise HTTPException(404, f"Session {thread_id} has no agent checkpoint.")
    return snap


@router.get("/survey/{thread_id}")
def get_survey(thread_id: str, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    snap = _finished_session(backend, thread_id)
    coach_on = snap["values"].get("coach_mode") != "off"
    questions = [q for q in research.SURVEY if coach_on or not q.get("coach_only")]
    return {"questions": questions, "answers": research.get_survey(backend, thread_id)}


@router.put("/survey/{thread_id}")
def put_survey(thread_id: str, body: SurveyAnswers, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    snap = _finished_session(backend, thread_id)
    if not snap["finished"]:
        raise HTTPException(409, "The survey opens when the session has finished.")
    unknown = set(body.answers) - set(research.SURVEY_IDS)
    bad = {k: v for k, v in body.answers.items() if not 1 <= v <= 5}
    if unknown or bad:
        raise HTTPException(422, f"Unknown questions {sorted(unknown)} or answers outside 1-5 {bad}.")
    answers: dict[str, Any] = {**body.answers, "comment": body.comment.strip() or None}
    research.save_survey(backend, thread_id, snap["values"]["student_id"], answers)
    return {"answers": answers}
