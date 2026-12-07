"""Learners: profile, assessments, concept mastery, session history and the plain API chat."""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.domain.enums import CompetencyLevel, PreferredLanguage
from knowledge_prep.catalog import TOPICS, topic_label
from webapi import data
from webapi.auth import current_user
from webapi.backend import AgentBackend
from webapi.deps import get_backend, require_learner
from webapi.serialize import clean

router = APIRouter(tags=["learners"])


class NewLearner(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)


class Personalization(BaseModel):
    language: PreferredLanguage | None = None
    competency: CompetencyLevel | None = None
    interests: list[str] = Field(default_factory=list, max_length=50)
    explanation_style: str | None = Field(default=None, max_length=500)
    detail_level: str | None = Field(default=None, max_length=500)


def _factory(backend: AgentBackend):
    return backend.services.app.session_factory


@router.get("/options")
def options() -> dict[str, Any]:
    return {"languages": [v.value for v in PreferredLanguage], "levels": [v.value for v in CompetencyLevel],
            "catalogue": [{"topic_id": t.topic_id, "label": topic_label(t.topic_id)} for t in TOPICS]}


@router.get("/learners")
def learners(request: Request, backend: AgentBackend = Depends(get_backend)) -> list[dict[str, Any]]:
    rows = data.list_learners(_factory(backend))
    user = current_user(request)
    if user is not None and not user.is_admin:  # a student sees only their own profile
        rows = [r for r in rows if r["id"] == user.learner_id]
    return clean(rows)


@router.post("/learners", status_code=201)
def create_learner(body: NewLearner, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    name = body.display_name.strip()
    if not name:
        raise HTTPException(422, "Enter a display name.")
    return {"id": backend.services.app.create_learner(name)}


@router.get("/learners/{learner_id}")
def learner(row: dict = Depends(require_learner)) -> dict[str, Any]:
    return clean(row)


@router.put("/learners/{learner_id}/personalization")
def personalization(learner_id: str, body: Personalization,
                    backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    saved = data.update_personalization(
        _factory(backend), learner_id, language=body.language, competency=body.competency,
        interests=[i.strip() for i in body.interests if i.strip()],
        explanation_style=(body.explanation_style or "").strip(), detail_level=(body.detail_level or "").strip())
    if saved is None:
        raise HTTPException(404, "Learner no longer exists.")
    return clean(saved)


@router.get("/learners/{learner_id}/assessments")
def assessments(learner_id: str, backend: AgentBackend = Depends(get_backend)) -> list[dict[str, Any]]:
    return clean(data.learner_assessments(_factory(backend), learner_id))


@router.get("/learners/{learner_id}/mastery")
def mastery(learner_id: str, topic: str, session: str | None = None,
            backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    out = data.concept_mastery(_factory(backend), learner_id, topic)
    out["session_results"] = (data.session_concept_results(_factory(backend), learner_id, topic, session)
                              if session else {})
    return clean(out)


@router.get("/learners/{learner_id}/needs")
def needs(learner_id: str, topic: str, backend: AgentBackend = Depends(get_backend),
          _: dict = Depends(require_learner)) -> dict[str, Any]:
    return clean(backend.recommender().learner_needs(learner_id, topic))


@router.get("/learners/{learner_id}/history")
def history(learner_id: str, backend: AgentBackend = Depends(get_backend)) -> list[dict[str, Any]]:
    rows = []
    for s in data.learner_sessions(_factory(backend), learner_id):
        snap = backend.get_state(s["id"])
        values = snap["values"] if snap else {}
        if snap is not None:
            kind = "agent (finished)" if snap["finished"] else "agent (in progress)"
        else:
            kind = "API chat" if s["api_interactions"] else "empty"
        rows.append({**s, "kind": kind, "is_agent": snap is not None, "finished": bool(snap and snap["finished"]),
                     "topic_id": values.get("topic_id") or None, "policy_id": values.get("policy_id") or None,
                     "questions": len(values.get("qa_log", [])) if snap else s["api_interactions"],
                     "pre_score": values.get("pre_score"), "post_score": values.get("post_score")})
    return clean(rows)


@router.post("/learners/{learner_id}/chat-sessions", status_code=201)
def create_chat_session(learner_id: str, backend: AgentBackend = Depends(get_backend),
                        _: dict = Depends(require_learner)) -> dict[str, str]:
    """A LearningSession row for plain text questions (POST /api/sessions/{id}/interactions/text-question)."""
    return {"session_id": backend.services.app.create_learning_session(learner_id)}


@router.get("/learners/{learner_id}/chat-sessions/{session_id}")
def chat_session(learner_id: str, session_id: str,
                 backend: AgentBackend = Depends(get_backend)) -> list[dict[str, Any]]:
    factory = _factory(backend)
    if not data.session_exists(factory, session_id, learner_id):
        raise HTTPException(404, "This chat session does not belong to the learner.")
    rows = data.session_interactions(factory, session_id)
    for row in rows:
        row["runtime_configuration"] = data.runtime_configuration(factory, row["runtime_configuration_id"])
    return clean(rows)
