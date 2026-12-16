"""Status, dashboard, monitoring, adaptation memory and the topic indexes."""
import re
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.core.config import get_settings as get_app_settings
from config import settings
from knowledge_prep.catalog import topic_label
from services import speech
from webapi import data
from webapi.auth import current_user
from webapi.backend import AgentBackend
from webapi.deps import get_backend
from webapi.serialize import clean

router = APIRouter(tags=["system"])

TOPIC_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")  # it becomes a file name


@router.get("/config")
def config() -> dict[str, Any]:
    """Settings the screens show. Listed one by one: no secrets leave the server."""
    from services.speech.tts import VOICES

    app = get_app_settings()
    problems = speech.status()
    return clean({
        "embedding_backend": settings.embedding_backend, "local_llm": settings.local_llm_model,
        "cloud_llm": settings.groq_model, "api_llm": app.llm_model_id,
        "crag_threshold": settings.crag_retrieval_threshold, "crag_min_chunk_score": settings.crag_min_chunk_score,
        "max_questions": settings.max_questions_per_session, "knn_k": settings.knn_k, "coach_mode": settings.coach_mode,
        "min_experiences": settings.min_experiences, "epsilon": settings.epsilon,
        "probe_method": settings.probe_method, "probe_url": settings.probe_url,
        "probe_timeout_s": settings.probe_timeout_s, "youtube_key_set": bool(settings.youtube_api_key),
        "rec_missing_feature_prior": settings.rec_missing_feature_prior,
        "speech": {"stt_problem": problems["stt"], "tts_problem": problems["tts"],
                   "stt_backend": settings.stt_backend, "stt_max_seconds": settings.stt_max_seconds,
                   "voices": list(dict.fromkeys((settings.tts_voice, *VOICES))), "voice": settings.tts_voice,
                   "speed": settings.tts_speed},
    })


def _providers(backend: AgentBackend) -> list[dict[str, Any]]:
    return [p.__dict__ for p in backend.provider_statuses()]


@router.get("/status")
def status(request: Request, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    """Cheap live checks for the sidebar and dashboard (never waits for a running session step)."""
    db = data.database_status(backend.services.app.session_factory)
    user = current_user(request)
    if user is not None and not user.is_admin:  # a student needs only "is it working", not paths and counts
        return clean({"db": {"ok": db.ok, "url": "", "counts": {}, "error": db.error and "database unavailable"},
                      "providers": _providers(backend), "embedder": "", "topics_total": 0, "topics_ready": 0})
    topics = backend.topics()
    return clean({"db": db.__dict__, "providers": _providers(backend), "embedder": backend.embedder_name,
                  "topics_total": len(topics),
                  "topics_ready": sum(backend.index_status(t).compatible for t in topics)})


@router.get("/activity")
def activity(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    """Counts since the server started. Reads the checkpoints, so it waits while a session step is running."""
    factory = backend.services.app.session_factory
    return clean({"stats": data.interaction_stats(factory, since=data.APP_STARTED),
                  "agent_sessions": backend.agent_session_count()})


@router.post("/monitoring/measure")
def measure(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    cpu, mem = backend.cpu_mem()
    rtt, rtt_error = backend.probe_rtt()
    return clean({"time": time.strftime("%H:%M:%S"), "cpu": cpu, "mem": mem, "rtt_ms": rtt, "rtt_error": rtt_error})


@router.get("/adaptation")
def adaptation(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    app = backend.services.app
    store = backend.services.experience_store()
    utilities = store.utilities()  # rows without a transition have none
    experiences = []
    for e in app.get_experiences():
        u = utilities.get(e["id"], {})
        experiences.append({
            "id": e["id"], "created_at": e["created_at"], "session_id": e["session_id"], "topic_id": e["topic_id"],
            "policy_id": e["policy_id"], "utility_before": u.get("utility_before"),
            "utility_after": u.get("utility_after"), "reward": e["reward"], "qoe_before": e["qoe_before"],
            "qoe_after": e["qoe_after"],
            **{k: (e["state"] or {}).get(k) for k in ("rtt_ms", "cpu", "mem", "competency_num", "last_qoe")}})
    return clean({"policies": app.list_policies(), "experiences": experiences, "usable": store.count()})


# ---- knowledge and retrieval -------------------------------------------------------------------

class Upload(BaseModel):
    topic: str
    text: str = Field(max_length=2_000_000)


class Retrieval(BaseModel):
    topic: str
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    corrective: bool = False


def _known_topic(backend: AgentBackend, topic: str):
    topics = backend.topics()
    if topic not in topics:
        raise HTTPException(404, f"Unknown topic {topic!r}.")
    return topics[topic]


@router.get("/topics")
def topics(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    rows = []
    for topic, source in backend.topics().items():
        s = backend.index_status(topic)
        bank = data.question_bank(backend.services.app.session_factory, topic)
        rows.append({"topic_id": topic, "label": topic_label(topic), "source": source.name if source else None,
                     "exists": s.exists, "compatible": s.compatible, "n_chunks": s.n_chunks, "dim": s.dim,
                     "embedding_model": s.embedding_model, "error": s.error,
                     "bank": f"{bank['n_items']} items ({bank['model_provider']})" if bank else None})
    return clean({"embedder": backend.embedder_name, "index_dir": settings.vector_index_dir, "topics": rows})


def _build(backend: AgentBackend, topic: str, source) -> dict[str, Any]:
    try:
        meta = backend.build_index(topic, source)
    except Exception as exc:
        raise HTTPException(500, f"Index build failed for {topic}: {type(exc).__name__}: {exc}") from exc
    return {"topic": topic, "n_chunks": len(meta.chunks), "embedding_model": meta.embedding_model, "dim": meta.dim}


@router.post("/topics/{topic}/index")
def build_index(topic: str, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    source = _known_topic(backend, topic)
    if source is None:
        raise HTTPException(422, f"Topic {topic!r} has no transcript to build from.")
    return _build(backend, topic, source)


@router.post("/topics/build-missing")
def build_missing(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    built, failed = [], []
    for topic, source in backend.topics().items():
        if source is None or backend.index_status(topic).compatible:
            continue
        try:
            built.append(_build(backend, topic, source)["topic"])
        except HTTPException as exc:
            failed.append(str(exc.detail))
    return {"built": built, "failed": failed}


@router.post("/topics", status_code=201)
def upload(body: Upload, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    if not TOPIC_ID.fullmatch(body.topic):
        raise HTTPException(422, "Topic id must be lowercase letters, digits, '_' or '-'.")
    if not body.text.strip():
        raise HTTPException(422, "The transcript is empty.")
    folder = backend.upload_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{body.topic}.txt"
    path.write_text(body.text, encoding="utf-8")
    return _build(backend, body.topic, path)


@router.post("/retrieve")
def retrieve(body: Retrieval, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    _known_topic(backend, body.topic)
    query = body.query.strip()
    if not query:
        raise HTTPException(422, "Enter a query.")
    try:
        result = backend.retrieve(body.topic, query, body.top_k, corrective=body.corrective)
    except Exception as exc:
        raise HTTPException(500, f"Retrieval failed: {type(exc).__name__}: {exc}") from exc
    return clean(result)


# ---- video recommendations (the runs themselves are app/api/routes/recommendations.py) ----------

@router.get("/recommender")
def recommender_status(backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    try:
        client = backend.recommender().pipeline.data_client
    except Exception as exc:
        raise HTTPException(503, f"The recommender could not be initialised: {type(exc).__name__}: {exc}") from exc
    return {"configured": client.configured, "transcripts_enabled": settings.transcripts_enabled,
            "quota_used": client.quota.used, "quota_daily": client.quota.daily_units,
            "topics": [{"topic_id": t, "label": topic_label(t)} for t in backend.topics()]}
