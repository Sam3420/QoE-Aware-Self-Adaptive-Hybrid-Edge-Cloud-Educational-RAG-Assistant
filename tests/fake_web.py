"""The web app on fake services: no network, no models, no API keys, nothing written to data/.

Used by the web API tests, and to click through the whole UI offline:

    npm --prefix frontend run build
    python -m tests.fake_web            # http://127.0.0.1:8765 (PORT to change it)
    FAKE_WEB_LOGIN=1 python -m tests.fake_web   # with sign-in: admin / demo-admin, student / demo-student
"""
import os
import secrets
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agent.deps import Services, make_fake_services, set_services
from agent.graph import get_checkpointer
from agent.interfaces import AppGateway, CragKnowledgeRetriever, FakeMCQProvider
from agent.recommendations import make_recommender
from app.llm.types import LLMGenerateRequest, LLMGenerateResult
from config import Settings, settings
from services import speech
from services.crag import CragRetriever
from services.fakes import FakeSearchBackend
from services.vector_store import HashingEmbedder
from telemetry import tracing
from tests.youtube_fakes import FakeTranscripts, FakeYouTubeApi, make_client
from webapi import deps
from webapi.backend import AgentBackend
from webapi.main import DIST, create_app


class WebStore(FakeSearchBackend):
    """The fake retriever, plus what the web screens also read from a real vector store."""

    embedder = HashingEmbedder()

    def __init__(self) -> None:
        super().__init__()
        self._cache: dict = {}


class FakeAssistant:
    """The text-question route's LLM."""

    def generate(self, request: LLMGenerateRequest) -> LLMGenerateResult:
        return LLMGenerateResult(text="A **short** answer from the fake assistant.", model_provider="fake",
                                 model_name="fake-assistant")


def fake_recommender(services: Services, cache_dir: Path, api_key: str | None = "test-key"):
    cfg = Settings(_env_file=None, rec_similarity_floor=0.0, rec_similarity_ceil=0.6, youtube_cache_dir=cache_dir,
                   transcript_chunk_words=20, transcript_chunk_overlap_words=5, rec_concept_cover_threshold=0.5)
    return make_recommender(services, data_client=make_client(FakeYouTubeApi(), api_key=api_key),
                            transcripts=FakeTranscripts(), embedder=HashingEmbedder(), cfg=cfg)


def make_backend(services: Services, folder: Path, *, api_key: str | None = "test-key") -> AgentBackend:
    services.crag.store = WebStore()
    return AgentBackend(services, get_checkpointer(folder / "checkpoints.db"), upload_dir=folder / "uploads",
                        recommender=fake_recommender(services, folder / "youtube", api_key),
                        assistant_llm=FakeAssistant())


def make_app(backend: AgentBackend, dist: Path = DIST, *, auth_enabled: bool = False):
    """The web app over `backend`; without login unless asked (tests/test_web_auth.py tests the login)."""
    app = create_app(dist, auth_enabled=auth_enabled)
    app.dependency_overrides[deps.get_backend] = lambda: backend
    return app


def install_fake_speech() -> None:
    """Speech 'models' that hear a fixed question and say a beep."""
    from services.speech.stt import WhisperSTT
    from services.speech.tts import KokoroTTS

    beep = (0.2 * np.sin(2 * np.pi * 440 * np.arange(4800) / 24000)).astype(np.float32)
    speech._stt = WhisperSTT(model_id="fake", pipeline=lambda inputs: {"text": "How do plants make food from light?"})
    speech._tts = KokoroTTS(repo_id="fake", model_file="fake",
                            engine=SimpleNamespace(create=lambda *a, **k: (beep, 24000)))
    speech.status = lambda: {"stt": None, "tts": None}


def main() -> None:
    import uvicorn

    tracing.set_client(None)  # never send fake traces to the Langfuse in .env
    folder = Path(tempfile.mkdtemp(prefix="qoe-fake-web-"))
    for name, value in {"video_prefetch_count": 0, "warmup_on_start": False, "prewarm_video_caches": False,
                        "network_watch_enabled": False, "network_confirm_delay_s": 0.0, "lq_judge_enabled": False,
                        "embedding_backend": "hashing", "vector_index_dir": folder / "indexes"}.items():
        setattr(settings, name, value)
    install_fake_speech()
    # a database file rather than the tests' in-memory one: a browser sends requests in parallel
    engine = create_engine(f"sqlite:///{folder / 'app.db'}", connect_args={"check_same_thread": False})
    crag = CragRetriever(store=WebStore(), min_chunk_score=settings.crag_min_chunk_score)
    gateway = AppGateway(sessionmaker(bind=engine, autoflush=False, future=True),
                         retriever=CragKnowledgeRetriever(crag), mcq_llm=FakeMCQProvider())
    gateway.ensure_ready()
    services = make_fake_services(app=gateway)
    services.crag = crag
    set_services(services)
    backend = make_backend(services, folder)
    for topic, source in backend.topics().items():
        if source:
            backend.build_index(topic, source)
    login = os.getenv("FAKE_WEB_LOGIN", "") not in ("", "0", "false")
    if login:  # FAKE_WEB_LOGIN=1: try the sign-in and the student view with two demo accounts
        from app.db.models.learner import LearnerProfile
        from webapi import auth

        auth._secret = secrets.token_bytes(32)  # this run only; never data/auth_secret
        with gateway.session_factory() as db:
            learner = LearnerProfile(display_name="Demo student")
            db.add(learner)
            db.flush()
            auth.create_account(db, username="admin", password="demo-admin", role="admin")
            auth.create_account(db, username="student", password="demo-student", role="student",
                                learner_id=learner.id)
            db.commit()
        print("Login on: admin / demo-admin, student / demo-student")
    print(f"Fake web app (data in {folder})")
    uvicorn.run(make_app(backend, auth_enabled=login), host="127.0.0.1", port=int(os.getenv("PORT", "8765")),
                log_level="warning")


if __name__ == "__main__":
    main()
