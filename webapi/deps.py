"""The shared AgentBackend, built on first use (and warmed at start-up)."""
import logging
import threading

from fastapi import Depends, HTTPException

from webapi import data
from webapi.backend import AgentBackend

logger = logging.getLogger(__name__)

_backend: AgentBackend | None = None
_lock = threading.Lock()


def create_backend() -> AgentBackend:
    """The real services, built once per process; a failed construction is retried on the next call."""
    global _backend
    with _lock:
        if _backend is None:
            _backend = AgentBackend()
        return _backend


def get_backend() -> AgentBackend:
    """FastAPI dependency (tests override it with a backend on fake services)."""
    try:
        return create_backend()
    except Exception as exc:  # the agent, DB or vector store could not be set up: say why
        logger.exception("backend initialisation failed")
        raise HTTPException(503, f"The backend services could not be initialised: {type(exc).__name__}: {exc}") from exc


def require_learner(learner_id: str, backend: AgentBackend = Depends(get_backend)) -> dict:
    learner = data.get_learner(backend.services.app.session_factory, learner_id)
    if learner is None:
        raise HTTPException(404, f"Learner {learner_id} does not exist.")
    return learner
