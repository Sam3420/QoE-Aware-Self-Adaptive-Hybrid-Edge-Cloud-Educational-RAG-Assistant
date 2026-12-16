"""Learning sessions: start the agent, read where it is, and answer its interrupts (with streamed answers)."""
import json
import queue
import threading
from collections.abc import Iterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from webapi.auth import own_learner_only
from webapi.backend import AgentBackend, StepResult
from webapi.deps import get_backend
from webapi.serialize import clean
from webapi.views import session_view

router = APIRouter(prefix="/agent-sessions", tags=["learning sessions"])


class StartSession(BaseModel):
    learner_id: str
    topic_id: str = ""  # empty: the session pauses at the topic choice
    coach_mode: Literal["rules", "off"] | None = None  # the proactive coach for this session; None: COACH_MODE


class Reply(BaseModel):
    payload: dict[str, Any]
    expect: dict[str, Any] | None = None  # fields of the interrupt being answered, e.g. {"type": "pre_test"}


def step_json(step: StepResult) -> dict[str, Any]:
    """The step without the runner's raw return value: a final_state holds answer keys."""
    return clean({"ok": step.error is None, "thread_id": (step.out or {}).get("thread_id"), "trace": step.trace,
                  "elapsed_ms": step.elapsed_ms, "error": step.error, "error_traceback": step.error_traceback})


def _require_session(backend: AgentBackend, thread_id: str) -> None:
    if backend.get_state(thread_id) is None:
        raise HTTPException(404, f"Session {thread_id} has no agent checkpoint.")


@router.post("")
def start_session(body: StartSession, request: Request, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    own_learner_only(request, body.learner_id)
    return step_json(backend.start_session(body.learner_id, body.topic_id, body.coach_mode))


@router.get("/{thread_id}")
def get_session(thread_id: str, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    view = session_view(backend, thread_id)
    if view is None:
        raise HTTPException(404, f"Session {thread_id} has no agent checkpoint.")
    return view


@router.post("/{thread_id}/resume")
def resume(thread_id: str, body: Reply, backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    _require_session(backend, thread_id)
    return step_json(backend.resume(thread_id, body.payload, body.expect))


_DONE = object()


@router.post("/{thread_id}/resume-stream")
def resume_stream(thread_id: str, body: Reply, backend: AgentBackend = Depends(get_backend)) -> StreamingResponse:
    """Like resume, as JSON lines: {"token": text} while the model writes, {"reset": true} when that route failed
    and another will answer, and finally {"step": ...}. The streamed text is a preview; the stored turn replaces it."""
    _require_session(backend, thread_id)
    texts: queue.Queue[Any] = queue.Queue()

    def work() -> None:
        step: StepResult | None = None
        try:
            step = backend.resume_streaming(thread_id, body.payload, texts.put, body.expect)
        finally:
            texts.put((_DONE, step or StepResult(None, error="The step stopped unexpectedly; see the server log.")))

    def lines() -> Iterator[str]:
        # the step runs to the end even if the browser goes away, so the checkpoint is never left half-way
        threading.Thread(target=work, name="answer-stream", daemon=True).start()
        while True:
            item = texts.get()
            if isinstance(item, tuple) and item[0] is _DONE:
                yield json.dumps({"step": step_json(item[1])}) + "\n"
                return
            yield json.dumps({"reset": True} if item is None else {"token": item}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})
