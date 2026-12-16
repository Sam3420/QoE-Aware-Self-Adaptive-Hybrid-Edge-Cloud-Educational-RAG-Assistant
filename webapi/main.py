"""The one server: the JSON API under /api and the built React app (frontend/dist) at /.

    python -m uvicorn webapi.main:app --host 127.0.0.1 --port 8501     (from the repository root)

The text-question and recommendation routes are the existing ones (app/api/routes); they are wired to the same
services and database as the learning sessions.
"""
import logging
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from sqlalchemy.orm import Session

from app.api import dependencies as core
from app.api.routes import health, interactions, recommendations
from app.core.config import get_settings
from app.core.logging import configure_logging
from telemetry import tracing
from webapi import auth, deps
from webapi.backend import AgentBackend
from webapi.routes import auth as auth_routes
from webapi.routes import learners, research, sessions, speech, system

logger = logging.getLogger(__name__)

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


def _db_session(backend: AgentBackend = Depends(deps.get_backend)) -> Iterator[Session]:
    session = backend.services.app.session_factory()
    try:
        yield session
    finally:
        session.close()


def _llm(backend: AgentBackend = Depends(deps.get_backend)):
    return backend.assistant_llm or core.get_llm_provider(get_settings())


def _recommender(backend: AgentBackend = Depends(deps.get_backend)):
    return backend.recommender()


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    def warm() -> None:  # tables, services and model warm-up, so the first page does not wait for them
        try:
            deps.create_backend()
        except Exception:  # reported to the browser by the first request, which retries
            logger.exception("backend initialisation failed at start-up")

    if deps.get_backend not in app.dependency_overrides:
        threading.Thread(target=warm, name="backend-init", daemon=True).start()
    yield
    tracing.shutdown()  # flush Langfuse on server shutdown


def create_app(dist: Path = DIST, *, auth_enabled: bool | None = None) -> FastAPI:
    """auth_enabled: None follows AUTH_ENABLED (default on); False makes every visitor an admin (tests, demos)."""
    configure_logging(get_settings().log_level)
    login = get_settings().auth_enabled if auth_enabled is None else auth_enabled
    # With login on, the API docs are served below to admins only, not by FastAPI's open defaults.
    app = FastAPI(title=get_settings().app_name, lifespan=_lifespan,
                  **({"docs_url": None, "redoc_url": None, "openapi_url": None} if login else {}))
    app.state.auth_enabled = login
    app.include_router(health.router)
    for module in (auth_routes, health, interactions, recommendations, sessions, learners, system, speech, research):
        app.include_router(module.router, prefix="/api", dependencies=[Depends(auth.authorize)])
    app.dependency_overrides.update({core.get_db_session: _db_session, core.get_llm_provider: _llm,
                                     recommendations.get_recommender: _recommender})

    if login:
        @app.get("/openapi.json", include_in_schema=False)
        def openapi(_: auth.User = Depends(auth.require_admin)):
            return JSONResponse(app.openapi())

        @app.get("/docs", include_in_schema=False)
        def docs(_: auth.User = Depends(auth.require_admin)):
            return get_swagger_ui_html(openapi_url="/openapi.json", title=f"{app.title} · API")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        """A built file, or index.html so a reload on any screen works."""
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "No such API route.")
        index = dist / "index.html"
        if not index.is_file():
            return HTMLResponse("<p>The web app is not built yet. Run <code>npm install</code> and "
                                "<code>npm run build</code> in <code>frontend/</code>, then reload.</p>", 503)
        file = (dist / path).resolve()
        if path and file.is_file() and file.is_relative_to(dist.resolve()):
            return FileResponse(file)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
