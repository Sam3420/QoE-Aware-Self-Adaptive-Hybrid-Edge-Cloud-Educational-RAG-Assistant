"""Sign in, sign out and who am I (the access rules themselves are in webapi/auth.py)."""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from webapi import auth
from webapi.backend import AgentBackend
from webapi.deps import get_backend

router = APIRouter(prefix="/auth", tags=["auth"])


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def _me(request: Request, user: auth.User) -> dict[str, Any]:
    return {"auth_enabled": auth.auth_enabled(request),
            "user": {"username": user.username, "role": user.role, "learner_id": user.learner_id,
                     "display_name": user.display_name}}


@router.post("/login")
def login(body: Credentials, request: Request, response: Response,
          backend: AgentBackend = Depends(get_backend)) -> dict[str, Any]:
    if not auth.auth_enabled(request):
        return _me(request, auth.LOCAL_ADMIN)
    user = auth.login(request, response, backend.services.app.session_factory, body.username, body.password)
    return _me(request, user)


@router.post("/logout")
def logout(response: Response) -> dict[str, bool]:
    auth.logout(response)
    return {"ok": True}


@router.get("/me")
def me(request: Request) -> dict[str, Any]:
    user = auth.current_user(request)
    if user is None:
        raise HTTPException(401, "Please sign in.")
    return _me(request, user)
