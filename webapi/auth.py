"""Login and role-based access for the web app: admin (every page and API) and student (own learning only).

- Accounts live in the app database (`user_accounts`); passwords are stored as salted scrypt hashes.
- A successful login sets an HttpOnly cookie holding a signed token (HMAC-SHA256 with AUTH_SECRET). Every request
  re-reads the account, so disabling an account or changing its password ends its sessions at once.
- `authorize` runs before every /api route and is deny-by-default: a student may call only the routes in
  STUDENT_ROUTES, and only for their own learner and their own learning sessions. Admins may call everything.
- With AUTH_ENABLED=false (local development, tests) every request is treated as an admin.

Accounts are created with scripts/create_user.py.
"""
import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models.user_account import UserAccount
from webapi import data
from webapi.backend import AgentBackend
from webapi.deps import get_backend

COOKIE = "qoe_session"
ROLES = ("admin", "student")
USERNAME = re.compile(r"^[A-Za-z0-9._-]{3,64}$")
MIN_PASSWORD = 8

# ---- passwords ---------------------------------------------------------------------------------

_N, _R, _P = 2 ** 14, 8, 1  # scrypt cost: about 50 ms and 16 MB per hash


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                                dklen=len(bytes.fromhex(digest)))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual.hex(), digest)


# ---- signed session tokens ---------------------------------------------------------------------

_secret_lock = threading.Lock()
_secret: bytes | None = None


def _signing_key() -> bytes:
    """AUTH_SECRET, or a random secret created once in data/auth_secret (so logins survive a restart)."""
    global _secret
    with _secret_lock:
        if _secret is None:
            settings = get_settings()
            if settings.auth_secret and settings.auth_secret.get_secret_value():
                _secret = settings.auth_secret.get_secret_value().encode()
            else:
                path = settings.resolved_data_root() / "auth_secret"
                if path.is_file() and path.read_text(encoding="utf-8").strip():
                    _secret = path.read_text(encoding="utf-8").strip().encode()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    value = secrets.token_urlsafe(48)
                    path.write_text(value, encoding="utf-8")
                    _secret = value.encode()
        return _secret


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _password_version(account: UserAccount) -> str:
    """Changes with the password hash, so a new password invalidates every earlier token."""
    return hashlib.sha256(account.password_hash.encode()).hexdigest()[:16]


def make_token(account: UserAccount, now: float | None = None) -> str:
    expires = int((now or time.time()) + get_settings().auth_session_hours * 3600)
    body = _b64(json.dumps({"uid": account.id, "pv": _password_version(account), "exp": expires}).encode())
    signature = _b64(hmac.new(_signing_key(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{signature}"


def read_token(token: str, now: float | None = None) -> dict[str, Any] | None:
    try:
        body, signature = token.split(".")
        expected = _b64(hmac.new(_signing_key(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        claims = json.loads(_unb64(body))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(claims, dict) or claims.get("exp", 0) < (now or time.time()):
        return None
    return claims


# ---- the current user --------------------------------------------------------------------------

@dataclass(frozen=True)
class User:
    id: str
    username: str
    role: str
    learner_id: str | None
    display_name: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


LOCAL_ADMIN = User(id="local", username="local", role="admin", learner_id=None, display_name="Local (no login)")


def auth_enabled(request: Request) -> bool:
    flag = getattr(request.app.state, "auth_enabled", None)
    return get_settings().auth_enabled if flag is None else flag


def _user_from_cookie(request: Request, factory: data.Factory) -> User | None:
    return _user_from_token(request.cookies.get(COOKIE, ""), factory)


def _user_from_token(token: str, factory: data.Factory) -> User | None:
    claims = read_token(token)
    if claims is None:
        return None
    with data.db_session(factory) as db:
        account = db.get(UserAccount, claims.get("uid"))
        if account is None or not account.active or claims.get("pv") != _password_version(account):
            return None
        name = None
        if account.learner_id:
            learner = data.get_learner(factory, account.learner_id)
            name = learner.get("display_name") if learner else None
        return User(account.id, account.username, account.role, account.learner_id, name or account.username)


def current_user(request: Request) -> User | None:
    """The user `authorize` attached to this request (None on public routes when nobody is signed in)."""
    return getattr(request.state, "user", None)


# ---- access policy -----------------------------------------------------------------------------

PUBLIC_ROUTES = {("POST", "/api/auth/login"), ("POST", "/api/auth/logout"), ("GET", "/api/auth/me"),
                 ("GET", "/api/health")}

# What a student's screens call (learning session, profile, history, speech). Each entry: method, path pattern,
# and which named group must be the student's own learner ("learner") or one of their sessions ("thread").
STUDENT_ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = tuple((m, re.compile(p)) for m, p in (
    ("GET", r"/api/(config|status|options|topics)"),
    ("GET", r"/api/learners"),  # filtered to the student's own learner by the route
    ("GET", r"/api/learners/(?P<learner>[^/]+)"),
    ("PUT", r"/api/learners/(?P<learner>[^/]+)/personalization"),
    ("GET", r"/api/learners/(?P<learner>[^/]+)/(assessments|mastery|history)"),
    ("POST", r"/api/agent-sessions"),  # the route checks that the body's learner is the student's own
    ("GET", r"/api/agent-sessions/(?P<thread>[^/]+)"),
    ("POST", r"/api/agent-sessions/(?P<thread>[^/]+)/(resume|resume-stream)"),
    ("POST", r"/api/speech/(stt|tts)"),
    ("GET", r"/api/research/survey/(?P<thread>[^/]+)"),  # the survey after their own session
    ("PUT", r"/api/research/survey/(?P<thread>[^/]+)"),
))


def student_may(user: User, method: str, path: str, owns_session: Callable[[str, str], bool]) -> bool:
    """Whether a student may make this call (pure apart from the session-ownership lookup)."""
    if user.learner_id is None:
        return False
    for allowed_method, pattern in STUDENT_ROUTES:
        match = pattern.fullmatch(path)
        if allowed_method != method or match is None:
            continue
        groups = match.groupdict()
        if groups.get("learner") is not None and groups["learner"] != user.learner_id:
            return False
        if groups.get("thread") is not None and not owns_session(groups["thread"], user.learner_id):
            return False
        return True
    return False


def _backend(request: Request) -> AgentBackend:
    """The backend as routes get it (honouring a test's dependency override), built only when needed."""
    return request.app.dependency_overrides.get(get_backend, get_backend)()


def authorize(request: Request) -> None:
    """Router-level dependency of every /api route: attach the user, then allow or refuse the call."""
    if not auth_enabled(request):
        request.state.user = LOCAL_ADMIN
        return
    method, path = request.method.upper(), request.scope["path"].rstrip("/") or "/"
    if (method, path) == ("GET", "/api/health"):  # liveness: no database lookup
        request.state.user = None
        return
    factory = _backend(request).services.app.session_factory
    user = _user_from_cookie(request, factory)
    request.state.user = user
    if (method, path) in PUBLIC_ROUTES:
        return
    if user is None:
        raise HTTPException(401, "Please sign in.")
    if user.is_admin:
        return
    if not student_may(user, method, path, lambda thread, learner: data.session_exists(factory, thread, learner)):
        raise HTTPException(403, "This page is only available to administrators.")


def require_admin(request: Request, backend: AgentBackend = Depends(get_backend)) -> User:
    """For routes outside /api (the API docs): an admin, or 404 so the docs' existence is not revealed."""
    if not auth_enabled(request):
        return LOCAL_ADMIN
    user = _user_from_cookie(request, backend.services.app.session_factory)
    if user is None or not user.is_admin:
        raise HTTPException(404, "Not Found")
    return user


def own_learner_only(request: Request, learner_id: str) -> None:
    """For routes that take the learner in the body: a student may act only as themself."""
    user = current_user(request)
    if user is not None and not user.is_admin and user.learner_id != learner_id:
        raise HTTPException(403, "You can only start sessions for your own account.")


# ---- login, logout -----------------------------------------------------------------------------

_failures: dict[str, list[float]] = {}
_failures_lock = threading.Lock()
MAX_FAILURES, FAILURE_WINDOW_S = 5, 300


def _throttled(username: str) -> bool:
    now = time.time()
    with _failures_lock:
        recent = [t for t in _failures.get(username, []) if now - t < FAILURE_WINDOW_S]
        _failures[username] = recent
        return len(recent) >= MAX_FAILURES


def _record_failure(username: str) -> None:
    with _failures_lock:
        _failures.setdefault(username, []).append(time.time())


def login(request: Request, response: Response, factory: data.Factory, username: str, password: str) -> User:
    key = username.strip().lower()
    if _throttled(key):
        raise HTTPException(429, "Too many failed sign-ins. Wait five minutes and try again.")
    with data.db_session(factory) as db:
        account = db.scalar(select(UserAccount).where(UserAccount.username == key))
        ok = account is not None and account.active and verify_password(password, account.password_hash)
        if not ok:
            if account is None:
                verify_password(password, hash_password("timing"))  # same cost whether or not the user exists
            _record_failure(key)
            raise HTTPException(401, "Wrong username or password.")
        token = make_token(account)
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").startswith("https")
    response.set_cookie(COOKIE, token, max_age=int(get_settings().auth_session_hours * 3600), httponly=True,
                        samesite="lax", secure=secure, path="/")
    with _failures_lock:
        _failures.pop(key, None)
    user = _user_from_token(token, factory)
    if user is None:  # the account changed between the check and now
        raise HTTPException(401, "Wrong username or password.")
    return user


def logout(response: Response) -> None:
    response.delete_cookie(COOKIE, path="/")


# ---- account management (scripts/create_user.py) -----------------------------------------------

def create_account(db: Session, *, username: str, password: str, role: str,
                   learner_id: str | None = None) -> UserAccount:
    key = username.strip().lower()
    if not USERNAME.fullmatch(key):
        raise ValueError("Username: 3-64 characters, letters, digits, '.', '_' or '-'.")
    if role not in ROLES:
        raise ValueError(f"Role must be one of {ROLES}.")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"Password: at least {MIN_PASSWORD} characters.")
    if role == "student" and not learner_id:
        raise ValueError("A student account needs a learner profile.")
    if db.scalar(select(UserAccount).where(UserAccount.username == key)) is not None:
        raise ValueError(f"Username '{key}' is taken.")
    account = UserAccount(username=key, password_hash=hash_password(password), role=role,
                          learner_id=learner_id if role == "student" else None)
    db.add(account)
    db.flush()
    return account


def set_password(db: Session, username: str, password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"Password: at least {MIN_PASSWORD} characters.")
    account = db.scalar(select(UserAccount).where(UserAccount.username == username.strip().lower()))
    if account is None:
        raise ValueError(f"No account '{username}'.")
    account.password_hash = hash_password(password)
