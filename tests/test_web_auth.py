"""Login and role-based access of the web app (webapi/auth.py): admins see everything, students only their own
learning. Runs the real routes over fake services, with AUTH_ENABLED on."""
import pytest
from fastapi.testclient import TestClient

from app.db.models.learner import LearnerProfile
from config import settings
from tests.fake_web import make_app, make_backend
from webapi import auth

PASSWORD = "correct-horse-1"


@pytest.fixture
def site(services, tmp_path, monkeypatch):
    """The app with login on, one admin and two students (each with a learner profile)."""
    monkeypatch.setattr(settings, "vector_index_dir", tmp_path / "indexes")
    monkeypatch.setattr(settings, "embedding_backend", "hashing")
    monkeypatch.setattr(auth, "_secret", b"test-signing-key")  # never write data/auth_secret from a test
    monkeypatch.setattr(auth, "_failures", {})
    backend = make_backend(services, tmp_path)
    app = make_app(backend, auth_enabled=True)
    factory = backend.services.app.session_factory
    learners = {}
    with factory() as db:
        for name in ("alice", "bob"):
            learner = LearnerProfile(display_name=name.title())
            db.add(learner)
            db.flush()
            learners[name] = learner.id
            auth.create_account(db, username=name, password=PASSWORD, role="student", learner_id=learner.id)
        auth.create_account(db, username="teacher", password=PASSWORD, role="admin")
        db.commit()
    return app, backend, learners


def client_for(app, username=None):
    client = TestClient(app)
    if username:
        response = client.post("/api/auth/login", json={"username": username, "password": PASSWORD})
        assert response.status_code == 200, response.text
    return client


def test_nothing_but_sign_in_and_liveness_without_a_login(site):
    app, _, learners = site
    anonymous = client_for(app)
    assert anonymous.get("/api/health").status_code == 200
    assert anonymous.get("/api/auth/me").status_code == 401
    for path in ("/api/learners", "/api/status", "/api/adaptation", f"/api/learners/{learners['alice']}/history"):
        assert anonymous.get(path).status_code == 401, path
    assert anonymous.post("/api/agent-sessions", json={"learner_id": learners["alice"]}).status_code == 401
    assert anonymous.get("/docs").status_code == 404 and anonymous.get("/openapi.json").status_code == 404
    assert anonymous.get("/session").status_code in (200, 503)  # the page shell itself is public; its data is not


def test_wrong_passwords_are_refused_and_then_throttled(site):
    app, _, _ = site
    client = client_for(app)
    for _ in range(auth.MAX_FAILURES):
        assert client.post("/api/auth/login", json={"username": "alice", "password": "nope"}).status_code == 401
    assert client.post("/api/auth/login", json={"username": "alice", "password": PASSWORD}).status_code == 429


def test_a_student_sees_only_their_own_learning(site):
    app, _, learners = site
    alice = client_for(app, "alice")
    me = alice.get("/api/auth/me").json()["user"]
    assert me["role"] == "student" and me["learner_id"] == learners["alice"] and me["display_name"] == "Alice"

    assert [row["id"] for row in alice.get("/api/learners").json()] == [learners["alice"]]
    assert alice.get(f"/api/learners/{learners['alice']}/history").status_code == 200
    assert alice.get(f"/api/learners/{learners['bob']}/history").status_code == 403
    assert alice.get(f"/api/learners/{learners['bob']}").status_code == 403
    status = alice.get("/api/status").json()
    assert status["db"]["url"] == "" and status["db"]["counts"] == {}  # no server paths or counts for students

    for method, path in (("GET", "/api/adaptation"), ("GET", "/api/activity"), ("POST", "/api/monitoring/measure"),
                         ("POST", "/api/learners"), ("POST", "/api/retrieve"), ("GET", "/api/recommender"),
                         ("POST", "/api/topics/build-missing")):
        assert alice.request(method, path, json={}).status_code == 403, path

    assert alice.post("/api/agent-sessions", json={"learner_id": learners["bob"]}).status_code == 403
    step = alice.post("/api/agent-sessions", json={"learner_id": learners["alice"], "topic_id": "photosynthesis"})
    assert step.status_code == 200 and step.json()["ok"], step.text
    thread = step.json()["thread_id"]
    assert alice.get(f"/api/agent-sessions/{thread}").status_code == 200

    bob = client_for(app, "bob")  # another student cannot read or answer alice's session
    assert bob.get(f"/api/agent-sessions/{thread}").status_code == 403
    assert bob.post(f"/api/agent-sessions/{thread}/resume", json={"payload": {}}).status_code == 403


def test_an_admin_sees_everything_and_the_api_docs(site):
    app, _, learners = site
    admin = client_for(app, "teacher")
    assert admin.get("/api/auth/me").json()["user"]["role"] == "admin"
    assert {row["id"] for row in admin.get("/api/learners").json()} >= set(learners.values())
    assert admin.get(f"/api/learners/{learners['bob']}/history").status_code == 200
    assert admin.get("/api/status").json()["db"]["url"]
    assert admin.get("/openapi.json").status_code == 200 and admin.get("/docs").status_code == 200


def test_logout_and_a_new_password_end_the_session(site):
    app, backend, _ = site
    alice = client_for(app, "alice")
    alice.post("/api/auth/logout")
    assert alice.get("/api/auth/me").status_code == 401

    alice = client_for(app, "alice")
    with backend.services.app.session_factory() as db:
        auth.set_password(db, "alice", "another-password-2")
        db.commit()
    assert alice.get("/api/auth/me").status_code == 401  # the old cookie no longer matches the password


def test_a_tampered_or_expired_token_is_rejected(monkeypatch):
    monkeypatch.setattr(auth, "_secret", b"unit-test-key")
    account = type("A", (), {"id": "u1", "password_hash": "h"})()
    token = auth.make_token(account)
    assert auth.read_token(token)["uid"] == "u1"
    body, signature = token.split(".")
    assert auth.read_token(f"{body}x.{signature}") is None
    assert auth.read_token(token, now=10 ** 12) is None


def test_the_student_route_rules():
    student = auth.User("u", "s", "student", "L1")
    mine = lambda thread, learner: thread == "T1" and learner == "L1"  # noqa: E731
    assert auth.student_may(student, "GET", "/api/learners/L1/mastery", mine)
    assert not auth.student_may(student, "GET", "/api/learners/L2/mastery", mine)
    assert auth.student_may(student, "POST", "/api/agent-sessions/T1/resume-stream", mine)
    assert not auth.student_may(student, "POST", "/api/agent-sessions/T2/resume", mine)
    assert not auth.student_may(student, "DELETE", "/api/learners/L1", mine)
    assert not auth.student_may(student, "GET", "/api/learners/L1/recommendations", mine)
    assert not auth.student_may(auth.User("u", "s", "student", None), "GET", "/api/config", mine)


def test_passwords_are_hashed_with_a_salt():
    first, second = auth.hash_password("secret-pass"), auth.hash_password("secret-pass")
    assert first != second and "secret-pass" not in first
    assert auth.verify_password("secret-pass", first) and not auth.verify_password("wrong", first)
