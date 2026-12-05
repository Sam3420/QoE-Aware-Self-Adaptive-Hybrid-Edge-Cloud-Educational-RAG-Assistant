"""The web app's API (webapi/): what the React screens call, over the real graph on fake services."""
import json

import pytest
from fastapi.testclient import TestClient

from config import settings
from tests.conftest import ANSWERS
from tests.fake_web import make_app, make_backend
from tests.youtube_fakes import OBJECTIVE
from webapi.main import create_app

PICKS = ["ABCD".index(a) for a in ANSWERS]


@pytest.fixture
def web(services, tmp_path, monkeypatch):
    """A client of the whole web app, and the backend behind it."""
    monkeypatch.setattr(settings, "vector_index_dir", tmp_path / "indexes")
    monkeypatch.setattr(settings, "embedding_backend", "hashing")
    backend = make_backend(services, tmp_path)
    return TestClient(make_app(backend)), backend


def view(client, tid):
    response = client.get(f"/api/agent-sessions/{tid}")
    assert response.status_code == 200, response.text
    return response.json()


def resume(client, tid, payload, expect=None):
    step = client.post(f"/api/agent-sessions/{tid}/resume", json={"payload": payload, "expect": expect}).json()
    assert step["ok"], step["error"]
    return view(client, tid)


def start(client, topic="photosynthesis"):
    learner = client.post("/api/learners", json={"display_name": "Web learner"}).json()["id"]
    step = client.post("/api/agent-sessions", json={"learner_id": learner, "topic_id": topic}).json()
    assert step["ok"], step["error"]
    assert "final_state" not in step and "out" not in step  # the raw state holds answer keys
    return learner, step["thread_id"]


def assert_no_answer_keys(snapshot):
    text = json.dumps(snapshot)
    assert "answer_index" not in text and "test_items" not in text


def to_questions(client, tid, answers=PICKS):
    pause = resume(client, tid, {"answers": answers}, {"type": "pre_test"})["interrupt"]
    return resume(client, tid, {"item_id": pause["items"][0]["item_id"]}, {"type": "select_video"})


def test_a_whole_session_without_ever_sending_answers_before_the_submit(web):
    client, _ = web
    learner, tid = start(client)

    before = view(client, tid)
    assert before["interrupt"]["type"] == "pre_test" and before["interrupt"]["items"]
    assert all(set(i) <= {"question_no", "item_id", "question", "options", "concept", "concept_id", "reason", "source"}
               for i in before["interrupt"]["items"])
    assert_no_answer_keys(before)

    asking = to_questions(client, tid)
    assert asking["interrupt"]["type"] == "ask_question" and asking["values"]["policy_id"] and asking["engine"]
    assert asking["values"]["pre_result"] == {"correct": 5, "total": 5,
                                              "competency": asking["values"]["pre_result"]["competency"]}
    assert_no_answer_keys(asking)

    # the question step streams: tokens (when the model streams), then the finished step
    with client.stream("POST", f"/api/agent-sessions/{tid}/resume-stream", json={
            "payload": {"query": "How do plants make glucose from light?"},
            "expect": {"type": "ask_question", "question_no": 1}}) as response:
        assert response.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in response.iter_lines() if line]
    assert events[-1]["step"]["ok"] and all({"token", "reset", "step"} & set(e) for e in events)
    answered = view(client, tid)
    assert len(answered["conversation"]) == 1 and answered["conversation"][0]["response"]

    wrapup = resume(client, tid, {"end": True}, {"type": "ask_question"})
    assert wrapup["interrupt"]["type"] == "post_test_and_feedback"
    assert_no_answer_keys(wrapup)

    done = resume(client, tid, {"answers": PICKS, "rating": 4, "comment": "clear"}, {"type": "post_test_and_feedback"})
    assert done["finished"] and done["values"]["post_review"]["items"][0]["answer"]  # revealed after scoring
    # the summary screen's evaluation: baseline for a first session, unavailable weighted metrics disclosed
    evaluation = done["values"]["evaluation"]
    assert evaluation["status"] == "completed" and evaluation["baseline_used"] and evaluation["lq"]
    assert {"qoe_after", "sre_after", "reward", "utility_after"} <= set(evaluation)
    assert any(evaluation["metrics"][m] is None for m in done["weighted_metrics"] if m in evaluation["metrics"])
    assert done["experience"]["policy_id"] and done["feedback"][0]["rating"] == 4

    # the other screens read the same session
    history = client.get(f"/api/learners/{learner}/history").json()
    assert history[0]["kind"] == "agent (finished)" and history[0]["questions"] == 1
    assert client.get(f"/api/learners/{learner}/mastery", params={"topic": "photosynthesis", "session": tid}).is_success
    assert [a["type"] for a in client.get(f"/api/learners/{learner}/assessments").json()]
    assert client.get("/api/activity").json()["agent_sessions"] == 1
    assert client.get("/api/adaptation").json()["experiences"]
    status = client.get("/api/status").json()
    assert status["db"]["ok"] and status["db"]["counts"]["learners"] == 1
    assert "cpu" in client.post("/api/monitoring/measure").json()
    assert client.get("/api/options").json()["catalogue"]


def test_a_stale_reply_is_refused_and_the_session_does_not_move(web):
    client, _ = web
    _, tid = start(client)
    resume(client, tid, {"answers": PICKS}, {"type": "pre_test"})
    # a second click on "Submit warmup test": the session is at the video choice now
    step = client.post(f"/api/agent-sessions/{tid}/resume",
                       json={"payload": {"answers": PICKS}, "expect": {"type": "pre_test"}}).json()
    assert not step["ok"] and step["error"].startswith("StaleReply")
    assert view(client, tid)["interrupt"]["type"] == "select_video"
    assert client.get("/api/agent-sessions/nope").status_code == 404


def test_text_questions_use_the_apps_own_route_and_belong_to_their_learner(web):
    client, _ = web
    learner = client.post("/api/learners", json={"display_name": "Asker"}).json()["id"]
    other = client.post("/api/learners", json={"display_name": "Other"}).json()["id"]
    chat = client.post(f"/api/learners/{learner}/chat-sessions").json()["session_id"]
    answer = client.post(f"/api/sessions/{chat}/interactions/text-question", json={"question": "What is osmosis?"})
    assert answer.status_code == 200, answer.text
    rows = client.get(f"/api/learners/{learner}/chat-sessions/{chat}").json()
    assert rows[0]["status"] == "completed" and "fake assistant" in rows[0]["assistant_output"]
    assert rows[0]["runtime_configuration"] and rows[0]["occurred_at"].endswith("+00:00")
    assert client.get(f"/api/learners/{other}/chat-sessions/{chat}").status_code == 404


def test_recommendations_are_ranked_and_feedback_is_recorded(web):
    client, backend = web
    learner = client.post("/api/learners", json={"display_name": "Viewer"}).json()["id"]
    assert client.get("/api/recommender").json()["configured"]
    run = client.post(f"/api/learners/{learner}/recommendations", json={
        "topic_id": "photosynthesis", "objective": OBJECTIVE, "concepts": ["chlorophyll"]}).json()
    top = run["recommendations"][0]
    assert top["title"] == "Photosynthesis explained simply"
    assert "Transcript (en, manual captions) addresses the objective" in top["explanation"]
    for event in ("displayed", "accepted"):
        recorded = client.post(f"/api/recommendations/{run['id']}/events",
                               json={"event_type": event, "item_id": top["item_id"]})
        assert recorded.status_code == 201
    assert client.get(f"/api/recommendations/{run['id']}").json()["reward"] is not None
    assert client.get(f"/api/learners/{learner}/needs", params={"topic": "photosynthesis"}).is_success


def test_a_missing_youtube_key_is_reported(services, tmp_path):
    client = TestClient(make_app(make_backend(services, tmp_path, api_key=None)))
    assert client.get("/api/recommender").json()["configured"] is False


def test_uploads_cannot_leave_the_upload_folder(web, tmp_path):
    client, backend = web
    for topic in ("../escape", "a/b", "UPPER", ""):
        assert client.post("/api/topics", json={"topic": topic, "text": "Water evaporates."}).status_code == 422
    assert not list(tmp_path.rglob("escape*"))
    assert client.post("/api/topics", json={"topic": "water_cycle", "text": "   "}).status_code == 422
    saved = client.post("/api/topics", json={"topic": "water_cycle", "text": "Water evaporates, condenses and rains."})
    assert saved.status_code == 201, saved.text
    assert (backend.upload_dir() / "water_cycle.txt").is_file()
    rows = {r["topic_id"]: r for r in client.get("/api/topics").json()["topics"]}
    assert rows["water_cycle"]["compatible"]
    found = client.post("/api/retrieve", json={"topic": "water_cycle", "query": "why does water evaporate"}).json()
    assert found["chunks"] and found["top_score"] > 0
    assert client.post("/api/retrieve", json={"topic": "../x", "query": "q"}).status_code == 404


def test_the_config_screen_gets_no_secrets(web, monkeypatch):
    from pydantic import SecretStr

    client, _ = web
    for name in ("groq_api_key", "youtube_api_key", "hf_token"):
        monkeypatch.setattr(settings, name, SecretStr(f"secret-value-of-{name}"))
    text = client.get("/api/config").text + client.get("/api/status").text
    assert "secret-value" not in text and client.get("/api/config").json()["youtube_key_set"]


def test_the_server_serves_the_built_app_and_only_files_inside_it(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    client = TestClient(create_app(dist))
    assert client.get("/session?learner=abc").text == "<div id=root></div>"  # a reload on any screen
    assert client.get("/assets/app.js").text == "console.log(1)"
    for path in ("/..%2Fsecret.txt", "/assets/..%2F..%2Fsecret.txt", "/%2E%2E/secret.txt"):
        assert "do not serve" not in client.get(path).text
    assert client.get("/api/nothing-here").status_code == 404
    assert client.get("/health").json() == client.get("/api/health").json() == {"status": "ok"}
    assert TestClient(create_app(tmp_path / "missing")).get("/").status_code == 503  # not built yet
