"""Research data (webapi/research.py): the coach chosen per session, one row per session for the teacher, the CSV,
and the learner's survey, with the access rules of webapi/auth.py."""
import csv
import io

from tests.test_web_api import PICKS, resume, to_questions, view, web  # noqa: F401  (web is a fixture)
from tests.test_web_auth import PASSWORD, client_for, site  # noqa: F401  (site is a fixture)


def finish(client, learner, coach_mode):
    step = client.post("/api/agent-sessions", json={"learner_id": learner, "topic_id": "photosynthesis",
                                                    "coach_mode": coach_mode}).json()
    assert step["ok"], step["error"]
    tid = step["thread_id"]
    assert view(client, tid)["values"]["coach_mode"] == coach_mode
    to_questions(client, tid)
    resume(client, tid, {"query": "How do plants make glucose from light?"}, {"type": "ask_question"})
    resume(client, tid, {"end": True}, {"type": "ask_question"})
    done = resume(client, tid, {"answers": PICKS, "rating": 4, "comment": "clear"}, {"type": "post_test_and_feedback"})
    assert done["finished"]
    return tid


def test_each_session_keeps_its_coach_choice_and_becomes_a_research_row(web):
    client, _ = web
    learner = client.post("/api/learners", json={"display_name": "R1"}).json()["id"]
    on, off = finish(client, learner, "rules"), finish(client, learner, "off")

    survey = client.get(f"/api/research/survey/{off}").json()
    assert survey["answers"] is None and "coach_useful" not in {q["id"] for q in survey["questions"]}
    assert "coach_useful" in {q["id"] for q in client.get(f"/api/research/survey/{on}").json()["questions"]}
    assert client.put(f"/api/research/survey/{off}", json={"answers": {"speed": 9}}).status_code == 422
    assert client.put(f"/api/research/survey/{off}", json={"answers": {"nope": 3}}).status_code == 422
    saved = client.put(f"/api/research/survey/{off}", json={"answers": {"speed": 4, "learned": 5}, "comment": " ok "})
    assert saved.status_code == 200 and saved.json()["answers"]["comment"] == "ok"

    rows = {r["session_id"]: r for r in client.get("/api/research/sessions").json()["rows"]}
    assert rows[on]["coach_mode"] == "rules" and rows[off]["coach_mode"] == "off"
    assert [rows[on]["session_no"], rows[off]["session_no"]] == [1, 2]
    row = rows[off]
    assert row["finished"] and row["questions"] == 1 and row["rating"] == 4 and row["comment"] == "clear"
    assert row["gain"] == round(row["post_score"] - row["pre_score"], 4)
    assert row["qoe_after"] is not None and row["sre_after"] is not None and row["reward"] is not None
    assert row["survey_speed"] == 4 and row["survey_learned"] == 5 and row["survey_ease"] is None

    sheet = list(csv.DictReader(io.StringIO(client.get("/api/research/sessions.csv").text)))
    assert len(sheet) == 2 and {r["coach_mode"] for r in sheet} == {"rules", "off"}

    client.put(f"/api/research/survey/{off}", json={"answers": {"speed": 4}, "comment": '=HYPERLINK("x")'})
    sheet = {r["session_id"]: r for r in csv.DictReader(io.StringIO(client.get("/api/research/sessions.csv").text))}
    assert sheet[off]["survey_comment"] == "'=HYPERLINK(\"x\")"  # stays text in Excel


def test_students_answer_only_their_own_survey_and_never_see_the_research_table(site):
    app, _, learners = site
    alice, bob = client_for(app, "alice"), client_for(app, "bob")
    step = alice.post("/api/agent-sessions", json={"learner_id": learners["alice"], "topic_id": "photosynthesis",
                                                   "coach_mode": "off"}).json()
    tid = step["thread_id"]
    assert alice.get(f"/api/research/survey/{tid}").status_code == 200
    assert alice.put(f"/api/research/survey/{tid}", json={"answers": {"speed": 3}}).status_code == 409  # not finished
    assert bob.get(f"/api/research/survey/{tid}").status_code == 403
    for path in ("/api/research/sessions", "/api/research/sessions.csv"):
        assert alice.get(path).status_code == 403
    teacher = client_for(app, "teacher")
    assert teacher.get("/api/research/sessions").json()["rows"][0]["participant"] == "alice"
