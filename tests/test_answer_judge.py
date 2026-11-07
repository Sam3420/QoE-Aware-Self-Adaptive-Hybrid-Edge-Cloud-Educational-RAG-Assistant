"""LQ for every answer: background grounding judge, the route's measured prior, and LQ in the session's QoE."""
import json

import pytest

from agent import answer_judge
from services.llm_clients import GenerationResult
from tests.conftest import ANSWERS, pass_pretest


class Verifier:
    """Fake grounding judge replying with a fixed share of supported claims."""

    def __init__(self, score):
        self.reply, self.calls = json.dumps({"score": score, "issue": ""}), 0

    def generate(self, request):
        self.calls += 1
        return GenerationResult(text=self.reply, provider="cloud", model="judge-fake", latency_ms=5.0)


@pytest.fixture
def judge_on(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "lq_judge_enabled", True)
    monkeypatch.setattr(settings, "lq_source", "langfuse")  # no evaluator scores in tests, so the judge is used


def _entry(question_no, model_used, **extra):
    return {"question_no": question_no, "model_used": model_used, **extra}


def test_judged_answers_keep_their_score_and_others_get_the_route_prior(services, judge_on):
    from config import settings

    services.verifier = Verifier(0.6)
    answer_judge.submit("s1", 1, "q", ["chunk"], "answer", "cloud")
    services.verifier = None  # e.g. no Groq key for the second answer: it cannot be judged
    answer_judge.submit("s1", 2, "q", ["chunk"], "answer", "local")
    lq = answer_judge.session_quality("s1", [_entry(1, "cloud:m"), _entry(2, "local:m"), _entry(3, "extractive:x")])
    assert lq.value == pytest.approx((0.6 + settings.lq_prior_local) / 2)
    assert (lq.scored, lq.answers) == (1, 2) and "grounding judge on 1" in lq.source  # extractive: no LQ


def test_p5_check_of_a_local_answer_is_reused(services, judge_on):
    lq = answer_judge.session_quality("s2", [_entry(1, "local:m", check_score=0.4, escalated=False)])
    assert lq.value == pytest.approx(0.4) and lq.scored == 1


def test_nothing_is_judged_while_the_cloud_is_unreachable(services, judge_on):
    from config import settings

    verifier = Verifier(0.9)
    services.verifier = verifier
    services.network_watch().record_probe(None)
    answer_judge.submit("s3", 1, "q", ["chunk"], "answer", "local")
    lq = answer_judge.session_quality("s3", [_entry(1, "local:m")])
    assert verifier.calls == 0 and lq.value == pytest.approx(settings.lq_prior_local) and lq.scored == 0


def test_a_session_gets_lq_from_the_judge_and_it_enters_qoe(runner, learner, services, judge_on):
    services.verifier = Verifier(0.8)
    out = runner.start_session(learner, "photosynthesis")
    tid = out["thread_id"]
    pass_pretest(runner, tid)
    runner.resume(tid, {"query": "How do plants convert sunlight into chemical energy?"})
    runner.resume(tid, {"end": True})
    final = runner.resume(tid, {"answers": ANSWERS, "rating": 4})["final_state"]
    lq = final["evaluation"]["lq"]
    assert lq["value"] == pytest.approx(0.8) and lq["scored"] == 1 and "grounding judge" in lq["source"]
    assert final["evaluation"]["metrics"]["LQ"] == pytest.approx(0.8)  # stored with the experience, used by kNN
