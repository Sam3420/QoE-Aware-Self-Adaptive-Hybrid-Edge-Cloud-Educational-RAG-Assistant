"""Per-question adaptation: network watch, deadline hedge, mid-session policy switch, segments and drift."""
import random
import time

import pytest

from agent import question_policy
from agent.experience_store import ExperienceStore
from agent.policy_engine import PolicyEngine, stability
from services.fakes import FakeLLMClient
from services.llm_clients import GenerationRequest, LLMError
from services.network_watch import NetworkWatch, classify_rtt
from tests.conftest import ANSWERS, favour, pass_pretest, seed_experiences

QUESTION = "How do plants convert sunlight into chemical energy?"
ADVANCED = {"rtt_ms": 180.0, "cpu": 0.35, "mem": 0.55, "competency_num": 1.0, "last_qoe": 0.5}


def _watch(**kw):
    return NetworkWatch(lambda: 100.0, interval_s=10, good_rtt_ms=250, slow_rtt_ms=1000, recover_readings=2, **kw)


# ---- network watch ------------------------------------------------------------------------------------

def test_watch_goes_down_at_once_and_recovers_after_two_good_readings():
    watch = _watch()
    assert watch.status() == "unknown"
    watch.record_probe(120.0)
    assert watch.status() == "good"
    watch.record_probe(None)
    assert watch.status() == "down" and not watch.recovered()
    watch.record_probe(110.0)
    assert watch.status() == "down"  # one lucky probe is not enough
    watch.record_probe(115.0)
    assert watch.status() == "good" and watch.recovered()
    watch.record_probe(1500.0)
    assert watch.status() == "slow"


def test_failed_cloud_call_marks_down_and_successes_set_the_deadline():
    watch = _watch()
    assert watch.deadline_s(2.5, 8.0) == 2.5  # no history: the floor
    for ms in [1000.0] * 18 + [5000.0, 9000.0]:
        watch.report_call(True, ms)
    assert watch.deadline_s(2.5, 8.0) == 5.0  # p95 of the recent cloud answers
    for _ in range(20):
        watch.report_call(True, 12000.0)
    assert watch.deadline_s(2.5, 8.0) == 8.0  # clipped to the cap
    watch.report_call(False)
    assert watch.status() == "down"


def test_poll_with_a_working_probe_stays_good_and_fresh():
    calls = []

    def probe():
        calls.append(1)
        return 30.0

    watch = NetworkWatch(probe, interval_s=10, good_rtt_ms=250, slow_rtt_ms=600, recover_readings=2)
    for _ in range(3):  # every poll calls the probe again (the first reading must not replace the probe)
        watch.poll()
    assert len(calls) == 3 and watch.status() == "good" and watch.fresh_probe(20) == (True, 30.0)


def test_one_failed_probe_is_retried_before_the_network_counts_as_down():
    outcomes = iter([RuntimeError("blip"), 25.0, RuntimeError("no route"), RuntimeError("no route")])

    def probe():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    watch = NetworkWatch(probe, interval_s=10, good_rtt_ms=250, slow_rtt_ms=600, recover_readings=2,
                         confirm_delay_s=0.0)
    watch.record_probe(20.0)
    watch.poll()  # fails, then the retry succeeds: still good
    assert watch.status() == "good" and watch.snapshot()["last_error"] is None
    watch.poll()  # fails twice: down, with the reason kept
    assert watch.status() == "down" and "no route" in watch.snapshot()["last_error"]


def test_poll_counts_a_probe_exception_as_down():
    def broken():
        raise RuntimeError("no route")

    watch = NetworkWatch(broken, interval_s=10, good_rtt_ms=250, slow_rtt_ms=1000, recover_readings=2)
    watch.poll()
    assert watch.status() == "down"


def test_context_rtt_classification():
    assert classify_rtt(5000, fail_ms=5000, slow_rtt_ms=1000) == "down"
    assert classify_rtt(1200, fail_ms=5000, slow_rtt_ms=1000) == "slow"
    assert classify_rtt(80, fail_ms=5000, slow_rtt_ms=1000) == "good"


# ---- deadline hedge -------------------------------------------------------------------------------------

class SlowClient(FakeLLMClient):
    def __init__(self, *args, delay_s, **kw):
        super().__init__(*args, **kw)
        self.delay_s, self.calls = delay_s, 0

    def generate(self, request):
        self.calls += 1
        time.sleep(self.delay_s)
        return super().generate(request)


class FailingClient(FakeLLMClient):
    def generate(self, request):
        raise LLMError("boom")


def _request():
    return GenerationRequest(system="s", prompt="Question: q\nAnswer:", max_tokens=50, temperature=0.0)


@pytest.fixture
def fast_hedge(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "hedge_min_s", 0.05)
    monkeypatch.setattr(settings, "hedge_max_s", 0.1)


def test_late_cloud_answer_is_hedged_by_the_local_model(services, fast_hedge):
    services.router.clients["cloud"] = SlowClient("cloud", "slow-cloud", 1.0, delay_s=0.6)
    started = time.perf_counter()
    result, delivery, deadline_ms = question_policy.generate(services.router, "cloud", _request())
    assert result.provider == "local" and delivery == "hedge" and deadline_ms == pytest.approx(50.0)
    assert time.perf_counter() - started < 0.5  # did not wait for the slow cloud answer


def test_fast_cloud_answer_never_starts_the_local_model(services, fast_hedge):
    local = SlowClient("local", "local-fake", 1.0, delay_s=0.0)
    services.router.clients["local"] = local
    result, delivery, _ = question_policy.generate(services.router, "cloud", _request())
    assert result.provider == "cloud" and delivery == "normal" and local.calls == 0


def test_cloud_failure_before_the_deadline_is_raised_for_the_normal_fallback(services, fast_hedge):
    services.router.clients["cloud"] = FailingClient("cloud", "broken", 1.0)
    with pytest.raises(LLMError):
        question_policy.generate(services.router, "cloud", _request())


def test_router_skips_the_cloud_while_the_watch_says_down(services):
    watch = services.network_watch()
    assert services.router.is_available("cloud")
    watch.record_probe(None)
    assert not services.router.is_available("cloud") and services.router.is_available("local")


# ---- engine ---------------------------------------------------------------------------------------------

def test_mid_session_selection_never_explores(services, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "policy_engine", "v2")
    monkeypatch.setattr(settings, "policy_v2_epsilon", 1.0)  # would always explore if allowed
    services.experiences = ExperienceStore(services.app.session_factory, index_dir=None)  # v2 embedder, in memory
    seed_experiences(services, [("P1", 0.8), ("P1", 0.8), ("P2", 0.6)], context=ADVANCED)
    engine = PolicyEngine(services.experience_store(), random.Random(0))
    decision = engine.select(ADVANCED, ["P1", "P2", "P3"], "P1", explore=False)  # P3 untried
    assert decision.action_id == "P1" and decision.mode == "greedy"
    assert engine.select(ADVANCED, ["P1", "P2", "P3"], "P1").mode == "exploration"  # session start still explores


def test_sessions_whose_network_changed_count_less():
    assert stability({"next_state": {"adaptation": {"drift": 0.25}}}) == pytest.approx(0.75)
    assert stability({"next_state": {}}) == 1.0  # recorded before per-question adaptation


# ---- a whole session ----------------------------------------------------------------------------------

def test_policy_switches_mid_session_and_the_first_policy_is_stored(runner, learner, services):
    favour(services, "P4", context=ADVANCED)  # the configured engine starts on P4
    out = runner.start_session(learner, "photosynthesis")
    tid = out["thread_id"]
    pass_pretest(runner, tid)
    assert runner.get_state(tid)["values"]["policy_id"] == "P4"  # cloud policy chosen at the start
    watch = services.network_watch()

    runner.resume(tid, {"query": QUESTION})  # Q1 on a good network
    watch.record_probe(None)  # Wi-Fi drops
    runner.resume(tid, {"query": "What does chlorophyll do?"})  # Q2: switched before answering
    watch.record_probe(90.0)
    watch.record_probe(95.0)  # back, confirmed by two readings
    runner.resume(tid, {"query": "Why are leaves green?"})  # Q3: back on the session policy

    values = runner.get_state(tid)["values"]
    q1, q2, q3 = values["qa_log"]
    assert (q1["policy_id"], q1["network"], q1["model_used"].split(":")[0]) == ("P4", "good", "cloud")
    assert q2["policy_id"] in ("P1", "P2") and q2["network"] == "down" and q2["model_used"].startswith("local:")
    assert "cloud unreachable" in q2["policy_switch"] and q2["delivery"] == "normal"  # the engine's local pick
    assert question_policy.engine_label() in q2["policy_switch"]  # the configured engine decided
    assert q3["policy_id"] == "P4" and "network back" in q3["policy_switch"]  # the engine's best again
    assert values["policy_id"] == "P4"  # the session's first policy never changes

    runner.resume(tid, {"end": True})
    final = runner.resume(tid, {"answers": ANSWERS, "rating": 5})["final_state"]
    adaptation = final["evaluation"]["adaptation"]
    assert adaptation["start_policy"] == "P4" and adaptation["switches"] == 2
    assert [s["policy_id"] for s in adaptation["segments"]] == ["P4", q2["policy_id"], "P4"]
    assert adaptation["drift"] == pytest.approx(1 / 3, abs=1e-4)
    assert adaptation["policy_usage"] == {"P4": 2, q2["policy_id"]: 1}
    stored = services.app.get_experiences()[0]
    assert stored["session_id"] == final["session_id"] and stored["policy_id"] == "P4"


def test_switching_can_be_turned_off(runner, learner, services, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "per_question_policy", False)
    favour(services, "P4", context=ADVANCED)
    out = runner.start_session(learner, "photosynthesis")
    pass_pretest(runner, out["thread_id"])
    services.network_watch().record_probe(None)
    runner.resume(out["thread_id"], {"query": QUESTION})
    entry = runner.get_state(out["thread_id"])["values"]["qa_log"][0]
    assert entry["policy_id"] == "P4" and entry["policy_switch"] is None
    assert entry["model_used"].startswith("cloud:")  # off: the router ignores the watch, exactly as before


def test_benchmark_isolation_keeps_the_recorded_settings(tmp_path, monkeypatch):
    import os

    from evaluation.benchmarks import isolation

    monkeypatch.setattr(isolation, "WORK", tmp_path)
    (tmp_path / "check").mkdir()
    (tmp_path / "check" / "app.db").touch()  # exists: the real data/app.db is not copied
    monkeypatch.chdir(tmp_path)  # isolate() changes directory; this restores it
    saved = dict(os.environ)
    try:
        isolation.isolate("check", fresh_copy=False)
        assert (os.environ["PER_QUESTION_POLICY"], os.environ["HEDGE_ENABLED"],
                os.environ["NETWORK_WATCH_ENABLED"], os.environ["CLOUD_LLM_TIMEOUT_S"]) == ("false", "false",
                                                                                           "false", "60")
    finally:
        os.environ.clear()
        os.environ.update(saved)


# ---- the probe and the session-start context ------------------------------------------------------------

def test_tcp_probe_is_the_median_of_three_connects(monkeypatch):
    import socket as socket_module

    from services.monitoring import SystemMonitor

    calls = []

    class Conn:
        def close(self):
            pass

    def connect(address, timeout):
        calls.append((address, timeout))
        time.sleep(0.001 * len(calls))
        return Conn()

    monkeypatch.setattr(socket_module, "create_connection", connect)
    rtt = SystemMonitor().probe_rtt("https://api.groq.com", 4.0)
    assert len(calls) == 3 and calls[0][0] == ("api.groq.com", 443) and 0 < rtt < 1000


def test_tcp_probe_failure_raises_probe_error(monkeypatch):
    import socket as socket_module

    from services.monitoring import ProbeError, SystemMonitor

    def refuse(address, timeout):
        raise OSError("network unreachable")

    monkeypatch.setattr(socket_module, "create_connection", refuse)
    with pytest.raises(ProbeError, match="network unreachable"):
        SystemMonitor().probe_rtt("https://api.groq.com", 1.0)


def test_a_slow_probe_that_succeeded_is_not_an_outage(services):
    from agent.nodes.context import measure_context
    from config import settings

    services.monitor.rtt_ms = 6000.0  # answered, just slowly
    context, _ = measure_context(services, "learner", "beginner")
    assert context["rtt_ms"] == settings.rtt_fail_ms - 1  # below the guard's "unreachable" marker


def test_context_uses_a_fresh_watch_reading_instead_of_probing(services):
    from agent.nodes.context import measure_context

    services.network_watch().record_probe(33.0)
    services.monitor.rtt_ms = 999.0  # would be used only if the reading were stale
    context, errors = measure_context(services, "learner", "beginner")
    assert context["rtt_ms"] == 33.0 and not errors


def test_a_session_started_offline_moves_to_a_cloud_policy_when_the_network_is_back(runner, learner, services,
                                                                                    monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "policy_engine", "v2")
    monkeypatch.setattr(settings, "policy_v2_epsilon", 0.0)
    services.monitor.rtt_ms = None  # the probe fails: offline at the start
    out = runner.start_session(learner, "photosynthesis")
    tid = out["thread_id"]
    pass_pretest(runner, tid)
    values = runner.get_state(tid)["values"]
    assert values["policy_id"] in ("P1", "P2") and "local policies only" in values["decision_reason"]

    runner.resume(tid, {"query": QUESTION})  # Q1: still offline
    watch = services.network_watch()
    watch.record_probe(30.0)
    watch.record_probe(28.0)  # back, confirmed
    runner.resume(tid, {"query": "What does chlorophyll do?"})  # Q2: decided again for a working network
    q1, q2 = runner.get_state(tid)["values"]["qa_log"]
    assert q1["policy_id"] == values["policy_id"] and q1["model_used"].startswith("local:")
    assert q2["policy_id"] in ("P3", "P4", "P5") and "network back" in q2["policy_switch"]
    assert runner.get_state(tid)["values"]["policy_id"] == values["policy_id"]  # the stored action stays the first


def test_an_outage_during_the_engines_own_local_choice_leads_to_a_new_decision(services):
    from agent.policies import POLICIES

    good = {**ADVANCED, "rtt_ms": 20.0}
    favour(services, "P4", context=good)  # on this network the cloud policy has the best record
    state = {"policy_id": "P2", "runtime_config": POLICIES["P2"].runtime_config(), "context": good, "qa_log": [],
             "question_policy": {}}  # P2: the engine's own pick at the start (e.g. an exploration), not an outage
    watch = services.network_watch()
    watch.record_probe(20.0)
    assert question_policy.choose_for_question(state)["question_policy"]["policy_id"] == "P2"  # good: kept

    watch.record_probe(None)  # Wi-Fi off
    state["question_policy"] = question_policy.choose_for_question(state)["question_policy"]
    assert state["question_policy"]["policy_id"] == "P2" and state["question_policy"]["chosen_under"] == "down"

    watch.record_probe(21.0)
    watch.record_probe(19.0)  # back, confirmed
    state["qa_log"] = [{"question_no": 1}, {"question_no": 2}]
    switched = question_policy.choose_for_question(state)["question_policy"]
    assert switched["policy_id"] == "P4" and "network back" in switched["reason"] and switched["switched_at"] == 3
