"""Session evaluation (QoE, SRE, utility, reward) and experience storage."""
import logging
from datetime import datetime
from typing import Any

from agent.deps import get_services
from agent.observability import log_event
from agent.session_metrics import build_next_state, sample_resources
from agent.state import AgentState
from config import settings
from metrics.reward import AdaptationAction, IncompleteTransition, RewardResult, RuntimeState, compute_reward
from telemetry import tracing
from telemetry.answer_quality import AnswerQuality, session_answer_quality

logger = logging.getLogger(__name__)


def evaluate_session(state: AgentState) -> dict[str, Any]:
    """Measure s_next, score s and s_next, and compute R = μ1·ΔQoE + μ2·ΔSRE for the executed policy."""
    services = get_services()
    store = services.experience_store()
    if not state["qa_log"]:  # the policy never ran: there is no transition to evaluate
        return {"evaluation": {"status": "not_executed",
                               "reason": "no question was answered, so the selected policy was never applied"}}

    since = datetime.fromisoformat(state["prev_state_at"]) if state.get("prev_state_at") else None
    end = sample_resources(services.monitor, settings)
    lq = _answer_quality(state)
    s_next = build_next_state(state, end=end, session_factory=services.app.session_factory, cfg=settings,
                              since=since, llm_quality=lq.value)
    from agent.question_policy import adaptation_summary

    s_next.adaptation = adaptation_summary(state)  # the first policy is the action; this is what followed it
    s = RuntimeState.model_validate(state["prev_state"]) if state.get("prev_state") else RuntimeState(
        context={}, baseline=True)
    action = AdaptationAction(action_id=state["policy_id"], config=state["runtime_config"])
    weights = store.weights()
    try:
        result = compute_reward(s, s_next, action, weights, policy=settings.metric_missing_policy,
                                baseline_qoe=settings.baseline_qoe, baseline_sre=settings.baseline_sre)
    except IncompleteTransition as exc:
        return {"evaluation": {"status": "incomplete", "reason": str(exc)},
                "session_errors": [f"evaluation: {exc}"]}
    # Session outcomes as Langfuse session scores (one learning session = one Langfuse session).
    learning_gain = s_next.qoe_metrics.LG if s_next.qoe_metrics else None
    for name, value in (("session_qoe", result.after.qoe), ("session_sre", result.after.sre),
                        ("adaptation_reward", result.reward), ("learning_gain", learning_gain)):
        tracing.score(name=name, value=value, session_id=state["session_id"], data_type="NUMERIC",
                      metadata={"policy_id": action.action_id, "weights_version": result.weights_version})

    predicted = (state.get("candidate_utilities") or {}).get(action.action_id, {}).get("estimated")
    qoe_detail = result.after.qoe_detail
    evaluation = {
        "status": "completed",
        "qoe_before": result.before.qoe, "qoe_after": result.after.qoe,
        "sre_before": result.before.sre, "sre_after": result.after.sre,
        "utility_before": result.before.utility, "utility_after": result.after.utility,
        "predicted_utility": predicted,  # estimate made before execution, kept separate from the observation
        "delta_qoe": result.delta_qoe, "delta_sre": result.delta_sre, "reward": result.reward,
        "baseline_used": result.baseline_used, "weights_version": result.weights_version,
        "qoe_components": qoe_detail.components if qoe_detail else {},
        "qoe_coverage": qoe_detail.coverage if qoe_detail else None,
        "metrics": s_next.qoe_metrics.model_dump() if s_next.qoe_metrics else {},
        "sre_components": result.after.sre_detail.components if result.after.sre_detail else {},
        "sre_notes": result.after.sre_detail.notes if result.after.sre_detail else [],
        "lq": lq.model_dump(),
        "coach": coach_summary(state.get("suggestion_log") or []),
        "coach_mode": state.get("coach_mode"),
        "reflection": state.get("reflection") or {},  # suggestion acceptance (shown/accepted/rate)  # LQ evidence: answers scored by the Langfuse evaluator, or why it is unavailable
        "adaptation": s_next.adaptation,
        "result": result.model_dump(mode="json"),
        "next_state": s_next.model_dump(mode="json"),
    }
    log_event("reward_computed", session_id=state["session_id"], policy_id=action.action_id, reward=result.reward,
              delta_qoe=result.delta_qoe, delta_sre=result.delta_sre, qoe=result.after.qoe, sre=result.after.sre,
              predicted_utility=predicted, observed_utility=result.after.utility,
              baseline_used=result.baseline_used, weights_version=result.weights_version)
    return {"evaluation": evaluation, "qoe": result.after.qoe, "sre": result.after.sre, "reward": result.reward}


def coach_summary(log: list[dict[str, Any]]) -> dict[str, Any]:
    """Suggestions shown and accepted this session, overall and per action (acceptance-rate metric)."""
    by_action: dict[str, dict[str, int]] = {}
    for entry in log:
        counts = by_action.setdefault(entry["action"], {"shown": 0, "accepted": 0})
        counts["shown"] += 1
        counts["accepted"] += int(entry["accepted"])
    shown, accepted = len(log), sum(int(e["accepted"]) for e in log)
    return {"shown": shown, "accepted": accepted, "acceptance_rate": round(accepted / shown, 4) if shown else None,
            "by_action": by_action}


def _answer_quality(state: AgentState) -> AnswerQuality:
    """LQ: Langfuse evaluator scores when there are any, else the grounding judge with measured priors
    (agent/answer_judge.py); none when LQ_SOURCE=off."""
    if settings.lq_source == "off":
        return AnswerQuality(reason="LQ_SOURCE=off")
    lq = _langfuse_quality(state["session_id"])
    if lq.value is not None:
        return lq.model_copy(update={"source": "Langfuse evaluator"})
    if settings.lq_judge_enabled:
        from agent.answer_judge import session_quality

        judged = session_quality(state["session_id"], state["qa_log"])
        if judged.value is not None:
            return judged
    return lq


def _langfuse_quality(session_id: str) -> AnswerQuality:
    return session_answer_quality(session_id, names=settings.lq_score_names, score_min=settings.lq_score_min,
                                  score_max=settings.lq_score_max, wait_s=settings.lq_wait_s,
                                  timeout_s=settings.lq_timeout_s)


def store_experience(state: AgentState) -> dict[str, Any]:
    """Persist (s, a, R, s_next) once, in the DB and the FAISS index; skip transitions that did not complete."""
    evaluation = state.get("evaluation") or {}
    if evaluation.get("status") != "completed":
        log_event("transition_not_stored", session_id=state["session_id"], status=evaluation.get("status"))
        return {"session_errors": [f"experience not stored: {evaluation.get('reason', 'evaluation incomplete')}"]}
    store = get_services().experience_store()
    try:
        record, created = store.record_transition(
            student_id=state["student_id"], session_id=state["session_id"], topic_id=state["topic_id"],
            context=state["context"], s=RuntimeState.model_validate(state["prev_state"] or {"context": {},
                                                                                            "baseline": True}),
            s_next=RuntimeState.model_validate(evaluation["next_state"]),
            action=AdaptationAction(action_id=state["policy_id"], config=state["runtime_config"]),
            result=RewardResult.model_validate(evaluation["result"]),
            predicted_utility=evaluation.get("predicted_utility"))
    except Exception as exc:  # a storage failure must not lose the learner's finished session
        logger.error("store_experience failed: %s", exc)
        return {"session_errors": [f"store_experience failed: {exc}"]}
    log_event("transition_stored", session_id=state["session_id"], experience_id=record["id"], created=created)
    return {}
