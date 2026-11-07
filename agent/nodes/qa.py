"""Question-answering loop: ask, CRAG retrieve/correct, route, generate."""
import time
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from agent.deps import get_services
from agent import question_policy
from agent.escalation import check_answer, reason_to_escalate_before
from agent.schemas import QALogEntry, QuestionReply
from agent.state import AgentState
from config import settings
from services.llm_clients import LLMError, build_request
from services.streaming import current_sink
from services.vector_store import EmbeddingError, IndexNotFoundError, RetrievedChunk

_ROUTES = ("local", "cloud")


def _base_route(route: str) -> str:
    """The route a policy starts on: P5's "escalate" starts on the local SLM."""
    return "local" if route == "escalate" else route


def _provider_order(preferred: str) -> list[str]:
    """Preferred route, then the other route, then the model-free extractive fallback."""
    preferred = _base_route(preferred)
    return [preferred, *(r for r in _ROUTES if r != preferred), "extractive"]


def ask_question(state: AgentState) -> dict[str, Any]:
    """Pause for {"query": str} or {"end": true} (re-asking on invalid input) and reset per-question fields.

    The coach's suggestion travels in the payload; {"accept_suggestion": true} does what it offers, and every reply
    logs whether the suggestion shown was accepted (suggestion_log).
    """
    from agent.nodes.coaching import classify_question, log_suggestion

    video = state.get("video") or {}
    suggestion = state.get("suggestion") or {}
    formative = state.get("formative_result") or {}
    prompt: dict[str, Any] = {
        "type": "ask_question",
        "question_no": len(state["qa_log"]) + 1,
        "video": {"video_id": video.get("video_id"), "title": video.get("title"), "url": video.get("url")},
        "next_steps": ["ask a doubt", "watch another video", "take the wrapup test"],
        "prompt": 'Ask a doubt about the video ({"query": "..."}), watch another video ({"more_videos": true}) '
                  'or take the wrapup test ({"end": true}).',
        "suggestion": {k: suggestion.get(k) for k in ("action", "concept_id", "label", "reason")}
        if suggestion.get("action") else None,
        "formative_result": formative if formative and formative.get("question_no") == len(state["qa_log"]) else None,
    }
    # interrupt() must come first: this node re-runs from the top on each resume.
    while True:
        raw = interrupt(prompt)
        try:
            reply = QuestionReply.model_validate(raw)
        except ValidationError as exc:
            prompt = {**prompt, "error": exc.errors(include_url=False)[0]["msg"]}
            continue
        if reply.accept_suggestion and not suggestion.get("action"):
            prompt = {**prompt, "error": "there is no suggestion to accept"}
            continue
        break
    logged = {"suggestion_log": log_suggestion(state, accepted=reply.accept_suggestion), "suggestion": {}}
    query = reply.query
    if reply.accept_suggestion:
        action = suggestion["action"]
        if action == "formative_check":
            return {**logged, "suggestion": suggestion, "continue_session": False, "video_action": "formative"}
        if action == "another_video":
            goals = (state.get("session_plan") or {}).get("goals") or []
            focus = next((g["name"] for g in goals if g["concept_id"] == suggestion["concept_id"]),
                         suggestion["concept_id"].replace("_", " "))
            return {**logged, "continue_session": False, "video_action": "focus", "video_focus": focus}
        if action == "post_test":
            return {**logged, "continue_session": False, "video_action": "end"}
        query = suggestion["query"]  # review / follow_up: the templated question
        accepted_concept = suggestion.get("concept_id")
    if reply.more_videos:
        return {**logged, "continue_session": False, "video_action": "more"}
    if reply.end:
        return {**logged, "continue_session": False, "video_action": "end"}
    return {
        **logged,
        # tagged before answering, so the answer can be scaffolded for its concept (no LLM: matching.py)
        "question_concept": classify_question(state, query, accepted_concept if reply.accept_suggestion else None),
        "query": query,
        "retrieval_query": query,
        "question_started_at": time.time(),
        "q_errors": [],
        "continue_session": True,
        "chunks": [],
        "retrieval_score": 0.0,
        "crag_retries": 0,  # retry budget is per question
        "model_used": "",
        "response": "",
        "escalation": {},
        **question_policy.choose_for_question(state),  # the network may have changed: no probe, cached status
    }


def crag_retrieve(state: AgentState) -> dict[str, Any]:
    """Retrieve the policy's top_k chunks, merge them with earlier attempts, and record the best score."""
    crag = get_services().crag
    top_k = question_policy.effective_config(state)["top_k"]
    try:
        # The chosen video's transcript index; sessions from before video selection used the topic index.
        resource_id = state.get("resource_id") or state["topic_id"]
        result = crag.retrieve(resource_id, state["retrieval_query"], top_k, grade_query=state["query"])
    except (IndexNotFoundError, EmbeddingError) as exc:
        return {"q_errors": [*state["q_errors"], f"retrieval: {exc}"]}
    previous = [RetrievedChunk.model_validate(c) for c in state["chunks"]]
    merged = crag.merge(previous, result.chunks, top_k)
    return {
        "chunks": [c.model_dump() for c in merged],
        "retrieval_score": max(state["retrieval_score"], result.top_score),
    }


def corrective_retrieve(state: AgentState) -> dict[str, Any]:
    """Rewrite the query for the next retrieval attempt and count the retry."""
    attempt = state["crag_retries"] + 1
    rewritten = get_services().crag.rewrite_query(state["query"], state["topic_id"], attempt)
    return {"retrieval_query": rewritten, "crag_retries": attempt}


def llm_router(state: AgentState) -> dict[str, Any]:
    """Pick the policy's route if healthy, else the other route, else the extractive fallback.

    P5 ("escalate") starts on the local route but goes to the cloud when retrieval confidence stayed low.
    """
    router = get_services().router
    cfg = question_policy.effective_config(state)
    preferred, update = _base_route(cfg["route"]), {}
    if cfg["route"] == "escalate":
        reason = reason_to_escalate_before(state["retrieval_score"], cfg["threshold"])
        if reason and router.is_available("cloud"):
            preferred = "cloud"
            update["escalation"] = {"stage": "before", "reason": reason}
        elif reason:
            update["q_errors"] = [*state["q_errors"], f"escalation: {reason}, but the cloud route is unavailable"]
    provider = next(p for p in _provider_order(preferred) if p == "extractive" or router.is_available(p))
    update["model_used"] = f"{provider}:{router.model_name(provider)}"
    if provider != preferred:
        update["q_errors"] = [*update.get("q_errors", state["q_errors"]),
                              f"router: '{preferred}' unavailable, used '{provider}'"]
    return update


def generate_response(state: AgentState) -> dict[str, Any]:
    """Generate the answer, falling back along the provider order on failure, and append a qa_log entry."""
    from agent.nodes.coaching import scaffold_for

    router = get_services().router
    scaffold = scaffold_for(state)
    cfg = question_policy.effective_config(state)
    preferred = cfg["route"]
    chosen = state["model_used"].split(":", 1)[0]
    request = build_request(
        state["query"],
        [c["text"] for c in state["chunks"]],
        grounded=state["retrieval_score"] >= cfg["threshold"],
        competency=state["competency"],
        language=state["profile"].get("language", "en"),
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        scaffold=scaffold or None,
    )
    errors = list(state["q_errors"])
    order = _provider_order(preferred)
    candidates = [chosen, *(p for p in order[order.index(chosen) + 1:] if p == "extractive" or router.is_available(p))]
    delivery, deadline_ms = "normal", None
    for provider in candidates:
        try:  # a cloud call is bounded by the hedge deadline (the local model starts if the cloud is late)
            result, delivery, deadline_ms = question_policy.generate(router, provider, request)
            break
        except LLMError as exc:
            errors.append(f"generation ({provider}): {exc}")
    if delivery == "hedge":
        errors.append(f"hedge: the cloud answer took longer than {deadline_ms / 1000:.1f} s, so the local model "
                      "answered")
    elif result.provider != chosen:
        errors.append(f"router: '{chosen}' failed, answered by '{result.provider}'")
    if delivery == "normal" and result.provider != _base_route(preferred):
        delivery = "fallback"  # the route the policy wanted could not answer

    escalation = dict(state.get("escalation") or {})
    if preferred == "escalate" and result.provider == "local":
        result, escalation = _check_and_escalate(state, request, result, errors)

    model_used = f"{result.provider}:{result.model}"
    entry = QALogEntry(
        question_no=len(state["qa_log"]) + 1,
        query=state["query"],
        retrieval_query=state["retrieval_query"],
        retrieval_score=state["retrieval_score"],
        crag_retries=state["crag_retries"],
        n_chunks=len(state["chunks"]),
        preferred_route=preferred,
        model_used=model_used,
        latency_ms=max(0.0, (time.time() - state["question_started_at"]) * 1000),
        gen_latency_ms=result.latency_ms,
        error="; ".join(errors) or None,
        resource_id=state.get("resource_id") or state["topic_id"],
        video_title=(state.get("video") or {}).get("title"),
        concept_id=(state.get("question_concept") or {}).get("concept_id"),
        scaffold=scaffold or None,
        escalated=bool(escalation.get("stage")),
        escalation_stage=escalation.get("stage"),
        escalation_reason=escalation.get("reason"),
        check_supported=escalation.get("check_supported"),
        check_score=escalation.get("check_score"),
        check_ms=escalation.get("check_ms"),
        draft_model=escalation.get("draft_model"),
        policy_id=question_policy.effective_policy_id(state) or None,
        network=(state.get("question_policy") or {}).get("network"),
        delivery=delivery,
        deadline_ms=round(deadline_ms, 1) if deadline_ms is not None else None,
        policy_switch=(state.get("question_policy") or {}).get("reason")
        if (state.get("question_policy") or {}).get("switched_at") == len(state["qa_log"]) + 1 else None,
    )
    if not (entry.check_score is not None and result.provider == "local" and not entry.escalated):  # else reused
        from agent import answer_judge

        answer_judge.submit(state["session_id"], entry.question_no, state["query"], [c["text"] for c in state["chunks"]],
                            result.text, result.provider)  # LQ, in the background after the answer is shown
    return {"response": result.text, "model_used": model_used, "q_errors": errors, "escalation": escalation,
            "scaffold": scaffold,
            "qa_log": [entry.model_dump()]}


def _check_and_escalate(state: AgentState, request: Any, local: Any, errors: list[str]) -> tuple[Any, dict[str, Any]]:
    """P5 after a local answer: check its grounding and, if unsupported, answer again with the cloud LLM.

    The local answer has already streamed to the learner; a replacement clears it (sink(None)) and shows the cloud
    answer. When the check cannot run, or the cloud fails, the local answer stands and the reason is logged.
    """
    services = get_services()
    if services.verifier is None:
        return local, {"check_supported": None}
    check = check_answer(services.verifier, state["query"], [c["text"] for c in state["chunks"]], local.text)
    record: dict[str, Any] = {"check_supported": check.supported, "check_score": check.score,
                              "check_ms": round(check.ms, 1)}
    if check.error:
        errors.append(f"escalation check: {check.error}")
    if check.supported is not False:
        return local, record
    reason = f"check score {check.score:.2f} < {settings.escalation_min_check_score:.2f}" + (
        f": {check.issue}" if check.issue else "")
    if not services.router.is_available("cloud"):
        errors.append(f"escalation: {reason}, but the cloud route is unavailable; the local answer stands")
        return local, record
    try:
        cloud = services.router.generate("cloud", request)
    except LLMError as exc:
        errors.append(f"escalation: cloud answer failed ({exc}); the local answer stands")
        return local, record
    sink = current_sink()
    if sink is not None:
        sink(None)  # replace the streamed local answer
        sink(cloud.text)
    return cloud, {**record, "stage": "after", "reason": reason, "draft_model": f"{local.provider}:{local.model}"}
