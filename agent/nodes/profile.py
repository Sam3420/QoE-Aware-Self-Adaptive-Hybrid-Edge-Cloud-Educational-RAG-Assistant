"""Learner profile loading."""
from typing import Any

from agent.deps import get_services
from agent.state import AgentState


def load_profile(state: AgentState) -> dict[str, Any]:
    """Load the learner profile (every session then takes a pre-test planned from the learner's history).

    Also starts the network watch, so that by the time the policy is chosen (after the warmup test and the video
    choice) a fresh network reading is ready and the learner does not wait for a probe.
    """
    services = get_services()
    services.network_watch()
    return {"profile": services.app.get_learner_profile(state["student_id"])}
