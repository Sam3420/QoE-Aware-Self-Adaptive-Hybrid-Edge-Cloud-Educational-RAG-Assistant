"""Generated MCQs: cloud only, every question passes the quality gate, existing questions kept otherwise."""
import json
import re

import pytest

from agent import mcq_quality
from agent.interfaces import RouterLLMProvider
from app.llm.types import LLMGenerateRequest, LLMProviderError
from services.llm_clients import GenerationResult
from services.llm_router import LLMRouter

MATERIAL = "[1] Chlorophyll absorbs light energy. [2] Stomata let carbon dioxide into the leaf."
PROMPT = f"Topic: photosynthesis\n\nStudy material:\n{MATERIAL}\n\nWrite exactly 2 multiple-choice questions ..."


def item(n, key=0, options=None):
    return {"question": f"Which statement about leaves is true, number {n}?",
            "options": options or [f"right {n}", f"wrong {n}a", f"wrong {n}b", f"wrong {n}c"],
            "answer_index": key, "concept": "leaves", "explanation": "From the material."}


class Cloud:
    """Fake cloud LLM: hands out generation batches in order; the checker answers A unless told otherwise."""

    provider, model = "cloud", "cloud-fake"

    def __init__(self, batches, wrong_for=(), available=True):
        self.batches, self.wrong_for, self.available = list(batches), set(wrong_for), available
        self.generations = self.checks = 0

    def is_available(self):
        return self.available

    def generate(self, request):
        if request.operation == "check-mcqs":
            self.checks += 1
            questions = [line for line in request.prompt.splitlines() if re.match(r"Q\d+\. ", line)]
            verdicts = [{"q": i, "answer": "B" if any(w in q for w in self.wrong_for) else "A", "supported": True,
                         "ambiguous": False} for i, q in enumerate(questions, start=1)]
            return GenerationResult(text=json.dumps(verdicts), provider="cloud", model=self.model, latency_ms=1.0)
        self.generations += 1
        return GenerationResult(text=json.dumps(self.batches.pop(0)), provider="cloud", model=self.model,
                                latency_ms=1.0)


class Local(Cloud):
    provider, model = "local", "gemma-fake"


def _provider(cloud, local=None):
    router = LLMRouter([cloud, local or Local([])], health_ttl_s=0)
    return RouterLLMProvider(router, providers=("cloud",), verify=True, verify_attempts=3)


def _request():
    return LLMGenerateRequest(prompt=PROMPT, model_id="m", max_tokens=100, temperature=0.2)


def test_only_questions_that_pass_are_returned_collected_over_attempts():
    cloud = Cloud([[item(1), item(2)], [item(3)]], wrong_for={"number 2"})  # Q2's key is not what a solver picks
    result = _provider(cloud).generate(_request())
    questions = [q["question"] for q in json.loads(result.text)]
    assert questions == [item(1)["question"], item(3)["question"]]
    assert (cloud.generations, cloud.checks) == (2, 2)


def test_malformed_questions_never_reach_the_bank():
    assert mcq_quality.form_problem(item(1, options=["a", "a", "b", "c"])) == "duplicate options"
    assert mcq_quality.form_problem(item(1, options=["a", "b", "c", "All of the above"])) == \
        "an all/none-of-the-above option"
    assert mcq_quality.form_problem({**item(1), "answer_index": 4}) == "invalid answer index"
    assert mcq_quality.form_problem(item(1)) is None


def test_too_few_good_questions_raises_so_the_existing_ones_are_kept():
    cloud = Cloud([[item(1), item(2)]] * 3, wrong_for={"number 1", "number 2"})
    with pytest.raises(LLMProviderError, match="existing questions are kept"):
        _provider(cloud).generate(_request())


def test_without_the_cloud_the_small_local_model_never_writes_questions():
    local = Local([[item(1), item(2)]])
    with pytest.raises(LLMProviderError):
        _provider(Cloud([], available=False), local).generate(_request())
    assert local.generations == 0


def test_explanations_are_not_gated():
    cloud = Cloud([["Because chlorophyll absorbs light."]])
    request = LLMGenerateRequest(prompt="Explain", model_id="m", max_tokens=50, temperature=0.2,
                                 operation="explain-answers")
    assert json.loads(_provider(cloud).generate(request).text) == ["Because chlorophyll absorbs light."]
    assert cloud.checks == 0


def test_the_study_material_and_count_are_read_from_the_generation_prompt():
    assert mcq_quality.material_from_prompt(PROMPT) == MATERIAL
    assert mcq_quality.requested_count(PROMPT, 5) == 2


def test_options_are_shuffled_with_the_key_and_explanation_following():
    original = {**item(7, key=1), "explanation": "Option B is right because the material says so."}
    moved = mcq_quality.shuffle_options(original)
    assert sorted(moved["options"]) == sorted(original["options"])
    assert moved["options"][moved["answer_index"]] == original["options"][1]  # the same answer is still keyed
    assert f"Option {'ABCD'[moved['answer_index']]} is right" in moved["explanation"]
    assert mcq_quality.shuffle_options(original) == moved  # the same question always gets the same order
    keys = {mcq_quality.shuffle_options(item(n))["answer_index"] for n in range(12)}
    assert len(keys) > 1  # a batch all keyed A no longer comes out all A


def test_returned_questions_are_shuffled():
    cloud = Cloud([[item(1), item(2)]])
    returned = json.loads(_provider(cloud).generate(_request()).text)
    for original, out in zip([item(1), item(2)], returned):
        assert out["options"][out["answer_index"]] == original["options"][original["answer_index"]]
