"""Quality gate for generated multiple-choice questions (warmup/wrapup banks, bank top-ups, concept items).

A generated question is kept only if
1. its form is sound: a question, exactly 4 distinct options, a valid answer index, no "all/none of the above";
2. a second model, solving it blind from the same study material, picks the keyed answer;
3. that model judges the keyed answer supported by the study material, and only one option defensible.

The checker is the cloud LLM, the same blind cross-check scripts/validate_content_package.py --llm runs on the
content packages. Agreement does not prove an item right (a human review still does), but it removes most wrong keys
and vague questions that a generator writes.
"""
import json
import re
from typing import Any

from services.llm_clients import GenerationRequest

LETTERS = "ABCD"
WEAK_OPTIONS = re.compile(r"\b(all|none|both|neither) of (the )?(above|these)\b", re.IGNORECASE)

CHECK_SYSTEM = ("You check multiple-choice questions for school learners against the study material. Solve each "
                "question yourself; do not assume any option is correct. Reply with one JSON array and nothing else.")


def material_from_prompt(prompt: str) -> str:
    """The study material inside app/services/mcq.py's generation prompt ("Study material: ... Write exactly")."""
    match = re.search(r"Study material:\n(.*?)\n\nWrite exactly", prompt, re.DOTALL)
    return match.group(1).strip() if match else ""


def requested_count(prompt: str, default: int) -> int:
    match = re.search(r"Write exactly (\d+)", prompt)
    return int(match.group(1)) if match else default


def parse_items(text: str) -> list[dict[str, Any]]:
    """The JSON array of questions in a generator reply (code fences and surrounding text tolerated)."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return []
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def form_problem(item: dict[str, Any]) -> str | None:
    """Why a question is malformed, or None."""
    question, options, key = item.get("question"), item.get("options"), item.get("answer_index")
    if not isinstance(question, str) or len(question.strip()) < 10:
        return "no real question"
    if not isinstance(options, list) or len(options) != 4 or not all(isinstance(o, str) and o.strip() for o in options):
        return "not exactly 4 options"
    if len({o.strip().lower() for o in options}) != 4:
        return "duplicate options"
    if any(WEAK_OPTIONS.search(o) for o in options):
        return "an all/none-of-the-above option"
    if not isinstance(key, int) or not 0 <= key <= 3:
        return "invalid answer index"
    return None


def shuffle_options(item: dict[str, Any]) -> dict[str, Any]:
    """The item with its options in a random order (fixed per question) and the key moved with them.

    Generators tend to put the correct answer in the same position (a live gpt-oss-120b batch keyed all five B);
    learners notice. A letter named in the explanation ("option B") is moved too.
    """
    import random

    order = list(range(4))
    random.Random(item["question"]).shuffle(order)  # seeded by the text: the same question keeps its order
    new_index = {old: new for new, old in enumerate(order)}
    out = {**item, "options": [item["options"][old] for old in order], "answer_index": new_index[item["answer_index"]]}
    if isinstance(item.get("explanation"), str):
        out["explanation"] = re.sub(r"\b(option|answer)\s+([A-D])\b",
                                    lambda m: f"{m.group(1)} {LETTERS[new_index[LETTERS.index(m.group(2))]]}",
                                    item["explanation"], flags=re.IGNORECASE)
    return out


def check_prompt(material: str, items: list[dict[str, Any]]) -> str:
    questions = "\n\n".join(
        f"Q{n}. {item['question']}\n" + "\n".join(f"  {LETTERS[i]}. {o}" for i, o in enumerate(item["options"]))
        for n, item in enumerate(items, start=1))
    return (f"Study material:\n{material or '(none)'}\n\nQuestions:\n{questions}\n\n"
            "For every question, reply with an object in a JSON array, in order:\n"
            '{"q": <number>, "answer": "<the single best option letter>", '
            '"supported": <true if the study material supports that answer>, '
            '"ambiguous": <true if more than one option could reasonably be correct, or the question is unclear>}')


def blind_check(router: Any, items: list[dict[str, Any]], material: str) -> list[str | None]:
    """For each item: None if it passes, else why it was rejected. Raises LLMError if the checker fails."""
    request = GenerationRequest(system=CHECK_SYSTEM, prompt=check_prompt(material, items), max_tokens=1500,
                                temperature=0.0, operation="check-mcqs")
    reply = router.generate("cloud", request).text
    match = re.search(r"\[.*\]", reply, re.DOTALL)
    verdicts = json.loads(match.group(0)) if match else []
    by_q = {int(v.get("q", 0)): v for v in verdicts if isinstance(v, dict) and str(v.get("q", "")).isdigit()}
    out = []
    for n, item in enumerate(items, start=1):
        v = by_q.get(n)
        key = LETTERS[item["answer_index"]]
        if v is None:
            out.append("the checker gave no verdict")
        elif str(v.get("answer", "")).strip().upper()[:1] != key:
            out.append(f"blind answer {str(v.get('answer'))[:1]} differs from the key {key}")
        elif v.get("supported") is not True:
            out.append("the keyed answer is not supported by the study material")
        elif v.get("ambiguous") is True:
            out.append("more than one option is defensible")
        else:
            out.append(None)
    return out
