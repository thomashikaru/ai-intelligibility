"""A working LLM-as-judge for the two judged features, using Claude (Anthropic API).

Use it instead of the paper's judge (Jev, via TypeSafe):

    judge:
      provider: python
      callable: examples/llm_judge.py:judge
      max_usd: 20

Credentials: run `ant auth login` once (or set ANTHROPIC_API_KEY). The key is read by the
SDK from your environment; it never goes in the config, and nothing here prints it.

    pip install anthropic

Change MODEL (or set AII_JUDGE_MODEL) to trade quality for cost; `estimate()` uses the
prices below, so update them if you change the model. Before relying on a new judge,
compare it with the paper's: `ai-intelligibility judge-validate -c <config> --limit 200`.

To write a judge for another provider, keep the two functions' signatures:
`judge(items) -> list[float]` (P(yes), one per item, same order) and, optionally,
`estimate(items) -> float` (dollars).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

JUDGE_NAME = "claude-llm-judge-v1"           # recorded with every answer
MODEL = os.environ.get("AII_JUDGE_MODEL", "claude-opus-5-5")
PRICE_PER_M = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00),
               "claude-haiku-5-5": (0.10, 0.50)}        # USD per million (input, output)
EST_OUTPUT_TOKENS = 400                       # thinking + the short JSON answer, per item
CONCURRENCY = 8

SYSTEM = ("You are a careful linguist annotating English sentences for a study. Answer the "
          "question about the marked word using the definitions given. Give your answer as "
          "a probability that the answer is yes.")

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "one short sentence"},
        "p_yes": {"type": "number", "description": "probability the answer is yes, 0 to 1"},
    },
    "required": ["reason", "p_yes"],
    "additionalProperties": False,
}

_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(max_retries=4)
    return _client


def _one(item) -> float:
    client = _get_client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": item.prompt_text()}],
    )
    if response.stop_reason != "end_turn":
        return float("nan")                   # refusal or truncation: left unanswered
    text = next(b.text for b in response.content if b.type == "text")
    return min(1.0, max(0.0, float(json.loads(text)["p_yes"])))


def judge(items) -> list[float]:
    """P(yes) for each item, in order. A failed item is NaN; the toolkit reports it as
    unanswered rather than counting it as no."""
    def safe(item):
        try:
            return _one(item)
        except Exception as e:  # noqa: BLE001 - report the kind, never the request
            print(f"judge: item {item.item_id} failed ({type(e).__name__})")
            return float("nan")
    with ThreadPoolExecutor(CONCURRENCY) as ex:
        return list(ex.map(safe, items))


def estimate(items) -> float:
    """Projected dollars: about 4 characters per input token, plus EST_OUTPUT_TOKENS out."""
    p_in, p_out = PRICE_PER_M.get(MODEL, PRICE_PER_M["claude-opus-5-5"])
    tokens_in = sum(len(SYSTEM) + len(it.prompt_text()) for it in items) / 4
    return (tokens_in * p_in + len(items) * EST_OUTPUT_TOKENS * p_out) / 1e6
