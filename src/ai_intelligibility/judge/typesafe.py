"""The paper's judge: Jev through the TypeSafe API (needs your own TypeSafe key).

Each candidate is sent as its own request (one item per request: in the paper's pilot,
batch neighbours moved answers more than an identical re-send did). A request carries
the question set's shared definitions as state, the item, and every question of the
part (denominal: 3 questions; animate verb: 4); only the deciding question's answer
decides the item, but the others are asked so that the request is the one the paper
sent, and they are logged.

Safety and bookkeeping, as in the paper's runs:

* the model version is pinned (`jev-1.13.0`); a reply from any other version is refused
  and nothing is written for it;
* every answer is appended to `answers.jsonl` and every request's token usage to
  `usage.jsonl` as it lands, so an interrupted run resumes without paying twice;
* the key is read from the environment variable named in the config and passed to the
  client; it is never printed, logged or written anywhere.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from .base import FEATURE_PARTS, CostEstimate, JudgeItem, question_file, question_sha

MODEL = "jev-1.13.0"
PRICE_PER_M_INPUT_USD = 0.04      # output tokens are free
# Mean input tokens per request in the paper's runs (one item, all questions of the part).
INPUT_TOKENS_PER_REQUEST = {"c": 1211, "e": 1486}
TIMEOUT_S = 120.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def substitute_item(instructions: str, k: int) -> str:
    """`{item}.sentence` -> `` `items[k].sentence` `` for the k-th item of a request."""
    return re.sub(r"\{item\}((?:\.\w+)*)",
                  lambda m: f"`items[{k}]{m.group(1) or ''}`", instructions)


def item_state(item: JudgeItem) -> dict:
    """The JSON object for one item, field names as in the paper's requests."""
    if FEATURE_PARTS[item.feature][1] == "c":
        return {"sentence": item.sentence,
                "sentence_with_target_marked": item.marked,
                "target": {"word": item.target, "lemma": item.lemma}}
    return {"sentence": item.sentence,
            "sentence_with_verb_marked": item.marked,
            "verb": {"word": item.target, "lemma": item.lemma},
            "subject_word": item.subject}


def make_request(item: JudgeItem, questions_mode: str = "all") -> tuple[dict, dict, dict]:
    """(state, questions, question name -> question key) for one single-item request."""
    fname, part, primary, _ = FEATURE_PARTS[item.feature]
    cfg, _ = question_file(fname)
    spec = cfg["parts"][part]
    state = {"definitions": spec["definitions"], "items": [item_state(item)]}
    keys = list(spec["questions"]) if questions_mode == "all" else [primary]
    questions, index = {}, {}
    for key in keys:
        q = spec["questions"][key]
        name = f"{key}__0"
        questions[name] = {"type": "noul", "instructions": substitute_item(q["instructions"], 0),
                           "criteria": q["criteria"]}
        index[name] = key
    return state, questions, index


class TypeSafeJudge:
    """Jev via TypeSafe. `log_dir` holds answers.jsonl, usage.jsonl and errors.jsonl."""

    def __init__(self, log_dir: str | Path, model: str = MODEL,
                 api_key_env: str = "TYPESAFE_API_KEY", concurrency: int = 4,
                 max_retries: int = 4, questions: str = "all", log=print):
        self.log_dir = Path(log_dir)
        self.model = model
        self.api_key_env = api_key_env
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.questions = questions
        self.log = log
        self.name = f"typesafe:{model}"

    # -- cost --------------------------------------------------------------------------

    def estimate(self, items: list[JudgeItem], passes: int = 1) -> CostEstimate:
        done = self._done()
        todo = [it for it in items for p in range(passes)
                if (it.item_id, _pass_name(p)) not in done]
        tokens = sum(INPUT_TOKENS_PER_REQUEST[FEATURE_PARTS[it.feature][1]] for it in todo)
        return CostEstimate(len(items), len(todo), tokens * PRICE_PER_M_INPUT_USD / 1e6,
                            f"{len(items) * passes - len(todo):,} requests already answered")

    # -- answers on disk ---------------------------------------------------------------

    def _answers(self) -> list[dict]:
        f = self.log_dir / "answers.jsonl"
        if not f.exists():
            return []
        return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]

    def _done(self) -> set[tuple[str, str]]:
        return {(a["item_id"], a["pass"]) for a in self._answers()}

    def _primary(self, items: list[JudgeItem], pass_name: str) -> list[float]:
        prim = {it.feature: FEATURE_PARTS[it.feature][2] for it in items}
        got = {(a["item_id"], a["question"]): a["p"] for a in self._answers()
               if a["pass"] == pass_name}
        out = []
        for it in items:
            p = got.get((it.item_id, prim[it.feature]))
            out.append(float("nan") if p is None else float(p))
        return out

    # -- sending -----------------------------------------------------------------------

    def judge(self, items: list[JudgeItem], pass_name: str = "a") -> list[float]:
        done = self._done()
        todo = [it for it in items if (it.item_id, pass_name) not in done]
        if todo:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(
                    f"the TypeSafe judge needs an API key in the environment variable "
                    f"{self.api_key_env} (it is unset). Set it, or use judge.provider: "
                    f"python with your own judge, or none for candidate counts only.")
            asyncio.run(self._run(todo, pass_name, key))
            del key
        return self._primary(items, pass_name)

    async def _run(self, todo: list[JudgeItem], pass_name: str, key: str) -> None:
        from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy, TypeSafeAPIError

        self.log_dir.mkdir(parents=True, exist_ok=True)
        sem = asyncio.Semaphore(self.concurrency)
        lock = asyncio.Lock()
        n_fail = 0
        t0 = time.monotonic()
        self.log(f"  judge {self.model}, pass {pass_name}: {len(todo):,} requests")

        async with AsyncTypeSafeClient(api_key=key, model=self.model, timeout=TIMEOUT_S,
                                       retry=RetryPolicy(max_retries=self.max_retries)
                                       ) as client:
            async def one(item: JudgeItem) -> None:
                nonlocal n_fail
                state, questions, index = make_request(item, self.questions)
                sha = question_sha(item.feature)
                async with sem:
                    t1 = time.monotonic()
                    try:
                        resp = await client.system_one(state=state, questions=questions)
                    except TypeSafeAPIError as e:
                        n_fail += 1
                        fail = {"pass": pass_name, "item_id": item.item_id,
                                "status": getattr(e, "status", None),
                                "error": type(e).__name__, "ts": _now()}
                        async with lock:
                            with open(self.log_dir / "errors.jsonl", "a") as f:
                                f.write(json.dumps(fail) + "\n")
                        return
                    elapsed = time.monotonic() - t1
                if not self.model.endswith("latest") and resp.model != self.model:
                    raise RuntimeError(f"asked for {self.model}, answered by {resp.model}; "
                                       "nothing written for this item")
                missing = set(questions) - set(resp.nouls)
                if missing:
                    raise RuntimeError(f"{item.item_id}: {len(missing)} questions unanswered")
                ts = _now()
                rows = [{"item_id": item.item_id, "feature": item.feature,
                         "question": qkey, "pass": pass_name,
                         "p": float(resp.nouls[name].noul), "judge": self.name,
                         "model": resp.model, "question_sha": sha, "ts": ts}
                        for name, qkey in index.items()]
                usage = {"item_id": item.item_id, "pass": pass_name,
                         "input_tokens": resp.usage.input_tokens,
                         "output_tokens": resp.usage.output_tokens,
                         "model": resp.model, "elapsed_s": round(elapsed, 2), "ts": ts}
                async with lock:
                    with open(self.log_dir / "answers.jsonl", "a") as f:
                        f.writelines(json.dumps(r) + "\n" for r in rows)
                    with open(self.log_dir / "usage.jsonl", "a") as f:
                        f.write(json.dumps(usage) + "\n")

            await asyncio.gather(*(one(it) for it in todo))
        self.log(f"  pass {pass_name}: {len(todo) - n_fail:,} answered, {n_fail:,} failed "
                 f"in {time.monotonic() - t0:.0f}s")
        if n_fail:
            self.log(f"  {n_fail} requests failed (see {self.log_dir / 'errors.jsonl'}); "
                     "re-run to retry them")


def _pass_name(k: int) -> str:
    return "abcdefghijklmnopqrstuvwxyz"[k]
