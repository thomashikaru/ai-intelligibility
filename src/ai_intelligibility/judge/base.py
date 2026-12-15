"""The judge interface: one yes/no question about one word in one sentence.

Two features need a judge, because a parser can find candidates but cannot decide them:

* `denominal_verbs`: is the marked verb a denominal verb (a verb built on a noun, "So
  yes, calendar it")? The question set is part `c`; the deciding question `c_denominal`.
* `animate_verb_inanimate_subject`: is the marked verb one that literally only a person
  or animal does, used with a subject that is not alive ("the conversation is eating
  its own tail")? Part `e`; the deciding question `e_living_verb_nonliving_subject`.

A judge returns, for each `JudgeItem`, the probability that the answer is yes. That is
the whole contract (`Judge.judge`). An item counts as an instance when the mean of its
passes is above 0.5 (`accept.py`); the paper judged denominal candidates once and
animate-verb candidates twice.

The paper's judge is Jev 1.13.0 through the TypeSafe API (`typesafe.py`). Any other
judge, such as an LLM you prompt yourself, plugs in through `PythonJudge`
(`python_judge.py`); see docs/custom_judge.md and `examples/llm_judge.py`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol, runtime_checkable

from ..resources import package_data

YES = 0.5

# feature id -> (question-set file, part, deciding question, paper's number of passes)
FEATURE_PARTS = {
    "denominal_verbs": ("jev_pilot_questions.json", "c", "c_denominal", 1),
    "animate_verb_inanimate_subject": ("jev_animverb_questions.json", "e",
                                       "e_living_verb_nonliving_subject", 2),
}
# The subject shown to the judge when the parser's subject is a dropped code span.
CODE_SPAN_TEXT = "an inline code identifier that was removed from the text"


@dataclass(frozen=True)
class JudgeItem:
    """One candidate, as a judge sees it."""
    item_id: str
    feature: str            # a key of FEATURE_PARTS
    sentence: str           # the sentence as written
    marked: str             # the same sentence with the target word in [brackets]
    target: str             # the target word as written
    lemma: str              # its lemma
    subject: str = ""       # animate-verb items: the parser's subject word
    doc_id: str = ""
    version: str = ""
    sentence_id: int = -1
    token_index: int = -1

    @property
    def question(self) -> "Question":
        return question_for(self.feature)

    def prompt_text(self) -> str:
        """A self-contained plain-text prompt for an LLM judge: the definitions, the
        sentence and the deciding question, in the wording the paper's judge was given."""
        q = self.question
        lines = ["Definitions:"]
        for name, d in q.definitions.items():
            lines.append(f"- {name}: {d.get('what', '')}")
            if d.get("examples"):
                lines.append("  Examples: " + " | ".join(d["examples"]))
            if d.get("not"):
                lines.append("  Not: " + " | ".join(d["not"]))
        lines += ["", f"Sentence: {self.sentence}",
                  f"Sentence with the target marked: {self.marked}",
                  f"Target word: {self.target} (lemma: {self.lemma})"]
        if self.subject:
            lines.append(f"The parser read the subject as: {self.subject}")
        lines += ["", "Question: " + q.render(self), "",
                  f"Answer yes if: {q.criteria.get('true', '')}",
                  f"Answer no if: {q.criteria.get('false', '')}"]
        return "\n".join(lines)


@dataclass(frozen=True)
class Question:
    feature: str
    part: str
    key: str
    instructions: str
    criteria: dict
    definitions: dict = field(default_factory=dict)

    def render(self, item: JudgeItem) -> str:
        """The question with its `{item}...` references filled in from the item."""
        values = {"{item}.sentence_with_target_marked": item.marked,
                  "{item}.sentence_with_verb_marked": item.marked,
                  "{item}.sentence": item.sentence,
                  "{item}.target.word": item.target,
                  "{item}.verb.word": item.target,
                  "{item}.target.lemma": item.lemma,
                  "{item}.verb.lemma": item.lemma,
                  "{item}.subject_word": item.subject}
        text = self.instructions
        for k in sorted(values, key=len, reverse=True):
            text = text.replace(k, f"“{values[k]}”")
        return text.replace("`definitions.", "the definition `")


@lru_cache(maxsize=None)
def question_file(name: str) -> tuple[dict, str]:
    """A question-set file and the first 16 hex of its SHA-256."""
    raw = package_data(f"questions/{name}").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()[:16]


# The hashes of the question parts the paper's judge was asked (see `question_sha`).
PAPER_QUESTION_SHA = {"denominal_verbs": "dd11c908b9046616",
                      "animate_verb_inanimate_subject": "829c77815d3ec847"}


def question_sha(feature: str) -> str:
    """First 16 hex of the SHA-256 of what the judge is asked for a feature: the part's
    definitions and questions, as canonical JSON. A description field elsewhere in the
    file does not change it; a change to the wording does."""
    fname, part, _key, _ = FEATURE_PARTS[feature]
    spec = question_file(fname)[0]["parts"][part]
    return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()
                          ).hexdigest()[:16]


def question_for(feature: str) -> Question:
    fname, part, key, _ = FEATURE_PARTS[feature]
    cfg, _sha = question_file(fname)
    spec = cfg["parts"][part]
    q = spec["questions"][key]
    return Question(feature, part, key, q["instructions"], q["criteria"],
                    spec.get("definitions", {}))


@dataclass
class CostEstimate:
    n_items: int
    n_requests: int
    usd: float | None          # None: the judge cannot price itself
    note: str = ""

    def __str__(self) -> str:
        usd = "unknown cost" if self.usd is None else f"about ${self.usd:,.2f}"
        return (f"{self.n_items:,} items, {self.n_requests:,} requests, {usd}"
                + (f" ({self.note})" if self.note else ""))


@runtime_checkable
class Judge(Protocol):
    """Anything with these three members can judge."""
    name: str

    def estimate(self, items: list[JudgeItem], passes: int = 1) -> CostEstimate: ...

    def judge(self, items: list[JudgeItem], pass_name: str = "a") -> list[float]: ...


class NoJudge:
    """No judge: the judged features report their candidate counts only."""
    name = "none"

    def estimate(self, items, passes=1):
        return CostEstimate(len(items), 0, 0.0, "candidates only")

    def judge(self, items, pass_name="a"):
        raise RuntimeError("judge provider is 'none': nothing is judged")
