"""Bring your own judge: any Python function from `list[JudgeItem]` to `list[float]`.

Point the config at it:

    judge:
      provider: python
      callable: examples/llm_judge.py:judge     # a file path, or a module path
      name: my-llm-judge-v1                     # recorded with every answer

The function receives a list of `JudgeItem`s (see `judge/base.py`: the sentence, the
sentence with the target in brackets, the target word and lemma, the subject for
animate-verb items, and `item.prompt_text()`, a ready-made prompt in the paper's
wording) and returns one probability of "yes" per item, in the same order. Return 1.0
and 0.0 if your judge only says yes or no.

If the module also defines `estimate(items) -> float` (dollars), the toolkit shows that
number before judging and holds it to `judge.max_usd`. If not, the cost is reported as
unknown and the run needs `--yes` to go ahead.

Validate a new judge against the paper's before you rely on it:
`ai-intelligibility judge-validate --config <your config>` compares it with Jev's saved
answers on the included sample.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

from .base import CostEstimate, JudgeItem


def load_callable(spec: str):
    """`path/to/file.py:func` or `package.module:func` -> the object."""
    if ":" not in spec:
        raise ValueError(f"judge callable {spec!r}: expected 'file.py:function' or "
                         "'module:function'")
    target, _, attr = spec.rpartition(":")
    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"judge file not found: {path}")
        name = f"_aii_judge_{abs(hash(str(path)))}"
        mod_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[name] = module
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    if not hasattr(module, attr):
        raise AttributeError(f"{target} has no {attr!r}")
    return module, getattr(module, attr)


class PythonJudge:
    def __init__(self, callable_spec: str, name: str | None = None):
        self.module, self.fn = load_callable(callable_spec)
        if isinstance(self.fn, type):          # a class: instantiate it
            self.fn = self.fn()
        self.name = name or getattr(self.module, "JUDGE_NAME", None) or callable_spec

    def estimate(self, items: list[JudgeItem], passes: int = 1) -> CostEstimate:
        est = getattr(self.module, "estimate", None)
        usd = float(est(items)) * passes if callable(est) else None
        return CostEstimate(len(items), len(items) * passes, usd,
                            "" if usd is not None else "the judge module has no estimate()")

    def judge(self, items: list[JudgeItem], pass_name: str = "a") -> list[float]:
        fn = getattr(self.fn, "judge", self.fn)
        out = list(fn(items))
        if len(out) != len(items):
            raise ValueError(f"judge {self.name!r} returned {len(out)} answers for "
                             f"{len(items)} items")
        return [float(p) for p in out]
