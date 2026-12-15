"""Judges for the two features a parser cannot decide on its own. See `base.py`."""
from .base import (FEATURE_PARTS, YES, CostEstimate, Judge, JudgeItem, NoJudge, Question,
                   question_for)
from .python_judge import PythonJudge

__all__ = ["FEATURE_PARTS", "YES", "CostEstimate", "Judge", "JudgeItem", "NoJudge",
           "PythonJudge", "Question", "question_for", "accept"]


def accept(probabilities) -> bool:
    """The paper's rule: an item is an instance when the mean P(yes) over its passes is
    above 0.5 (averaging first, then cutting once)."""
    import math
    vals = [float(p) for p in probabilities if p is not None and not math.isnan(float(p))]
    return bool(vals) and sum(vals) / len(vals) > YES
