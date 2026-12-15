"""A judge's API key never leaves the environment variable: not in answers, logs,
manifests, exceptions or anything printed."""
import sys
import types
from pathlib import Path

import pytest

FAKE_KEY = "tsk-FAKEKEY-0123456789abcdefTESTONLY"


def _fake_typesafe(seen: dict, fail: bool = False):
    mod = types.ModuleType("typesafe_sdk")

    class TypeSafeAPIError(Exception):
        status = 500

    class RetryPolicy:
        def __init__(self, max_retries=0):
            pass

    class _N:
        def __init__(self, p):
            self.noul = p

    class _Resp:
        def __init__(self, questions, model):
            self.nouls = {name: _N(0.8) for name in questions}
            self.model = model
            self.usage = types.SimpleNamespace(input_tokens=1200, output_tokens=0)

    class AsyncTypeSafeClient:
        def __init__(self, api_key, model, timeout=None, retry=None):
            seen["key"] = api_key
            self.model = model

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def system_one(self, state, questions):
            if fail:
                raise TypeSafeAPIError(f"auth failed for key {seen['key']}")
            return _Resp(questions, self.model)

    mod.AsyncTypeSafeClient = AsyncTypeSafeClient
    mod.RetryPolicy = RetryPolicy
    mod.TypeSafeAPIError = TypeSafeAPIError
    return mod


def _items():
    from ai_intelligibility.judge import JudgeItem
    return [JudgeItem(item_id=f"i{k}", feature="denominal_verbs", sentence="We bucket the logs.",
                      marked="We [bucket] the logs.", target="bucket", lemma="bucket")
            for k in range(3)]


def _all_text(root: Path) -> str:
    return "\n".join(p.read_text(errors="ignore") for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("fail", [False, True])
def test_typesafe_key_not_leaked(tmp_path, monkeypatch, capsys, fail):
    seen = {}
    monkeypatch.setitem(sys.modules, "typesafe_sdk", _fake_typesafe(seen, fail))
    monkeypatch.setenv("MY_JUDGE_KEY", FAKE_KEY)
    from ai_intelligibility.judge.typesafe import TypeSafeJudge
    logs = []
    j = TypeSafeJudge(tmp_path, api_key_env="MY_JUDGE_KEY", log=logs.append)
    ps = j.judge(_items(), pass_name="a")
    assert seen["key"] == FAKE_KEY                  # the SDK got it ...
    out = capsys.readouterr()
    blob = _all_text(tmp_path) + "\n".join(map(str, logs)) + out.out + out.err
    assert FAKE_KEY not in blob                     # ... and nothing else did
    if not fail:
        assert all(abs(p - 0.8) < 1e-9 for p in ps)


def test_missing_key_message_names_variable_only(tmp_path, monkeypatch):
    monkeypatch.delenv("MY_JUDGE_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "typesafe_sdk", _fake_typesafe({}))
    from ai_intelligibility.judge.typesafe import TypeSafeJudge
    with pytest.raises(Exception) as e:
        TypeSafeJudge(tmp_path, api_key_env="MY_JUDGE_KEY", log=lambda *a: None).judge(_items())
    assert "MY_JUDGE_KEY" in str(e.value)


def test_example_llm_judge_key_not_leaked(monkeypatch, capsys):
    """examples/llm_judge.py with a mocked Anthropic SDK."""
    import importlib.util
    seen = {}
    mod = types.ModuleType("anthropic")

    class Anthropic:
        def __init__(self, max_retries=2):
            import os
            seen["key"] = os.environ.get("ANTHROPIC_API_KEY")
            self.messages = self

        def create(self, **kw):
            raise RuntimeError("upstream error")      # the judge must not print kw or key

    mod.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    path = Path(__file__).parents[1] / "examples" / "llm_judge.py"
    spec = importlib.util.spec_from_file_location("llm_judge_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ps = m.judge(_items())
    assert all(p != p for p in ps)                  # NaN: unanswered, not "no"
    assert m.estimate(_items()) > 0
    out = capsys.readouterr()
    assert FAKE_KEY not in out.out + out.err


def test_question_wording_is_the_papers():
    """The definitions and questions the judge is asked are the paper's, word for word."""
    from ai_intelligibility.judge.base import PAPER_QUESTION_SHA, question_sha
    for feature, sha in PAPER_QUESTION_SHA.items():
        assert question_sha(feature) == sha, feature
