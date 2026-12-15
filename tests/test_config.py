import pytest
from pydantic import ValidationError

from ai_intelligibility import Config


def test_minimal_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("data: {kind: table, path: x.csv, register: chat}\nfeatures: free\n")
    cfg = Config.from_yaml(p)
    assert "unattested_bigrams" not in cfg.feature_ids()
    assert cfg.versions() == ["original", "rt:nllb:jpn_Jpan"]
    assert Config.from_dict(cfg.to_dict()) == cfg


def test_feature_options():
    cfg = Config.from_dict({"data": {"kind": "sample"},
                            "features": ["noun_stacks", {"ngram_surprisal": {"lm": "kenlm"}}]})
    assert cfg.feature_options("ngram_surprisal").lm == "kenlm"


@pytest.mark.parametrize("bad", [
    {"judge": {"api_key": "abc"}},
    {"judge": {"api_key_env": "ts" + "_live_ABC123DEF456GHI789JK"}},
    {"judge": {"api_key_env": "sk" + "-ant-api03-x1x2x3x4x5x6x7x8x9x0xx"}},
    {"resources": {"token": "x"}},
    {"features": ["no_such_feature"]},
    {"data": {"kind": "table", "path": "x.csv"}},            # no register
    {"compute": {"shard": "4/4"}},
    {"data": {"kind": "sample"}, "typo_key": 1},
])
def test_rejects(bad):
    base = {"data": {"kind": "sample"}}
    base.update(bad)
    with pytest.raises((ValidationError, ValueError)):
        Config.from_dict(base)


def test_secret_value_never_echoed():
    secret = "sk" + "-ant-api03-SUPERSECRETVALUE1234567890"
    with pytest.raises((ValidationError, ValueError)) as e:
        Config.from_dict({"data": {"kind": "sample"}, "judge": {"api_key_env": secret}})
    assert secret not in str(e.value)


def test_init_template_loads(tmp_path):
    from ai_intelligibility.cli import INIT_TEMPLATE
    p = tmp_path / "c.yaml"
    p.write_text(INIT_TEMPLATE)
    cfg = Config.from_yaml(p)
    assert cfg.features == "free" and cfg.judge.provider == "none"


def test_any_flores_pivot():
    cfg = Config.from_dict({"data": {"kind": "sample"}, "round_trip": {"translations": [
        {"pivot": "deu_Latn"}, {"translator": "tgemma", "pivot": "zho_Hans"}]}})
    assert cfg.versions() == ["original", "rt:nllb:deu_Latn", "rt:tgemma:zho_Hans"]
    assert Config.from_dict({"data": {"kind": "sample"}}).versions()[1] == "rt:nllb:jpn_Jpan"
    for bad in ({"pivot": "german"}, {"pivot": "eng_Latn"},
                {"translator": "tgemma", "pivot": "ace_Arab"}):
        with pytest.raises(ValidationError):
            Config.from_dict({"data": {"kind": "sample"},
                              "round_trip": {"translations": [bad]}})


def test_translator_language_tables():
    from ai_intelligibility.roundtrip.languages import NLLB_CODES, TGEMMA_CODES
    assert len(NLLB_CODES) == 202 and set(TGEMMA_CODES) <= NLLB_CODES
    try:
        from transformers.models.nllb.tokenization_nllb import FAIRSEQ_LANGUAGE_CODES
    except ImportError:
        return
    assert NLLB_CODES == set(FAIRSEQ_LANGUAGE_CODES)
