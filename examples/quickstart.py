"""Quickstart: the included sample, step by step. Run from the repo root:

    uv run python examples/quickstart.py
"""
import ai_intelligibility as aii

# 1. A config. The sample config reads the included texts, replays their saved round trips
#    and the paper's judge answers, and uses the paper's KenLM surprisals: no GPU, no key.
cfg = aii.sample_config("results/quickstart")
print(cfg.to_yaml())

# 2. Run. Stages are cached under results/quickstart/stages/; a second run is instant.
result = aii.run(cfg)

# 3. Per-sentence counts (one row per version x document x sentence) ...
print(result.per_sentence.head())

# ... per-document counts and rates ...
print(result.per_doc()[["version", "doc_id", "model", "setting", "noun_stacks"]].head())

# ... pooled values by group, with 95% cluster-bootstrap intervals ...
s = result.summary(by="setting")
print(s[["setting", "label", "value", "ci_lo", "ci_hi"]].to_string(index=False))

# ... and the round-trip comparison: does the feature survive paraphrase?
c = result.round_trip_contrast(by="setting", versions=["rt:nllb:jpn_Jpan"])
print(c[["setting", "measure", "original", "round_trip", "p_bh", "delta_sd"]].round(3)
      .to_string(index=False))

# 4. Your own text, in memory (parse-based features only; no round trip):
own = aii.Config.from_dict({"output_dir": "results/quickstart_own",
                            "data": {"kind": "python", "register": "general"},
                            "features": ["dependency_length", "object_relatives", "noun_stacks"],
                            "round_trip": {"enabled": False}})
r = aii.run(own, documents=["The retry budget exhaustion handler logs the failure.",
                            "The man the dog bit ran away."])
print(r.per_doc()[["doc_id", "noun_stacks", "object_relatives_reduced"]])
