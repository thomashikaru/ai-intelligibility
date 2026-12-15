# Guide for coding agents

You were probably asked to "compute the intelligibility features on my corpus" or "use
my own judge instead of Jev". This file says how, and what not to break.

## The recipe

1. `uv sync --all-extras`, then `uv run ai-intelligibility download parser` and
   `download lexicons`, then `uv run ai-intelligibility doctor`.
2. Smoke test: `uv run ai-intelligibility sample --out results/sample`. It must finish
   and print a table. `uv run pytest -m "not slow"` must pass.
3. Look at the user's data and write `ai-intelligibility.yaml` (`ai-intelligibility init`
   writes a commented template; the reference is `docs/config.md`). Decide, and tell the
   user, which **register** the text is (`chat`, `code`, `essay`, `general`): it picks the
   human reference corpus and which segments the detectors read.
   - A table of texts: `data.kind: table`. Chat logs with tool calls: `chat_jsonl`, which
     keeps only each turn's final reply, as the paper did.
   - Set `group_cols` to what the user wants to compare (e.g. `[model]`) and
     `cluster_col` to the unit that should be resampled together (a conversation, an
     author). Without it each document is its own cluster.
4. `uv run ai-intelligibility estimate` and report the numbers (sentences, translation
   time, judge cost) to the user **before** running anything slow or paid.
5. `uv run ai-intelligibility run`. Paid judging stops at the cost gate unless
   `judge.max_usd` covers the projection; do not pass `--yes` without the user's
   approval of the amount.
6. Report from `summary.csv` and `round_trip_contrast.csv` (figures in `figures/`), and
   quote the caveats in `manifest.json` (`notes`, parser comparability, judge used).

## Invariants: do not change these if numbers are to be compared with the paper

- The tokenizer and sentence splitter (`text/`), the parser pin (`en_core_web_trf` 3.8.0),
  the detectors (`detectors/`), the per-sentence counting (`measure.py`, `ngrams.py`),
  and the statistics (`stats.py`, `result.py`). The tests in `tests/` check them against
  the paper's own numbers; if a change makes a parity test fail, the change is wrong.
- The wording of the judge's questions in `src/ai_intelligibility/data/questions/` (the
  definitions and questions of parts `c` and `e`) must not change. Its hash is recorded
  with every judge answer, and `tests/test_judge_keys.py` checks it against the paper's.
- The judge's acceptance rule: an item is an instance when the mean P(yes) over the
  passes is above 0.5 (`judge.accept`). Two passes for animate-verb items, one for
  denominal items.
- Never put an API key in a config, a file, a log line or a command line. Configs name
  the environment variable (`api_key_env`); the code reads it at request time. The
  config loader rejects anything that looks like a key.

## Replacing the judge (Jev) with your own

The judge is an interface, `judge(items) -> list[float]`: one probability of "yes" per
item. To use another model:

1. Copy `examples/llm_judge.py` (a working Claude judge) or write a new file with a
   function `judge(items)`. Each `item` is a `JudgeItem` (`judge/base.py`):
   `item.sentence`, `item.marked` (target in [brackets]), `item.target`, `item.lemma`,
   `item.subject` (animate-verb items), `item.feature`, and `item.prompt_text()`, a
   complete prompt in the paper's wording. Return floats in [0, 1], same order, NaN
   for an item that failed (it is then reported as unanswered, never counted as "no").
2. Optionally define `estimate(items) -> float` (dollars) so the cost gate works, and
   `JUDGE_NAME = "..."` so answers are labelled.
3. Config: `judge: {provider: python, callable: path/to/file.py:judge, max_usd: ...}`.
4. Validate before using it: `uv run ai-intelligibility judge-validate --limit 200`
   compares it with Jev's saved answers on held-out paper items and writes accuracy,
   kappa, precision/recall against Jev. Report these numbers with any result.

Files you may change for this: your judge file and the config. Files you must not
change: `judge/base.py`, `judge/items.py`, the question JSON files, `runner.py`.

## Where things are

| Path | What |
|---|---|
| `config.py` | every option, validated |
| `io/readers.py` | input formats |
| `sentences.py`, `text/` | segmentation into sentences (markdown-aware, code masked) |
| `measure.py`, `detectors/` | parse-based counts |
| `ngrams.py`, `reference/` | n-gram counts, attestation index, surprisal |
| `roundtrip/` | translation (NLLB-200, TranslateGemma), loop rule |
| `judge/` | judge interface, TypeSafe client, Python judges |
| `runner.py` | stages, caching, manifest |
| `result.py`, `stats.py` | summaries, bootstrap, round-trip test |
| `plots.py` | the paper-style figures (`plot` command; end of every run) |

Stage outputs are cached under `<output_dir>/stages/`; a changed setting re-runs only
the stages it affects. Delete that folder to start over.
