# Reproducing the paper's numbers

## What the tests check

`tests/` holds the paper's own intermediate results for the included sample (270 texts,
5,964 sentences, five versions) and checks the toolkit against them:

| check | test | tolerance |
|---|---|---|
| sentence table (text, segment kinds, placeholders) | `test_parity_sentences_ngrams.py` | exact |
| n-gram counts, unattested bigrams, KenLM surprisal, all five versions | same | exact (1e-9 relative for surprisal sums) |
| parse-based counts and dependency-length bands, all versions, from the paper's parses | `test_parity_parses.py` | exact |
| judge candidates (denominal, animate-verb) for the essays | same | exact item sets |
| loop sentences | same | exact |
| parsing with the pinned parser reproduces the paper's parses | `test_parse_reproduction.py` (slow) | > 99.5% of tokens |
| full run: counts and replayed judge counts equal the paper's | `test_sample_run.py` (slow) | exact |

`uv run pytest` runs all of them (about two minutes on a laptop with the parser
installed); `-m "not slow"` skips parsing.

## The full corpus

With the three references built (`build-reference --corpus wikipedia`, `stackexchange`,
`opensubtitles`) and the paper's corpus as input:

- `features: all` with `ngram_surprisal: {lm: kenlm}`;
- registers `chat`, `code`, `essay`, as in the paper; `cluster_col` the conversation (the
  essay for essays) and, for essays, `strata_col` the prompt;
- `round_trip.translations`: NLLB Japanese and Russian, TranslateGemma Japanese and Russian;
- the judge: Jev 1.13.0.

Summaries: `result.summary(by=["setting", "model"])` and
`result.round_trip_contrast(by=["setting", "model"])`. The paper's figures adjust
p-values (Benjamini–Hochberg) within a figure; `p_bh` adjusts within a round-trip
version over everything in the call, so call it once per figure's set of rows to match.
`ai-intelligibility plot OUT_DIR` draws the paper's round-trip figures from them, one
figure per round trip with one BH family per figure, as in the paper.

## Known differences

- The paper's judged rates for chat and coding replies were computed on answers not
  included with the sample; the sample replays the essay answers only.
- References rebuilt with `build-reference` are close to the paper's but not
  identical ([building_references.md](building_references.md) gives the numbers), so
  `unattested_bigrams` and KenLM surprisal can differ slightly from the paper's values.
  The sample replays the paper's own values for its texts.
- Verb + preposition pairs outside the paper's corpus are scored from the references'
  counts using the verb forms seen in *your* parses; the paper's table was extended the
  same way, but over its own corpus, so a handful of borderline decisions can differ.
