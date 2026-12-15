# The translation round trip

Is a feature a property of how a model writes, or of what it is writing about? The
paper's answer is a paraphrase baseline: translate each sentence into another language
and back with a machine-translation model, then measure the round trip the same way. The
content survives; the model's phrasing mostly does not. A feature that drops in the
round trip is a matter of phrasing.

## What the toolkit does

1. Splits every document into sentences (the same table the original is measured on).
2. Translates each sentence to the pivot and back:
   - `nllb`: NLLB-200 3.3B (beam 4, bfloat16), the paper's main translator;
   - `tgemma`: TranslateGemma 4B (greedy), the paper's second translator. It needs a
     newer `transformers` than the paper's parser allows, so it runs as a separate
     step (see "TranslateGemma" below).
   The paper's pivots were Japanese (`jpn_Jpan`, the main comparison and the default)
   and Russian (`rus_Cyrl`); any other language works too (see "Other pivot
   languages" below). Model revisions are pinned and recorded in the manifest. Inline-code placeholders (`X`)
   are kept through translation where the translator keeps them.
3. Measures the back-translations with exactly the same code. The original text is also
   measured through this sentence-by-sentence path (`identity_check`); the run fails if
   the two disagree.
4. **Loop rule.** A translator sometimes gets stuck repeating itself. A sentence whose
   back-translation repeats a phrase (1 to 10 words) four or more times back to back,
   more often than the source does, is a loop; it
   is left out of *every* version (the original and all round trips) in round-trip
   comparisons. Single-version summaries keep every sentence. `in_loop` in
   `per_sentence.parquet` marks them.

Configure it under `round_trip:`:

```yaml
round_trip:
  enabled: true
  translations:
    - {translator: nllb, pivot: jpn_Jpan}
    - {translator: nllb, pivot: rus_Cyrl}
  drop_loops: true
```

Each translation is a **version** (`rt:nllb:jpn_Jpan`). Translation is resumable: it
writes chunks of 2,000 sentences under `stages/translate/`.

### TranslateGemma

TranslateGemma needs `transformers` 4.50 or later, and the paper's parser
(`spacy-transformers` 1.3) needs an earlier version, so the two can't share one
environment. The paper translated in a separate environment too. With `uv`, translate
first with a newer `transformers` layered on top, then run as usual:

```bash
uv run --with 'transformers>=4.50,<5' ai-intelligibility run -c my.yaml --until translate
uv run ai-intelligibility run -c my.yaml
```

The second command finds the saved translations and goes on from there. Without `uv`,
run the first command in a second virtual environment with the toolkit and
`transformers>=4.50` installed. NLLB has no such conflict.

### Other pivot languages

A pivot is named by its FLORES-200 code, `language_Script`: `deu_Latn` (German),
`fra_Latn` (French), `spa_Latn` (Spanish), `zho_Hans` (simplified Chinese), `kor_Hang`
(Korean), `arb_Arab` (Arabic), `hin_Deva` (Hindi) and so on.

```yaml
round_trip:
  translations:
    - {translator: nllb, pivot: jpn_Jpan}     # the paper's main comparison
    - {translator: nllb, pivot: deu_Latn}     # a new pivot
```

- **`nllb`** accepts all 202 FLORES-200 languages (the full list is in
  `src/ai_intelligibility/roundtrip/languages.py`).
- **`tgemma`** accepts 75 widely used ones (`TGEMMA_CODES` in the same file). Its own
  evaluation covers 55 languages, so read a sample of round trips before relying on a
  rarer one.

A misspelt code fails when the config loads, with suggestions ("did you mean
deu_Latn?"). Translation quality varies by language and translator, so before a large
run, translate a few hundred sentences (`run --until translate` on a small input) and
read the back-translations in `stages/translate/`. Results through a new pivot are
best reported beside the paper's Japanese ones, not in place of them.

## The comparison

`result.round_trip_contrast(by="model")` (and `round_trip_contrast.csv`) gives, per group
and measure, on the sentences kept by the loop rule:

| column | meaning |
|---|---|
| `original`, `round_trip` | pooled values |
| `diff` | round trip minus original |
| `se_jackknife`, `df`, `p` | delete-one-cluster jackknife SE of the difference; two-sided t test with clusters minus strata degrees of freedom |
| `p_bh` | Benjamini–Hochberg adjusted p, over all groups and measures of one round-trip version |
| `delta_sd` | (original − round trip) / SD, where SD is the spread of cluster-level values pooled within group and version: the paper's standardized scale |
| `boot_diff_lo`, `boot_diff_hi` | paired cluster-bootstrap 95% interval of the difference |

Clusters (`cluster_col`) are resampled whole, and the pairing is kept: each replicate
drops or draws the same cluster in both versions. Set `strata_col` (e.g. the prompt of an
essay) to resample within strata.

## Compute

NLLB-200 3.3B needs about 8 GB of GPU memory in bfloat16. On a CPU it is slow (fine for a
few hundred sentences, not for a corpus). `ai-intelligibility estimate` prints a rough
time. For large corpora, shard (docs/compute.md).

## Saved translations

If you have back-translations already (or want to rerun measurement without
translating), give a parquet with `doc_id, sentence_id, version, back` and set
`round_trip: {use_saved: true, saved: path.parquet}`. The sample uses this.
