# ai-intelligibility

Measure the linguistic features of **"Why is AI-generated language so hard to
understand?"** (Clark, Martin & Mahowald, 2026, [arXiv:2610.29162](https://arxiv.org/abs/2610.29162))
on a corpus of your own, and compare each text with its **translation round trip**, the
paper's paraphrase baseline.

| Feature | What it counts | Needs |
|---|---|---|
| `dependency_length` | mean words between a word and its head, standardized to Wikipedia's mix of sentence lengths | parser |
| `object_relatives` | object relative clauses with a relativizer ("the file *that* you sent") and without ("the file you sent"), per 1,000 words | parser |
| `noun_stacks` | runs of three or more common nouns ("retry budget exhaustion"), per 1,000 words | parser |
| `unattested_bigrams` | bigrams (adjacent word pairs) never seen in a register-matched human corpus, per 1,000 bigrams | a reference (`build-reference`) |
| `ngram_surprisal` | trigram perplexity under a human-text model | GPT-2 (download) or a KenLM model of a reference (the paper's measure) |
| `denominal_verbs` | nouns used as ad hoc verbs ("we *bucket* the logs"), per 1,000 sentences | parser + a judge |
| `animate_verb_inanimate_subject` | verbs that normally take an animate subject, used with an inanimate subject ("the test *wants*…"), per 1,000 sentences | parser + lexicons + a judge |

Definitions and caveats: [docs/features.md](docs/features.md). The round trip:
[docs/round_trip.md](docs/round_trip.md).

### Key terms

- **Round trip**: a text machine-translated into another language (the **pivot**, e.g.
  Japanese) and back into English. It says the same thing in a translator's words, so
  a feature that drops in the round trip is a property of the wording, not the content.
- **Version**: the original text (`original`) or one of its round trips, named
  `rt:<translator>:<pivot>`, e.g. `rt:nllb:jpn_Jpan`.
- **Register**: the kind of text (`chat`, `code`, `essay`, `general`). It picks the
  human corpus that bigrams are checked against (OpenSubtitles, StackExchange,
  Wikipedia) and which parts of a text are read (code blocks are always skipped).
- **Cluster**: texts that are not independent (e.g. the turns of one conversation).
  Confidence intervals resample whole clusters. By default each text is its own.
- **Judge**: an LLM that decides whether a candidate is a real instance (two features).
  The paper used **Jev**, a model served by the **TypeSafe** API; you can use your own.
- **Reference**: a large corpus of human writing in one register, prepared for the
  n-gram measures: a bigram index, a KenLM model and some counts. You build it once
  with `ai-intelligibility build-reference` (see below).
- **Loop**: a translation that got stuck repeating itself. Such sentences are left out
  of round-trip comparisons in every version.

## Install

Python 3.11 to 3.13 (the repo pins 3.12 for `uv`; newer Pythons lack wheels for some
dependencies).

```bash
git clone https://github.com/thomashikaru/ai-intelligibility && cd ai-intelligibility
uv sync --all-extras           # or: pip install -e ".[all]"
uv run ai-intelligibility download parser     # the paper's parser (uv sync already installs it)
uv run ai-intelligibility download lexicons   # WordNet + VerbNet, for animate-verb candidates
uv run ai-intelligibility doctor
```

The extras are `lm` (GPT-2 surprisal), `roundtrip` (translators), `kenlm`,
`typesafe` (the paper's judge), `hf` (Hugging Face datasets), `judge` (the Anthropic SDK,
for the example judge) and `all`.

## Five-minute quickstart: the included sample

The package includes 270 texts from the paper's corpus (chat and coding replies and essays
from nine models), with their saved round trips, the paper's judge answers for the essays,
and the slices of the reference data they need. It runs on a laptop CPU in a few minutes:

```bash
uv run ai-intelligibility sample --out results/sample
```

```python
import ai_intelligibility as aii
result = aii.run(aii.sample_config("results/sample"))
result.summary(by="setting")                 # pooled values with 95% cluster-bootstrap CIs
result.round_trip_contrast(by="setting")     # original vs each round trip, paired test
```

On the sample the toolkit reproduces the paper's per-sentence counts exactly, for the
original text and all four round trips (`tests/`). `examples/quickstart.py` walks
through the same steps with comments.

**What to expect.** The run prints notes that some candidates "have no judge answer",
and the two judged features show `NaN` for chat and code. Both are expected: the sample
includes the paper's judge answers for the essays only, so those panels of the figures
read "not measured".

## Your own corpus

```bash
uv run ai-intelligibility init        # writes ai-intelligibility.yaml, then runs doctor
# edit the file: where the data is, which features, which round trips, the judge
uv run ai-intelligibility estimate    # sentences, translation time, judge cost; sends nothing
uv run ai-intelligibility run         # resumable; re-run after any interruption
```

Commands read `ai-intelligibility.yaml` in the current folder; `-c other.yaml` picks
another.

**A first run without a GPU.** Put a few `.txt` files in a folder and measure the
parse-based features, without round trips (seconds to minutes):

```yaml
output_dir: results/first_try
data: {kind: text_dir, path: my_texts/, register: general}
features: [dependency_length, object_relatives, noun_stacks]
round_trip: {enabled: false}
```

Rates per 1,000 words need a few thousand words per group to mean much, and
`dependency_length` is blank (with a note) until every sentence-length band has data.

A config for a table of chat replies, with the paper's main round trip:

```yaml
output_dir: results/my_study
data:
  kind: table                  # table | text_dir | chat_jsonl | hf_dataset | python
  path: data/replies.csv
  id_col: id
  text_col: text
  group_cols: [model]
  register: chat               # chat | code | essay | general: picks the reference corpus
  cluster_col: conversation_id
features: free                 # no judge, no reference; downloads GPT-2 (0.5 GB) for surprisal
round_trip:                    # downloads NLLB-200 3.3B (over 10 GB); a GPU with ~8 GB for
  translations: [{translator: nllb, pivot: jpn_Jpan}]   # more than a few thousand sentences
```

Or in Python, with documents you already have in memory:

```python
cfg = aii.Config.from_dict({"output_dir": "results/x", "data": {"kind": "python", "register": "general"},
                            "features": ["dependency_length", "noun_stacks"],
                            "round_trip": {"enabled": False}})
result = aii.run(cfg, documents=["First text.", "Second text."])
result.per_doc()
```

The full reference is in [docs/config.md](docs/config.md). Every key is checked, so a typo
is an error rather than a silent default.

## Outputs

In `output_dir`:

| File | What | Use it for |
|---|---|---|
| `summary.csv` | one row per group x measure: `value` with a 95% cluster-bootstrap interval (`ci_lo`, `ci_hi`), `n_docs`, `n_clusters`, `note` when no value can be given | **the numbers to report** |
| `round_trip_contrast.csv` | one row per group x measure x round trip (below) | **does the feature survive paraphrase** |
| `per_doc.csv` | one row per text and version: raw counts and the measures | your own models (e.g. regressions) |
| `per_sentence.parquet` | the counts per sentence and version | finding where a feature occurs |
| `figures/` | the paper's figures for this run, PNG and PDF (below) | a first look; slides and drafts |
| `examples/` | every judge candidate with its sentence, the word in [brackets] | spot-checking |
| `manifest.json` | versions, settings, checks and notes | your methods section |

`round_trip_contrast.csv` columns: `original` and `round_trip` (the measure on matched
sentences); `diff` = round trip **minus** original, with its jackknife `se_jackknife`,
`df`, `p` and the Benjamini-Hochberg-adjusted `p_bh`; `boot_diff_lo`/`boot_diff_hi`, a
bootstrap interval of `diff`; `sd_units`, the spread of text-level values used as the
scale; and `delta_sd` = (original **minus** round trip) / `sd_units`, the paper's figure 2
scale, positive when the original has more of the feature.

**Figures.** Each run ends by drawing the paper's figures in `figures/`, measures across
and groups (e.g. models) down, one block of rows per register:

- `original`: each group's value (diamond) with its 95% interval;
- `round_trip_<translator>_<pivot>`, one per round trip: the original (filled diamond)
  and the round trip (open circle), joined by a segment coloured by direction, with
  stars where the difference is significant after Benjamini-Hochberg adjustment.

`figure_values.csv` holds every value drawn. To redraw them, for example with another
grouping: `ai-intelligibility plot results/my_study --by setting`. Set `plots: false` in
the config to skip them.

`per_doc.csv` columns: the measures under their names in the feature table (the two
object-relative measures are `object_relatives_full` and `object_relatives_reduced`),
your `group_cols`, and the raw counts they are computed from: `n_sentences`,
`n_parse_tokens` (words), `n_rel_obj_full`/`n_rel_obj_contact` (object relatives with/
without a relativizer), `n_stack_deep` (noun stacks), `dl_arcsum_<band>`/`dl_arcs_<band>`
(summed dependency length and number of dependencies in sentences of that length band),
`n_ngram_tokens_2g`/`n_unattested_2g` (bigrams, unattested bigrams),
`n_ngram_tokens_3g`/`sum_surprisal_3g` (trigrams, summed surprisal in bits),
`n_denominal_cand`/`k_denominal` and `n_animverb_cand`/`k_animverb` (judge candidates and
accepted instances).

## Judged features and cost

Two features are decided by an LLM judge. The paper used **Jev 1.13.0** through the
TypeSafe API; to use it, put your own key in an environment variable (never in the
config) and give the variable's name:

```bash
export TYPESAFE_API_KEY=...      # your key
```

```yaml
judge: {provider: typesafe, api_key_env: TYPESAFE_API_KEY, max_usd: 10}
```

The run projects the cost first and stops unless it is under `max_usd` (or you pass
`--yes`). Or bring your own judge (`examples/llm_judge.py` is a working Claude-based one;
install it with `uv sync --extra judge`; see [docs/custom_judge.md](docs/custom_judge.md)), and check it against the paper's with
`ai-intelligibility judge-validate`. Details: [docs/judges.md](docs/judges.md).

## Compute

Parsing runs anywhere (a GPU makes it several times faster). Round trips need a GPU
for anything beyond a few thousand sentences. Long jobs shard: `run --shard i/N` on N
machines, then `merge`. [docs/compute.md](docs/compute.md) has a SLURM template.
Building a reference uses every CPU of one machine
([docs/building_references.md](docs/building_references.md)).

## References: the human corpora behind the n-gram measures

`unattested_bigrams` and the paper's surprisal measure (`ngram_surprisal: {lm: kenlm}`)
compare your text with a large human corpus in the same register. Build the paper's
three once. Each command downloads its corpus from the original source and builds the
same references the paper used:

```bash
ai-intelligibility build-reference --corpus wikipedia       # essay, general (11.6 GB download)
ai-intelligibility build-reference --corpus stackexchange   # code (28.5 GB)
ai-intelligibility build-reference --corpus opensubtitles   # chat (9.5 GB)
```

Each should take an hour or two on a 30-core machine, plus the download. `--scale
reduced` builds a fifth of each corpus in minutes, but its rates are not comparable with the paper's: a smaller
reference has seen fewer bigrams, so more of yours count as unattested.

Or build one from your own corpus, of any size, and use it for a register:

```bash
ai-intelligibility build-reference --name my_forum --input corpus/
# then, in the config:  resources: {references: {chat: my_forum}}
```

Training the KenLM model needs KenLM's `lmplz` program, built from source; `--no-lm`
skips it. Everything except these two features works without a reference.
[docs/building_references.md](docs/building_references.md) covers the requirements,
time and disk space, larger corpora, and clusters.

## Using a coding agent

[AGENTS.md](AGENTS.md) is written for coding agents (and humans in a hurry): the recipe,
the invariants that keep numbers comparable with the paper, and how to swap the judge.

## Citing

```bibtex
@article{clark2026intelligibility,
  title   = {Why is AI-generated language so hard to understand?},
  author  = {Clark, Thomas Hikaru and Martin, Matias B. and Mahowald, Kyle},
  journal = {arXiv preprint arXiv:2610.29162},
  year    = {2026}
}
```

MIT licence. The included sample is model-written text from the paper's corpus. The
reference corpora keep their own licences (docs/building_references.md).
