# Building references

Two features compare your text with a **reference**: a large corpus of human writing in
the same register.

- `unattested_bigrams` asks whether each bigram ever occurs in the reference.
- `ngram_surprisal` with `lm: kenlm` scores each trigram with a KenLM model trained on
  the reference.

A reference also supplies the verb + preposition counts that one filter of
`animate_verb_inanimate_subject` uses for pairs outside the paper's corpus (see
[features.md](features.md)).

`ai-intelligibility build-reference` builds a reference from one of the paper's three
corpora or from your own. It downloads and builds; nothing else needs to be fetched by
hand.

## Requirements

| What | Needed for | How to get it |
|---|---|---|
| the toolkit with the `kenlm` extra | scoring with KenLM | `uv sync --all-extras` |
| KenLM's `lmplz` and `build_binary` programs | training the KenLM model | build from source (below) |
| `zstd` | compressing the token file (optional) | macOS: `brew install zstd`; Debian/Ubuntu: `apt install zstd` |
| 7-Zip | the Stack Exchange corpus only | macOS: `brew install sevenzip`; Debian/Ubuntu: `apt install p7zip-full` |

The Python `kenlm` package can only read models. Training needs KenLM's own programs,
which are built from source:

```bash
# Build dependencies.
#   macOS:          brew install cmake boost eigen
#   Debian/Ubuntu:  sudo apt install build-essential cmake libboost-program-options-dev \
#                     libboost-system-dev libboost-thread-dev libboost-test-dev \
#                     libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev
git clone https://github.com/kpu/kenlm
cd kenlm && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j 8 lmplz build_binary
export AII_KENLM_BIN=$PWD/bin      # or pass --kenlm-bin to build-reference
```

To skip KenLM, pass `--no-lm`. You still get the bigram index and the verb +
preposition counts, and `ngram_surprisal` can use GPT-2 (`lm: gpt2`, the default)
instead.

## The paper's corpora

```bash
ai-intelligibility build-reference --list
ai-intelligibility build-reference --corpus wikipedia        # essay and general text
ai-intelligibility build-reference --corpus stackexchange    # code
ai-intelligibility build-reference --corpus opensubtitles    # chat
```

Each command downloads the files the paper used, from their original sources, and
builds the reference. A run then uses it for its register without any configuration.
`--dry-run` shows what would be downloaded and where it would go, without doing it.

The paper built each corpus at two scales, and `--scale` chooses between them:

- **`--scale paper`** (the default) gives the references the paper's results use:
  about 14 billion tokens in all.
- **`--scale reduced`** gives about a fifth of that. The paper used this scale to check
  its pipeline. It builds in minutes rather than hours, but its rates are not
  comparable with the paper's (see below).

| Corpus | Register | Scale | Source | Download | Tokens |
|---|---|---|---|---|---|
| `wikipedia` | essay, general | paper | English Wikipedia, Hugging Face `wikimedia/wikipedia` `20231101.en` at a pinned revision: all 41 files | 11.6 GB | 3.1 billion |
| | | reduced | every 4th file (11) | 3.6 GB | 0.97 billion |
| `stackexchange` | code | paper | questions and answers from 22 technical Stack Exchange sites and Stack Overflow, archive.org dump of April 2024 | 28.5 GB | about 4.7 billion |
| | | reduced | the 22 sites without Stack Overflow | 5.5 GB | 0.50 billion |
| `opensubtitles` | chat | paper | OpenSubtitles v2024 (OPUS), English, every line | 9.5 GB | about 6.4 billion |
| | | reduced | OpenSubtitles v2018, every 2nd line | 3.7 GB | 1.2 billion |

`--shards` (Wikipedia), `--sites` (Stack Exchange), and `--release` and `--stride`
(OpenSubtitles) choose other parts of a corpus.

### Time, memory and disk

These are measured times for the reduced scale on one 30-core machine with 26 workers:

| Corpus (reduced) | Tokenize and count | Index | KenLM | Peak memory | Reference on disk |
|---|---|---|---|---|---|
| `wikipedia` | 6 min | 0.5 min | 5.5 min | 21 GB (KenLM) | 5.7 GB (model 3.3 GB) |
| `stackexchange` | 3 min | 0.1 min | 2 min | 17 GB | 2.0 GB (model 1.0 GB) |
| `opensubtitles` | 11 min | 0.1 min | 2.5 min | 17 GB | 2.4 GB (model 1.1 GB) |

The paper scale has 3 to 9 times as many tokens per corpus. Expect roughly that many
times longer to tokenize, about an hour per corpus on a similar machine, and models a
few times larger. `lmplz` keeps to the memory it is given (`--lm-memory`) and spills
the rest to disk. Downloading usually takes longer than building.

The downloads go to `<reference dir>/_downloads/` and are kept, so you can rebuild
without downloading again. An interrupted download resumes when you run the command
again. Delete that folder once the references are built if you need the space.

### How close is a rebuild to the paper's?

A rebuild matches the paper's closely. The toolkit's tokenizer is a copy of the
paper's, and the downloads are checked against the sizes of the files the paper used.
Rebuilding the reduced scale on this machine reproduced the paper's own reduced build
closely:

| Corpus (reduced) | Tokens | Lines | Bigram types |
|---|---|---|---|
| `wikipedia` | +0.000% | −0.004% | +0.001% |
| `stackexchange` | +0.000% | −0.18% | +0.01% |
| `opensubtitles` | −0.000% | +0.000% | −0.000% |

The small differences come from sentence splitting in rare cases, such as
abbreviations. They don't matter to the analysis.

**The scale matters, though.** `unattested_bigrams` counts bigrams the reference has
never seen, and a larger reference has seen more of them. On the included sample, the
rate per 1,000 bigrams is:

| Register | Paper-scale reference | Reduced reference |
|---|---|---|
| chat (OpenSubtitles) | 85 | 131 |
| code (Stack Exchange) | 34 | 82 |
| essay (Wikipedia) | 34 | 60 |

So compare rates only between texts measured against the same reference, and build
the paper scale if you want to set your numbers beside the paper's. KenLM surprisal
depends less on the scale. On the sample's trigrams, the reduced models' surprisals
correlate with the paper-scale models' at r = 0.96 to 0.98.

## Your own corpus

```bash
ai-intelligibility build-reference --name my_forum --input corpus/
```

`--input` takes files or folders:

- `.txt` and `.md` files (also `.gz` or `.zst` compressed) are one document each, read as
  markdown, so code blocks are skipped and headings and list items are boundaries.
- Tables (`.csv`, `.tsv`, `.parquet`, `.jsonl`) give one document per row of the
  `--text-col` column (default `text`).
- `--one-per-line` reads each line as a separate sentence or utterance (as for
  subtitles), so no n-gram runs from one line into the next.

Then name the reference in your config for the register it stands for:

```yaml
resources:
  references: {chat: my_forum}      # chat | code | essay | general
```

`unattested_bigrams`, `ngram_surprisal` with `lm: kenlm` and the verb + preposition
counts all use it. Rates against a reference other than the paper's are comparable
between your own conditions, not with the paper's numbers.

The reference should be human-written text in the register of the text you measure,
and as large as you can manage. An attestation test on a small corpus calls many
ordinary bigrams unattested. The paper's references have 3 to 6 billion tokens each.

## Scaling up

The build runs in a single pass and its memory use stays bounded, so a corpus larger
than the paper's works too.

- **Workers.** `--workers` sets the number of tokenizing processes (default: all CPUs
  but one). On 26 cores the build tokenizes about 2.5 million tokens a second.
- **Memory.** The bigram index is de-duplicated in 16 parts, so it needs about
  8 bytes × (bigram types) ÷ 16 of RAM at a time. `lmplz` sorts n-grams in the memory
  that `--lm-memory` gives it (default `50%` of RAM), and spills the rest to its
  temporary folder (`--tmp-dir`) on disk.
- **Disk.** The token file is about a quarter of the corpus's plain-text size. The
  KenLM model needs about 8 bytes per trigram type, and `lmplz` writes a temporary ARPA
  file about three times the model's size. Pass `--delete-tokens` to remove the token
  file once the model is built.
- **Larger models.** `--order` changes the KenLM order. The paper's surprisal measure
  uses trigrams; a higher order changes what `ngram_surprisal` measures.
- **Trial builds.** `--max-tokens 10000000` stops early, so you can check the setup and
  time a build before a long run.
- **Resuming.** Each step is recorded in `build.json` when it finishes, and running the
  same command again skips finished steps. `--lm-only` retrains the model from the saved
  token file. `--force` starts from scratch.

On a cluster, run each corpus as one job on one node:

```bash
#!/bin/bash
#SBATCH --job-name=reference
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
export AII_KENLM_BIN=$HOME/kenlm/build/bin
export AII_REFERENCE_DIR=$HOME/references
ai-intelligibility build-reference --corpus "$1" --workers 31 --lm-memory 80G \
  --tmp-dir "${TMPDIR:-/tmp}"
```

Submit it with `sbatch build_reference.sh wikipedia`, and likewise for the other two
corpora.

## Where references go

References go to `<reference dir>/<name>/`. The reference dir is, in order of
precedence:

1. `--reference-dir` (when building) or `resources.reference_dir` (when running);
2. the `AII_REFERENCE_DIR` environment variable;
3. the toolkit's cache folder: `~/.cache/ai-intelligibility/reference` on Linux,
   `~/Library/Caches/ai-intelligibility/reference` on macOS.

`ai-intelligibility doctor` lists the references it finds.

| File | What it is |
|---|---|
| `tokens.txt.zst` | the corpus, tokenized: one run of tokens per line, a new line at every sentence end and boundary |
| `attested_2gram.npy` | every bigram type in the corpus, as sorted 64-bit hashes |
| `kenlm.binary` | the KenLM trigram model (modified Kneser-Ney) |
| `verb_prep_counts.parquet` | counts of "pronoun + verb form + preposition" trigrams |
| `form_counts.parquet` | counts of "pronoun + verb form + any word" trigrams |
| `verb_prep_counts.json` | the total number of pronoun-initial trigrams, and the pronouns |
| `build.json` | the source, settings, counts and timings of the build |

`attested_2gram.npy` is a NumPy `uint64` array, sorted, without duplicates. Each entry
is the 64-bit BLAKE2b hash (`digest_size=8`, read little-endian) of a bigram's UTF-8
string: the tokenizer's lowercased forms joined by one space, with digit runs written
`<NUM>`. Two different bigrams share a hash with probability about 1e-11 per lookup,
so the test can wrongly call an unattested bigram attested but never the reverse.

## Licences

The corpora keep their licences: Wikipedia and Stack Exchange are CC BY-SA 4.0, and
OpenSubtitles is distributed under the terms at opus.nlpl.eu. The references you build
are derived from them.
