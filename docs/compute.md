# Compute

| Stage | CPU | GPU | Notes |
|---|---|---|---|
| sentence split, n-grams | fast | – | |
| parse (`en_core_web_trf`) | workable for tens of thousands of sentences | much faster | `compute.device`, `batch_size`; the sample (15,000 sentences over five versions) parses in a few minutes on a laptop GPU |
| round trip (NLLB-200 3.3B) | slow | needed for a corpus | about 8 GB of GPU memory in bfloat16 |
| round trip (TranslateGemma 4B) | slow | needed for a corpus | float32, about 16 GB |
| GPT-2 surprisal | ok | fast | one pass over unique trigrams |
| judge | network | – | `judge.concurrency` |

`ai-intelligibility estimate` gives a rough projection for your corpus and device.

## Resuming and caching

Every stage writes its output under `<output_dir>/stages/` with a signature of its inputs
and settings. A rerun skips finished stages; translation and judging also resume within
a stage. Change a feature list and only the affected stages run again.

## Sharding

```bash
ai-intelligibility run -c cfg.yaml --shard 0/8      # ... through 7/8, on 8 machines
ai-intelligibility merge -c cfg.yaml                # combines output_dir/shards/*
```

Documents are assigned to shards by a hash of their id, so a shard's membership never
changes. Each shard caches separately under `output_dir/shards/shard-i-of-N/`.

A SLURM array job: `examples/slurm_array.sh` (fill in the account, partition and
paths; nothing there is specific to one cluster).

## Models and caches

Hugging Face models download on first use to the Hugging Face cache (`HF_HOME`). The
toolkit's own cache (lexicons, custom references, surprisal lookups) is
`resources.cache_dir`, `AII_CACHE_DIR`, or the platform's user cache folder.
