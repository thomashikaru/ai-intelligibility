# Configuration reference

A config is YAML (or a dict passed to `Config.from_dict`). Unknown keys are errors. Keys
that look like secrets (`api_key`, `token`, …) and values that look like API keys are
rejected: keys live in environment variables.

```yaml
output_dir: results/my_study        # outputs and the stage cache (stages/)

data:
  kind: table                       # table | text_dir | chat_jsonl | hf_dataset | sample | python
  path: data/replies.csv            # file, glob ("data/*.jsonl") or folder
  text_col: text
  id_col: id                        # unique per document (default: row number)
  group_cols: [model, condition]    # carried into every output; summarize by these
  register: chat                    # chat | code | essay | general  (or register_col: <column>)
  cluster_col: conversation_id      # resampling unit (default: the conversation for
                                    # chat_jsonl, else the document)
  strata_col: prompt                # resample within (optional)
  headings_col: null                # a column listing heading lines (optional)
  mask_spans_col: null              # [[start, end], ...] character ranges to mask (optional)
  # text_dir:   glob: "**/*.md", group_from_path: [model]   (folder names -> columns)
  # chat_jsonl: messages_col: messages, conversation_id_col: id, role: assistant
  # hf_dataset: dataset: user/name, dataset_config: null, split: train

features: all                       # all | free | a list:
# - dependency_length
# - object_relatives
# - noun_stacks
# - unattested_bigrams: {reference: auto}     # auto (each register's reference) | one reference name or folder
# - ngram_surprisal: {lm: gpt2}               # gpt2 (lm_model: any HF causal LM) | kenlm | table (table: path)
# - denominal_verbs
# - animate_verb_inanimate_subject
# "free" = dependency_length, object_relatives, noun_stacks, ngram_surprisal

round_trip:
  enabled: true
  translations: [{translator: nllb, pivot: jpn_Jpan}]   # nllb | tgemma; any FLORES-200
                                    # code (docs/round_trip.md); the paper: jpn_Jpan, rus_Cyrl
  drop_loops: true
  identity_check: true
  use_saved: false
  saved: null                       # parquet: doc_id, sentence_id, version, back

judge:
  provider: typesafe                # typesafe | python | none
  model: jev-1.13.0
  api_key_env: TYPESAFE_API_KEY     # the NAME of the environment variable
  max_usd: null                     # run only if the projected cost is at most this
  concurrency: 4
  max_retries: 4
  callable: null                    # provider: python -> "file.py:function"
  name: null                        # label stored with your judge's answers
  passes: {denominal_verbs: 1, animate_verb_inanimate_subject: 2}

compute:
  device: auto                      # auto | cpu | cuda | mps
  parser: en_core_web_trf
  batch_size: 64
  n_process: 1
  translate_batch_tokens: null      # translator batch size in tokens (default per model)
  shard: null                       # "i/N" (or `run --shard i/N`)

resources:
  reference_dir: null               # built references (or AII_REFERENCE_DIR; default
                                    # <cache_dir>/reference). docs/building_references.md
  references: {}                    # register -> reference name, e.g. {chat: my_forum};
                                    # the default is the paper's: chat: opensubtitles,
                                    # code: stackexchange, essay and general: wikipedia
  data_dir: null                    # a folder of reference files in the paper's own
                                    # layout (reference/, lexicons/), if you have one
  cache_dir: null                   # models, lexicons, references (or AII_CACHE_DIR)
  lexicon_dir: null                 # WordNet/VerbNet (or AII_LEXICON_DIR)

plots: true                         # draw the paper's figures in figures/ after a run
```

## Input formats

- **table**: `.csv`, `.tsv`, `.jsonl`, `.json`, `.parquet`, or a glob of them.
- **text_dir**: every `.txt`/`.md` file under `path` is a document; its relative path is
  the id; `group_from_path` names the folder levels (`[model, condition]`).
- **chat_jsonl**: one conversation per line with a `messages` list in the Anthropic or
  OpenAI shape. A *turn* runs from one user message to the next; its **turn-final reply**
  is the last assistant text block, kept only if the turn does not end on a tool call
  (text before a tool call is narration, not a reply). Each reply is a document,
  `<conversation id>:t<turn>`.
- **hf_dataset**: `datasets.load_dataset(dataset, dataset_config, split=split)`, then as a table.
- **python**: `aii.run(cfg, documents=[...])` with strings, dicts (keyed like a table
  row) or `aii.Document`s.
- **sample**: the sample included with the package.
