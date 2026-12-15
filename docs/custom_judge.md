# Writing your own judge

A judge is a Python function:

```python
def judge(items: list[JudgeItem]) -> list[float]:
    """P(yes) for each item, in the same order. NaN = no answer."""
```

Each `JudgeItem` has:

| field | example |
|---|---|
| `feature` | `"denominal_verbs"` or `"animate_verb_inanimate_subject"` |
| `sentence` | `We bucket the logs by hour.` |
| `marked` | `We [bucket] the logs by hour.` |
| `target`, `lemma` | `bucket`, `bucket` |
| `subject` | the parser's subject (animate-verb items), e.g. `function` |
| `prompt_text()` | a complete prompt: the paper's definitions, examples, sentence and question |
| `item_id`, `doc_id`, `version`, `sentence_id`, `token_index` | provenance |

Point the config at the function:

```yaml
judge:
  provider: python
  callable: my_judge.py:judge        # a file path, or an importable module:function
  name: my-judge-v1                  # stored with the answers; change it when the judge changes
  max_usd: 20
```

Optional module-level extras:

- `estimate(items) -> float`: projected dollars, so the cost gate can work (without it
  the cost is "unknown" and the run needs `--yes`);
- `JUDGE_NAME = "..."`: a default label.

The function is called once per feature and pass with all the items still unanswered.
Batch, parallelize and retry inside it as you like. Do not print requests or keys.

## A working example

`examples/llm_judge.py` uses Claude through the Anthropic SDK: structured output with a
`p_yes` field, a thread pool, NaN for failed items, and a cost estimate from a price table.
Install the SDK with `uv sync --extra judge` (or `pip install anthropic`). Then sign in:
`ant auth login` opens a browser to sign in to an Anthropic Console account and stores
the credentials where the SDK finds them (`ant` is Anthropic's command-line tool); or set
`ANTHROPIC_API_KEY` to a key from the Console. Then:

```yaml
judge: {provider: python, callable: examples/llm_judge.py:judge, max_usd: 20}
```

## For coding agents

To replace Jev with a model the user names:

1. Copy `examples/llm_judge.py` to a new file; change only the client call and the
   price table. Keep `item.prompt_text()` as the prompt unless asked otherwise, so the
   judge sees the paper's definitions.
2. Keep the key in an environment variable the SDK reads; never write it to a file, a
   log or the config.
3. Run `ai-intelligibility judge-validate -c <config> --limit 200` and show the user the
   agreement with Jev **before** judging their corpus.
4. Do not edit `judge/base.py`, `judge/items.py` or the question files.
