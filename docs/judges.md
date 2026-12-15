# Judges and cost

`denominal_verbs` and `animate_verb_inanimate_subject` are found in two steps: the
detectors propose candidates (cheap, local), and a judge decides each one. The judge
sees the sentence, the target word in brackets, the feature's definitions with examples,
and a yes/no question; it returns P(yes). An item counts when the mean P(yes) over its
passes is above 0.5.

## The paper's judge: Jev via TypeSafe

`provider: typesafe` sends each candidate to Jev 1.13.0, with the question files the
paper used (`src/ai_intelligibility/data/questions/`, byte-identical; their SHA-256 is
stored with every answer). You need your own TypeSafe API key:

```bash
export TYPESAFE_API_KEY=...        # in your shell or a secrets manager, never in a file in the repo
```

**Cost.** One request per candidate per pass, billed on input tokens (about 1,200 for a
denominal item, 1,500 for an animate-verb item, at $0.04 per million input tokens at the
time of writing): about $0.05 per 1,000 denominal candidates and $0.12 per 1,000
animate-verb candidates (two passes). On the included sample there are about 200 to 650
candidates of each kind per 1,000 sentences, so a corpus of 100,000 sentences costs on
the order of $5 to $10 per version. `ai-intelligibility estimate` gives the number for your
corpus.

**The cost gate.** Before sending anything, the run projects the cost. It goes ahead only
if `judge.max_usd` is set and at least the projection, or with `--yes`. Answers are
appended to `<output_dir>/judge/typesafe/answers.jsonl` as they arrive, so an
interrupted run resumes without paying twice. Failed requests are logged to
`errors.jsonl` and retried on the next run; an item without an answer makes its
document's judged count missing (never zero).

## No judge

`provider: none` reports candidate rates (`*_candidates` measures). They are upper
bounds and loose ones: on the sample's essays, Jev accepted about 1 in 10 denominal
candidates and 1 in 7 animate-verb candidates.

## Your own judge

See [custom_judge.md](custom_judge.md). Validate it first:

```bash
ai-intelligibility judge-validate -c my.yaml --limit 200
```

It runs your judge on held-out candidates from the paper's essays (balanced between
Jev's yes and no decisions) and writes `judge_validation.json`: accuracy, Cohen's kappa,
precision and recall against Jev, and the rank correlation of the probabilities. Rates
from a different judge are not the paper's rates; report them with this table.
