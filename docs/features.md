# The features

Every feature is counted **per sentence**, as a numerator and a denominator, and pooled
over whatever is grouped (a model, a register, a condition): the sum of numerators over
the sum of denominators. A document's rate is never averaged with another's, so long
and short documents weigh by their size. Section numbers refer to the paper.

## Text processing (all features)

- Text is read as Markdown. Code blocks are skipped; inline code (`like_this`) becomes
  the placeholder word `X`, so "set `retries` to 3" is parsed as "set X to 3".
- Segments are paragraphs, list items, block quotes, headings and table cells, split
  into sentences. Parse-based **denominators** (words, dependency arcs) count prose
  segments only (paragraphs, list items, block quotes).
- The **detectors** read every segment in `chat` and `code` text, and prose only in
  `essay` and `general` text (as the paper did for essays).
- `data.mask_spans_col` lets you mask spans (e.g. anonymized names): their words keep
  their place in the parse but leave the n-grams and part-of-speech profile.

## dependency_length

The mean distance, in words, between each word and its syntactic head (arcs to and from
punctuation, and the root, excluded). Longer sentences have longer dependencies, so the
value is **directly standardized**: the mean is taken within five sentence-length bands
(1–5, 6–10, 11–15, 16–20, 21–30 words) and averaged with Wikipedia's share of arcs in
each band as weights. Sentences over 30 words do not enter. Units: words per dependency.
A set of sentences with no arcs in some band has no standardized value (NaN): short
documents usually do, so read this feature pooled over groups, not per document.

## object_relatives

Relative clauses whose gap is the object of the clause, with a relativizer ("the bug
*that* we fixed": `object_relatives_full`) and without one ("the bug we fixed":
`object_relatives_reduced`), per 1,000 parsed words. Subject relatives, infinitival
relatives and adjunct relatives are classified and left out.

## noun_stacks

Maximal runs of compound common nouns with three or more members ("cache invalidation
logic"), none a proper noun, per 1,000 parsed words.

## unattested_bigrams

Bigrams of the text that never occur in the register's human reference corpus, per
1,000 bigrams. The reference is OpenSubtitles for `chat`, Stack Exchange for `code`,
Wikipedia for `essay` and `general`. Bigrams spanning a masked word are left out.
Needs that reference built (`ai-intelligibility build-reference --corpus <name>`), or
one of your own named in `resources.references`
([building_references.md](building_references.md)).

## ngram_surprisal

Trigram perplexity, `2 ** (mean surprisal in bits)` over the text's trigrams:

- `lm: kenlm`: the paper's measure: a KenLM trigram model of the register's reference
  (built by `build-reference`).
- `lm: gpt2` (default): GPT-2 scores each trigram in isolation. Same quantity, different
  model: values are **not comparable with the paper's**, only between your conditions.
- `lm: table`: a parquet of `gram, surprisal_bits` you supply.

## denominal_verbs (judged)

Nouns pressed into service as verbs ("we *bucket* the logs", "*hydrate* the cache").
Candidates are verbs whose lemma is mainly a noun in the register's human reference
corpus (part-of-speech profiles are included with the package); a judge decides each candidate.
Instances per 1,000 sentences.

## animate_verb_inanimate_subject (judged)

Verbs that normally take an animate subject, used with an inanimate subject ("the function *wants*
a string", "the test *complains*"). Candidates come from VerbNet and WordNet (subject
animacy, the verb's literal sense) with filters for fixed verb + preposition pairings;
a judge decides each candidate, twice (two independent passes, averaged). Instances per
1,000 sentences.

For both judged features an item is an instance when the judge's mean P(yes) is above
0.5. Without a judge (`judge.provider: none`) the run reports **candidate** rates,
which are upper bounds, not the paper's measure.

## Caveats

- Use the pinned parser (`en_core_web_trf` 3.8.0). Another parser gives different
  counts; the manifest records which was used.
- Short documents give noisy rates; pool over groups (the summaries do).
- The registers matter: choose the one closest to your text. Mixing registers in one
  comparison compares references too.
