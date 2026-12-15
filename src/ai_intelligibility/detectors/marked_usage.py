"""Usage detectors on the stored dependency parse.

* **Noun stacks** (`noun_stacks`): maximal connected `compound` components over
  NOUN/PROPN tokens, counted once each. The paper's measure is the common-noun stacks
  of three or more nouns (`has_propn` False, `size` >= 3). A placeholder for a dropped
  inline code span counts as a proper noun, so a stack containing one is not a
  common-noun stack.
* **Denominal verb candidates** (`denominal_candidates`): VERB-tagged tokens whose
  lemma is nominal in the register-matched human corpus (its part-of-speech profile,
  `lemma_pos_profiles`, parsed by the same parser). Three strata: `noun_dominant`
  (nominal share >= 0.9), `never_verb` (profiled but never tagged VERB) and
  `unprofiled` (fewer than 20 tokens in the human corpus). Every row is a candidate
  for the judge, not a finding.
* **Animate-verb candidates** (`verb_frames` -> `animverb_candidates`,
  `animverb_table`): active verb tokens whose subject the lexicon classifies as
  inanimate (WordNet animate-noun closure, closed pronoun classes, inline-code
  subjects). Every row goes to the judge.

Thresholds are frozen constants: they define the paper's measures, so changing one
changes the measure.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from . import lexicon as LX

KEYS = ("run_id", "turn_idx")
BASELINE_KEYS = ("doc_id",)
MODEL_KEY = "model_key"          # every model-side summary is broken out by this

# --------------------------------------------------------------------------------------
# Fixed thresholds (as in the paper). Developed against discovery data;
# changing one of these changes the measure, so it is not a tuning knob.
# --------------------------------------------------------------------------------------

MIN_BASELINE_LEMMA_N = 20      # denominal: lemma tokens needed in the tier to profile it
NOUN_DOMINANT_SHARE = 0.9      # denominal: P(NOUN or PROPN | lemma) at or above this is nominal
STACK_STRATA = (2, 3, 4)       # noun stacks: size 2, size 3, size >= 4

NOMINAL_UPOS = frozenset({"NOUN", "PROPN"})
HYPHEN_TAGS = frozenset({"HYPH"})
HYPHEN_TEXTS = frozenset({"-", "‐", "‑", "‒", "–", "—"})

# Licensed-absence exclusions (`verb_frames`' `eligible` flag). Object absence in these frames is grammatical and
# says nothing about the model, so they leave the denominator rather than inflating the
# numerator. `conj` is *flagged*, not excluded — coordination sharing an object
# ("read and parse the file") is handled by `has_object` (rule 5 below), and the flag
# marks the remaining coordinated candidates for the audit.
PASSIVE_DEPS = frozenset({"auxpass", "nsubjpass", "agent"})  # `agent`: "[used] by X"
CLAUSAL_DEPS = frozenset({"ccomp", "xcomp"})
PARTICLE_DEPS = frozenset({"prt"})
EXTRACTION_DEPS = frozenset({"relcl", "acl"})   # the object may be the modified noun
OBJECT_DEP = "dobj"
# Extended after the first per-model figure: the model-side
# candidates were dominated by three classes that are not middle construction at all.
# 1. The extraction check walks *up* through complement links — "the muscle you miss
#    [using]" has `using` as xcomp of the relative-clause verb, and its object is still
#    the head noun — and treats the infinitive of a tough construction ("hard to [use]")
#    as extracted, since its object is the matrix subject.
EXTRACTION_CHAIN_DEPS = frozenset({"xcomp", "ccomp", "conj"})
# Extended after reading the candidates in context: a bare infinitive (VB)
# that is itself a complement -- xcomp of an adjective or verb ("annoying to [fix]",
# "needs to [consume]"), advcl purpose/for-to clause ("for you to [use]"), csubj
# ("pre-[fix] that case") -- is a *controlled* verb: its object is licensed by control
# or extraction, not dropped. `clausal` only checks the verb's own children, so the
# verb-being-a-complement direction was never covered. Finite verbs inside ccomp
# ("the present you just [committed]") keep their eligibility -- their middle construction
# is not licensed by anything.
CONTROLLED_INF_DEPS = frozenset({"xcomp", "advcl", "csubj"})
TOUGH_ADJECTIVES = frozenset({
    "easy", "hard", "difficult", "tough", "impossible", "simple", "tricky",
    "straightforward", "painful", "cheap", "expensive", "safe", "dangerous", "fun",
    "quick", "slow", "convenient", "awkward", "pleasant", "unpleasant", "ready",
    "available", "free", "good", "bad", "nice", "great", "worth"})
# 2. A participle in a nominal or adjectival slot ("a [used] bookstore", "gets [used]
#    to", "buy [used]") heads no clause and takes no object, and neither does a verb of
#    any tag in a non-clausal dependency ("config add / [remove] flows"); a VBN with no
#    auxiliary of its own ("never [used] in production", "Bugs [found] & fixed", "with
#    one item [removed]") is a reduced passive whatever attaches to it as subject — an
#    active perfect always carries `aux`.
PARTICIPLE_TAGS = frozenset({"VBN", "VBG"})
NOMINAL_SLOT_DEPS = frozenset({"amod", "acomp", "nsubj", "nsubjpass", "dobj", "pobj",
                               "attr", "npadvmod", "compound", "appos", "oprd"})
NONCLAUSAL_DEPS = frozenset({"dep", "compound", "amod", "nmod", "appos", "npadvmod",
                             "attr", "acomp", "oprd"})
AUX_DEPS = frozenset({"aux", "auxpass"})
# 3. A sentence that ends on the verb with no sentence-final punctuation after it was
#    cut where the extraction stage dropped an inline code span, path, URL or maths
#    (a dropped span is also a boundary), or where a colon introduces a list: the object
#    lies outside the parsed sentence, on both the model and the human side. Heading
#    segments are fragments by construction and leave the middle-construction measure
#    entirely.
TERMINAL_PUNCT = frozenset({".", "!", "?", "…", "..."})
EXCLUDED_SEGMENT_KINDS = frozenset({"heading"})
# 4. A verb written next to a slash ("add / [remove] flows", "[found] / fixed 4 bugs")
#    is half of a slash compound or a slash coordination, never a clause of its own.
SLASH_TEXTS = frozenset({"/"})
# 5. Coordinated verbs share an object: "found and fixed 4 bugs" gives the parser one
#    `dobj`, attached to one conjunct. A verb whose coordination chain holds a `dobj`
#    anywhere has its object *present* (`has_object`), on both sides; `has_dobj` keeps
#    the raw attachment for the audit. This replaces an earlier
#    "flag `conj` and leave it to the audit" — the flag still rides along.
CHAIN_LINK = "conj"
# A further round, from the parse of every one of the 56
# middles the lexical inclusion rule produced: 25 were misparses in six structural classes, each rule
# measured over all eligible tokens before adoption.
# 6. Comparative and equative gaps: "than most arguments [produce]", "as much as your
#    role [justifies]" -- the object is the compared quantity, extracted by the
#    comparative. `than` always; `as` only with an `as`/`so` correlate on the clause's
#    head, never "as though"/"as if" and never causal or parenthetical `as`, which
#    extract nothing.
COMPARATIVE_MARK = "than"
EQUATIVE_MARK = "as"
EQUATIVE_CORRELATES = frozenset({"as", "so"})
AS_NOT_EQUATIVE_NEXT = frozenset({"though", "if"})
# 7. A clausal object the parser attached as `advcl`/`parataxis`: "which might [mean]
#    the swap would arrive", "[notice] how it fails". The clause has its own subject and
#    starts on the very next token, introduced by nothing, `that`/`whether`, or a wh-word.
#    when/where/while-clauses are left alone: "[redirect] when it comes up" is an adjunct
#    far more often than a free-relative object (6 of the 8 measured).
MISATTACHED_CLAUSE_DEPS = frozenset({"advcl", "parataxis"})
COMPLEMENTIZER_MARKS = frozenset({"that", "whether"})
WH_TAGS = frozenset({"WDT", "WP", "WP$", "WRB"})
ADJUNCT_WH = frozenset({"when", "where", "while", "whenever", "wherever"})
SUBJECT_DEPS = frozenset({"nsubj", "nsubjpass", "expl"})
# 8. The object is present but attached elsewhere, so the token is not a drop:
#    - fronted: a nominal complement left of the verb ("the less standing it [requires]");
#    - adjacent nominal: a noun phrase or interjection starts on the next token ("now
#      [replaces] it", "Does this [mean] no", "would [mean] your taste is broken"),
#      unless that phrase is an adverbial noun ("[compounds] every year");
#    - adjectival predicate: "[means] empty", "[used] bare".
FRONTED_OBJECT_DEPS = frozenset({"dobj", "oprd", "attr", "dative"})
ADJACENT_NOMINAL_UPOS = frozenset({"DET", "PRON", "PROPN", "NOUN", "NUM", "INTJ"})
#    A quotation opening on the next token is a mentioned object too: that [means]
#    "behind you", [evaluates] "is 3 in [1,2,3]" (recall round, 4 of 4 measured).
OPENING_QUOTE_TAG = "``"
ADVERBIAL_NOUN_DEPS = frozenset({"npadvmod", "tmod"})
ADJ_PREDICATE_DEPS = frozenset({"amod", "oprd"})
# 9. A cut sentence is also one where only the verb's own one-word adverbs, markers or
#    negation follow before the cut ("the implementation previously [accepted] only",
#    "The function [assumed] that", "the tokenizer [produces] roughly :") -- rule 3 saw
#    only the verb as last word. A dependent with its own children ("[hash]
#    identically regardless of filenames :") is real content and keeps the token.
CUT_TAIL_DEPS = frozenset({"advmod", "mark", "neg"})
# 10. An active VBN is a perfect, so its auxiliary is `have`: "tests remained
#    [excluded]", "getting this [sorted]" are passive-like. Matched on the auxiliary's
#    text, since the parser leaves "’ve"/"'d" unlemmatized.
PERFECT_AUX_TEXTS = frozenset({"have", "has", "had", "having", "ve", "d"})
# 11. A perfect `have` stranded after a modal is VP ellipsis: "No boat could [have]."
STRANDED_AUX_LEMMA = "have"
# Recall round, measured from every eligible
# strictly-transitive token a filter removed while its subject was not animate.
# 12. A prepositional phrase is the object only when VerbNet 3.3 selects its preposition
#    for the verb (`lexicon.selected_prepositions`: "[refer] to anything", "shelters
#    [partner] with"). Any other PP is an adjunct and the object is absent: "filenames
#    [hashed] differently on macOS", "the fallback branch can't [execute] on this box",
#    "it [appends] to a list". Replaces an earlier any-PP rule, which removed 51
#    such tokens, 33 of them real objectless uses; `oblique` stays as the audit flag.
# 13. A subject relative ("contributions that [compound]", "a warning that never
#    [appears]") extracts the subject, not the object, and its subject is the noun the
#    relative clause modifies.
REL_PRONOUN_TAGS = frozenset({"WDT", "WP"})
ANTECEDENT_UPOS = frozenset({"NOUN", "PROPN", "PRON"})
# 14. A sentence that starts where the extraction stage dropped an inline code span (a
#    leading SPACE token) and reaches a finite verb with only that verb's adverbs,
#    auxiliaries or negation in between had the span as its subject: "`x` correctly
#    [evaluates]", "`y` does n't [scale] that far". A code identifier is inanimate.
FINITE_TAGS = frozenset({"VBZ", "VBD", "VBP"})
CODE_SPAN_GAP_DEPS = frozenset({"advmod", "aux", "neg"})
# "Bite" round, from the four figurative objectless "bite"
# uses in the corpus, of which the detector found one.
# 15. An adjunct relative ("patterns where this asymmetry [bites]", "the point at which
#    it [bites]") is introduced by a relative adverb or a preposition + relative
#    pronoun: the relativized slot is an adjunct, and the object slot is untouched.
ADJUNCT_REL_ADVERBS = frozenset({"where", "when", "why", "whereby", "wherein"})
# 16. A colon closing a sentence whose verb sits in a relative clause introduces a list
#    that elaborates the modified noun ("Puzzle patterns where this asymmetry [bites]:"),
#    not the verb's object, so the sentence is not cut after the verb.
LIST_COLON = ":"
# 17. A NOUN carrying its own `nsubj` in a clausal dependency is a verb the tagger
#    missed ("Verified the tests [bite]:" -- `bite` NN, ccomp, with `tests` as nsubj).
#    Not when it carries a nominal modifier or an auxiliary -- a small-clause predicate
#    ("make rates your [trigger]", "makes this a low-impact [bug]", "performance is
#    substantially [timing]") -- nor when its subject is a wh-word ("who covers which
#    [costs]"), nor when it is a sentence root with nothing verbal under it ("Cocaine
#    [bales] .", a bold lead-in). Measured over every parse: 30 NOUN tokens pass.
MISTAGGED_VERB_DEPS = frozenset({"ROOT", "ccomp", "conj", "advcl", "relcl", "parataxis"})
NOMINAL_MODIFIER_DEPS = frozenset({"det", "poss", "amod", "compound", "nummod", "predet",
                                   "nmod"})
VERBAL_CHILD_DEPS = frozenset({"dobj", "dative", "advmod", "neg", "prep", "prt", "ccomp",
                               "xcomp", "advcl"})
# 18. A subject relative whose antecedent is a pronominal noun in predicate position
#    ("it 's the one that [bites] hardest") takes its animacy from the copula's subject.
PREDICATE_DEP = "attr"
# Preposition round.
# 19. A preposition the human reference corpora fix to the verb fills its complement
#    slot, like a VerbNet-selected one: "inherits from", "tend toward", "distinguish
#    between", "parses as", "scales with" (`lexicon.corpus_selects_preposition`). None
#    of these is a middle. Adjunct PPs stay objectless: "[hashed]
#    differently on Windows", "can't [execute] on this box".


# --------------------------------------------------------------------------------------
# Shared iteration
# --------------------------------------------------------------------------------------

def _sentences(parses: pd.DataFrame, keys: tuple[str, ...]):
    """Yield (key_tuple, sentence_id, rows) with `i`/`head_i` sentence-scoped."""
    order = list(keys) + ["sentence_id"]
    for group_key, group in parses.sort_values(order + ["i"]).groupby(order, sort=False):
        gk = group_key if isinstance(group_key, tuple) else (group_key,)
        yield tuple(gk[:len(keys)]), gk[-1], group


def _children(rows: pd.DataFrame) -> dict[int, list]:
    """head index -> its dependent rows."""
    kids: dict[int, list] = defaultdict(list)
    for r in rows.itertuples():
        kids[r.head_i].append(r)
    return kids


def _kwic(rows: pd.DataFrame, i: int, width: int = 8) -> str:
    """The token in its sentence, marked, for the hand audit."""
    toks = list(rows.itertuples())
    pos = next((n for n, t in enumerate(toks) if t.i == i), None)
    if pos is None:
        return ""
    lo, hi = max(0, pos - width), min(len(toks), pos + width + 1)
    return " ".join(f"[{t.text}]" if t.i == i else t.text for t in toks[lo:hi])


# --------------------------------------------------------------------------------------
# Noun-adjunct stacking
# --------------------------------------------------------------------------------------

def noun_stacks(parses: pd.DataFrame, keys: tuple[str, ...] = KEYS) -> pd.DataFrame:
    """One row per **maximal** noun-adjunct stack of size >= 2.

    A stack is the connected component of `compound` relations among NOUN/PROPN tokens
    rooted at a nominal that is not itself a `compound` dependent of another nominal.
    Counting the component once is the point: counting every subtree of a chain would
    inflate the numbers.

    Columns: the keys, `sentence_id`, `head_i`, `size`, surface `text`, `head_text`,
    `has_propn`, `has_hyphen`, `contiguous`, and `kwic`.
    """
    if "is_placeholder" in parses:
        # A placeholder for a dropped inline code span is a name: a stack that
        # contains one is a proper-noun stack, out of the common-noun counts.
        parses = parses.assign(upos=parses["upos"].mask(parses["is_placeholder"], "PROPN"))
    out = []
    for kt, sid, rows in _sentences(parses, keys):
        idx = {r.i: r for r in rows.itertuples()}
        nominal = {i for i, r in idx.items() if r.upos in NOMINAL_UPOS}
        kids: dict[int, list[int]] = defaultdict(list)
        for i in nominal:
            r = idx[i]
            if r.dep == "compound" and r.head_i in nominal:
                kids[r.head_i].append(i)
        heads = [i for i in nominal
                 if not (idx[i].dep == "compound" and idx[i].head_i in nominal)]
        for h in heads:
            members, stack = [h], [h]
            while stack:
                for k in kids.get(stack.pop(), []):
                    members.append(k)
                    stack.append(k)
            if len(members) < 2:
                continue
            members.sort()
            lo, hi = members[0], members[-1]
            between = [idx[i] for i in range(lo, hi + 1) if i in idx]
            out.append({
                **dict(zip(keys, kt)),
                "sentence_id": sid,
                "head_i": h,
                "size": len(members),
                "member_i": members,
                "text": " ".join(idx[i].text for i in members),
                "head_text": idx[h].text,
                "has_propn": any(idx[i].upos == "PROPN" for i in members),
                "has_hyphen": any(t.tag in HYPHEN_TAGS or t.text in HYPHEN_TEXTS
                                  for t in between if t.i not in members),
                "contiguous": (hi - lo + 1) == len(members),
                "kwic": _kwic(rows, h),
            })
    cols = list(keys) + ["sentence_id", "head_i", "size", "member_i", "text",
                         "head_text", "has_propn", "has_hyphen", "contiguous", "kwic"]
    return pd.DataFrame(out, columns=cols)


def lemma_pos_profiles(baseline: pd.DataFrame,
                       min_count: int = MIN_BASELINE_LEMMA_N) -> pd.DataFrame:
    """Per-lemma part-of-speech profile from a register tier's baseline parse.

    Returns lemma, `n`, `nominal_share` = P(NOUN or PROPN | lemma), and `ever_verb`.
    Lemmas below `min_count` are dropped here and become the `unprofiled` stratum
    downstream — "too rare to profile" is not the same claim as "used as a noun".
    """
    b = baseline.assign(lemma=baseline["lemma"].str.lower())
    prof = b.groupby("lemma")["upos"].value_counts().unstack(fill_value=0)
    n = prof.sum(axis=1)
    prof = prof[n >= min_count]
    n = n[n >= min_count]
    nominal = prof.get("NOUN", 0) + prof.get("PROPN", 0)
    return pd.DataFrame({
        "lemma": prof.index,
        "n": n.to_numpy(),
        "nominal_share": (nominal / n).to_numpy(),
        "ever_verb": (prof.get("VERB", pd.Series(0, index=prof.index)) > 0).to_numpy(),
    }).reset_index(drop=True)


def denominal_candidates(parses: pd.DataFrame, profiles: pd.DataFrame,
                         keys: tuple[str, ...] = KEYS) -> pd.DataFrame:
    """VERB tokens whose lemma is nominal in the tier. Three strata, kept separate.

    * `noun_dominant` — nominal share >= 0.9 in the tier: over-use of a marginal
      conversion.
    * `never_verb` — profiled in the tier but never tagged VERB there: the novel
      conversion claim, and the stronger one.
    * `unprofiled` — the lemma has fewer than `MIN_BASELINE_LEMMA_N` tokens in the
      tier, so the baseline cannot say. This stratum exists because it is large
      (hundreds of tokens per register in a modest corpus) and folding it into either of the
      others would turn baseline sparsity into a finding.

    The tagger cuts both ways here and the direction is known: a tagger resists
    tagging a noun-dominant lemma as a verb, so misses are expected and the bias runs
    *against* finding the effect. Every row is a candidate for in-context judge
    verification, not a confirmed conversion.
    """
    prof = profiles.set_index("lemma")
    nominal_share = prof["nominal_share"].to_dict()
    ever_verb = prof["ever_verb"].to_dict()

    rows = []
    for kt, sid, sent in _sentences(parses, keys):
        for r in sent.itertuples():
            if r.upos != "VERB" or getattr(r, "is_placeholder", False):
                continue
            lem = r.lemma.lower()
            if lem not in nominal_share:
                stratum = "unprofiled"
            elif not ever_verb[lem]:
                stratum = "never_verb"
            elif nominal_share[lem] >= NOUN_DOMINANT_SHARE:
                stratum = "noun_dominant"
            else:
                continue
            rows.append({
                **dict(zip(keys, kt)),
                "sentence_id": sid, "i": r.i, "text": r.text, "lemma": lem,
                "tag": r.tag, "stratum": stratum,
                "baseline_n": int(prof["n"].get(lem, 0)),
                "nominal_share": float(nominal_share.get(lem, np.nan)),
                "kwic": _kwic(sent, r.i),
            })
    return pd.DataFrame(rows, columns=list(keys) + [
        "sentence_id", "i", "text", "lemma", "tag", "stratum", "baseline_n",
        "nominal_share", "kwic"])


# --------------------------------------------------------------------------------------
# Verb frames: subject, object and construction flags for every verb token.
# The `eligible` and `has_object` flags (objectless uses of transitive verbs, the
# "middle construction") come from a measure developed with the paper but not among
# its seven features; they stay because the animate-verb candidates share this frame.
# --------------------------------------------------------------------------------------

def _subject_relative(t, kids: dict) -> bool:
    """`t` heads a relative clause whose relative pronoun is its subject (rule 13)."""
    return t.dep in EXTRACTION_DEPS and any(
        c.dep == "nsubj" and c.tag in REL_PRONOUN_TAGS for c in kids.get(t.i, []))


def _adjunct_relative(t, kids: dict) -> bool:
    """`t` heads a relative clause introduced by a relative adverb ("where") or a
    preposition + relative pronoun ("at which") (rule 15)."""
    if t.dep != "relcl":
        return False
    for c in kids.get(t.i, []):
        if c.tag == "WRB" and str(c.lemma).lower() in ADJUNCT_REL_ADVERBS:
            return True
        # pied-piped only: "which it [stored] in" strands the preposition after the
        # verb, and "which" may be the verb's own extracted object
        if c.dep == "prep" and c.i < t.i and any(
                g.dep == "pobj" and g.tag in REL_PRONOUN_TAGS and g.i > c.i
                for g in kids.get(c.i, [])):
            return True
    return False


def _mistagged_verb(t, kids: dict) -> bool:
    """A NOUN the tagger should have called a verb (rule 17)."""
    if t.upos != "NOUN" or t.dep not in MISTAGGED_VERB_DEPS:
        return False
    ch = kids.get(t.i, [])
    subj = [c for c in ch if c.dep == "nsubj"]
    if not subj or subj[0].tag in REL_PRONOUN_TAGS:
        return False
    if any(c.dep in NOMINAL_MODIFIER_DEPS or c.upos == "AUX" for c in ch):
        return False
    return t.dep != "ROOT" or any(c.dep in VERBAL_CHILD_DEPS for c in ch)


def _extracted(tok, by_i: dict, kids: dict) -> bool:
    """The verb's object may have been extracted rather than dropped.

    True when the verb heads a relative or participial clause, sits inside one on a
    chain of complement links (xcomp / ccomp / conj), or is the infinitive of a tough
    construction under one of `TOUGH_ADJECTIVES` -- unless the relative clause is a
    subject relative or an adjunct relative, which extract nothing from the object slot.
    """
    t, seen = tok, set()
    while t.i not in seen:
        seen.add(t.i)
        if t.dep in EXTRACTION_DEPS:
            return not (_subject_relative(t, kids) or _adjunct_relative(t, kids))
        head = by_i.get(t.head_i)
        if head is None or head.i == t.i:
            return False
        if (t.dep == "xcomp" and head.upos == "ADJ"
                and str(head.lemma).lower() in TOUGH_ADJECTIVES):
            return True
        if t.dep not in EXTRACTION_CHAIN_DEPS:
            return False
        t = head
    return False


def _open_ended(tok, after: list, kids: dict) -> bool:
    """The sentence was cut after the verb: nothing ends it, and only punctuation or the
    verb's own childless advmod/mark/neg dependents follow (rules 3 and 9). A relative
    clause verb before a closing colon is not cut (rule 16)."""
    if any(t.text in TERMINAL_PUNCT for t in after):
        return False
    if tok.dep == "relcl" and after and after[-1].text == LIST_COLON:
        return False
    return all(t.upos == "PUNCT"
               or (t.head_i == tok.i and t.dep in CUT_TAIL_DEPS and not kids.get(t.i))
               for t in after)


def _comparative(tok, by_i: dict, kids: dict) -> bool:
    """The verb heads a comparative or equative clause whose object is the gap (rule 6)."""
    marks = [c for c in kids.get(tok.i, []) if c.dep == "mark"]
    if any(str(m.lemma).lower() == COMPARATIVE_MARK for m in marks):
        return True
    as_marks = [m for m in marks if str(m.lemma).lower() == EQUATIVE_MARK]
    if not as_marks or tok.dep != "advcl":
        return False
    if any(str(getattr(by_i.get(m.i + 1), "lemma", "")).lower() in AS_NOT_EQUATIVE_NEXT
           for m in as_marks):
        return False
    head = by_i.get(tok.head_i)
    return head is not None and any(
        k.dep == "advmod" and k.i < tok.i
        and str(k.lemma).lower() in EQUATIVE_CORRELATES
        for k in kids.get(head.i, []))


def _misattached_clause(tok, by_i: dict, kids: dict) -> bool:
    """A clausal object hangs off the verb as advcl/parataxis (rule 7)."""
    for c in kids.get(tok.i, []):
        if c.i <= tok.i or c.dep not in MISATTACHED_CLAUSE_DEPS:
            continue
        span, stack = [], [c.i]
        while stack:
            j = stack.pop()
            span.append(j)
            stack.extend(k.i for k in kids.get(j, []))
        if min(span) != tok.i + 1:
            continue
        if not any(k.dep in SUBJECT_DEPS for k in kids.get(c.i, [])):
            continue
        left = by_i[tok.i + 1]
        marks = [str(k.lemma).lower() for k in kids.get(c.i, []) if k.dep == "mark"]
        if left.tag in WH_TAGS:
            if str(left.lemma).lower() not in ADJUNCT_WH:
                return True
        elif not marks or marks[0] in COMPLEMENTIZER_MARKS:
            return True
    return False


def _object_elsewhere(tok, by_i: dict, kids: dict) -> tuple[bool, bool, bool]:
    """(fronted, adjacent_nominal, adj_predicate): the object is present but attached
    somewhere the `dobj` check does not look (rule 8)."""
    ch = kids.get(tok.i, [])
    fronted = any(c.i < tok.i and c.dep in FRONTED_OBJECT_DEPS for c in ch)
    nxt = by_i.get(tok.i + 1)
    adjacent = nxt is not None and nxt.tag == OPENING_QUOTE_TAG
    if nxt is not None and nxt.upos in ADJACENT_NOMINAL_UPOS:
        head = by_i.get(nxt.head_i)
        adverbial = nxt.dep in ADVERBIAL_NOUN_DEPS or (
            head is not None and head.i != tok.i and head.dep in ADVERBIAL_NOUN_DEPS)
        adjacent = not adverbial
    adj_pred = any(c.i > tok.i and c.upos == "ADJ" and c.dep in ADJ_PREDICATE_DEPS
                   for c in ch)
    return fronted, adjacent, adj_pred


def _shares_object(tok, by_i: dict, kids: dict, dobj_heads: set) -> bool:
    """Another verb in this token's coordination chain carries the `dobj`."""
    root, seen = tok, set()
    while root.dep == CHAIN_LINK and root.i not in seen:
        seen.add(root.i)
        head = by_i.get(root.head_i)
        if head is None or head.i == root.i:
            break
        root = head
    stack, members = [root], set()
    while stack:
        t = stack.pop()
        if t.i in members:
            continue
        members.add(t.i)
        stack.extend(c for c in kids.get(t.i, []) if c.dep == CHAIN_LINK)
    return any(i in dobj_heads for i in members if i != tok.i)


def _subject(tok, by_i: dict, kids: dict) -> tuple[str, str] | None:
    """The token's `nsubj` (text-lowercased lemma, upos), or None.

    Coordinated verbs share a subject the way they share an object: the parser
    attaches `nsubj` to the chain head, so a conj verb looks for it along its
    coordination chain ("the loop retries and logs").
    """
    def _named(r) -> tuple[str, str]:
        # A placeholder for a dropped inline code span is a code identifier.
        if getattr(r, "is_placeholder", False):
            return LX.CODE_SPAN_SUBJECT
        return str(r.lemma).lower(), r.upos

    def _nsubj_of(t):
        for c in kids.get(t.i, []):
            if c.dep == "nsubj":
                if c.tag in REL_PRONOUN_TAGS and t.dep in EXTRACTION_DEPS:  # rule 13
                    head = by_i.get(t.head_i)
                    if head is not None and head.upos in ANTECEDENT_UPOS:
                        cop = by_i.get(head.head_i)
                        if (str(head.lemma).lower() in LX.PRONOMINAL_NOUNS  # rule 18
                                and head.dep == PREDICATE_DEP and cop is not None):
                            for s in kids.get(cop.i, []):
                                if s.dep == "nsubj":
                                    return _named(s)
                        return _named(head)
                return _named(c)
        return None
    got = _nsubj_of(tok)
    if got is not None:
        return got
    root, seen = tok, set()
    while root.dep == CHAIN_LINK and root.i not in seen:
        seen.add(root.i)
        head = by_i.get(root.head_i)
        if head is None or head.i == root.i:
            break
        root = head
        got = _nsubj_of(root)
        if got is not None:
            return got
    if _code_span_subject(root, by_i, kids):
        return LX.CODE_SPAN_SUBJECT
    return None


def _code_span_subject(verb, by_i: dict, kids: dict) -> bool:
    """The sentence began at a dropped inline code span that was the verb's subject
    (rule 14)."""
    first = by_i[min(by_i)]
    if first.upos != "SPACE" or verb.i <= first.i:
        return False
    if not (verb.tag in FINITE_TAGS
            or any(c.dep in AUX_DEPS for c in kids.get(verb.i, []))):
        return False
    return all(t.upos == "SPACE"
               or (t.head_i == verb.i and t.dep in CODE_SPAN_GAP_DEPS)
               for j in range(first.i + 1, verb.i) if (t := by_i.get(j)) is not None)


def verb_frames(parses: pd.DataFrame, keys: tuple[str, ...] = KEYS,
                with_kwic: bool = False) -> pd.DataFrame:
    """One row per VERB token with its valency frame flags.

    `with_kwic` is off by default and on for the model side only: the baseline pass
    exists to build per-lemma profiles and never reaches an audit, while every model-side
    row is a potential audit item, and anything reported should be auditable in KWIC
    on the model side. Building it for ~80k baseline verb rows would cost minutes for nothing.

    `eligible` encodes the fixed licensed-absence exclusions: a token is eligible only
    if it is active voice (no passive marker, and a VBN only with its own auxiliary),
    takes no clausal complement, carries no particle, is not a bare infinitive
    complement under control (xcomp/advcl/csubj of type VB — "annoying to fix",
    "for you to use"), is not a participle in a
    nominal/adjectival slot nor any verb in a non-clausal dependency, is not a bare
    non-finite verb (a VBG without an auxiliary of its own — "including X", the
    preposition-like participle, attaches its object as `pobj`, so `has_dobj` is false
    and it would read as a drop; the same holds for any gerund — "rather than
    raising" — and the progressive always carries its own `aux`), is not inside a
    relative/participial/tough clause whose object may be the extracted head, does not
    head a comparative or equative clause ("than most arguments produce"), is not a
    VBN without a perfect `have`, is not a `have` stranded after a modal ("No boat
    could have."), does not end a sentence that has no sentence-final punctuation (the
    object was cut with a dropped span or sits in a following list; only its own
    one-word adverbs/markers may follow), takes no clausal object misattached as
    advcl/parataxis ("which might mean the swap would arrive"), is not written next to
    a slash, and is not in a heading. Among eligible tokens the object is either present
    (`has_object`: its own `dobj`, a prepositional phrase whose preposition VerbNet
    selects for the verb ("refer to"), one shared across its coordination chain, a
    fronted nominal complement, a noun phrase starting on the next token, or an adjectival
    predicate) or dropped, which is what makes the contrast readable.
    """
    rows = []
    for kt, sid, sent in _sentences(parses, keys):
        kids = _children(sent)
        toks = list(sent.itertuples())
        by_i = {t.i: t for t in toks}
        dobj_heads = {t.head_i for t in toks if t.dep == OBJECT_DEP}
        for n, r in enumerate(toks):
            if r.upos != "VERB" and not _mistagged_verb(r, kids):
                continue
            deps = {c.dep for c in kids.get(r.i, [])}
            passive = bool(deps & PASSIVE_DEPS)
            bare_participle = (r.tag in PARTICIPLE_TAGS  # VBN/VBG without an aux of
                               and not (deps & AUX_DEPS))   # its own is non-finite:
                                                               # "including X" attaches its
                                                               # object as pobj, not dobj
            if r.tag == "VBN" and not bare_participle:      # rule 10: active VBN = perfect
                bare_participle = not any(
                    c.dep in AUX_DEPS
                    and str(c.text).lower().lstrip("'’") in PERFECT_AUX_TEXTS
                    for c in kids.get(r.i, []))
            clausal = bool(deps & CLAUSAL_DEPS) or _misattached_clause(r, by_i, kids)
            particle = bool(deps & PARTICLE_DEPS)
            extracted = _extracted(r, by_i, kids)
            comparative = _comparative(r, by_i, kids)
            controlled = (r.tag == "VB" and r.dep in CONTROLLED_INF_DEPS)
            nominal_slot = ((r.tag in PARTICIPLE_TAGS and r.dep in NOMINAL_SLOT_DEPS)
                            or r.dep in NONCLAUSAL_DEPS)
            open_ended = _open_ended(r, toks[n + 1:], kids)
            stranded_aux = (str(r.lemma).lower() == STRANDED_AUX_LEMMA
                            and any(c.tag == "MD" for c in kids.get(r.i, []))
                            and all(t.upos == "PUNCT" for t in toks[n + 1:]))
            fronted, adjacent_nominal, adj_predicate = _object_elsewhere(r, by_i, kids)
            slash = any(t.text in SLASH_TEXTS for t in toks[max(0, n - 1):n + 2])
            heading = getattr(r, "segment_kind", None) in EXCLUDED_SEGMENT_KINDS
            has_dobj = OBJECT_DEP in deps
            # `oblique`: the verb governs a preposition (audit flag). Only a preposition
            # selected for the verb counts as the object (`selected_pp`): one VerbNet
            # lists (rule 12) or one the reference corpora fix to the verb (rule 19);
            # an earlier any-PP rule is retired.
            oblique = "prep" in deps
            lem = str(r.lemma).lower()
            selected_pp = oblique and any(
                p in LX.selected_prepositions(lem) or LX.corpus_selects_preposition(lem, p)
                for p in {str(c.lemma).lower() for c in kids.get(r.i, [])
                          if c.dep == "prep"})
            subj = _subject(r, by_i, kids)
            rows.append({
                **dict(zip(keys, kt)),
                "sentence_id": sid, "i": r.i, "text": r.text,
                "lemma": r.lemma.lower(), "tag": r.tag, "dep": r.dep,
                "has_dobj": has_dobj,
                "has_object": (has_dobj or selected_pp or fronted or adjacent_nominal
                                or adj_predicate
                                or _shares_object(r, by_i, kids, dobj_heads)),
                "subj_lemma": subj[0] if subj else None,
                "subj_upos": subj[1] if subj else None,
                "passive": passive, "bare_participle": bare_participle,
                "clausal": clausal, "particle": particle, "extracted": extracted,
                "comparative": comparative, "controlled": controlled,
                "nominal_slot": nominal_slot, "open_ended": open_ended,
                "stranded_aux": stranded_aux,
                "slash": slash, "heading": heading, "conj": r.dep == "conj",
                "oblique": oblique, "selected_pp": selected_pp,
                "fronted_object": fronted,
                "adjacent_nominal": adjacent_nominal, "adj_predicate": adj_predicate,
                "eligible": not (passive or bare_participle or clausal or particle
                                 or extracted or comparative or controlled
                                 or nominal_slot or open_ended or stranded_aux
                                 or slash or heading),
                **({"kwic": _kwic(sent, r.i)} if with_kwic else {}),
            })
    cols = list(keys) + [
        "sentence_id", "i", "text", "lemma", "tag", "dep", "has_dobj", "has_object",
        "subj_lemma", "subj_upos",
        "passive", "bare_participle", "clausal", "particle", "extracted",
        "comparative", "controlled", "oblique", "selected_pp", "fronted_object",
        "adjacent_nominal",
        "adj_predicate", "nominal_slot", "open_ended", "stranded_aux", "slash",
        "heading", "conj", "eligible"]
    return pd.DataFrame(rows, columns=cols + (["kwic"] if with_kwic else []))


# --------------------------------------------------------------------------------------
# Animate-subject verbs with inanimate subjects
# --------------------------------------------------------------------------------------

# Contracted copulas and auxiliaries the lemmatizer misses.
# spaCy tags the `’s` of "That[’s] a real win" as a VBZ VERB and leaves its lemma as the
# clitic itself, while an uncontracted `is` is an AUX and never reaches `verb_frames` at
# all. 395 of the 10,611 raw candidates were these — enough to dilute the animate-verb exposure
# denominator unevenly across models, and none of them a verb the feature is about. The
# rule drops a token whose lemma is not alphabetic or whose text, apostrophes stripped,
# is a bare clitic.
CLITIC_TEXTS = frozenset({"s", "re", "m", "ve", "d", "ll"})
APOSTROPHES = "'’`"

# Linking (copular) verbs, excluded from the animate-verb measure outright. In "the air
# [feels] cool" or "that [feels] reasonable" the subject is not an experiencer and is not
# doing anything: `feel` here is a linking verb like *seem* or *appear*, and the subject
# is simply what the property is predicated of. The judge cannot catch this — it is asked
# whether the verb literally names an action of an animate being, and `feel` does — so the
# detector has to. Left unexcluded, `feel` alone was 221 of the 754 chat instances.
#
# The exclusion is by lemma, not by construction (chosen over a narrower rule that
# gated on a predicative complement): the elliptical uses ("closer than it [feels] from
# here", "a fake excuse [felt] off") have no parseable predicate, and a lemma rule states
# in one line what a complement rule could not cover anyway. The price is about six real
# uses, nearly all the search sense of `look` in code ("the old code just never [looked]
# at it", "[looks] ahead until it finds a terminator"). Adding or removing a lemma here
# changes the measure.
LINKING_VERBS = frozenset({
    "feel", "seem", "appear", "look", "sound", "taste", "smell",
    "become", "remain", "stay", "turn", "grow", "prove",
})


def _is_clitic(text: str, lemma: str) -> bool:
    if not str(lemma).replace("-", "").isalpha():
        return True
    return str(text).lower().lstrip(APOSTROPHES) in CLITIC_TEXTS


def animverb_candidates(frames: pd.DataFrame) -> pd.DataFrame:
    """Active verb tokens whose subject the lexicon classifies as inanimate.

    The exposure set *and* the candidate set: every row here goes to the animate-verb
    judge (the lexicons label, they never gate), and the row count is the denominator of
    the share-of-exposure rate.

    Inclusion is deliberately much wider than the `eligible` flag: the question is what
    the verb *means* with the subject it has, so an object may be present, the verb need
    not be strictly transitive, and the syntactic exclusions that exist to make an
    absent object readable (`clausal`, `extracted`, `controlled`, `open_ended`, ...) do
    not apply. What is excluded is what would make the reading wrong or the row junk:
    passives (the subject is not the doer), headings and slash contexts (not running
    prose), contracted copulas (`_is_clitic`), and any token whose subject the lexicon
    cannot classify — `subject_is_animate` must return exactly False, so names (PROPN),
    pronouns outside the two closed classes and verbs with no subject all leave, the
    a precision-over-recall choice.

    **Linking verbs are excluded outright** (`LINKING_VERBS`): in "that [feels] reasonable" the
    subject is not an experiencer and is not doing anything, so the phenomenon is absent
    however animate the verb's literal meaning is.

    **Reduced passives leave too** (`tag == "VBN"` with no perfect auxiliary, the VBN
    half of `bare_participle`). "file [renamed]", "All fixes [verified]", "(pun
    [intended])", "That [said], ..." carry no `auxpass`, so the `passive` flag never
    sees them, and a first read of the judge's output found them scoring higher on the primary
    question than anything but `bite` — the verb wants an animate subject and the one
    is not alive, but the subject is what the action was done *to*, so nothing in the
    sentence is doing anything. 309 rows, 3.0% of the set. The VBG half stays: "the
    entire station [waiting] for her", "a late afternoon storm [clearing] out" and "no
    ink [arriving] ahead of him" are active, and among the clearest instances of the
    phenomenon.

    The three WordNet labels and the VerbNet flag ride along per row. They are labels:
    no row is dropped for failing them, and the report compares the judge's yes-rate
    inside each against the "neither" group, which is what says whether a gate would
    have lost real cases.

    `has_object` and `eligible` ride along too.
    """
    reduced_passive = (frames["tag"] == "VBN") & frames["bare_participle"]
    linking = frames["lemma"].isin(LINKING_VERBS)
    keep = frames[~frames["passive"] & ~reduced_passive & ~linking
                  & ~frames["heading"] & ~frames["slash"]].copy()
    clitic = np.array([_is_clitic(t, l) for t, l in zip(keep["text"], keep["lemma"])],
                      dtype=bool)
    keep = keep[~clitic]
    keep["subj_animate"] = [LX.subject_is_animate(s, u)
                            for s, u in zip(keep["subj_lemma"], keep["subj_upos"])]
    cand = keep[keep["subj_animate"] == False].copy()   # noqa: E712 — None must not pass
    # `.map` over an empty column returns object dtype, so the dtypes are stated: an
    # empty candidate set has to have the same schema as a full one.
    for col, fn, dtype in (("wn_somebody_all", LX.wn_somebody_all, bool),
                           ("wn_somebody_first", LX.wn_somebody_first, bool),
                           ("wn_somebody_share", LX.wn_somebody_share, float),
                           ("animagent_verb", LX.has_animate_agent, bool)):
        cand[col] = cand["lemma"].map(fn).astype(dtype)
    cand["lexicon_labelled"] = cand["wn_somebody_first"] | cand["animagent_verb"]
    return cand


def animverb_table(parses: pd.DataFrame, log=print) -> pd.DataFrame:
    """Animate-verb candidates end to end on the model side, per setting, with `seed_id` merged in.

    `verb_frames` keys on `(run_id, turn_idx)` and carries no `seed_id`, so it is taken
    from the parses on `run_id` — every run has exactly one seed.
    """
    model_of = dict(zip(parses["run_id"], parses[MODEL_KEY]))
    seed_of = dict(zip(parses["run_id"], parses["seed_id"]))
    parts = []
    for setting in sorted(parses["setting"].unique()):
        arm = parses[parses["setting"] == setting]
        f = verb_frames(arm, with_kwic=True)
        f["setting"] = setting
        f[MODEL_KEY] = f["run_id"].map(model_of)
        f["seed_id"] = f["run_id"].map(seed_of)
        parts.append(animverb_candidates(f))
    cand = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(cand):
        log(f"  {len(cand)} animate-verb candidates "
            f"({int(cand['lexicon_labelled'].sum())} inside a lexicon label, "
            f"{int((~cand['lexicon_labelled']).sum())} in neither)")
    return cand
