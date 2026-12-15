"""Lexical predicates for the animate-verb detector (and the verb + preposition check
that the denominal and animate-verb frames share).

* **`has_animate_agent(lemma)`**: VerbNet 3.3. True iff at least one of the lemma's
  VerbNet classes restricts its `Agent` role to `+animate` ("bite" is in `swat-18.2`).
  A lemma-level flag, reported as `animagent_verb`.
* **`subject_is_animate(lemma, upos)`**: classifies a verb's subject as animate (True),
  inanimate (False) or unknown (None) from closed pronoun classes and the WordNet
  animate-noun closure. Animate-verb candidates need False.
* **`wn_somebody_all/_first/_share(lemma)`**: three WordNet labels: does every sense of
  this verb, its first-listed sense, or the weighted majority of its SemCor-tagged uses
  take a *person* as subject. They gate nothing: the judge sees every candidate, and
  the judge's yes-rate is reported inside and outside each label, because no lexicon
  rule isolates the phenomenon (each rule is dominated by ordinary verbs, and the
  strictest one excludes `bite`, the verb the feature is about).
* **`selected_prepositions` / `corpus_selects_preposition`**: whether a verb takes a
  preposition as its complement ("inherits from", "scales with"), from VerbNet and from
  verb + preposition counts in the human reference corpora.

Both lexicons are loaded offline from the lexicon directory (populated by
`ai-intelligibility download lexicons`), so a run stays network-free. The module
asserts the loaded WordNet version on first use, so an NLTK upgrade that changed
WordNet is an error rather than a silent drift.
"""
from __future__ import annotations

import functools
from pathlib import Path

from .. import resources as _resources


def _lexicon_dir() -> Path:
    """Where WordNet 3.0 and VerbNet live (`ai-intelligibility download lexicons`)."""
    return _resources.lexicon_dir()

# Pinned corpus versions. The module asserts WordNet matches on first use; VerbNet 3.3
# is the only version NLTK provides, so an assertion there would be tautology, but the
# version is recorded in `data/lexicons/PROVENANCE.txt` (written by the fetch script)
# and carried in the controls dict for the record.
PINNED_WORDNET_VERSION = "3.0"



# --------------------------------------------------------------------------------------
# Offline load + version assertion
# --------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _load():
    """Import the corpora from the lexicon directory and assert the WordNet version.

    Returns the `(wordnet, verbnet)` reader pair. Cached so the import + assert happens
    once per process. Raises `RuntimeError` if the lexicons are missing (run
    `ai-intelligibility download lexicons`) or if the loaded WordNet version disagrees
    with the pin.
    """
    lexdir = _lexicon_dir()
    if not (lexdir / "corpora").exists():
        raise RuntimeError(
            f"lexicon data missing at {lexdir} — run "
            f"`ai-intelligibility download lexicons` first")
    import nltk
    if str(lexdir) not in nltk.data.path:
        nltk.data.path.insert(0, str(lexdir))
    from nltk.corpus import wordnet as wn, verbnet as vn
    if wn.get_version() != PINNED_WORDNET_VERSION:
        raise RuntimeError(
            f"WordNet version mismatch: loaded {wn.get_version()} != pinned "
            f"{PINNED_WORDNET_VERSION}. Re-run `ai-intelligibility download "
            f"lexicons`.")
    return wn, vn


# --------------------------------------------------------------------------------------
# Predicates
# --------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------
# Animate-verb detector: WordNet "Somebody"-subject labels
# --------------------------------------------------------------------------------------

# WordNet sentence-frame ids whose SUBJECT slot is not a person: the "Something %s ..."
# frames (1, 4, 5, 6, 10, 11, 12, 35) and the impersonal "It ..." frames (3, 34). Read
# off NLTK's `VERB_FRAME_STRINGS` (checked against the loaded table). Frame 23,
# "Somebody's (body part) %s", counts as a Somebody frame: its subject belongs to a
# person. A sense is *Somebody-only* when it has frames and none of them is in this set.
NON_SOMEBODY_FRAME_IDS = frozenset({1, 3, 4, 5, 6, 10, 11, 12, 34, 35})


def _somebody_only(synset) -> bool:
    """True iff this sense has frame evidence and every frame takes a person subject.

    A sense with no frames at all returns False: no evidence is not evidence.
    """
    fids = set(synset.frame_ids())
    return bool(fids) and not (fids & NON_SOMEBODY_FRAME_IDS)


@functools.lru_cache(maxsize=None)
def _verb_synsets(lemma: str):
    wn, _ = _load()
    return tuple(wn.synsets(lemma.lower(), pos="v"))


def wn_somebody_all(lemma: str) -> bool:
    """WordNet 3.0: True iff *every* verb sense of `lemma` takes only a person subject.

    The strictest of the three animate-verb labels, and the one that demonstrates why no
    lexicon rule can gate the feature: WordNet lists `bite`'s figurative senses
    ("Something bites somebody"), so the motivating verb scores False here. A lemma
    WordNet does not know returns False — a lexicon gap, not evidence.
    """
    ss = _verb_synsets(lemma)
    return bool(ss) and all(_somebody_only(s) for s in ss)


def wn_somebody_first(lemma: str) -> bool:
    """The same test on the first-listed (most frequent) sense only. `bite` passes."""
    ss = _verb_synsets(lemma)
    return bool(ss) and _somebody_only(ss[0])


def wn_somebody_share(lemma: str) -> float:
    """Share of `lemma`'s SemCor-tagged uses that fall in Somebody-only senses, or NaN.

    Weighted by `Lemma.count()`, the SemCor tagged frequency, so a sense nobody uses
    cannot outvote the common one. Only the counts of *this* lemma are weighed: a synset
    carries its synonyms' lemmas too, and their frequencies say nothing about this word.
    NaN when WordNet has no verb senses for the lemma or none of them is tagged — the
    label is then simply missing rather than silently 0.
    """
    lem = lemma.lower()
    total = hit = 0
    for s in _verb_synsets(lem):
        n = sum(l.count() for l in s.lemmas() if l.name().lower() == lem)
        total += n
        if _somebody_only(s):
            hit += n
    return hit / total if total else float("nan")


def has_animate_agent(lemma: str) -> bool:
    """VerbNet 3.3: True iff any class membership restricts Agent to `+animate`.

    Read from the raw `<THEMROLE>` XML (NLTK's high-level `themroles()` strips the
    `SELRESTRS` child, returning `None`, so the XML walk is required). A lemma with no
    VerbNet class returns False — "no stated restriction", the same conservative
    direction as a WordNet miss.
    """
    _, vn = _load()
    for class_id in vn.classids(lemma=lemma.lower()):
        node = vn.vnclass(class_id)
        for them in node.iter("THEMROLE"):
            if them.get("type") != "Agent":
                continue
            for sel in them.iter("SELRESTR"):
                if sel.get("type") == "animate" and sel.get("Value") == "+":
                    return True
    return False


def _class_and_parents(class_id: str) -> list[str]:
    """`class_id` and the classes it inherits frames from: "refer-37.9-1" -> itself and
    "refer-37.9" (a VerbNet subclass inherits its parents' frames)."""
    ids, parts = [class_id], class_id.split("-")
    while len(parts) > 2:
        parts = parts[:-1]
        ids.append("-".join(parts))
    return ids


@functools.lru_cache(maxsize=None)
def selected_prepositions(lemma: str) -> frozenset[str]:
    """VerbNet 3.3: the prepositions some frame of `lemma`'s classes places directly
    after the verb, adverbs aside ("NP V PP.theme" with `to` for `refer`).

    `verb_frames` counts a prepositional phrase as the verb's object only when its
    preposition is in this set: "[refer] to anything" has its object, "filenames [hashed]
    differently on macOS" does not. A lemma with no VerbNet class selects nothing, so
    its PPs are adjuncts -- measured on the paper's model corpus, the set marks 4 of 11
    hand-labelled selected pairs and 1 of 22 adjunct pairs.
    """
    _, vn = _load()
    out = set()
    for class_id in vn.classids(lemma=lemma.lower()):
        for cid in _class_and_parents(class_id):
            try:
                frames = vn.frames(cid)
            except (ValueError, KeyError):
                continue
            for frame in frames:
                syntax = frame["syntax"]
                tags = [s["pos_tag"] for s in syntax]
                if "VERB" not in tags:
                    continue
                after = [s for s in syntax[tags.index("VERB") + 1:]
                         if s["pos_tag"] not in ("ADV", "ADVP")]
                if after and after[0]["pos_tag"] == "PREP":
                    value = after[0]["modifiers"].get("value", "")
                    out.update(v.lower() for v in value.replace("|", " ").split())
    return frozenset(out)


# Fixed verb + preposition pairs from the human reference corpora. VerbNet lists
# almost none of the pairs the models use ("inherit from", "tend toward", "parse as",
# "scale with"), and none of them leaves the verb's complement slot empty. The included
# table records, for each (lemma, prep) governed in the parses, how much more often the
# preposition follows a personal pronoun + the verb than a personal pronoun + any word,
# over the 3-gram tables of the three reference corpora at the reduced scale
# (`build-reference --scale reduced`; 127 million pronoun-initial trigrams).
VERB_PREP_ASSOCIATION = _resources.package_data("verb_prep_association.parquet")
PRONOUN_SUBJECTS = frozenset({"i", "you", "we", "they", "he", "she", "it"})
# Fixed thresholds (as in the paper): a pair is fixed at this lift with at least this
# many trigrams.
SELECTED_PREP_MIN_LIFT = 2.0
SELECTED_PREP_MIN_COUNT = 5


def finite_forms(lemma: str) -> set[str]:
    """Regular finite surface forms of a verb lemma (base, -s, -ed and their spelling
    variants). Applied blindly like `_singular_candidates`: a bogus form matches nothing
    in the count tables. The build script adds each lemma's observed forms, which cover
    irregular pasts."""
    lem = lemma.lower()
    out = {lem, lem + "s", lem + "es", lem + "d", lem + "ed"}
    if lem.endswith("y"):
        out |= {lem[:-1] + "ies", lem[:-1] + "ied"}
    if (len(lem) >= 3 and lem[-1] not in "aeiouwxy" and lem[-2] in "aeiou"
            and lem[-3] not in "aeiou"):
        out.add(lem + lem[-1] + "ed")
    return out


@functools.lru_cache(maxsize=1)
def _verb_prep_lift() -> dict[tuple[str, str], tuple[int, float]]:
    if not VERB_PREP_ASSOCIATION.exists():
        raise RuntimeError(
            f"verb-preposition table missing at {VERB_PREP_ASSOCIATION}: the package "
            f"install is incomplete")
    import pandas as pd
    t = pd.read_parquet(VERB_PREP_ASSOCIATION)
    return {(l, p): (int(n), float(x))
            for l, p, n, x in zip(t["lemma"], t["prep"], t["n_verb_prep"], t["lift"])}


def corpus_selects_preposition(lemma: str, prep: str) -> bool:
    """True iff `lemma` + `prep` is a fixed pairing in the human reference corpora
    (lift >= SELECTED_PREP_MIN_LIFT over at least SELECTED_PREP_MIN_COUNT trigrams).

    The included table holds the pairs of the paper's corpus, with the paper's values. A
    pair outside it is computed from the pronoun-trigram counts of the built references
    (`verb_prep_counts.parquet`, written by `build-reference`), summed over the
    references in use: the verb's regular finite forms plus the forms seen in the
    parses (`observe_verb_forms`). With no built reference, an unknown pair counts as
    not selected and is tallied in `UNKNOWN_PAIRS`, which the run reports."""
    key = (lemma.lower(), prep.lower())
    hit = _verb_prep_lift().get(key)
    if hit is None:
        hit = _computed_lift(*key)
    if hit is None:
        UNKNOWN_PAIRS[key] = UNKNOWN_PAIRS.get(key, 0) + 1
        return False
    n, lift = hit
    return n >= SELECTED_PREP_MIN_COUNT and lift >= SELECTED_PREP_MIN_LIFT


# Pairs neither the table nor a built reference could score, with how often asked.
UNKNOWN_PAIRS: dict[tuple[str, str], int] = {}
_OBSERVED_FORMS: dict[str, set[str]] = {}


def observe_verb_forms(parses) -> None:
    """Record the finite verb forms in a parse table (irregular pasts and the like), so
    computed lifts use the same forms the paper's table builder did."""
    fin = parses[(parses["upos"] == "VERB") & parses["tag"].isin(["VB", "VBP", "VBZ", "VBD"])]
    for lem, text in zip(fin["lemma"].str.lower(), fin["text"].str.lower()):
        _OBSERVED_FORMS.setdefault(lem, set()).add(text)
    _computed_lift.cache_clear()


@functools.lru_cache(maxsize=1)
def _release_counts():
    """(form+prep counts, form totals, per-prep totals, n_any), summed over the built
    references in use, or None if none has the counts."""
    dirs = _resources.verb_prep_count_dirs()
    if not dirs:
        return None
    import json

    import pandas as pd
    fp_t = pd.concat([pd.read_parquet(d / "verb_prep_counts.parquet") for d in dirs])
    ft_t = pd.concat([pd.read_parquet(d / "form_counts.parquet") for d in dirs])
    n_any = sum(int(json.loads((d / "verb_prep_counts.json").read_text())["n_any"])
                for d in dirs)
    fp_s = fp_t.groupby(["form", "prep"])["count"].sum()
    fp = {k: int(c) for k, c in fp_s.items()}
    ft = {k: int(c) for k, c in ft_t.groupby("form")["count"].sum().items()}
    any_prep = {k: int(c) for k, c in fp_t.groupby("prep")["count"].sum().items()}
    return fp, ft, any_prep, n_any


@functools.lru_cache(maxsize=None)
def _computed_lift(lemma: str, prep: str) -> tuple[int, float] | None:
    rc = _release_counts()
    if rc is None:
        return None
    fp, ft, any_prep, n_any = rc
    forms = finite_forms(lemma) | _OBSERVED_FORMS.get(lemma, set())
    nv = sum(ft.get(f, 0) for f in forms)
    nvp = sum(fp.get((f, prep), 0) for f in forms)
    base = any_prep.get(prep, 0) / n_any if n_any else 0.0
    lift = (nvp / nv) / base if nv and base else 0.0
    return nvp, lift


# A subject that was an inline code span the extraction stage dropped:
# `marked_usage` returns this pair for it, and a code identifier is inanimate.
CODE_SPAN_UPOS = "CODE"
CODE_SPAN_SUBJECT = ("<code span>", CODE_SPAN_UPOS)


# Subject animacy. The animate-verb measure needs an INANIMATE subject ("the test
# wants"); names and pronouns whose animacy depends on context are left unclassified.
ANIMATE_PRONOUNS = frozenset({
    "i", "you", "he", "she", "we", "they", "ye", "thou",
    "somebody", "someone", "anyone", "anybody", "nobody", "no one",
    "everyone", "everybody", "who", "whoever", "whomever", "one",
})
# Pronominal subjects that are inanimate in the overwhelming majority of their uses;
# "it" can refer to a person but almost never does in these registers.
INANIMATE_PRONOUNS = frozenset({"it", "this", "that", "which", "whatever"})


# Nouns the parser tags NOUN that stand in for an antecedent noun phrase ("the others
# were misremembering", "one could argue"): their animacy is the antecedent's, which
# the lexicon cannot see, so they return None like PROPN. 16 eligible subjects in the
# paper's model corpus.
PRONOMINAL_NOUNS = frozenset({
    "other", "others", "another", "rest", "many", "most", "some", "few", "several",
    "both", "all", "each", "none", "either", "neither", "one", "ones", "half", "any",
})
# Animate roots. `animal_group.n.01` is included because "herding breeds
# ... will chase and harass" read as inanimate. The wider group roots were measured and
# rejected -- under the any-sense rule `social_group.n.01` / `organization.n.01` make
# `loop`, `function`, `line`, `class`, `branch` and `cell` animate.
ANIMATE_NOUN_ROOTS = ("person.n.01", "animal.n.01", "animal_group.n.01")


@functools.lru_cache(maxsize=1)
def _animate_noun_synsets():
    """The set of noun synsets under `ANIMATE_NOUN_ROOTS` in WordNet 3.0.

    Cached. Every hyponym of those roots is an animate noun sense; a subject noun
    whose lemma has ANY synset in the set is treated as animate (any animate sense
    licenses the ellipsis reading, so the detector requires the subject to be
    inanimate in every sense the lexicon knows).
    """
    wn, _ = _load()
    roots = [wn.synset(name) for name in ANIMATE_NOUN_ROOTS]
    seen, stack = set(), list(roots)
    while stack:
        s = stack.pop()
        if s.name() in seen:
            continue
        seen.add(s.name())
        stack.extend(s.hyponyms())
    return seen


@functools.lru_cache(maxsize=None)
def _animate_noun_lemmas() -> frozenset[str]:
    """Lemmas of every animate noun synset, plus the small closed classes WordNet's
    hypernym tree reaches poorly (`folk`, `guys`, ... built by checking the corpus
    subject nouns against the tree and adding what it missed). Adding a lemma here
    changes the measure.
    """
    wn, _ = _load()
    lemmas = set()
    for name in _animate_noun_synsets():
        for lem in wn.synset(name).lemmas():
            lemmas.add(lem.name().lower().replace("_", " "))
    lemmas |= {"folk", "guys", "folks"}
    return frozenset(lemmas)


# Irregular plurals whose singular is animate but which no rule reaches.
IRREGULAR_SINGULARS = {
    "people": "person", "men": "man", "women": "woman", "children": "child",
    "geese": "goose", "mice": "mouse", "feet": "foot", "teeth": "tooth",
}


def _singular_candidates(lemma: str) -> set[str]:
    """`lemma` plus its regular/irregular singularizations.

    WordNet's noun lemmas are singular ("user", not "users"), so an animate plural
    subject ("the users might expect") would read as inanimate without this. The
    regular rules are applied blindly -- a bogus candidate simply matches nothing.
    """
    out = {lemma}
    if lemma in IRREGULAR_SINGULARS:
        out.add(IRREGULAR_SINGULARS[lemma])
    if lemma.endswith("ies"):
        out.add(lemma[:-3] + "y")
    if lemma.endswith("es"):
        out.add(lemma[:-2])
    if lemma.endswith("s"):
        out.add(lemma[:-1])
    return out


def subject_is_animate(subj_lemma: str, subj_upos: str) -> bool | None:
    """Animacy of a subject token, or `None` when the lexicon cannot say.

    `True` = animate (personal pronoun, animate noun); `False` = inanimate (it/this/
    that/which, non-animate noun); `None` = cannot say (PROPN subject -- a name is
    usually a person or a product and the lexicon has no view; a pronoun outside both
    closed classes, like `something`; a pronominal noun, like `others`, whose animacy
    is its antecedent's). Animate-verb candidates require `False` -- `None`
    and `True` both leave. Precision over recall: an unknown subject is not evidence
    of an inanimate one.
    """
    lem = str(subj_lemma).lower()
    if subj_upos == CODE_SPAN_UPOS:
        return False
    if subj_upos == "PRON":
        if lem in ANIMATE_PRONOUNS:
            return True
        if lem in INANIMATE_PRONOUNS:
            return False
        return None
    if subj_upos == "PROPN":
        return None
    if subj_upos in ("NOUN", "X", "SYM"):
        if lem in PRONOMINAL_NOUNS:
            return None
        # inanimate iff the noun has no animate sense (in any singularization) -- a
        # plain boolean, not `or None` (an inanimate noun is the case being counted;
        # unknown is only for PROPN/odd pronouns)
        return bool(_singular_candidates(lem) & _animate_noun_lemmas())
    return None


def verbnet_coverage_rate(lemmas) -> float:
    """Fraction of `lemmas` that have at least one VerbNet 3.3 class membership.

    Reported alongside the animate-Agent stratum so a small stratum is never misread
    as a detector defect when it is really VerbNet's coverage ceiling (~3,626 lemmas).
    """
    _, vn = _load()
    if not len(lemmas):
        return float("nan")
    n = sum(1 for lem in lemmas if vn.classids(lemma=lem.lower()))
    return n / len(lemmas)
