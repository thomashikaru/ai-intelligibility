"""The `ai-intelligibility` command.

    ai-intelligibility init                    write a commented config and check the setup
    ai-intelligibility doctor                  check the setup
    ai-intelligibility download parser|lexicons
    ai-intelligibility estimate -c CONFIG      sentences, judge items, cost and time; sends nothing
    ai-intelligibility run -c CONFIG [--yes] [--until STAGE] [--shard i/N]
    ai-intelligibility merge -c CONFIG         combine shards
    ai-intelligibility status -c CONFIG        which stages are done
    ai-intelligibility summary -c CONFIG [--by COL]
    ai-intelligibility plot [OUT_DIR | -c CONFIG] [--by COL]   paper-style figures
    ai-intelligibility build-reference --corpus wikipedia|stackexchange|opensubtitles
    ai-intelligibility build-reference --name NAME --input FILES...   your own corpus
    ai-intelligibility judge-validate -c CONFIG   your judge vs the paper's on the sample
    ai-intelligibility sample [--out DIR]      run the included sample end to end
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from . import resources as R

INIT_TEMPLATE = """\
# ai-intelligibility configuration. Every key is optional except data.
# Reference: docs/config.md. Keys you do not know are errors, so typos fail loudly.
# Before a long run: `ai-intelligibility estimate` shows the size, time and cost.
output_dir: results/my_study

data:
  kind: table                 # table | text_dir | chat_jsonl | hf_dataset | python | sample
  path: data/replies.csv      # a file (.csv .tsv .jsonl .parquet), a glob, or a folder (text_dir)
  text_col: text
  id_col: id                  # unique per document
  group_cols: [model]         # what you want to compare (columns of your table)
  register: chat              # chat | code | essay | general: picks the human reference corpus
  # cluster_col: conversation_id   # texts resampled together in the bootstrap (default: each text)
  # strata_col: prompt             # resample within prompts

features: free                # dependency_length, object_relatives, noun_stacks and
                              # ngram_surprisal (GPT-2, a 0.5 GB download). Or `all`, or a list:
# features:
#   - dependency_length
#   - object_relatives
#   - noun_stacks
#   - unattested_bigrams            # needs a built reference (build-reference)
#   - ngram_surprisal: {lm: gpt2}   # gpt2 | kenlm (the paper's; needs a built reference)
#   - denominal_verbs               # needs a judge (below)
#   - animate_verb_inanimate_subject  # needs a judge (below)

round_trip:                   # the paper's comparison: each text against its paraphrase
  # Translating downloads NLLB-200 3.3B (over 10 GB) and needs a GPU with about 8 GB for
  # more than a few thousand sentences. Set enabled: false to measure the texts only.
  enabled: true
  translations:
    - {translator: nllb, pivot: jpn_Jpan}   # the paper's main comparison
    # - {translator: nllb, pivot: rus_Cyrl}
    # - {translator: tgemma, pivot: jpn_Jpan}
    # - {translator: nllb, pivot: deu_Latn}   # any FLORES-200 code (docs/round_trip.md)
  drop_loops: true            # drop sentences whose translation got stuck repeating itself

judge:                        # only for denominal_verbs and animate_verb_inanimate_subject
  provider: none              # none | typesafe (the paper's Jev; your key) | python (your own)
  # provider: typesafe
  # api_key_env: TYPESAFE_API_KEY   # the NAME of the variable that holds the key
  # max_usd: 5                      # refuse to start if the projected cost is higher
  # provider: python
  # callable: examples/llm_judge.py:judge

compute:
  device: auto                # auto | cpu | cuda | mps
  parser: en_core_web_trf     # the paper's parser
  batch_size: 64

resources:
  # reference_dir: ~/data/references   # where build-reference puts references
  #                                     # (default: the toolkit's cache folder)
  # references: {chat: my_forum}        # use your own reference for a register
"""


def _load_cfg(path: str | None):
    from .config import Config
    if not path:
        for cand in ("ai-intelligibility.yaml", "ai-intelligibility.yml"):
            if Path(cand).exists():
                path = cand
                break
    if not path:
        raise SystemExit("no config: pass -c CONFIG (or run `ai-intelligibility init`)")
    return Config.from_yaml(path)


def cmd_doctor(_a) -> int:
    ok = True
    print(f"ai-intelligibility {__version__}, Python {sys.version.split()[0]}")
    parser = R.parser_installed()
    print(f"  parser en_core_web_trf: {'installed' if parser else 'MISSING (download parser)'}")
    ok &= parser
    lex = R.lexicons_ok()
    print(f"  lexicons (WordNet, VerbNet): {'ok' if lex else 'missing (download lexicons)'}"
          f"  [{R.lexicon_dir()}]")
    for mod, why in (("torch", "round trips, GPT-2 surprisal"), ("transformers", "same"),
                     ("sentencepiece", "NLLB tokenizer"), ("kenlm", "KenLM surprisal"),
                     ("typesafe_sdk", "the TypeSafe judge")):
        try:
            __import__(mod)
            print(f"  {mod}: ok")
        except ImportError:
            print(f"  {mod}: not installed ({why})")
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else \
            "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"  compute device: {dev}")
    except ImportError:
        pass
    key = os.environ.get("TYPESAFE_API_KEY")
    print(f"  TYPESAFE_API_KEY: {'set' if key else 'not set'}")
    print(f"  references [{R.reference_dir()}]:")
    refs = R.describe_references()
    for line in refs or ["none built yet (ai-intelligibility build-reference --list)"]:
        print(f"    {line}")
    print(f"  cache: {R.cache_dir()}")
    return 0 if ok else 1


def cmd_init(a) -> int:
    p = Path(a.out)
    if p.exists() and not a.force:
        print(f"{p} exists; pass --force to overwrite")
    else:
        p.write_text(INIT_TEMPLATE)
        print(f"wrote {p}")
    return cmd_doctor(a)


def cmd_download(a) -> int:
    if a.what == "parser":
        R.download_parser()
    elif a.what == "lexicons":
        R.download_lexicons()
    return 0


def cmd_run(a) -> int:
    from .runner import GateError, Run
    cfg = _load_cfg(a.config)
    if a.shard:
        cfg = cfg.model_copy(update={"compute": cfg.compute.model_copy(update={"shard": a.shard})})
    if a.output_dir:
        cfg = cfg.model_copy(update={"output_dir": a.output_dir})
    try:
        Run(cfg).run(until=a.until, yes=a.yes)
    except GateError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 3
    return 0


def cmd_estimate(a) -> int:
    from .judge.items import to_judge_items
    from .runner import JUDGED_FEATURES, Run
    cfg = _load_cfg(a.config)
    r = Run(cfg)
    problems = r.preflight()
    for p in problems:
        print("problem: " + p)
    docs = r.documents()
    sents = r.sentences()
    n_rt = len(cfg.versions()) - 1
    print(f"{len(docs):,} documents, {len(sents):,} sentences, "
          f"{sents['text'].str.split().str.len().sum():,} words")
    if n_rt and not cfg.round_trip.use_saved:
        rates = {"cuda": 15.0, "mps": 1.0, "cpu": 0.3}   # round trips per second, NLLB-3.3B
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else \
                "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            dev = "cpu"
        hours = len(sents) * n_rt / rates[dev] / 3600
        print(f"round trips: {n_rt} x {len(sents):,} sentences; roughly {hours:,.1f} h on "
              f"{dev} (very rough: about {rates[dev]:g} round trips/s for NLLB-3.3B)")
    judged = [f for f in r.features if f in JUDGED_FEATURES]
    if judged and cfg.judge.provider != "none" and not cfg.judge.use_saved:
        if problems:
            print("judge cost: fix the problems above first (it needs the parses)")
            return 1
        print("finding judge candidates (parses every version; this is the slow part)...")
        judge = r.make_judge()
        for v in cfg.versions():
            if v != "original" and not cfg.round_trip.use_saved:
                print(f"  {v}: needs its translation first; candidates counted for "
                      "the original only")
                continue
        total = 0.0
        unknown = False
        for f in judged:
            items = []
            for v in cfg.versions():
                if v == "original" or cfg.round_trip.use_saved:
                    items += to_judge_items(r.candidates(v, f), f)
            est = judge.estimate(items, cfg.judge.passes.get(f, 1))
            print(f"  {f}: {est}")
            if est.usd is None:
                unknown = True
            else:
                total += est.usd
        print(f"judge total: {'unknown' if unknown else f'about ${total:,.2f}'}"
              f" (judge.max_usd = {cfg.judge.max_usd})")
    return 0


def cmd_status(a) -> int:
    cfg = _load_cfg(a.config)
    st = Path(cfg.output_dir) / "stages"
    if not st.exists():
        print("nothing run yet")
        return 0
    for p in sorted(st.rglob("*.parquet")):
        if "chunks" in p.parts:
            continue
        print(f"  {p.relative_to(st)}  ({p.stat().st_size / 1e6:.1f} MB)")
    for f in ("per_sentence.parquet", "summary.csv", "round_trip_contrast.csv", "manifest.json"):
        q = Path(cfg.output_dir) / f
        print(f"{'done' if q.exists() else 'missing':8s} {f}")
    return 0


def cmd_summary(a) -> int:
    import pandas as pd

    from .result import Result
    cfg = _load_cfg(a.config)
    res = Result.load(cfg.output_dir)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    s = res.summary(by=a.by, version=a.version)
    print(s.drop(columns=["units"]).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    return 0


def cmd_plot(a) -> int:
    from .plots import plot_run
    out = a.out_dir or _load_cfg(a.config).output_dir
    try:
        plot_run(out, by=a.by)
    except (ValueError, FileNotFoundError) as e:
        print(f"plot: {e}", file=sys.stderr)
        return 2
    return 0


def cmd_merge(a) -> int:
    from .runner import merge_shards
    cfg = _load_cfg(a.config)
    merge_shards(cfg.output_dir, cfg)
    return 0


def cmd_build_reference(a) -> int:
    from .reference import corpora as C
    from .reference.build import BuildOptions, build_reference, compare_with_paper
    if a.list:
        print(C.describe())
        print("\nBuild one with: ai-intelligibility build-reference --corpus <name> "
              "[--scale reduced]")
        return 0
    if a.reference_dir:
        R.set_reference_dir(a.reference_dir)
    root = R.reference_dir()
    if a.count_table:  # an existing count<TAB>gram table: the bigram index only
        from .reference.index import build_from_count_table
        out = R.custom_reference_path(a.name) if not a.out else Path(a.out)
        idx = build_from_count_table(a.count_table, name=a.name)
        idx.save(out)
        print(f"wrote {out}: {len(idx):,} attested bigram types")
        return 0
    if bool(a.corpus) == bool(a.input):
        raise SystemExit("pass either --corpus (one of the paper's corpora) or --input "
                         "(your own files); --list shows the paper's corpora")
    steps = ("lm",) if a.lm_only else ("count", "index", "lm")
    opt = BuildOptions(lm=not a.no_lm, order=a.order, lm_memory=a.lm_memory,
                       kenlm_bin=a.kenlm_bin, tmp_dir=a.tmp_dir, max_tokens=a.max_tokens,
                       keep_tokens=not a.delete_tokens, force=a.force, steps=steps)
    if a.workers:
        opt.workers = a.workers
    sel = None
    if a.corpus:
        name = a.name or a.corpus
        try:
            sel = C.selection(
                a.corpus, a.scale,
                shards=(tuple(range(C.WIKIPEDIA_N_SHARDS)) if a.shards == "all" else
                        tuple(int(x) for x in a.shards.split(","))) if a.shards else None,
                sites=tuple(a.sites.split(",")) if a.sites else None,
                release=a.release, stride=a.stride)
        except (KeyError, ValueError) as exc:
            raise SystemExit(str(exc))
        source = sel.describe()
        downloads = Path(a.download_dir) if a.download_dir else root / "_downloads" / a.corpus
        print(f"{a.corpus} ({sel.scale} scale): {sel.download_bytes() / 1e9:.1f} GB to "
              f"download into {downloads} (files already there are not downloaded "
              f"again); the reference goes to {root / name}")
        if a.dry_run:
            return 0

        def docs():
            yield from C.iter_selection(sel, C.download(sel, downloads))
        if a.corpus == "stackexchange" and not a.lm_only:
            try:
                C.seven_zip()  # fail now, not after the download
            except RuntimeError as exc:
                raise SystemExit(str(exc))
    else:
        if not a.name:
            raise SystemExit("--input needs --name: what to call the reference")
        name = a.name
        files = [str(p) for p in a.input]
        source = {"files": files, "one_per_line": a.one_per_line, "text_col": a.text_col}
        if a.dry_run:
            print(f"would build {root / name} from {len(files)} paths")
            return 0

        def docs():
            if a.one_per_line:
                yield from C.iter_lines(files)
            else:
                yield from C.iter_files(files, a.text_col)
    if opt.lm and not a.no_lm:
        from .reference.build import kenlm_programs
        try:
            kenlm_programs(opt.kenlm_bin)
        except RuntimeError as exc:  # say so before hours of tokenizing
            raise SystemExit(str(exc))
    rec = build_reference(name, docs(), root, source, opt)
    print(f"\n{root / name}: {', '.join(rec['steps_done'])} done")
    known = C.PAPER_BUILDS.get((sel.corpus, sel.scale)) if sel else None
    if known and not rec["truncated"]:
        print(f"compared with the paper's build ({sel.scale} scale):")
        print("\n".join(compare_with_paper(rec, known)))
    reg = {"wikipedia": "essay and general", "stackexchange": "code",
           "opensubtitles": "chat"}.get(name)
    if reg:
        print(f"Runs use it for {reg} text automatically.")
    else:
        print(f"Use it with, in the config:\n  resources:\n    references: "
              f"{{chat: {name}}}   # or code, essay, general")
    return 0


def cmd_judge_validate(a) -> int:
    from .validate import judge_validate
    cfg = _load_cfg(a.config)
    return judge_validate(cfg, out_dir=a.out, yes=a.yes, limit=a.limit)


def cmd_sample(a) -> int:
    from .runner import Run
    from .sample import sample_config
    cfg = sample_config(a.out)
    res = Run(cfg).run()
    s = res.summary(by="setting")
    print(s[["setting", "label", "value", "ci_lo", "ci_hi"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\nExpected on the sample: the two judged features are NaN for chat and code, and\n"
          "the notes above say some candidates have no judge answer. The sample includes the\n"
          "paper's judge answers for the essays only.\n"
          f"Files in {a.out}/: summary.csv (this table), round_trip_contrast.csv (original\n"
          "vs each round trip), per_doc.csv; the README's 'Outputs' section explains them.")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Progress lines should reach a log file (or a cluster job's output) as they happen.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(prog="ai-intelligibility", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_cfg(p):
        p.add_argument("-c", "--config")
        return p

    p = sub.add_parser("init")
    p.add_argument("--out", default="ai-intelligibility.yaml")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    p = sub.add_parser("download")
    p.add_argument("what", choices=["parser", "lexicons"])
    p.set_defaults(fn=cmd_download)
    p = with_cfg(sub.add_parser("run"))
    p.add_argument("--yes", action="store_true", help="approve the projected judge cost")
    p.add_argument("--until", choices=["sentences", "translate", "parse", "candidates"])
    p.add_argument("--shard", help="i/N: process one slice of the documents")
    p.add_argument("--output-dir")
    p.set_defaults(fn=cmd_run)
    with_cfg(sub.add_parser("estimate")).set_defaults(fn=cmd_estimate)
    with_cfg(sub.add_parser("status")).set_defaults(fn=cmd_status)
    with_cfg(sub.add_parser("merge")).set_defaults(fn=cmd_merge)
    p = with_cfg(sub.add_parser("summary"))
    p.add_argument("--by", nargs="*")
    p.add_argument("--version", default="original")
    p.set_defaults(fn=cmd_summary)
    p = sub.add_parser(
        "build-reference", help="build a reference (bigram index, KenLM model) from a corpus",
        description="Build a reference from one of the paper's human corpora (--corpus) or "
                    "your own (--input). See docs/building_references.md.")
    p.add_argument("--list", action="store_true", help="list the paper's corpora")
    p.add_argument("--corpus", choices=["wikipedia", "stackexchange", "opensubtitles"],
                   help="download and build one of the paper's corpora")
    p.add_argument("--input", nargs="*", default=[],
                   help="your corpus: files or folders (.txt .md .gz .zst .csv .tsv "
                        ".parquet .jsonl)")
    p.add_argument("--name", help="the reference's name (default: the --corpus name)")
    p.add_argument("--text-col", default="text", help="text column of table inputs")
    p.add_argument("--one-per-line", action="store_true",
                   help="each line of the input is one sentence or utterance")
    p.add_argument("--scale", choices=["paper", "reduced"], default="paper",
                   help="paper: the files the paper's results use (the default); reduced: "
                        "about a fifth of that, the paper's quicker validation build")
    p.add_argument("--shards", help="Wikipedia: which of the 41 files, e.g. 0,4,8, or 'all'")
    p.add_argument("--sites", help="Stack Exchange: comma-separated sites "
                                   "(see --list for the scales' choices)")
    p.add_argument("--release", choices=["v2018", "v2024"], help="OpenSubtitles release")
    p.add_argument("--stride", type=int, help="OpenSubtitles: keep every Nth line")
    p.add_argument("--reference-dir", help="where references go (default: "
                                           "AII_REFERENCE_DIR or the cache)")
    p.add_argument("--download-dir", help="where downloads go (default: "
                                          "<reference dir>/_downloads)")
    p.add_argument("--workers", type=int, help="tokenizing processes (default: CPUs - 1)")
    p.add_argument("--max-tokens", type=int, help="stop after this many tokens (a trial)")
    p.add_argument("--no-lm", action="store_true", help="skip the KenLM model")
    p.add_argument("--lm-only", action="store_true",
                   help="only (re)train the KenLM model from the saved tokens")
    p.add_argument("--order", type=int, default=3, help="KenLM order (paper: 3)")
    p.add_argument("--lm-memory", default="50%", help="memory for lmplz's sort (-S)")
    p.add_argument("--kenlm-bin", help="folder with lmplz and build_binary "
                                       "(default: AII_KENLM_BIN or the PATH)")
    p.add_argument("--tmp-dir", help="lmplz's temporary files (default: in the reference)")
    p.add_argument("--delete-tokens", action="store_true",
                   help="delete tokens.txt.zst once the model is built")
    p.add_argument("--force", action="store_true", help="rebuild from scratch")
    p.add_argument("--dry-run", action="store_true", help="say what would be done")
    p.add_argument("--count-table", help=argparse.SUPPRESS)
    p.add_argument("--out", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_build_reference)
    p = with_cfg(sub.add_parser("judge-validate"))
    p.add_argument("--out", default="results/judge_validate")
    p.add_argument("--limit", type=int, default=None, help="judge at most this many items")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_judge_validate)
    p = sub.add_parser("plot", help="draw the paper-style figures for a finished run")
    p.add_argument("out_dir", nargs="?", help="the run's output folder (or give -c CONFIG)")
    p.add_argument("-c", "--config", default=None)
    p.add_argument("--by", default=None,
                   help="the group column down each panel (default: the first, e.g. model)")
    p.set_defaults(fn=cmd_plot)
    p = sub.add_parser("sample")
    p.add_argument("--out", default="results/sample")
    p.set_defaults(fn=cmd_sample)
    a = ap.parse_args(argv)
    if getattr(a, "config", None) is None and a.cmd in ("run", "estimate", "status", "merge",
                                                         "summary", "judge-validate"):
        a.config = None
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
