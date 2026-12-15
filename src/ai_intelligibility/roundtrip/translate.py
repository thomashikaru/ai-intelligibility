"""Round-trip translation: English -> pivot language -> English, one sentence at a time.

Two translators, with the paper's settings:

* `nllb`: facebook/nllb-200-3.3B, beam search with 4 beams, bfloat16. Inputs longer
  than 512 translator tokens are truncated (and flagged).
* `tgemma`: google/translategemma-4b-it at a pinned revision, the model card's
  translation template, greedy decoding, float32 (in bfloat16 its greedy output
  depended on which batch a sentence fell in). The model is gated on Hugging Face:
  accept its terms and log in with `huggingface-cli login` first; the toolkit never
  handles a Hugging Face token itself.

Every sentence is translated on its own, with no context, and decoding is
deterministic, so a sentence's round trip does not depend on its neighbours.
`translate_sentences` works through a sentence table in chunks and writes each chunk
as soon as it is done, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

from .languages import ENGLISH, TGEMMA_CODES, check_pivot

MODELS = {"nllb": "facebook/nllb-200-3.3B", "tgemma": "google/translategemma-4b-it"}
REVISION = {"tgemma": "10042cb0e6e7fdce748996a71dc3dc432a4e0c89"}
BEAMS = {"nllb": 4, "tgemma": 1}
DTYPE = {"nllb": "bfloat16", "tgemma": "float32"}
BATCH_TOKENS = {"nllb": 24000, "tgemma": 6000}
TG_LANG = TGEMMA_CODES
TG_MAX_BATCH = 48
ENG = ENGLISH
CHUNK = 2000
MAX_IN = 512          # translator tokens; longer NLLB inputs are truncated and flagged
LONG = 256            # flag: NLLB quality degrades on long inputs
RATIO = (0.5, 2.0)    # flag: back/source length ratio outside this band
# A stand-in X between quote marks of any common script ("X", „X“, «X», 「X」, 《X》...).
_QUOTES = "\"'“”‘’„‚«»‹›「」『』《》〈〉＂"
QUOTED_X = re.compile(f"[{_QUOTES}]X[{_QUOTES}]")


def device_for(device: str = "auto") -> str:
    import torch
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# TranslateGemma needs transformers 4.50 or later; the paper's parser (spacy-transformers
# 1.3) needs an earlier one, so the two cannot share an environment. The translate stage
# does not load the parser, so it can run on its own with a newer transformers.
TGEMMA_ENV_HELP = (
    "TranslateGemma needs transformers 4.50 or later (installed: {version}), and the "
    "paper's parser needs an earlier one, so translate in a separate step:\n"
    "  uv run --with 'transformers>=4.50,<5' ai-intelligibility run -c CONFIG "
    "--until translate\n"
    "then run as usual; the saved translations are reused. Without uv, run the first "
    "command in a second environment with transformers>=4.50 installed. See "
    "docs/round_trip.md.")


def load(name: str, device: str, dtype: str | None = None):
    import torch
    from transformers import AutoTokenizer

    dtype = dtype or DTYPE[name]
    if name == "tgemma":
        try:
            from transformers import AutoConfig, Gemma3ForConditionalGeneration
        except ImportError:
            import transformers
            raise RuntimeError(TGEMMA_ENV_HELP.format(version=transformers.__version__)
                               ) from None

        tok = AutoTokenizer.from_pretrained(MODELS[name], revision=REVISION[name])
        tok.padding_side = "left"
        cfg = AutoConfig.from_pretrained(MODELS[name], revision=REVISION[name])
        # The model's config gives the scaling of its full-attention layers as
        # `rope_parameters` (factor 8, linear). Some transformers versions read
        # `rope_scaling` instead, find null, and run those layers unscaled without a
        # warning; copying it over makes them agree with versions that read the key.
        text = cfg.text_config
        if hasattr(text, "rope_scaling") and text.rope_scaling is None and \
                getattr(text, "rope_parameters", None):
            text.rope_scaling = dict(text.rope_parameters["full_attention"])
        model = Gemma3ForConditionalGeneration.from_pretrained(
            MODELS[name], revision=REVISION[name], config=cfg,
            torch_dtype=getattr(torch, dtype))
        return tok, model.to(device).eval()
    from transformers import AutoModelForSeq2SeqLM

    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForSeq2SeqLM.from_pretrained(MODELS[name],
                                                  torch_dtype=getattr(torch, dtype))
    return tok, model.to(device).eval()


def n_tokens(name: str, tok, text: str) -> int:
    return len(tok(text, add_special_tokens=name == "nllb")["input_ids"])


def translate_tgemma(tok, model, texts: list[str], src: str, tgt: str,
                     max_batch_tokens: int) -> tuple[list[str], list[int], list[bool]]:
    """TranslateGemma: one user turn per sentence under the model's own template,
    greedy. Returns outputs, input token counts, and whether the output hit the cap."""
    import torch

    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "source_lang_code": TG_LANG[src],
                                       "target_lang_code": TG_LANG[tgt], "text": t}]}],
        tokenize=False, add_generation_prompt=True) for t in texts]
    lens = [n_tokens("tgemma", tok, t) for t in texts]
    plens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: -plens[i])
    out: list[str | None] = [None] * len(texts)
    capped = [False] * len(texts)
    i = 0
    while i < len(order):
        # A batch holds prompts of one length only, so nothing is padded.
        n = max(1, min(TG_MAX_BATCH, max_batch_tokens // plens[order[i]]))
        idx = [j for j in order[i:i + n] if plens[j] == plens[order[i]]]
        n = len(idx)
        cap = 3 * max(lens[j] for j in idx) + 32
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=False, top_k=None, top_p=None,
                                 max_new_tokens=cap, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j, row, s in zip(idx, new, tok.batch_decode(new, skip_special_tokens=True)):
            out[j] = s
            capped[j] = bool(row.shape[0] >= cap and row[-1].item() != tok.pad_token_id
                             and row[-1].item() not in (1, 106))
        i += n
    return out, lens, capped


def translate_nllb(tok, model, texts: list[str], src: str, tgt: str, beams: int,
                   max_batch_tokens: int) -> tuple[list[str], list[int]]:
    """NLLB: translate `texts`; returns outputs and input token counts, in input order."""
    import torch

    tok.src_lang = src
    lens = [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: -lens[i])
    out: list[str | None] = [None] * len(texts)
    bos = tok.convert_tokens_to_ids(tgt)
    i = 0
    while i < len(order):
        width = min(lens[order[i]], MAX_IN)
        n = max(1, min(128, max_batch_tokens // (width * beams)))
        idx = order[i:i + n]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_IN).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=beams,
                                 do_sample=False, max_new_tokens=2 * width + 16)
        for j, s in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[j] = s
        i += n
    return out, lens


def translate_sentences(sents: pd.DataFrame, translator: str, pivot: str, out_dir: Path,
                        device: str = "auto", batch_tokens: int | None = None,
                        beams: int | None = None, dtype: str | None = None,
                        log=print) -> pd.DataFrame:
    """Round-trip every sentence of a sentence table; resumable by chunk.

    Returns one row per sentence: the keys, `pivot`, `back` (the raw back-translation),
    token counts and quality flags."""
    if translator not in MODELS:
        raise ValueError(f"translator {translator!r}: one of {sorted(MODELS)}")
    check_pivot(translator, pivot)
    beams = beams or BEAMS[translator]
    if translator == "tgemma" and beams != 1:
        raise ValueError("tgemma decodes greedily (beams = 1)")
    batch_tokens = batch_tokens or BATCH_TOKENS[translator]
    out_dir = Path(out_dir)
    chunks = out_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    src = sents.reset_index(drop=True)
    src = src.assign(src_idx=range(len(src)))
    todo = [c for c in range(0, len(src), CHUNK)
            if not (chunks / f"{c // CHUNK:04d}.parquet").exists()]
    if todo:
        dev = device_for(device)
        tok, model = load(translator, dev, dtype)
        log(f"  {MODELS[translator]} on {dev}: {len(src):,} sentences via {pivot}, "
            f"{len(todo)} chunk(s) to do")
        for c in todo:
            path = chunks / f"{c // CHUNK:04d}.parquet"
            part = src.iloc[c:c + CHUNK]
            t0 = time.time()
            texts = part["text"].tolist()
            if translator == "tgemma":
                piv, n_src, cap1 = translate_tgemma(tok, model, texts, ENG, pivot, batch_tokens)
                back, n_piv, cap2 = translate_tgemma(tok, model, piv, pivot, ENG, batch_tokens)
            else:
                piv, n_src = translate_nllb(tok, model, texts, ENG, pivot, beams, batch_tokens)
                back, n_piv = translate_nllb(tok, model, piv, pivot, ENG, beams, batch_tokens)
            n_back = [n_tokens(translator, tok, t) for t in back]
            df = pd.DataFrame({"src_idx": part["src_idx"].to_numpy(), "pivot": piv,
                               "back": back, "n_src_tok": n_src, "n_pivot_tok": n_piv,
                               "n_back_tok": n_back, "device": dev})
            if translator == "tgemma":
                df["flag_cap"] = [x or y for x, y in zip(cap1, cap2)]
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.rename(path)
            dt = time.time() - t0
            log(f"  chunk {c // CHUNK:04d}: {len(part)} sentences in {dt:.0f}s")
    parts = sorted(chunks.glob("*.parquet"))
    tr = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    if not (tr["src_idx"].is_unique and set(tr["src_idx"]) == set(src["src_idx"])):
        raise RuntimeError(f"{out_dir}: chunks do not cover the sentence table; delete "
                           "the folder and run again")
    df = src.merge(tr, on="src_idx", validate="one_to_one").sort_values("src_idx")
    return add_flags(df)


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    ratio = df["n_back_tok"] / df["n_src_tok"].where(df["n_src_tok"] > 0)
    df = df.copy()
    df["flag_long"] = df["n_src_tok"] > LONG
    df["flag_truncated"] = df["n_src_tok"] > MAX_IN
    df["flag_ratio"] = (ratio < RATIO[0]) | (ratio > RATIO[1])
    df["flag_empty"] = df["back"].str.strip() == ""
    df["flag_multiline"] = df["back"].str.strip().str.contains("\n")
    df["flag_quoted_x"] = df["back"].str.contains(QUOTED_X) & \
        (df["placeholders"].map(lambda p: len(p) if p is not None else 0) > 0)
    return df


def model_revision(translator: str) -> str | None:
    """The Hugging Face commit the translator was loaded from, for the manifest."""
    if translator in REVISION:
        return REVISION[translator]
    try:
        from huggingface_hub import scan_cache_dir
        revs = [r.commit_hash for repo in scan_cache_dir().repos
                if repo.repo_id == MODELS[translator] for r in repo.revisions]
        return ",".join(revs) or None
    except Exception:  # noqa: BLE001
        return None
