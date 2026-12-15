"""Readers: a `DataSpec` -> a list of `Document`s.

| kind         | reads                                                              |
|--------------|--------------------------------------------------------------------|
| `table`      | .csv, .tsv, .jsonl, .json, .parquet (a file or a glob)             |
| `text_dir`   | a folder of .txt / .md files, one document each                    |
| `chat_jsonl` | one conversation per line, as a `messages` list; keeps the         |
|              | turn-final reply of each assistant turn                            |
| `hf_dataset` | a Hugging Face dataset (needs the `datasets` package)              |
| `sample`     | the small sample of the paper's corpus that comes with the package |
| `python`     | documents passed to `run(cfg, documents=...)`                      |

Every reader checks its column mapping before anything is parsed, and fails with a
message naming the file and the row.
"""
from __future__ import annotations

import glob as _glob
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..config import DataSpec


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    register: str
    meta: dict = field(default_factory=dict)       # grouping columns
    headings: tuple = ()                           # section-heading lines (optional)
    mask_spans: tuple = ()                         # masked character ranges (optional)


REGISTERS = ("chat", "code", "essay", "general")


def _files(path: str) -> list[Path]:
    p = Path(path).expanduser()
    if p.exists() and p.is_file():
        return [p]
    hits = sorted(Path(x) for x in _glob.glob(str(p), recursive=True))
    files = [h for h in hits if h.is_file()]
    if not files:
        raise FileNotFoundError(f"no files match {path}")
    return files


def read_table(path: str) -> pd.DataFrame:
    frames = []
    for f in _files(path):
        suf = "".join(f.suffixes[-2:]) if f.suffix == ".gz" else f.suffix
        if suf in (".parquet", ".pq"):
            frames.append(pd.read_parquet(f))
        elif suf in (".csv",):
            frames.append(pd.read_csv(f))
        elif suf in (".tsv",):
            frames.append(pd.read_csv(f, sep="\t"))
        elif suf in (".jsonl", ".jsonl.gz", ".ndjson"):
            frames.append(pd.read_json(f, lines=True))
        elif suf in (".json",):
            frames.append(pd.read_json(f))
        else:
            raise ValueError(f"{f}: unsupported table format {suf!r} (csv, tsv, jsonl, "
                             "json or parquet)")
    return pd.concat(frames, ignore_index=True)


def _register_of(spec: DataSpec, row: dict, where: str) -> str:
    reg = row.get(spec.register_col) if spec.register_col else spec.register
    if reg not in REGISTERS:
        raise ValueError(f"{where}: register {reg!r} is not one of {REGISTERS}")
    return reg


def _listish(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ()
    if isinstance(v, str):
        v = v.strip()
        return tuple(json.loads(v)) if v else ()
    return tuple(tuple(x) if isinstance(x, (list, tuple)) or hasattr(x, "tolist") else x
                 for x in (v.tolist() if hasattr(v, "tolist") else v))


def docs_from_frame(df: pd.DataFrame, spec: DataSpec, where: str) -> list[Document]:
    need = [spec.text_col] + ([spec.id_col] if spec.id_col else []) + spec.group_cols \
        + [c for c in (spec.register_col, spec.cluster_col, spec.strata_col,
                       spec.headings_col, spec.mask_spans_col) if c]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"{where}: missing column(s) {missing}; columns are "
                       f"{list(df.columns)}")
    docs = []
    seen = set()
    for i, row in enumerate(df.to_dict("records")):
        doc_id = str(row[spec.id_col]) if spec.id_col else str(i)
        if doc_id in seen:
            raise ValueError(f"{where}: duplicate document id {doc_id!r} (row {i})")
        seen.add(doc_id)
        text = row[spec.text_col]
        if not isinstance(text, str):
            raise ValueError(f"{where}: row {i} ({doc_id}) has no text")
        meta = {c: row[c] for c in spec.group_cols}
        for c in (spec.cluster_col, spec.strata_col):
            if c:
                meta[c] = row[c]
        docs.append(Document(
            doc_id=doc_id, text=text, register=_register_of(spec, row, f"{where} row {i}"),
            meta=meta,
            headings=_listish(row.get(spec.headings_col)) if spec.headings_col else (),
            mask_spans=_listish(row.get(spec.mask_spans_col)) if spec.mask_spans_col else ()))
    return docs


def read_text_dir(spec: DataSpec) -> list[Document]:
    root = Path(spec.path).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"data.path {root} is not a folder")
    docs = []
    for f in sorted(root.glob(spec.glob)):
        if not f.is_file() or f.suffix.lower() not in (".txt", ".md", ".markdown"):
            continue
        rel = f.relative_to(root)
        parts = rel.parts[:-1]
        meta = {name: (parts[k] if k < len(parts) else "")
                for k, name in enumerate(spec.group_from_path)}
        docs.append(Document(doc_id=str(rel), text=f.read_text(encoding="utf-8"),
                             register=spec.register or "general", meta=meta))
    if not docs:
        raise FileNotFoundError(f"no .txt or .md files under {root} matching {spec.glob}")
    return docs


# --------------------------------------------------------------------------------------
# Chat transcripts
# --------------------------------------------------------------------------------------

def _blocks(content) -> list[dict]:
    """A message's content as a list of blocks (Anthropic style), from either API shape."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for b in content:
        if isinstance(b, str):
            out.append({"type": "text", "text": b})
        elif isinstance(b, dict):
            t = b.get("type", "text")
            if t in ("text", "output_text"):
                out.append({"type": "text", "text": b.get("text", "")})
            elif t in ("tool_use", "tool_call", "function_call", "server_tool_use"):
                out.append({"type": "tool_use"})
            elif t in ("tool_result",):
                out.append({"type": "tool_result"})
    return out


def turn_final_replies(messages: list[dict], role: str = "assistant") -> list[tuple[int, str]]:
    """(turn index, reply) for each turn of a conversation that ends on prose.

    A turn starts at a user message and runs to the next one. Its turn-final reply is
    the last text block of the turn, provided the turn's last block is text: a turn that
    ends on a tool call (or a tool result) has no reply, because any text before the
    call is narration, not a reply. Tool calls in the OpenAI shape (`tool_calls` on an
    assistant message, `role: tool` results) are understood too."""
    out: list[tuple[int, str]] = []
    turn = -1
    last: list[dict] = []

    def close():
        if turn >= 0 and last and last[-1]["type"] == "text" and last[-1]["text"].strip():
            out.append((turn, last[-1]["text"]))

    for m in messages:
        r = m.get("role")
        blocks = _blocks(m.get("content"))
        if r == "user" and not any(b["type"] == "tool_result" for b in blocks) and \
                any(b["type"] == "text" and b["text"].strip() for b in blocks):
            close()
            turn += 1
            last = []
            continue
        if r == role:
            last.extend(b for b in blocks if b["type"] in ("text", "tool_use"))
            if m.get("tool_calls") or m.get("function_call"):
                last.append({"type": "tool_use"})
        elif r in ("tool", "function") or any(b["type"] == "tool_result" for b in blocks):
            last.append({"type": "tool_result"})
    close()
    return out


def read_chat_jsonl(spec: DataSpec) -> list[Document]:
    docs = []
    for f in _files(spec.path):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            msgs = rec.get(spec.messages_col) if isinstance(rec, dict) else rec
            if not isinstance(msgs, list):
                raise ValueError(f"{f} line {n + 1}: no {spec.messages_col!r} list")
            conv = str(rec.get(spec.conversation_id_col) if spec.conversation_id_col
                       else f"{f.stem}:{n}")
            meta = {c: rec.get(c) for c in spec.group_cols}
            reg = _register_of(spec, rec, f"{f} line {n + 1}")
            for turn, text in turn_final_replies(msgs, spec.role):
                docs.append(Document(doc_id=f"{conv}:t{turn}", text=text, register=reg,
                                     meta={**meta, "conversation_id": conv,
                                           "turn_idx": turn}))
    if not docs:
        raise ValueError(f"{spec.path}: no turn-final replies found")
    return docs


def read_hf_dataset(spec: DataSpec) -> list[Document]:
    try:
        import datasets
    except ImportError as e:
        raise ImportError("data.kind='hf_dataset' needs the `datasets` package: "
                          "pip install 'ai-intelligibility[hf]'") from e
    ds = datasets.load_dataset(spec.dataset, spec.dataset_config, split=spec.split)
    return docs_from_frame(ds.to_pandas(), spec, f"{spec.dataset}[{spec.split}]")


def read_sample(spec: DataSpec) -> list[Document]:
    from ..sample import load_sample_documents
    return [d for d in load_sample_documents() if d.register in spec.sample_settings]


def read_documents(spec: DataSpec, documents: Iterable | None = None) -> list[Document]:
    if spec.kind == "python":
        if documents is None:
            raise ValueError("data.kind='python' needs documents passed to run()")
        return list(coerce_documents(documents, spec))
    if documents is not None:
        raise ValueError("documents were passed to run() but data.kind is "
                         f"{spec.kind!r}; use data.kind='python'")
    if spec.kind == "table":
        return docs_from_frame(read_table(spec.path), spec, spec.path)
    if spec.kind == "text_dir":
        return read_text_dir(spec)
    if spec.kind == "chat_jsonl":
        return read_chat_jsonl(spec)
    if spec.kind == "hf_dataset":
        return read_hf_dataset(spec)
    if spec.kind == "sample":
        return read_sample(spec)
    raise ValueError(f"unknown data.kind {spec.kind!r}")


def coerce_documents(items: Iterable, spec: DataSpec) -> Iterable[Document]:
    for i, it in enumerate(items):
        if isinstance(it, Document):
            yield it
        elif isinstance(it, str):
            yield Document(doc_id=str(i), text=it, register=spec.register or "general")
        elif isinstance(it, dict):
            yield from docs_from_frame(pd.DataFrame([it]).assign(
                **({} if spec.id_col else {"_id": str(i)})),
                spec.model_copy(update={"id_col": spec.id_col or "_id",
                                        "register": spec.register or "general"}),
                f"document {i}")
        else:
            raise TypeError(f"document {i}: a Document, a dict or a string, not "
                            f"{type(it).__name__}")
