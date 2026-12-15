import json

import pandas as pd

from ai_intelligibility.config import DataSpec
from ai_intelligibility.io.readers import read_documents, turn_final_replies


def test_turn_final_replies_anthropic_shape():
    msgs = [
        {"role": "user", "content": "fix the bug"},
        {"role": "assistant", "content": [{"type": "text", "text": "Let me look."},
                                          {"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Fixed it."}]},
        {"role": "user", "content": "thanks; now docs"},
        {"role": "assistant", "content": [{"type": "text", "text": "Writing."},
                                          {"type": "tool_use", "id": "u", "name": "x", "input": {}}]},
    ]
    assert turn_final_replies(msgs) == [(0, "Fixed it.")]   # turn 1 ends on a tool call


def test_turn_final_replies_openai_shape():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]},
            {"role": "tool", "content": "r"},
            {"role": "assistant", "content": "Done."}]
    assert turn_final_replies(msgs) == [(0, "Done.")]


def test_chat_jsonl(tmp_path):
    p = tmp_path / "c.jsonl"
    rows = [{"id": "c1", "model": "m", "messages": [{"role": "user", "content": "q"},
                                                    {"role": "assistant", "content": "A."}]}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    docs = read_documents(DataSpec(kind="chat_jsonl", path=str(p), register="chat",
                                   conversation_id_col="id", group_cols=["model"]))
    assert [(d.doc_id, d.text, d.meta["model"]) for d in docs] == [("c1:t0", "A.", "m")]


def test_table_and_text_dir(tmp_path):
    pd.DataFrame({"id": ["a", "b"], "text": ["One.", "Two."], "g": [1, 2]}).to_csv(
        tmp_path / "t.csv", index=False)
    docs = read_documents(DataSpec(kind="table", path=str(tmp_path / "t.csv"), id_col="id",
                                   group_cols=["g"], register="general"))
    assert [d.doc_id for d in docs] == ["a", "b"]
    (tmp_path / "d" / "modelA").mkdir(parents=True)
    (tmp_path / "d" / "modelA" / "x.md").write_text("# Title\n\nText here.")
    docs = read_documents(DataSpec(kind="text_dir", path=str(tmp_path / "d"),
                                   register="essay", group_from_path=["model"]))
    assert docs[0].meta == {"model": "modelA"}
