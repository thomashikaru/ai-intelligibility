"""The figures draw from summary and round-trip tables of any shape: one or several
registers, paper model keys or other group names, missing measures."""
import numpy as np
import pandas as pd

from ai_intelligibility import plots as P


def _tables():
    rng = np.random.default_rng(0)
    rows, con = [], []
    for reg in ("chat", "essay"):
        for g in ("opus-5-5", "students", "a much longer group name"):
            for m in ("dependency_length", "noun_stacks", "denominal_verbs"):
                if m == "denominal_verbs" and reg == "chat":
                    continue                       # not measured in one block
                v = float(rng.uniform(1, 3))
                rows.append({"register": reg, "group": g, "version": "original",
                             "measure": m, "label": m, "units": "", "value": v,
                             "ci_lo": v - 0.3, "ci_hi": v + 0.3})
                con.append({"register": reg, "group": g, "version": "rt:nllb:deu_Latn",
                            "measure": m, "label": m, "original": v,
                            "round_trip": v * rng.uniform(0.6, 1.2),
                            "p_bh": float(rng.uniform(0, 0.1))})
    return pd.DataFrame(rows), pd.DataFrame(con)


def test_figures_draw(tmp_path):
    plt = P._style()
    summ, con = _tables()
    files = P.plot_original(plt, summ, "group", "register", tmp_path / "original")
    files += P.plot_round_trip(plt, con, "rt:nllb:deu_Latn", "group", "register",
                               tmp_path / "rt")
    files += P.plot_original(plt, summ[summ["register"] == "chat"], None, None,
                             tmp_path / "one_block")
    assert all(f.exists() and f.stat().st_size > 1000 for f in files)
    assert {f.suffix for f in files} == {".png", ".pdf"}
    assert P._version_title("rt:nllb:deu_Latn") == "round trip via German (NLLB-200)"
    assert P._stars(0.004) == "**" and P._stars(float("nan")) == ""
