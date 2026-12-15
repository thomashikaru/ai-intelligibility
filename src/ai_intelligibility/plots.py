"""Figures in the paper's style, drawn from a run's output folder.

Two kinds, each as PNG and PDF under `<output_dir>/figures/`:

* `original.{png,pdf}`: every measure's pooled value per group (filled diamond) with
  its 95% cluster-bootstrap interval, as in the paper's headline figures.
* `round_trip_<translator>_<pivot>.{png,pdf}`, one per round trip: the original's value
  (filled diamond) and the round trip's (open circle) per group, joined by a segment
  coloured by which is greater, with stars for the paired test of the difference
  (Benjamini-Hochberg adjusted over every test in the figure), as in the paper's
  round-trip figures. Sentences whose round trip loops are left out of both versions.

Layout, as in the paper: measures across, one panel each with its own x-axis; the groups
(e.g. models) down each panel; one block of rows per register when a run has several,
since registers are measured against different references and never pooled. The page is
6.3 inches wide (a two-column paper's text width) and type is sized to print at that
width. `figures/figure_values.csv` holds every value drawn.

    ai-intelligibility plot results/my_study [--by model]

`run` calls this at the end of every run unless `plots: false` is set in the config.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

WIDTH = 6.3                        # inches: ACL text width, as in the paper
FORMATS = (".png", ".pdf")
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#ffffff"
GRID, BASELINE, MUTED = "#e1e0d9", "#c3c2b7", "#898781"
HIGHER, LOWER = "#D01C8B", "#6B8E00"   # round trip above / below the original
PAD_FRAC = 0.055                   # blank margin either side of a panel's data

# The paper's model colours and short names, used when a group value is one of its
# model keys; any other group is drawn in the secondary ink and labelled as it is.
MODEL_COLORS = {
    "sonnet-5": "#fb7744", "opus-5": "#da5821", "opus-5-5": "#b43f01", "fable-5": "#892e01",
    "gpt-5-6-luna": "#86b6ef", "gpt-5-6-terra": "#5598e7", "gpt-5-6-sol": "#2a78d6",
    "glm-5": "#4a3aa7", "kimi-k2-5": "#1baf7a",
    "llama-3-1-8b-base": "#e07ab8", "llama-3-1-8b-instruct": "#a8327f",
    "olmo-3-7b-base": "#c9a227", "olmo-3-7b-instruct": "#977609", "olmo-3-7b-think": "#6b5406",
    "gemini-4-hydrogen": "#9bd8e4", "gemini-4-neon": "#2a9db4", "gemini-4-argon": "#0a5566",
    "gemini-4-carbon": "#063f4c", "human-sample": "#52514e",
}
MODEL_LABEL = {
    "sonnet-5": "Sonnet", "opus-5": "Opus 5", "opus-5-5": "Opus 5.5", "fable-5": "Fable",
    "gpt-5-6-sol": "Sol", "gpt-5-6-terra": "Terra", "gpt-5-6-luna": "Luna", "glm-5": "GLM",
    "kimi-k2-5": "Kimi", "llama-3-1-8b-base": "Llama base",
    "llama-3-1-8b-instruct": "Llama Inst.", "olmo-3-7b-base": "Olmo base",
    "olmo-3-7b-instruct": "Olmo Inst.", "olmo-3-7b-think": "Olmo Think",
    "gemini-4-hydrogen": "Hydrogen", "gemini-4-neon": "Neon", "gemini-4-argon": "Argon",
    "gemini-4-carbon": "Carbon", "human-sample": "Human",
}
MODEL_ORDER = list(MODEL_COLORS)
# Column headers: (name, units), the paper's wording.
HEADERS = {
    "object_relatives_full": ("object relatives,\nwith relativizer", "per 1k words"),
    "object_relatives_reduced": ("object relatives,\nno relativizer", "per 1k words"),
    "denominal_verbs": ("denominal\nverbs", "per 1k sentences"),
    "animate_verb_inanimate_subject": ("animate verbs,\ninanimate subj.", "per 1k sentences"),
    "dependency_length": ("dependency\nlength", "words, standardized"),
    "noun_stacks": ("stacked\nnouns", "per 1k words"),
    "unattested_bigrams": ("unattested\nword pairs", "per 1k pairs"),
    "ngram_perplexity": ("n-gram\nperplexity", "trigram model"),
}
MEASURE_ORDER = list(HEADERS)
REGISTER_LABEL = {"chat": "chat", "code": "coding", "essay": "essays", "general": "general"}
LANGUAGE = {"jpn_Jpan": "Japanese", "rus_Cyrl": "Russian", "deu_Latn": "German",
            "fra_Latn": "French", "spa_Latn": "Spanish", "zho_Hans": "Chinese",
            "kor_Hang": "Korean", "arb_Arab": "Arabic", "hin_Deva": "Hindi"}
TRANSLATOR = {"nllb": "NLLB-200", "tgemma": "TranslateGemma"}
STARS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))

# Sizes, in inches and points, from the paper's combined figures.
ROW_IN, BLOCK_PAD, HEAD, LEGEND, FOOT, RIGHT, WSPACE = 1.02 / 9, 0.2, 0.42, 0.2, 0.06, 0.12, 0.22
# Measures whose axis starts at zero (rates); the others start near their data.
FROM_ZERO = set(MEASURE_ORDER) - {"dependency_length", "ngram_perplexity"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.5, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.labelcolor": INK2,
        "pdf.fonttype": 42, "ps.fonttype": 42,   # embedded TrueType, searchable
    })
    return plt


def _stars(p: float) -> str:
    return next((s for cut, s in STARS if p < cut), "") if np.isfinite(p) else ""


def _label(group) -> str:
    return MODEL_LABEL.get(str(group), str(group))


def _order(values) -> list:
    vals = list(dict.fromkeys(values))
    known = [m for m in MODEL_ORDER if m in vals]
    return known + sorted((v for v in vals if v not in known), key=str)


def _version_title(version: str) -> str:
    _, translator, pivot = version.split(":")
    return (f"round trip via {LANGUAGE.get(pivot, pivot)} "
            f"({TRANSLATOR.get(translator, translator)})")


def _grid(plt, table: pd.DataFrame, measures: list[str], blocks: list, rows_of: dict,
          draw_cell, legend_handles, title: str | None = None):
    """The paper's grid: measures across, blocks of rows stacked. `draw_cell(ax, measure,
    block, row, y)` draws one row of one panel and returns the x values it used."""
    name_room = 0.12 if max((len(_label(r)) for rs in rows_of.values() for r in rs),
                            default=0) > 8 else 0.0
    left = 0.62 + name_room
    heights = {b: ROW_IN * max(len(rows_of[b]), 1) for b in blocks}
    head = HEAD + (0.16 if title else 0.0)
    n = len(measures)
    # The legend wraps onto more lines when there are fewer than four panels.
    ncol = len(legend_handles) if n >= 4 else max(1, min(len(legend_handles), n))
    legend_h = LEGEND + 0.15 * (int(np.ceil(len(legend_handles) / ncol)) - 1)
    height = head + legend_h + sum(heights.values()) + len(blocks) * BLOCK_PAD + FOOT
    # Panels are no wider than in a four-measure grid; fewer measures, a narrower page.
    ax_w = (WIDTH - left - RIGHT) / (max(n, 4) + WSPACE * (max(n, 4) - 1))
    width = left + RIGHT + ax_w * (n + WSPACE * (n - 1))
    fig = plt.figure(figsize=(width, height))
    top = height - head - legend_h
    first_row = []
    for b_i, block in enumerate(blocks):
        rows = rows_of[block]
        ys = {r: len(rows) - 1 - i for i, r in enumerate(rows)}
        bottom = top - heights[block]
        for c, m in enumerate(measures):
            ax = fig.add_axes(((left + c * ax_w * (1 + WSPACE)) / width, bottom / height,
                               ax_w / width, heights[block] / height))
            drawn = []
            for r, y in ys.items():
                drawn += [v for v in draw_cell(ax, m, block, r, y) if np.isfinite(v)]
            ax.set_ylim(-0.7, len(ys) - 0.3)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelsize=5, length=2, pad=1.5)
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
            ax.grid(True, axis="x")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if not drawn:
                ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center",
                        va="center", fontsize=5, color=MUTED)
                ax.set_xticks([])
                ax.grid(False)
            else:
                lo, hi = min(drawn), max(drawn)
                if m in FROM_ZERO and lo >= 0:
                    lo = 0.0
                pad = PAD_FRAC * (hi - lo) or max(abs(hi), 1.0) * PAD_FRAC
                ax.set_xlim(0.0 if m in FROM_ZERO and lo == 0 else lo - pad, hi + pad)
            if c == 0:
                ax.set_yticks(list(ys.values()), [_label(r) for r in ys], fontsize=5.5)
                if block is not None:
                    ax.set_ylabel(REGISTER_LABEL.get(block, str(block)), fontsize=7, color=INK)
                    ax.yaxis.set_label_coords((0.14 - left) / ax_w, 0.5)
            else:
                ax.set_yticks(list(ys.values()), [""] * len(ys))
            if b_i == 0:
                first_row.append(ax)
        top = bottom - BLOCK_PAD
    for ax, m in zip(first_row, measures):
        pos = ax.get_position()
        name, units = HEADERS.get(m, (table.loc[table["measure"] == m, "label"].iloc[0], ""))
        x = (pos.x0 + pos.x1) / 2
        fig.text(x, pos.y1 + 0.14 / height, name, ha="center", va="bottom", fontsize=6,
                 color=INK, linespacing=1.05)
        fig.text(x, pos.y1 + 0.04 / height, units, ha="center", va="bottom", fontsize=5,
                 color=INK2)
    if title:
        fig.text(0.01, 1 - 0.04 / height, title, ha="left", va="top", fontsize=7, color=INK)
    fig.legend(handles=legend_handles, loc="upper center", ncol=ncol,
               frameon=False, fontsize=5.5, handlelength=1.4, columnspacing=1.2,
               handletextpad=0.4,
               bbox_to_anchor=(0.5, 1 - (0.01 + (0.16 if title else 0.0)) / height))
    return fig


def _save(plt, fig, path: Path) -> list[Path]:
    out = []
    for ext in FORMATS:
        fig.savefig(path.with_suffix(ext), dpi=300)
        out.append(path.with_suffix(ext))
    plt.close(fig)
    return out


def _layout(table: pd.DataFrame, row_col: str | None, block_col: str | None):
    measures = [m for m in MEASURE_ORDER if m in set(table["measure"])] + \
        sorted(set(table["measure"]) - set(MEASURE_ORDER))
    blocks = _order(table[block_col]) if block_col else [None]
    rows_of = {}
    for b in blocks:
        sub = table if block_col is None else table[table[block_col] == b]
        rows_of[b] = _order(sub[row_col]) if row_col else ["all"]
    return measures, blocks, rows_of


def _key(block_col, row_col, block, row):
    k = {}
    if block_col:
        k[block_col] = block
    if row_col:
        k[row_col] = row
    return k


def _cell(table: pd.DataFrame, measure: str, key: dict) -> pd.Series | None:
    m = table["measure"] == measure
    for c, v in key.items():
        m &= table[c] == v
    sub = table[m]
    return sub.iloc[0] if len(sub) else None


def plot_original(plt, summ: pd.DataFrame, row_col, block_col, path: Path) -> list[Path]:
    from matplotlib.lines import Line2D
    summ = summ[summ["value"].notna()]
    measures, blocks, rows_of = _layout(summ, row_col, block_col)

    def draw(ax, m, block, row, y):
        c = _cell(summ, m, _key(block_col, row_col, block, row))
        if c is None:
            return []
        col = MODEL_COLORS.get(str(row), INK2)
        v, lo, hi = c["value"], c["ci_lo"], c["ci_hi"]
        if np.isfinite(lo) and np.isfinite(hi):
            ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt="none", ecolor=col,
                        elinewidth=0.8, capsize=1.5, capthick=0.6, zorder=2)
        ax.plot([v], [y], marker="D", ms=2.8, ls="none", color=col,
                markeredgecolor=SURFACE, markeredgewidth=0.4, zorder=3, clip_on=False)
        return [v, lo, hi]

    handles = [
        Line2D([], [], ls="none", marker="D", ms=3.2, color=INK2, markeredgecolor=SURFACE,
               markeredgewidth=0.4, label="pooled value"),
        Line2D([], [], color=INK2, lw=0.8, label="95% interval (whole conversations or "
               "documents resampled)"),
    ]
    fig = _grid(plt, summ, measures, blocks, rows_of, draw, handles)
    return _save(plt, fig, path)


def plot_round_trip(plt, con: pd.DataFrame, version: str, row_col, block_col,
                    path: Path) -> list[Path]:
    from matplotlib.lines import Line2D
    con = con[(con["version"] == version) & con["original"].notna() & con["round_trip"].notna()]
    measures, blocks, rows_of = _layout(con, row_col, block_col)

    def draw(ax, m, block, row, y):
        c = _cell(con, m, _key(block_col, row_col, block, row))
        if c is None:
            return []
        o, r, col = c["original"], c["round_trip"], MODEL_COLORS.get(str(row), INK2)
        if r != o:
            ax.plot([o, r], [y, y], color=HIGHER if r > o else LOWER, lw=1.1,
                    solid_capstyle="butt", zorder=2)
        mark = _stars(c.get("p_bh", np.nan))
        if mark:
            ax.annotate(mark, ((o + r) / 2, y), xytext=(0, -0.3), textcoords="offset points",
                        ha="center", va="baseline", fontsize=5.5, color=INK, zorder=5,
                        annotation_clip=False)
        ax.plot([r], [y], marker="o", ms=2.7, ls="none", markerfacecolor=SURFACE,
                markeredgecolor=col, markeredgewidth=0.7, zorder=3, clip_on=False)
        ax.plot([o], [y], marker="D", ms=2.5, ls="none", color=col,
                markeredgecolor=SURFACE, markeredgewidth=0.4, zorder=4, clip_on=False)
        return [o, r]

    handles = [
        Line2D([], [], ls="none", marker="D", ms=3.2, color=INK2, markeredgecolor=SURFACE,
               markeredgewidth=0.4, label="original"),
        Line2D([], [], ls="none", marker="o", ms=3.4, markerfacecolor=SURFACE,
               markeredgecolor=INK2, markeredgewidth=0.7, label=_version_title(version)),
        Line2D([], [], color=HIGHER, lw=1.4, label="round trip higher"),
        Line2D([], [], color=LOWER, lw=1.4, label="round trip lower"),
        Line2D([], [], ls="none", label="* p < .05   ** p < .01   *** p < .001 (BH-adjusted)"),
    ]
    fig = _grid(plt, con, measures, blocks, rows_of, draw, handles)
    return _save(plt, fig, path)


def plot_run(out_dir: str | Path, by: str | None = None, log=print) -> list[Path]:
    """Draw every figure for the run in `out_dir`; `by` is the group column down each
    panel (default: the run's first group column, e.g. model). Returns the files."""
    from .result import Result
    plt = _style()
    out = Path(out_dir)
    res = Result.load(out)
    row_col = by or (res.group_cols[:1] or [None])[0]
    if row_col and row_col not in res.documents.columns:
        raise ValueError(f"--by {row_col!r}: not a document column "
                         f"(have: {', '.join(res.group_cols) or 'none'})")
    block_col = "register" if res.documents["register"].nunique() > 1 else None
    by_cols = [c for c in (block_col, row_col) if c]
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    written, values = [], []
    summ = res.summary(by=by_cols or None, version="original")
    written += plot_original(plt, summ, row_col, block_col, figdir / "original")
    values.append(summ.assign(figure="original"))
    rts = sorted(v for v in res.per_sentence["version"].unique() if v.startswith("rt:"))
    if rts:
        con = res.round_trip_contrast(by=by_cols or None, versions=rts)
        for v in rts:
            stem = "round_trip_" + v.split(":", 1)[1].replace(":", "_")
            written += plot_round_trip(plt, con, v, row_col, block_col, figdir / stem)
            values.append(con[con["version"] == v].assign(figure=stem))
    pd.concat(values, ignore_index=True).to_csv(figdir / "figure_values.csv", index=False)
    log(f"figures: {', '.join(p.name for p in written if p.suffix == '.png')} in {figdir}")
    return written
