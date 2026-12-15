"""`judge-validate`: how far does your judge agree with the paper's?

The sample includes `judge_validation.parquet`: candidates of both judged features, each
with the paper's judge answer (Jev 1.13.0, mean P(yes) over its passes). This runs the
configured judge on those items and reports agreement with Jev's decisions (P > 0.5):
accuracy, Cohen's kappa, precision and recall against Jev, and the rank correlation of
the probabilities.

Numbers from a different judge are not the paper's numbers. Report them together with
this agreement table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .judge import YES, JudgeItem
from .resources import package_data


def validation_items(limit: int | None = None, seed: int = 0) -> tuple[list[JudgeItem], pd.DataFrame]:
    t = pd.read_parquet(package_data("sample/judge_validation.parquet"))
    if limit is not None and limit < len(t):
        # Stratified: equal shares of each feature x Jev decision, so a small check still
        # sees both kinds of answer.
        t = (t.groupby(["feature", "jev_yes"], group_keys=False)
             .apply(lambda g: g.sample(min(len(g), max(1, limit // 4)), random_state=seed)))
    items = [JudgeItem(item_id=r.item_id, feature=r.feature, sentence=r.sentence,
                       marked=r.sentence_marked, target=r.text, lemma=r.lemma,
                       subject=r.subject_word or "") for r in t.itertuples(index=False)]
    return items, t.reset_index(drop=True)


def agreement(jev_yes: np.ndarray, mine_p: np.ndarray) -> dict:
    mine_yes = mine_p > YES
    a, b = jev_yes.astype(bool), mine_yes.astype(bool)
    n = len(a)
    tp = int((a & b).sum())
    tn = int((~a & ~b).sum())
    fp = int((~a & b).sum())
    fn = int((a & ~b).sum())
    acc = (tp + tn) / n if n else float("nan")
    pe = ((a.mean() * b.mean()) + ((1 - a.mean()) * (1 - b.mean()))) if n else float("nan")
    kappa = (acc - pe) / (1 - pe) if n and pe < 1 else float("nan")
    return {"n": n, "accuracy": acc, "kappa": kappa,
            "precision_vs_jev": tp / (tp + fp) if tp + fp else float("nan"),
            "recall_vs_jev": tp / (tp + fn) if tp + fn else float("nan"),
            "jev_yes": int(a.sum()), "judge_yes": int(b.sum()),
            "confusion": {"both_yes": tp, "both_no": tn, "judge_only_yes": fp,
                          "jev_only_yes": fn}}


def judge_validate(cfg, out_dir: str = "results/judge_validate", yes: bool = False,
                   limit: int | None = None, log=print) -> int:
    from .runner import Run
    run = Run(cfg.model_copy(update={"output_dir": out_dir}), log=log)
    judge = run.make_judge()
    if judge.name == "none":
        log("judge.provider is none: nothing to validate")
        return 1
    items, table = validation_items(limit)
    est = judge.estimate(items, 1)
    log(f"validating {judge.name} on {len(items):,} sample items: {est}")
    cap = cfg.judge.max_usd
    if not yes and (est.usd is None or cap is None or est.usd > cap):
        log("STOPPED: approve the cost with --yes or set judge.max_usd")
        return 3
    p = np.asarray(judge.judge(items, pass_name="v"), dtype=float)
    table["judge_p"] = p
    rows = []
    for feat, g in table.groupby("feature"):
        ok = np.isfinite(g["judge_p"].to_numpy())
        r = agreement(g["jev_yes"].to_numpy()[ok], g["judge_p"].to_numpy()[ok])
        r["spearman_p"] = float(pd.Series(g["judge_p"][ok]).rank().corr(
            pd.Series(g["jev_p"][ok]).rank())) if ok.sum() > 2 else float("nan")
        r["feature"] = feat
        rows.append(r)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "judge_validation_items.csv", index=False)
    (out / "judge_validation.json").write_text(json.dumps(
        {"judge": judge.name, "reference": "jev-1.13.0", "features": rows}, indent=1))
    for r in rows:
        log(f"{r['feature']}: n={r['n']}, accuracy {r['accuracy']:.3f}, kappa "
            f"{r['kappa']:.3f}, precision {r['precision_vs_jev']:.3f}, recall "
            f"{r['recall_vs_jev']:.3f}, Spearman {r['spearman_p']:.3f}")
    log(f"wrote {out / 'judge_validation.json'}")
    return 0
