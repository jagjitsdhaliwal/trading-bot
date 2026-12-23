"""Quantitative pattern mining on the research dataset (training streams
only -- the holdout streams are not touched here).

Produces evidence for the strategist and for you:
  * per-setup statistics (from the annotations): count, win rate, points,
    MFE/MAE -> suggests stop/target sizes, hold times, time of day
  * feature contrasts: how entries differ from 'stayed flat' moments
  * interpretable models: a shallow decision tree per side (readable rules)
    and its cross-validated AUC (grouped by stream, so it can't memorise a day)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scalper.features import NUMERIC_FEATURES

OUT = Path("data/research")


def setup_stats(ds: pd.DataFrame) -> pd.DataFrame:
    pos = ds[(ds["label"] == 1) & ds.get("setup_name", pd.Series(index=ds.index)).notna()]
    if pos.empty:
        return pd.DataFrame()
    g = pos.groupby(["setup_name", "side"])
    return pd.DataFrame({
        "n": g.size(),
        "win_rate": g["points"].apply(lambda s: (s > 0).mean()).round(2),
        "avg_points": g["points"].mean().round(2),
        "median_mfe_ticks": g["mfe_ticks"].median().round(1),
        "median_mae_ticks": g["mae_ticks"].median().round(1),
        "p80_mae_winners_ticks": g.apply(lambda d: d.loc[d["points"] > 0, "mae_ticks"].quantile(0.8)).round(1),
        "median_hold_s": g["hold_s"].median().round(0),
        "median_mins_since_open": g["mins_since_open"].median().round(0),
    }).sort_values("n", ascending=False)


def contrasts(ds: pd.DataFrame, side: str) -> pd.DataFrame:
    """Standardised median difference, entries (this side) vs flat moments."""
    pos = ds[(ds["label"] == 1) & (ds["side"] == side)]
    neg = ds[ds["label"] == 0]
    rows = []
    for c in NUMERIC_FEATURES:
        a, b = pos[c].dropna(), neg[c].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        spread = np.nanstd(pd.concat([a, b])) or 1.0
        rows.append({
            "feature": c, "entry_median": round(float(a.median()), 3), "flat_median": round(float(b.median()), 3),
            "entry_p10": round(float(a.quantile(0.1)), 3), "entry_p90": round(float(a.quantile(0.9)), 3),
            "effect": round(float((a.median() - b.median()) / spread), 3),
        })
    df = pd.DataFrame(rows)
    return df.reindex(df["effect"].abs().sort_values(ascending=False).index) if not df.empty else df


def tree_rules(ds: pd.DataFrame, side: str, max_depth: int = 3) -> dict:
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier, export_text

    d = ds[(ds["label"] == 0) | (ds["side"] == side)].copy()
    y = (d["label"] == 1).astype(int)
    if y.sum() < 10:
        return {"side": side, "note": f"only {int(y.sum())} {side} entries -- too few to model"}
    X = d[NUMERIC_FEATURES].fillna(-999)
    leaf = max(5, int(0.03 * len(d)))
    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=leaf, class_weight="balanced", random_state=0)
    groups = d["session_id"]
    n_groups = groups.nunique()
    auc = None
    if n_groups >= 3:
        auc = float(np.mean(cross_val_score(clf, X, y, groups=groups, cv=GroupKFold(n_splits=min(5, n_groups)), scoring="roc_auc")))
    clf.fit(X, y)
    imp = sorted(zip(NUMERIC_FEATURES, clf.feature_importances_), key=lambda x: -x[1])
    return {
        "side": side, "n_entries": int(y.sum()), "n_flat": int((1 - y).sum()),
        "cv_auc_by_stream": round(auc, 3) if auc is not None else None,
        "rules": export_text(clf, feature_names=NUMERIC_FEATURES, decimals=2),
        "top_features": [(f, round(float(v), 3)) for f, v in imp[:8] if v > 0],
    }


def run(ds: pd.DataFrame, train_sessions: list[str]) -> dict:
    tr = ds[ds["session_id"].isin(train_sessions)]
    report = {
        "n_train_streams": len(train_sessions),
        "setups": setup_stats(tr).reset_index().to_dict("records"),
        "long": {"contrasts": contrasts(tr, "LONG").head(15).to_dict("records"), "tree": tree_rules(tr, "LONG")},
        "short": {"contrasts": contrasts(tr, "SHORT").head(15).to_dict("records"), "tree": tree_rules(tr, "SHORT")},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mining.json").write_text(json.dumps(report, indent=1, default=str))
    (OUT / "mining.md").write_text(to_markdown(report))
    return report


def to_markdown(r: dict) -> str:
    lines = [f"# Pattern mining ({r['n_train_streams']} training streams)", "", "## Setups (from annotations)", ""]
    if r["setups"]:
        lines.append(pd.DataFrame(r["setups"]).to_markdown(index=False))
    for side in ("long", "short"):
        t = r[side]["tree"]
        lines += ["", f"## {side.upper()} entries vs flat moments", ""]
        if r[side]["contrasts"]:
            lines.append(pd.DataFrame(r[side]["contrasts"]).to_markdown(index=False))
        lines += ["", f"Decision tree (cross-validated AUC by stream: {t.get('cv_auc_by_stream')}; 0.5 = no signal):", "", "```", t.get("rules", t.get("note", "")), "```"]
    return "\n".join(lines) + "\n"
