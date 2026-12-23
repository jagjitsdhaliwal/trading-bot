import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from analysis import dataset as dsmod
from analysis import mine
from analysis.strategist import _check
from analysis.validate import match
from reports import daily, reviewer
from scalper.features import NUMERIC_FEATURES
from scalper.spec import Condition, Distance, Setup, StrategySpec
from tests.scalper.conftest import make_session


def spec(feature="ret_1m_atr", value=0.5, name="s"):
    return StrategySpec(name=name, setups=[Setup(name="a", side="long", when=[Condition(feature=feature, op=">", value=value)],
                                                  stop=Distance(ticks=6), target=Distance(ticks=8))])


def test_strategist_rejects_unknown_features():
    assert _check(spec()) == []
    assert "unknown feature" in _check(spec(feature="magic_indicator"))[0]


def test_match_recall_precision():
    t0 = pd.Timestamp("2026-03-03 15:00", tz="UTC")
    trader = pd.DataFrame({"time": [t0, t0 + pd.Timedelta(minutes=10)], "side": ["LONG", "SHORT"], "points": [2.0, -1.0]})
    bot = pd.DataFrame({"entry_time": [t0 + pd.Timedelta(seconds=30), t0 + pd.Timedelta(minutes=30)],
                        "side": ["LONG", "LONG"], "points": [1.5, 0.5]})
    r, p, m = match(trader, bot, window_s=90)
    assert r == 0.5 and p == 0.5 and m.iloc[0]["lag_s"] == 30


@pytest.fixture
def fake_bars(monkeypatch):
    sessions = {date(2026, 3, d): make_session(f"2026-03-0{d}", seed=d) for d in (2, 3, 4)}
    monkeypatch.setattr(dsmod.bardata, "load_session", lambda root, d: sessions.get(pd.Timestamp(d).date(), pd.DataFrame()))
    return sessions


def test_dataset_build_and_mine(tmp_path, monkeypatch, fake_bars):
    monkeypatch.setattr(dsmod, "OUT", tmp_path)
    monkeypatch.setattr(mine, "OUT", tmp_path)
    rows = []
    rng = np.random.default_rng(0)
    for d in (3, 4):
        for k in range(12):
            et = pd.Timestamp(f"2026-03-0{d} 10:00", tz="America/New_York") + pd.Timedelta(minutes=8 * k + int(rng.integers(0, 5)))
            side = "LONG" if k % 2 == 0 else "SHORT"
            rows.append({"session_id": f"s{d}", "trade_idx": k, "instrument": "MESH6", "side": side,
                         "entry_time": et.tz_convert("UTC"), "exit_time": (et + pd.Timedelta(minutes=2)).tz_convert("UTC"),
                         "avg_entry": 5000.0, "points": float(rng.normal()), "max_qty": 1, "confidence": 0.9})
    ds = dsmod.build(pd.DataFrame(rows), negatives_per_trade=3)
    assert int(ds["label"].sum()) == 24
    assert (ds["label"] == 0).sum() == 72
    assert ds.loc[ds["label"] == 1, NUMERIC_FEATURES].notna().mean().mean() > 0.8
    train, hold = dsmod.chronological_split(ds, 0.5)
    assert train == ["s3"] and hold == ["s4"]
    ds["setup_name"] = np.where(ds["label"] == 1, "test_setup", None)
    rep = mine.run(ds, ["s3", "s4"])
    assert rep["setups"][0]["setup_name"] == "test_setup"
    assert "rules" in rep["long"]["tree"]
    assert (tmp_path / "mining.md").exists()


def test_daily_report_and_proposal_eval(tmp_path, monkeypatch):
    from scalper.engine import backtest, research_limits

    monkeypatch.setattr(daily, "REPORTS", tmp_path)
    bars = pd.concat([make_session(f"2026-03-0{d}", seed=d) for d in (2, 3, 4)])
    s = spec()
    from live.runner import _trade_json
    trades = [ _trade_json(t) for t in backtest(s, bars.loc[bars.index >= pd.Timestamp("2026-03-03 23:00", tz="UTC")], research_limits())]
    tdf = pd.DataFrame(trades)
    for c in ("entry_time", "exit_time"):
        tdf[c] = pd.to_datetime(tdf[c], utc=True)
    fills = pd.DataFrame([{"model_price": 5000.0, "broker_price": 5000.25}])
    md, html = daily.build(date(2026, 3, 4), tdf, fills, [], bars)
    assert "Daily report 2026-03-04" in md and "avg_slip_vs_model_ticks" in md and "<img" in html

    review = reviewer.Review(
        day_type="range", assessment="ok", what_worked=[], what_didnt=[], execution_notes=[],
        proposals=[
            reviewer.Proposal(title="stricter", hypothesis="h", change_summary="value 0.5->1.0", evidence_strength="weak",
                              modified_spec=spec(value=1.0)),
            reviewer.Proposal(title="bad", hypothesis="h", change_summary="x", evidence_strength="weak",
                              modified_spec=spec(feature="nope")),
        ],
    )
    res = reviewer.evaluate_proposals(s, review, bars, date(2026, 3, 4), tmp_path / "p")
    assert res[0]["error"] is None and res[0]["baseline"]["trades"] > 0 and res[0]["status"] == "NEEDS HUMAN APPROVAL"
    assert res[1]["error"] and "unknown feature" in res[1]["error"]
    assert (tmp_path / "p" / "proposal_1_spec.json").exists()
    assert "NOT applied" in reviewer.review_markdown(review, res, 40)
