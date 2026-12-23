import numpy as np
import pandas as pd

from scalper.engine import backtest, research_limits, trades_frame
from scalper.metrics import summary
from scalper.spec import Condition, Distance, Session, Setup, SpecRisk, StrategySpec
from tests.scalper.conftest import make_session


def spec_long_above(level, stop=8, target=8, **kw):
    return StrategySpec(
        name="t", instrument="MES", session=Session(start="09:30", end="15:00", flatten="15:55"),
        setups=[Setup(name="brk", side="long", when=[Condition(feature="price", op=">", value=level)],
                      stop=Distance(ticks=stop), target=Distance(ticks=target), max_hold_s=None, **kw)],
        risk=SpecRisk(contracts=1, max_trades_per_day=1, cooldown_s=0),
    )


def scripted(prices, day="2026-03-03", at="10:00:00"):
    """1s bars that are flat at 5000 all session except a scripted path at `at`."""
    s = make_session(day, n_hours=23)
    s[["open", "high", "low", "close"]] = 5000.0
    t0 = pd.Timestamp(f"{day} {at}", tz="America/New_York").tz_convert("UTC")
    i0 = s.index.get_loc(t0)
    for k, (o, h, l, c) in enumerate(prices):
        s.iloc[i0 + k, :4] = [o, h, l, c]
    s.iloc[i0 + len(prices):, :4] = prices[-1][3]
    return s


def test_target_fill_needs_trade_through_and_costs_applied():
    bars = scripted([
        (5000, 5001, 5000, 5001),       # signal bar (close 5001 > 5000.5)
        (5001, 5001, 5001, 5001),       # entry at open 5001 + 1 tick slip = 5001.25
        (5001, 5003.25, 5001, 5003.25), # touches target 5003.25 -> NOT filled
        (5003, 5003.5, 5003, 5003.5),   # trades through -> filled at 5003.25
    ])
    trades = backtest(spec_long_above(5000.5), bars, research_limits(), slippage_ticks=1)
    assert len(trades) == 1
    t = trades[0]
    assert t.entry_price == 5001.25 and t.exit_reason == "target" and t.exit_price == 5003.25
    assert t.points == 2.0
    assert abs(t.pnl - (2.0 * 5 - 2 * 0.62)) < 1e-9


def test_stop_wins_when_both_hit_in_same_bar():
    bars = scripted([
        (5000, 5001, 5000, 5001),
        (5001, 5001, 5001, 5001),
        (5001, 5010, 4990, 5001),       # huge bar through both stop and target
    ])
    t = backtest(spec_long_above(5000.5), bars, research_limits())[0]
    assert t.exit_reason == "stop"
    assert t.exit_price == 5001.25 - 2.0 - 0.25


def test_breakeven_move():
    bars = scripted([
        (5000, 5001, 5000, 5001),
        (5001, 5001, 5001, 5001),
        (5001, 5003, 5001, 5003),       # +7 ticks MFE -> stop to breakeven
        (5003, 5003, 5001, 5001),       # back to entry -> breakeven stop
    ])
    t = backtest(spec_long_above(5000.5, target=20, breakeven_after_ticks=6), bars, research_limits())[0]
    assert t.exit_reason == "breakeven"


def test_session_window_respected():
    bars = scripted([(5000, 5001, 5000, 5001)] * 3 + [(5000, 5000, 5000, 5000)], at="08:00:00")
    assert backtest(spec_long_above(5000.5), bars, research_limits()) == []


def test_random_walk_has_no_edge_after_costs():
    bars = pd.concat([make_session(f"2026-03-0{d}", d) for d in (2, 3, 4)])
    spec = StrategySpec(
        name="rw", setups=[Setup(name="any", side="long",
                                 when=[Condition(feature="ret_1m_atr", op=">", value=0.5)],
                                 stop=Distance(ticks=6), target=Distance(ticks=6))],
        risk=SpecRisk(max_trades_per_day=20, cooldown_s=30),
    )
    s = summary(trades_frame(backtest(spec, bars, research_limits())))
    assert s["trades"] > 10
    assert s["expectancy"] < 0   # costs make a coin flip a loser -- sanity check on the fill model
