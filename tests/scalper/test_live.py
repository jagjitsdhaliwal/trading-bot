import pandas as pd

from live.notify import format_event
from live.runner import LiveRunner, replay_feed
from scalper.engine import backtest, research_limits
from scalper.spec import Condition, Distance, Session, Setup, SpecRisk, StrategySpec
from tests.scalper.conftest import make_session


def busy_spec():
    return StrategySpec(
        name="parity", instrument="MES", session=Session(start="09:30", end="09:50", flatten="10:20"),
        setups=[
            Setup(name="up", side="long", when=[Condition(feature="ret_30s_atr", op=">", value=0.4)],
                  stop=Distance(ticks=6), target=Distance(atr=1.0), breakeven_after_ticks=4, max_hold_s=300),
            Setup(name="dn", side="short", when=[Condition(feature="ret_30s_atr", op="<", value=-0.4)],
                  stop=Distance(ticks=6), target=Distance(r=1.5), max_hold_s=300),
        ],
        risk=SpecRisk(contracts=1, max_trades_per_day=50, cooldown_s=20, max_consecutive_losses=100),
    )


def test_live_loop_matches_backtest(tmp_path):
    """The live loop, fed a historical day bar by bar, must make exactly the
    backtest's trades -- the guarantee that backtest results mean something."""
    s = make_session("2026-03-03", seed=7)
    s = s[(s.index >= pd.Timestamp("2026-03-03 09:00", tz="America/New_York")) &
          (s.index < pd.Timestamp("2026-03-03 10:30", tz="America/New_York"))]
    spec = busy_spec()
    bt = backtest(spec, s, research_limits())
    live = LiveRunner(spec, risk_limits=research_limits(), log_dir=tmp_path).run(replay_feed(s))
    assert len(bt) >= 3
    key = lambda t: (t.setup, t.entry_time, t.exit_time, round(t.entry_price, 2), round(t.exit_price, 2), t.exit_reason)  # noqa: E731
    assert [key(t) for t in live] == [key(t) for t in bt]
    logged = (tmp_path / "2026-03-03" / "trades.jsonl").read_text().splitlines()
    assert len(logged) == len(bt)


def test_format_event():
    t = pd.Timestamp("2026-03-03 15:00", tz="UTC")
    subj, body = format_event("s", {"type": "exit", "time": t, "setup": "x", "side": "LONG", "qty": 1,
                                     "price": 5001.0, "reason": "target", "pnl": 12.5, "points": 2.5})
    assert "+$12.50" in subj and "10:00:00 ET" in body
