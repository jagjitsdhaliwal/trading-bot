"""Event-driven execution of a StrategySpec on 1-second bars.

`SpecRunner` holds all decision + position-management logic and is driven one
bar at a time, so the backtester and the live loop run literally the same
code. The backtester only adds a fast-forward: while flat, it jumps straight
to the next bar where some setup's conditions are true (conditions are
evaluated vectorised over the session first).

Fill model (deliberately conservative -- scalping edges are thin):
  * Entry: market order at the NEXT bar's open, plus `slippage_ticks`.
  * Stop: filled at the stop price minus `slippage_ticks` once the bar
    trades at/through it.
  * Target: a resting limit, filled only if price trades THROUGH it by at
    least one tick (touching isn't enough to assume your order was filled).
  * Stop and target both inside the same 1s bar -> assume the stop.
  * Commission per contract per side from the contract table.
Every order also passes the project's RiskEngine (engine/risk/engine.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from engine.risk.engine import RiskDecision, RiskEngine, RiskLimits
from extraction.market_data import CONTRACTS
from scalper.features import ET, PriorDay, compute_features, rth_summary, split_sessions
from scalper.spec import Setup, StrategySpec

COMMISSION = {"ES": 2.25, "NQ": 2.25, "YM": 2.25, "RTY": 2.25, "CL": 2.5, "GC": 2.5}  # $/contract/side, all-in
MICRO_COMMISSION = 0.62


def contract(root: str) -> dict[str, float]:
    spec = dict(CONTRACTS[root])
    spec["commission"] = COMMISSION.get(root, MICRO_COMMISSION)
    return spec


@dataclass
class Position:
    setup: Setup
    side: int                 # +1 long, -1 short
    qty: int
    entry_time: pd.Timestamp
    entry_price: float
    stop: float
    target: float
    initial_stop: float
    scale_price: float | None = None
    scaled: bool = False
    mfe: float = 0.0
    mae: float = 0.0
    realized_points: float = 0.0     # points*contracts already closed (scale-outs)
    fills: list[dict] = field(default_factory=list)


@dataclass
class ClosedTrade:
    strategy: str
    setup: str
    side: str
    qty: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    points: float            # per-contract average points
    pnl: float               # dollars, after commission
    commission: float
    mfe: float
    mae: float
    exit_reason: str
    hold_s: float
    fills: list[dict]


Event = dict  # {"type": "entry"|"exit"|"scale"|"rejected"|"halt", ...}


class SpecRunner:
    def __init__(
        self,
        spec: StrategySpec,
        risk_limits: RiskLimits | None = None,
        slippage_ticks: float = 1.0,
        on_event: Callable[[Event], None] | None = None,
    ):
        self.spec = spec
        self.c = contract(spec.instrument)
        self.tick = self.c["tick"]
        self.slip = slippage_ticks * self.tick
        self.risk = RiskEngine(risk_limits or RiskLimits())
        self.on_event = on_event or (lambda e: None)
        self.position: Position | None = None
        self.pending: tuple[Setup, int, pd.Timestamp] | None = None   # (setup, side, signal_time)
        self.trades: list[ClosedTrade] = []
        self.day: date | None = None
        self.trades_today = 0
        self.consec_losses = 0
        self.last_exit: pd.Timestamp | None = None
        self.halted_reason: str | None = None

    # ------------------------------------------------------------------ day
    def new_day(self, d: date) -> None:
        self.day = d
        self.trades_today = 0
        self.consec_losses = 0
        self.halted_reason = None
        self.risk.start_new_day(d)

    # ------------------------------------------------------------ main step
    def on_bar(self, ts: pd.Timestamp, bar: dict, feat: dict, signals: dict[str, bool] | None = None) -> None:
        """Process one closed 1s bar. `bar` has open/high/low/close;
        `feat` is that bar's feature row. `signals` (setup name -> bool) may
        be precomputed (backtest); otherwise conditions are evaluated here."""
        t_et = ts.tz_convert(ET).time()

        # 1. fill a pending market entry at this bar's open
        if self.pending is not None and self.position is None:
            setup, side, _sig_t = self.pending
            self.pending = None
            self._enter(ts, bar, feat, setup, side)

        # 2. manage open position on this bar's range
        if self.position is not None:
            self._manage(ts, bar, t_et)

        # 3. look for a new entry (decided on this bar's close, filled next bar)
        if self.position is None and self.pending is None and self._can_trade(ts, t_et):
            for setup in self.spec.setups:
                fire = signals[setup.name] if signals is not None else bool(setup.signal(pd.DataFrame([feat]))[0])
                if fire:
                    self.pending = (setup, 1 if setup.side == "long" else -1, ts)
                    break

    def _can_trade(self, ts: pd.Timestamp, t_et) -> bool:
        s = self.spec.session
        if not (s.start_t <= t_et < s.end_t):
            return False
        if self.halted_reason or self.risk.state.kill_switch_triggered:
            return False
        if self.trades_today >= self.spec.risk.max_trades_per_day:
            return False
        if self.last_exit is not None and (ts - self.last_exit).total_seconds() < self.spec.risk.cooldown_s:
            return False
        return True

    # ---------------------------------------------------------------- entry
    def _enter(self, ts, bar, feat, setup: Setup, side: int) -> None:
        price = bar["open"] + side * self.slip
        atr = feat.get("atr_1m")
        atr = float(atr) if atr is not None and not np.isnan(atr) else 4 * self.tick
        stop_pts = setup.stop.points(atr, self.tick)
        tgt_pts = setup.target.points(atr, self.tick, stop_pts)
        qty = self.spec.risk.contracts
        risk_dollars = stop_pts * self.c["point_value"] * qty
        decision, reason = self.risk.check_order(proposed_risk_dollars=risk_dollars, quantity=qty)
        if decision != RiskDecision.APPROVED:
            self.on_event({"type": "rejected", "time": ts, "setup": setup.name, "reason": reason})
            return
        p = Position(
            setup=setup, side=side, qty=qty, entry_time=ts, entry_price=price,
            stop=price - side * stop_pts, target=price + side * tgt_pts, initial_stop=price - side * stop_pts,
        )
        if setup.scale_out and qty > 1:
            p.scale_price = price + side * setup.scale_out.at.points(atr, self.tick, stop_pts)
        p.fills.append({"time": ts, "qty": side * qty, "price": price, "kind": "entry"})
        self.position = p
        self.trades_today += 1
        self.on_event({"type": "entry", "time": ts, "setup": setup.name, "side": setup.side, "qty": qty,
                       "price": price, "stop": p.stop, "target": p.target})

    # ------------------------------------------------------------ management
    def _manage(self, ts, bar, t_et) -> None:
        p = self.position
        assert p is not None
        s, hi, lo = p.side, bar["high"], bar["low"]
        p.mfe = max(p.mfe, (hi - p.entry_price) if s > 0 else (p.entry_price - lo))
        p.mae = max(p.mae, (p.entry_price - lo) if s > 0 else (hi - p.entry_price))

        stop_hit = lo <= p.stop if s > 0 else hi >= p.stop
        if stop_hit:
            reason = "stop" if p.stop == p.initial_stop else ("breakeven" if p.stop == p.entry_price else "trail")
            self._exit(ts, p.stop - s * self.slip, reason)
            return
        through = lambda px: (hi >= px + self.tick) if s > 0 else (lo <= px - self.tick)  # noqa: E731
        if p.scale_price is not None and not p.scaled and through(p.scale_price):
            n = max(1, int(p.qty * p.setup.scale_out.fraction))  # type: ignore[union-attr]
            self._partial(ts, p.scale_price, n)
            p.stop = p.entry_price  # rest of the position is now risk-free
        if through(p.target):
            self._exit(ts, p.target, "target")
            return
        if p.setup.breakeven_after_ticks and p.mfe >= p.setup.breakeven_after_ticks * self.tick:
            if (p.stop < p.entry_price) if s > 0 else (p.stop > p.entry_price):
                p.stop = p.entry_price
        if p.setup.trail_ticks:
            trail = (hi - p.setup.trail_ticks * self.tick) if s > 0 else (lo + p.setup.trail_ticks * self.tick)
            if (trail > p.stop) if s > 0 else (trail < p.stop):
                p.stop = trail
        if p.setup.max_hold_s and (ts - p.entry_time).total_seconds() >= p.setup.max_hold_s:
            self._exit(ts, bar["close"] - s * self.slip, "time")
            return
        if t_et >= self.spec.session.flatten_t:
            self._exit(ts, bar["close"] - s * self.slip, "session_close")

    def _partial(self, ts, price, n) -> None:
        p = self.position
        assert p is not None
        p.realized_points += (price - p.entry_price) * p.side * n
        p.qty -= n
        p.scaled = True
        p.fills.append({"time": ts, "qty": -p.side * n, "price": price, "kind": "scale"})
        self.on_event({"type": "scale", "time": ts, "setup": p.setup.name, "qty": n, "price": price})

    def _exit(self, ts, price, reason) -> None:
        p = self.position
        assert p is not None
        p.fills.append({"time": ts, "qty": -p.side * p.qty, "price": price, "kind": reason})
        total_qty = sum(abs(f["qty"]) for f in p.fills if f["kind"] == "entry")
        pts_total = p.realized_points + (price - p.entry_price) * p.side * p.qty
        commission = 2 * total_qty * self.c["commission"]
        pnl = pts_total * self.c["point_value"] - commission
        exit_px = p.entry_price + p.side * pts_total / total_qty
        t = ClosedTrade(
            strategy=self.spec.name, setup=p.setup.name, side="LONG" if p.side > 0 else "SHORT",
            qty=total_qty, entry_time=p.entry_time, exit_time=ts, entry_price=p.entry_price,
            exit_price=exit_px, points=pts_total / total_qty, pnl=pnl, commission=commission,
            mfe=p.mfe, mae=p.mae, exit_reason=reason, hold_s=(ts - p.entry_time).total_seconds(), fills=p.fills,
        )
        self.trades.append(t)
        self.position = None
        self.last_exit = ts
        self.risk.record_trade_result(pnl)
        self.consec_losses = self.consec_losses + 1 if pnl < 0 else 0
        if self.consec_losses >= self.spec.risk.max_consecutive_losses:
            self.halted_reason = f"{self.consec_losses} consecutive losses"
            self.on_event({"type": "halt", "time": ts, "reason": self.halted_reason})
        self.on_event({"type": "exit", "time": ts, "setup": t.setup, "side": t.side, "qty": t.qty,
                       "price": price, "reason": reason, "pnl": pnl, "points": t.points})


# ----------------------------------------------------------------- backtest
def backtest(
    spec: StrategySpec,
    bars: pd.DataFrame,
    risk_limits: RiskLimits | None = None,
    slippage_ticks: float = 1.0,
    features_by_day: dict[date, pd.DataFrame] | None = None,
) -> list[ClosedTrade]:
    """Run the spec over 1s bars (UTC index, open/high/low/close/volume)."""
    runner = SpecRunner(spec, risk_limits, slippage_ticks)
    tick = runner.tick
    prior: PriorDay | None = None
    for d, sess in sorted(split_sessions(bars).items()):
        sess = sess.sort_index()
        f = features_by_day[d] if features_by_day and d in features_by_day else compute_features(sess, prior, tick)
        prior = rth_summary(sess) or prior
        runner.new_day(d)
        sig = {s.name: s.signal(f) for s in spec.setups}
        any_sig = np.zeros(len(f), dtype=bool)
        for v in sig.values():
            any_sig |= v
        o, h, l, c = (sess[k].to_numpy() for k in ("open", "high", "low", "close"))
        idx = sess.index
        frec = f.to_dict("records")
        i, n = 0, len(sess)
        while i < n:
            if runner.position is None and runner.pending is None:
                nxt = np.flatnonzero(any_sig[i:])
                if len(nxt) == 0:
                    break
                i += int(nxt[0])
            runner.on_bar(idx[i], {"open": o[i], "high": h[i], "low": l[i], "close": c[i]}, frec[i],
                          {k: bool(v[i]) for k, v in sig.items()})
            i += 1
        if runner.position is not None:  # data ended mid-trade
            runner._exit(idx[-1], c[-1], "end_of_data")
        runner.pending = None
    return runner.trades


def trades_frame(trades: list[ClosedTrade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=["setup", "side", "entry_time", "exit_time", "pnl", "points"])
    rows = [{k: v for k, v in t.__dict__.items() if k != "fills"} for t in trades]
    return pd.DataFrame(rows)


def research_limits(max_trade_risk: float = 500.0, max_contracts: int = 10) -> RiskLimits:
    """Limits for measuring a strategy's edge over months: per-trade sizing
    caps only. The account-level kill switches in RiskLimits' defaults
    (consecutive losses, trailing drawdown, profit target) are meant for a live or prop-firm
    account and need a manual reset, so in a long backtest the first losing
    streak would stop all trading for good. Run with RiskLimits() as well to
    check whether the strategy survives a prop-firm-style account."""
    return RiskLimits(
        max_daily_loss=1e9, max_trade_risk=max_trade_risk, max_trades_per_day=10_000,
        max_consecutive_losses=10_000, max_position_size=max_contracts,
        max_trailing_drawdown=None, profit_target=None,
    )
