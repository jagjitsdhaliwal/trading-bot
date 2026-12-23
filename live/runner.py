"""Live / paper trading loop for a StrategySpec.

Data: Databento live 1-second bars (CME Globex). On start it replays the
current session from its open (Databento intraday replay), so VWAP, overnight
levels etc. are right even if you start mid-day.

Decisions: the same SpecRunner as the backtester, fed one bar at a time, with
features computed by the same compute_features() on the session so far. A
test replays a historical day through this loop and checks it produces
exactly the backtest's trades.

Execution: orders go to a BrokerAdapter, PaperBrokerAdapter by default. The
runner tracks the model fill price and the broker's fill price, so the daily
report can show real slippage vs. the backtest assumption.

Logs: data/live/<YYYY-MM-DD>/events.jsonl and trades.jsonl (read by the
daily report).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pandas as pd

from engine.broker.base import BrokerAdapter, OrderSide, OrderType, Quote
from engine.broker.paper import PaperBrokerAdapter
from engine.risk.engine import RiskLimits
from live.notify import AsyncMulti, format_event
from scalper import data as bardata
from scalper.engine import ClosedTrade, SpecRunner
from scalper.features import ET, PriorDay, compute_features, rth_summary, session_date
from scalper.spec import StrategySpec

LIVE_DIR = Path("data/live")
Bar = dict


# ---------------------------------------------------------------- feeds
def replay_feed(bars: pd.DataFrame) -> Iterator[tuple[pd.Timestamp, Bar]]:
    """Historical bars as if live -- for dry runs and parity tests."""
    for ts, r in bars.sort_index().iterrows():
        yield ts, {"open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"], "volume": r["volume"]}


def databento_feed(root: str, start: pd.Timestamp | None = None) -> Iterator[tuple[pd.Timestamp, Bar]]:
    import databento as db

    client = db.Live(reconnect_policy="reconnect")
    client.subscribe(dataset="GLBX.MDP3", schema="ohlcv-1s", symbols=[f"{root}.v.0"], stype_in="continuous",
                     start=start.isoformat() if start is not None else None)
    for rec in client:
        if isinstance(rec, db.OHLCVMsg):
            ts = pd.Timestamp(rec.ts_event, unit="ns", tz="UTC")
            yield ts, {"open": rec.pretty_open, "high": rec.pretty_high, "low": rec.pretty_low,
                       "close": rec.pretty_close, "volume": rec.volume}


# ---------------------------------------------------------------- runner
class LiveRunner:
    def __init__(
        self,
        spec: StrategySpec,
        broker: BrokerAdapter | None = None,
        notifier: AsyncMulti | None = None,
        risk_limits: RiskLimits | None = None,
        slippage_ticks: float = 1.0,
        log_dir: Path = LIVE_DIR,
        prior: PriorDay | None = None,
        live_from: pd.Timestamp | None = None,
    ):
        self.spec = spec
        self.symbol = spec.instrument
        self.broker = broker or PaperBrokerAdapter()
        self.notifier = notifier
        self.runner = SpecRunner(spec, risk_limits, slippage_ticks, on_event=self._on_event)
        self.log_dir = log_dir
        self.prior = prior
        self.rows: list[Bar] = []
        self.index: list[pd.Timestamp] = []
        self.sdate: date | None = None
        self.broker_fills: list[dict] = []
        self._n_trades_logged = 0
        # Bars before live_from (the intraday catch-up replay) are buffered for
        # VWAP/levels but never traded on.
        self.live_from = live_from

    # bar-by-bar ---------------------------------------------------------
    def on_bar(self, ts: pd.Timestamp, bar: Bar) -> None:
        d = session_date(pd.DatetimeIndex([ts.tz_convert(ET)]))[0]
        if d != self.sdate:
            self._roll_session(d)
        self.rows.append(bar)
        self.index.append(ts)
        self.broker_quote(ts, bar["close"])

        if self.live_from is not None and ts < self.live_from:
            return

        feat: dict = {}
        r = self.runner
        needs = r.position is None and (r.pending is not None or r._can_trade(ts, ts.tz_convert(ET).time()))
        if needs:
            # Features are only needed while flat and able to act (signal, or the fill bar's ATR).
            sess = pd.DataFrame(self.rows, index=pd.DatetimeIndex(self.index))
            feat = compute_features(sess, self.prior, r.tick).iloc[-1].to_dict()
        r.on_bar(ts, bar, feat, None if needs else {s.name: False for s in self.spec.setups})

        while self._n_trades_logged < len(self.runner.trades):
            self._log("trades", _trade_json(self.runner.trades[self._n_trades_logged]))
            self._n_trades_logged += 1

    def _roll_session(self, d: date) -> None:
        if self.rows:
            sess = pd.DataFrame(self.rows, index=pd.DatetimeIndex(self.index))
            self.prior = rth_summary(sess) or self.prior
        self.rows, self.index = [], []
        self.sdate = d
        self.runner.new_day(d)
        self.runner.pending = None

    def broker_quote(self, ts: pd.Timestamp, price: float) -> None:
        if isinstance(self.broker, PaperBrokerAdapter):
            self.broker.set_quote(self.symbol, Quote(timestamp=ts.to_pydatetime(), bid=price, ask=price, last=price))

    # orders + notifications -------------------------------------------------
    def _on_event(self, e: dict) -> None:
        if e["type"] in ("entry", "scale", "exit"):
            self._route_order(e)
        self._log("events", {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in e.items()})
        msg = format_event(self.spec.name, e)
        if msg and self.notifier:
            self.notifier.send(*msg)

    def _route_order(self, e: dict) -> None:
        pos = self.runner.position
        if e["type"] == "entry":
            side = OrderSide.BUY if e["side"] == "long" else OrderSide.SELL
        else:
            # closing: opposite of the open position's side
            is_long = (pos.side > 0) if pos is not None else (e.get("side") == "LONG")
            side = OrderSide.SELL if is_long else OrderSide.BUY
        self.broker_quote(e["time"], e["price"])
        res = self.broker.place_order(self.symbol, side, int(e["qty"]), OrderType.MARKET)
        fill = {"time": e["time"].isoformat(), "kind": e["type"], "model_price": e["price"],
                "broker_price": res.filled_price, "status": res.status}
        self.broker_fills.append(fill)
        self._log("fills", fill)

    def _log(self, kind: str, rec: dict) -> None:
        if self.sdate is None:
            return
        p = self.log_dir / self.sdate.isoformat() / f"{kind}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    # main loop ------------------------------------------------------------
    def run(self, feed: Iterator[tuple[pd.Timestamp, Bar]]) -> list[ClosedTrade]:
        if self.notifier:
            self.notifier.send(f"[{self.spec.name}] started", f"{self.symbol}, broker={type(self.broker).__name__}")
        try:
            for ts, bar in feed:
                self.on_bar(ts, bar)
        except KeyboardInterrupt:
            print("stopping ...")
        finally:
            if self.runner.position is not None and self.index:
                self.runner._exit(self.index[-1], self.rows[-1]["close"], "shutdown")
            if self.notifier:
                self.notifier.send(f"[{self.spec.name}] stopped", f"{len(self.runner.trades)} trades this run")
                self.notifier.flush()
        return self.runner.trades


def prior_for(root: str, d: date) -> PriorDay | None:
    prev = pd.Timestamp(d) - pd.offsets.BDay(1)
    try:
        return rth_summary(bardata.load_session(root, prev.date()))
    except Exception:  # noqa: BLE001
        return None


def _trade_json(t: ClosedTrade) -> dict:
    d = {k: v for k, v in t.__dict__.items()}
    d["fills"] = [{**f, "time": f["time"].isoformat()} for f in t.fills]
    return {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in d.items()}
