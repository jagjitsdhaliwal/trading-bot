"""Strategy spec: a strategy as *data*, not code.

Phase 2 produces a spec (YAML/JSON) from the trader's behaviour; the same
spec is interpreted by the backtester and the live loop. Keeping strategies
declarative means:
  * an AI can propose a change as a small diff a human can read,
  * the proposal can be backtested before anyone approves it,
  * there is no generated code path that could behave differently live.

Example (YAML):

    name: vwap_pullback_v1
    instrument: MES
    session: {start: "09:35", end: "11:30", flatten: "15:55"}
    setups:
      - name: long_vwap_pullback
        side: long
        when:
          - {feature: ema_trend, op: "==", value: 1}
          - {feature: dist_vwap_ticks, op: between, value: [-2, 4]}
          - {feature: ret_5m_atr, op: ">", value: 0.5}
        stop: {ticks: 8}
        target: {ticks: 12}
        breakeven_after_ticks: 6
        max_hold_s: 600
    risk: {contracts: 1, max_trades_per_day: 6, cooldown_s: 120}
"""

from __future__ import annotations

from datetime import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

Op = Literal["<", "<=", ">", ">=", "==", "!=", "between", "outside", "abs<", "abs>"]


class Condition(BaseModel):
    feature: str
    op: Op
    value: float | list[float] | None = None
    other: str | None = Field(default=None, description="compare against another feature instead of a constant")

    def evaluate(self, f: pd.DataFrame) -> np.ndarray:
        if self.feature not in f:
            raise KeyError(f"spec references unknown feature '{self.feature}'")
        x = f[self.feature].to_numpy(dtype=float)
        rhs = f[self.other].to_numpy(dtype=float) if self.other else self.value
        with np.errstate(invalid="ignore"):
            match self.op:
                case "<": r = x < rhs
                case "<=": r = x <= rhs
                case ">": r = x > rhs
                case ">=": r = x >= rhs
                case "==": r = x == rhs
                case "!=": r = x != rhs
                case "abs<": r = np.abs(x) < rhs
                case "abs>": r = np.abs(x) > rhs
                case "between":
                    lo, hi = self.value  # type: ignore[misc]
                    r = (x >= lo) & (x <= hi)
                case "outside":
                    lo, hi = self.value  # type: ignore[misc]
                    r = (x < lo) | (x > hi)
        return np.asarray(r, dtype=bool) & ~np.isnan(x)

    def describe(self) -> str:
        rhs = self.other or self.value
        return f"{self.feature} {self.op} {rhs}"


class Distance(BaseModel):
    """A stop/target distance: fixed ticks, a multiple of 1m ATR, or (target
    only) a multiple of the initial stop (R)."""

    ticks: float | None = None
    atr: float | None = None
    r: float | None = None

    def points(self, atr_1m: float, tick: float, stop_points: float | None = None) -> float:
        if self.ticks is not None:
            return self.ticks * tick
        if self.atr is not None:
            return max(tick, round(self.atr * atr_1m / tick) * tick)
        if self.r is not None and stop_points is not None:
            return max(tick, round(self.r * stop_points / tick) * tick)
        raise ValueError("distance needs ticks, atr or r")


class ScaleOut(BaseModel):
    at: Distance
    fraction: float = 0.5


class Setup(BaseModel):
    name: str
    side: Literal["long", "short"]
    when: list[Condition]
    stop: Distance
    target: Distance
    scale_out: ScaleOut | None = None
    breakeven_after_ticks: float | None = None
    trail_ticks: float | None = None
    max_hold_s: int | None = 900
    notes: str = ""

    def signal(self, f: pd.DataFrame) -> np.ndarray:
        ok = np.ones(len(f), dtype=bool)
        for c in self.when:
            ok &= c.evaluate(f)
        return ok


class Session(BaseModel):
    start: str = "09:30"
    end: str = "15:45"
    flatten: str = "15:55"

    @staticmethod
    def _t(s: str) -> time:
        h, m = s.split(":")
        return time(int(h), int(m))

    @property
    def start_t(self) -> time:
        return self._t(self.start)

    @property
    def end_t(self) -> time:
        return self._t(self.end)

    @property
    def flatten_t(self) -> time:
        return self._t(self.flatten)


class SpecRisk(BaseModel):
    contracts: int = 1
    max_trades_per_day: int = 8
    cooldown_s: int = 60
    max_consecutive_losses: int = 3   # stop for the day after this many losers in a row


class StrategySpec(BaseModel):
    name: str
    version: int = 1
    instrument: str = "MES"
    description: str = ""
    session: Session = Field(default_factory=Session)
    setups: list[Setup]
    risk: SpecRisk = Field(default_factory=SpecRisk)

    @field_validator("setups")
    @classmethod
    def _non_empty(cls, v: list[Setup]) -> list[Setup]:
        if not v:
            raise ValueError("spec needs at least one setup")
        return v

    @classmethod
    def load(cls, path: str | Path) -> "StrategySpec":
        text = Path(path).read_text()
        if str(path).endswith((".yaml", ".yml")):
            import yaml
            return cls.model_validate(yaml.safe_load(text))
        return cls.model_validate_json(text)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if str(path).endswith((".yaml", ".yml")):
            import yaml
            path.write_text(yaml.safe_dump(self.model_dump(exclude_none=True), sort_keys=False))
        else:
            path.write_text(self.model_dump_json(indent=2, exclude_none=True))
