"""AI reviewer: reads the day's trades the way an expert futures scalper
would and proposes improvements to the strategy spec.

Guardrails (do not remove):
  * Proposals are written to data/reports/<date>/proposals/*.json. Nothing is
    applied to the live spec automatically.
  * Every proposal is backtested against the current spec on a lookback
    window that EXCLUDES today (so it can't just fit today), and the result
    is shown next to it. A human decides whether to adopt it.
  * One day is a tiny sample: the reviewer is told to prefer "keep watching"
    over changing rules on thin evidence.
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import anthropic
import pandas as pd
from pydantic import BaseModel, Field

from scalper.engine import backtest, research_limits, trades_frame
from scalper.metrics import summary
from scalper.spec import StrategySpec

MODEL = os.environ.get("REVIEW_MODEL", "claude-opus-5-6")

SYSTEM = """You are a veteran CME index-futures scalper with a long, consistently \
profitable track record, reviewing a junior trader's (an automated system's) day. \
You think in ticks, liquidity, and context: trend vs. range days, opening drive, \
lunch chop, reactions at VWAP and prior-day/overnight levels, and whether stops \
sit where obvious liquidity gets run.

Review honestly:
- What worked, what didn't, and whether losses were "good losses" (rules followed,
  normal variance) or signs of a flaw.
- Execution: slippage vs. model, stops too tight/loose relative to MAE/MFE,
  targets leaving money on the table or rarely reached.
- Context: should any setup have been skipped today given the day type?

Then propose at most 3 concrete changes to the strategy spec. Each must be a
small, testable change (one threshold, one filter, one exit tweak) with a clear
hypothesis. A single day is a small sample: if the evidence is thin, say so and
propose fewer changes or none. Never propose increasing size or loosening risk
limits to recover losses."""


class Proposal(BaseModel):
    title: str
    hypothesis: str = Field(description="what should improve and why, citing today's trades")
    change_summary: str = Field(description="exactly what changes in the spec, in one or two lines")
    modified_spec: StrategySpec = Field(description="the full spec with ONLY this change applied")
    evidence_strength: str = Field(description="'weak' / 'moderate' / 'strong' and why")


class Review(BaseModel):
    day_type: str = Field(description="e.g. 'trend up', 'range', 'news-driven chop'")
    assessment: str
    what_worked: list[str]
    what_didnt: list[str]
    execution_notes: list[str]
    proposals: list[Proposal]


def review_day(spec: StrategySpec, report_md: str, history: list[dict], client: anthropic.Anthropic | None = None) -> Review | None:
    client = client or anthropic.Anthropic()
    prompt = f"""Current strategy spec:
{spec.model_dump_json(indent=1, exclude_none=True)}

Recent daily summaries (oldest first):
{json.dumps(history[-20:], indent=1, default=str)}

Today's report:
{report_md[:60_000]}

Review the day and propose changes."""
    resp = client.messages.parse(
        model=MODEL, max_tokens=16000, system=SYSTEM, output_config={"effort": "high"},
        messages=[{"role": "user", "content": prompt}], output_format=Review,
    )
    if resp.stop_reason != "end_turn":
        return None
    return resp.parsed_output


def evaluate_proposals(spec: StrategySpec, review: Review, bars: pd.DataFrame, today: date, out_dir: Path) -> list[dict]:
    """Backtest each proposal vs. the current spec on bars BEFORE today."""
    hist = bars[bars.index < pd.Timestamp(today, tz="America/New_York").tz_convert("UTC") - pd.Timedelta(hours=6)]
    base = summary(trades_frame(backtest(spec, hist, research_limits()))) if not hist.empty else {}
    results = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(review.proposals):
        p.modified_spec.name = spec.name
        p.modified_spec.version = spec.version + 1
        try:
            cand = summary(trades_frame(backtest(p.modified_spec, hist, research_limits()))) if not hist.empty else {}
            err = None
        except Exception as e:  # noqa: BLE001 -- e.g. proposal referenced an unknown feature
            cand, err = {}, str(e)
        r = {"title": p.title, "change": p.change_summary, "hypothesis": p.hypothesis,
             "evidence_strength": p.evidence_strength, "baseline": base, "candidate": cand, "error": err,
             "status": "NEEDS HUMAN APPROVAL"}
        results.append(r)
        p.modified_spec.save(out_dir / f"proposal_{i + 1}_spec.json")
        (out_dir / f"proposal_{i + 1}.json").write_text(json.dumps(r, indent=1, default=str))
    return results


def review_markdown(review: Review, results: list[dict], lookback_days: int) -> str:
    md = ["## AI review (expert scalper)", "", f"**Day type:** {review.day_type}", "", review.assessment, ""]
    md += ["**Worked:**"] + [f"- {x}" for x in review.what_worked]
    md += ["", "**Didn't:**"] + [f"- {x}" for x in review.what_didnt]
    md += ["", "**Execution:**"] + [f"- {x}" for x in review.execution_notes]
    md += ["", f"### Proposals (backtested on the prior {lookback_days} days, today excluded; NOT applied)", ""]
    for i, r in enumerate(results, 1):
        b, c = r["baseline"], r["candidate"]
        md += [f"**{i}. {r['title']}** ({r['evidence_strength']})", f"- Change: {r['change']}", f"- Why: {r['hypothesis']}"]
        if r["error"]:
            md.append(f"- Backtest failed: {r['error']}")
        else:
            for k in ("trades", "net_pnl", "expectancy", "win_rate", "profit_factor", "max_drawdown"):
                md.append(f"- {k}: {b.get(k)} -> {c.get(k)}")
        md.append(f"- To adopt: review `proposals/proposal_{i}_spec.json`, then copy it over your spec.\n")
    return "\n".join(md)


def lookback_start(today: date, days: int) -> date:
    return today - timedelta(days=int(days * 1.5))
