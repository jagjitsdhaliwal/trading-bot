"""Strategist: Claude drafts a StrategySpec from the mining report and the
trade annotations (training streams only).

The output is a DRAFT for a human to review. It is saved under
strategies/specs/drafts/, it must reference only real feature names (checked
here), and it gets backtested and validated on the holdout streams before
anyone trades it.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from scalper.features import FEATURE_DOCS, NUMERIC_FEATURES
from scalper.spec import StrategySpec

MODEL = os.environ.get("RESEARCH_MODEL", "claude-opus-5-6")
DRAFTS = Path("strategies/specs/drafts")

SYSTEM = """You are a quantitative futures researcher turning a discretionary \
scalper's observed behaviour into a small, explicit, testable rule set.

Principles:
- Fewer, simpler rules beat many precise ones: every threshold is a chance to overfit.
  Use 2-4 conditions per setup and round thresholds to sensible values.
- Only encode setups that have enough examples (roughly >= 15) and that the
  annotations AND the quantitative evidence agree on. Leave out the rest and
  say so in open_questions.
- Size stops and targets from the measured excursions (e.g. stop just beyond the 80th
  percentile MAE of winning trades; target near the median MFE), in ticks or ATR multiples.
- Conditions may only use the listed feature names, plus 'price'.
- The session window should cover when the trader actually traded.
- You are describing what the trader does, not inventing a new strategy."""


class StrategyProposal(BaseModel):
    spec: StrategySpec
    rationale: str = Field(description="why these setups and thresholds, citing the evidence")
    evidence_per_setup: list[str] = Field(description="one line per setup: n examples, win rate, which evidence supports each condition")
    open_questions: list[str] = Field(description="what the data could not settle; what a human should check in the videos")


def _feature_catalog() -> str:
    return "\n".join(f"- {k}: {FEATURE_DOCS.get(k, '')}" for k in ["price", *NUMERIC_FEATURES])


def _check(spec: StrategySpec) -> list[str]:
    allowed = set(NUMERIC_FEATURES) | {"price", "in_rth"}
    errs = []
    for s in spec.setups:
        for c in s.when:
            for name in (c.feature, c.other):
                if name and name not in allowed:
                    errs.append(f"setup {s.name}: unknown feature '{name}'")
            if c.op in ("between", "outside") and not (isinstance(c.value, list) and len(c.value) == 2):
                errs.append(f"setup {s.name}: '{c.op}' needs value [lo, hi]")
    return errs


def propose(mining: dict, annotations: list[dict], instrument: str, name: str, client: anthropic.Anthropic | None = None) -> StrategyProposal:
    client = client or anthropic.Anthropic()
    setups = Counter(a["setup_name"] for a in annotations if a.get("is_valid_trade"))
    # Compact annotation digest: everything per setup, so the model sees all the evidence.
    by_setup: dict[str, list[dict]] = {}
    for a in annotations:
        if a.get("is_valid_trade"):
            by_setup.setdefault(a["setup_name"], []).append(
                {k: a[k] for k in ("entry_trigger", "key_levels", "trend_context", "stop_logic", "target_logic", "management", "rule_candidates")}
            )
    prompt = f"""Instrument: {instrument}. Name the spec '{name}'.

Feature catalog (the only names conditions may use):
{_feature_catalog()}

Setup frequency from the per-trade annotations: {dict(setups.most_common())}

Per-setup annotation details (training streams):
{json.dumps(by_setup, indent=1)[:150_000]}

Quantitative mining report (training streams):
{json.dumps(mining, indent=1, default=str)[:80_000]}

Draft the StrategySpec."""
    errs: list[str] = []
    for _attempt in range(2):
        content = prompt if not errs else prompt + "\n\nA previous draft had these problems; avoid them:\n" + "\n".join(errs)
        resp = client.messages.parse(
            model=MODEL, max_tokens=16000, system=SYSTEM, output_config={"effort": "high"},
            messages=[{"role": "user", "content": content}], output_format=StrategyProposal,
        )
        if resp.stop_reason != "end_turn" or resp.parsed_output is None:
            raise RuntimeError(f"strategist returned no usable output ({resp.stop_reason})")
        prop = resp.parsed_output
        errs = _check(prop.spec)
        if not errs:
            break
    else:
        raise RuntimeError("strategist spec still invalid: " + "; ".join(errs))

    prop.spec.instrument = instrument
    DRAFTS.mkdir(parents=True, exist_ok=True)
    prop.spec.save(DRAFTS / f"{prop.spec.name}.json")
    (DRAFTS / f"{prop.spec.name}.rationale.md").write_text(
        f"# {prop.spec.name}\n\n{prop.rationale}\n\n## Evidence\n" + "\n".join(f"- {e}" for e in prop.evidence_per_setup)
        + "\n\n## Open questions\n" + "\n".join(f"- {q}" for q in prop.open_questions) + "\n"
    )
    return prop
