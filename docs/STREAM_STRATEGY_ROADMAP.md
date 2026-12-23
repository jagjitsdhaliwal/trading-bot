# Stream -> strategy -> live bot: roadmap

Goal: learn a successful futures scalper's strategy from their recorded live
streams, turn it into deterministic rules, backtest it on this engine, then
paper/live trade it with notifications and a daily AI review.

Guiding rule (same as the rest of this repo): **AI reads, annotates and
proposes; deterministic code trades.** Every AI-proposed rule or change has to
pass a backtest on held-out data before a human approves it.

## Phase 1 -- streams -> trade log  (built: `extraction/`, `extract_streams.py`)
For each stream: download -> transcript with word timestamps -> spoken trade
actions -> pixel-change detection on the broker's position cell -> Claude
vision reads of the position panel -> fuse into fills and round-trip trades ->
align to CME time with Databento 1-second bars -> `trades.json` + `report.md`
with a "watch" link per trade for manual checking.

**Exit criterion:** on 2-3 streams, hand-check every trade in `report.md`.
Target >= 90% of real trades found, < 10% phantom trades, entry times within
about 5 seconds. Tune the layout, speech patterns and `max_vision_calls` until that holds.

## Phase 2 -- trade log -> strategy spec  (built: `analysis/`, `scalp.py dataset|annotate|mine|propose|validate`)
1. **Features (script):** for every trade and for a sample of no-trade moments,
   compute from Databento data at the aligned time: distance from VWAP, from
   prior-day high/low/close, from the overnight high/low and the opening range;
   ATR; momentum; volume vs average; time of day; trend state across 1, 5 and 15 minutes.
   MFE/MAE (how far price went for and against the trade) and how the trade
   was managed (stop distance, how long it was held, scaling).
2. **Annotation agent (Claude, structured output):** one call per trade, given
   chart frames + transcript excerpt + features -> setup type, stated reasons,
   reference levels, stop/target logic, management style, confidence.
3. **Two independent rule-finding passes:**
   - interpretive: an agent groups the annotations into 3-6 named setups with candidate rules
   - quantitative: an interpretable "would they enter now?" model (decision
     tree / gradient boosting + SHAP) on the features
   Rules that both passes agree on are the core strategy.
4. **Validation:** hold out about 25% of streams. Measure how many of the trader's
   trades the rules also take, how many extra trades they take, and the P&L gap.
   Iterate.
5. **Output:** `strategies/specs/<name>.yaml`, versioned in git.

## Phase 3 -- spec -> backtest  (built: `scalper/`, `scalp.py backtest|stability`)
Implemented as an interpreted JSON spec rather than generated code (see below).

Generate `strategies/<name>.py` on the existing `RiskManagedStrategy` base and
run it through `walk_forward.py` on Databento 1-second bars (or tick data) with
realistic slippage (at least one tick per side for market orders), commissions and
`RiskLimits`. Pass bar: positive expectancy out of sample after costs; parameters
stable within +/-20%.

## Phase 4 -- paper -> live  (built: `live/`, `scalp.py live`; Tradovate path untested)
Tradovate demo account for at least 2-4 weeks through `engine/paper/loop.py`, rebuilt for
sub-minute polling or a streaming feed. Notifications on every fill,
risk event and kill switch: email to the configured address plus a push
channel (Telegram/Pushover), because email is too slow for scalping. Live only after
paper results match the backtest.

## Phase 5 -- daily report + AI reviewer  (built: `reports/`, `scalp.py report`)
End-of-day script: trades, P&L, win rate, expectancy, MFE/MAE, slippage vs
backtest, results by setup and by time of day, a chart per trade. Then a Claude review in
the role of an expert scalper, producing *proposals* only, each with a backtest
command attached. Nothing is applied automatically.

## Extra ideas
- Process new streams continuously; compare the bot's decisions with the trader's on the same day.
- News and economic calendar filter (CPI, FOMC, NFP).
- Filter for choppy, trending or low-volume days.
- Replay viewer: chart + transcript + bot decisions side by side.
