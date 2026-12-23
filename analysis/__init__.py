"""Phase 2: turn the extracted trade log into a validated strategy spec.

  dataset   -> features at each of the trader's entries + at moments they stayed flat
  annotate  -> Claude reads each trade (chart frames, transcript, features) -> structured notes
  mine      -> setup statistics + interpretable models of when they enter
  propose   -> Claude drafts a StrategySpec from the evidence (a draft for a human to review)
  validate  -> replay the spec on held-out streams' days; compare with what the trader did
"""
