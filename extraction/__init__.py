"""Phase 1: turn recorded live-trading streams into a structured trade log.

Pipeline (see extraction/pipeline.py):
  download -> transcribe -> speech events -> position-cell change detection
  -> vision reads of the position panel -> fuse into fills/trades
  -> align to CME time with Databento -> trades.json + review report
"""
