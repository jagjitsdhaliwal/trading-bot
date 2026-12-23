import numpy as np
import pandas as pd

from scalper.features import NUMERIC_FEATURES, compute_features, features_for_bars
from tests.scalper.conftest import make_session


def test_columns_and_values(session):
    f = compute_features(session)
    for c in NUMERIC_FEATURES:
        assert c in f, c
    t = pd.Timestamp("2026-03-03 10:30", tz="America/New_York").tz_convert("UTC")
    row = f.loc[t]
    assert row["in_rth"] == 1 and abs(row["mins_since_open"] - 60) < 1e-9
    assert not np.isnan(row["vwap"]) and not np.isnan(row["orh"]) and not np.isnan(row["onh"])
    early = f.loc[pd.Timestamp("2026-03-03 09:40", tz="America/New_York").tz_convert("UTC")]
    assert np.isnan(early["orh"])  # opening range not complete yet


def test_no_lookahead(session):
    full = compute_features(session)
    for cut in ("09:31:07", "10:15:42", "13:02:59"):
        t = pd.Timestamp(f"2026-03-03 {cut}", tz="America/New_York").tz_convert("UTC")
        part = compute_features(session.loc[:t])
        a, b = full.loc[t, NUMERIC_FEATURES], part.loc[t, NUMERIC_FEATURES]
        diff = [c for c in NUMERIC_FEATURES if not (np.isclose(a[c], b[c], equal_nan=True))]
        assert diff == [], f"features use future data at {cut}: {diff}"


def test_prior_day_levels_carry():
    bars = pd.concat([make_session("2026-03-03", 1), make_session("2026-03-04", 2)])
    fb = features_for_bars(bars)
    d1, d2 = sorted(fb)
    assert fb[d1]["pdh"].isna().all()
    assert fb[d2]["pdh"].notna().all()
