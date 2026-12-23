from extraction.autolayout import Box, _to_frac, resized_size, slug


def test_resized_size_high_res_tier():
    assert resized_size(1920, 1080) == (1920, 1080)       # fits: coordinates map 1:1
    w, h = resized_size(3840, 2160)
    assert w <= 2576 and abs(w / h - 16 / 9) < 0.01


def test_to_frac_clamps_and_orders():
    assert _to_frac(Box(x0=1920, y0=1080, x1=960, y1=540), 1920, 1080) == [0.5, 0.5, 0.5, 0.5]
    f = _to_frac(Box(x0=-10, y0=0, x1=100, y1=50), 1000, 500, pad=0.1)
    assert f[0] == 0.0 and f[2] > 0.1


def test_slug():
    assert slug("Some Trader | LIVE!") == "some_trader_live"
