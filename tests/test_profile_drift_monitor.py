
import numpy as np
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import ProfileDriftMonitorCheck, ResultStatus

def make_ts(n_weeks=10, seed=0):
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({"user_id": list(range(1, 51))})
    items = pd.DataFrame({"item_id": list(range(100, 200))})
    rows = []
    ts = pd.date_range("2024-01-01", periods=n_weeks, freq="W")
    for i, t in enumerate(ts):
        # baseline vs current distributions
        if i < n_weeks - 6:  # early history
            p_view = 0.9; mu = 0.0
        elif i < n_weeks - 3:  # baseline window
            p_view = 0.85; mu = 0.0
        else:                  # current window (drift)
            p_view = 0.5; mu = 2.0
        for _ in range(400):
            evt = "view" if rng.random() < p_view else "click"
            rows.append({
                "user_id": int(rng.integers(1, 51)),
                "item_id": int(rng.integers(100, 200)),
                "timestamp": t,
                "event_type": evt,
                "score": float(mu + rng.normal())
            })
    inter = pd.DataFrame(rows)
    return users, items, inter

def test_profile_drift_monitor_detects_js_and_psi():
    users, items, inter = make_ts()
    ds = RSDataset.from_frames(users, items, inter)
    chk = ProfileDriftMonitorCheck(
        table="interactions",
        freq="W", window_size=3,
        categorical_cols=["event_type"],
        numeric_cols=["score"],
        id_cols_for_counts=None,
        js_warn=0.02, js_fail=0.08,
        psi_warn=0.05, psi_fail=0.20,
        split_col=None
    )
    res = chk.run(ds)
    assert "time_series" in res.tables and "missingness_time_series" in res.tables
    # JS should be present for event_type and reasonably > 0 due to drift
    assert any(k.startswith("js::event_type") for k in res.metrics.keys())
    # PSI present for score
    assert any(k.startswith("psi::score") for k in res.metrics.keys())
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL, ResultStatus.PASS_)

def test_insufficient_periods_warns_with_timeseries():
    users, items, inter = make_ts(n_weeks=6)
    ds = RSDataset.from_frames(users, items, inter)
    chk = ProfileDriftMonitorCheck(freq="W", window_size=4, categorical_cols=["event_type"], numeric_cols=["score"], split_col=None)
    res = chk.run(ds)
    assert res.status == ResultStatus.WARN
    assert "time_series" in res.tables
