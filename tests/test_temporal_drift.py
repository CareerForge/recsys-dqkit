
import pandas as pd
import numpy as np
from rqcheck import RSDataset
from rqcheck.checks import TemporalDriftSeasonalityCheck, ResultStatus

def make_two_windows(freq="D", window_size=7):
    # Build 3*window_size buckets; last window has smaller volume & flipped event_type share
    n = window_size * 3
    ts = pd.date_range("2024-01-01", periods=n, freq=freq)
    users = pd.DataFrame({"user_id": list(range(1, 6))})
    items = pd.DataFrame({"item_id": list(range(10, 20))})

    rows = []
    # baseline = middle block; current = last block
    for i, t in enumerate(ts):
        if i < window_size:        # early (ignored)
            clicks, purchases = 10, 2
        elif i < 2*window_size:    # baseline
            clicks, purchases = 12, 3
        else:                      # current (lower volume, inverted shares)
            clicks, purchases = 6, 9
        # create interactions
        for _ in range(clicks):
            rows.append({"user_id": np.random.randint(1,6), "item_id": np.random.randint(10,20), "timestamp": t, "event_type":"click"})
        for _ in range(purchases):
            rows.append({"user_id": np.random.randint(1,6), "item_id": np.random.randint(10,20), "timestamp": t, "event_type":"purchase"})
    inter = pd.DataFrame(rows)
    inter["split"] = "train"
    return users, items, inter

def test_volume_and_event_type_js_drift_detected():
    users, items, inter = make_two_windows(window_size=5)
    ds = RSDataset.from_frames(users, items, inter)

    chk = TemporalDriftSeasonalityCheck(
        freq="D", window_size=5,
        interactions_categorical_cols=["event_type"],
        split_col="split", split_values=["train"],
        js_warn=0.05, js_fail=0.1,
        volume_warn=0.20, volume_fail=0.40
    )
    res = chk.run(ds)
    # Volume decreased (current window has fewer interactions)
    assert abs(res.metrics["volume_change"]) > 0
    # Event type distribution drift should be noticeable
    assert res.metrics["js_categorical"]["event_type"] >= 0.05
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_seasonality_tables_present():
    users = pd.DataFrame({"user_id":[1,2]})
    items = pd.DataFrame({"item_id":[10,11]})
    ts = pd.date_range("2024-02-01", periods=48, freq="H")
    inter = pd.DataFrame({
        "user_id": [1,2]*24,
        "item_id": [10,11]*24,
        "timestamp": ts,
        "event_type": ["click"]*48,
        "split":"train"
    })
    ds = RSDataset.from_frames(users, items, inter)
    chk = TemporalDriftSeasonalityCheck(freq="H", window_size=8, interactions_categorical_cols=["event_type"], split_col="split", split_values=["train"])
    res = chk.run(ds)
    assert "seasonality_weekday" in res.tables
    assert "seasonality_hour" in res.tables
    assert "time_series" in res.tables

def test_numeric_psi_flags():
    # baseline uniform 0..1, current shifted to 0.7..1.0
    users = pd.DataFrame({"user_id":[1,2,3]})
    items = pd.DataFrame({"item_id":[10,11,12]})
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = []
    for i, t in enumerate(dates):
        val = np.random.rand() if i < 10 else (0.7 + 0.3*np.random.rand())
        rows.append({"user_id": (i%3)+1, "item_id": (i%3)+10, "timestamp": t, "score": val, "event_type":"click", "split":"train"})
        rows.append({"user_id": (i%3)+1, "item_id": (i%3)+10, "timestamp": t, "score": val, "event_type":"click", "split":"train"})
    inter = pd.DataFrame(rows)
    ds = RSDataset.from_frames(users, items, inter)

    chk = TemporalDriftSeasonalityCheck(freq="D", window_size=5, interactions_numeric_cols=["score"], interactions_categorical_cols=["event_type"], split_col="split", split_values=["train"], psi_warn=0.05, psi_fail=0.1)
    res = chk.run(ds)
    assert res.metrics["psi_numeric"]["score"] >= 0.05
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)
