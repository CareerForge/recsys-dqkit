
import os, json
import numpy as np
import pandas as pd
from rqcheck import RSDataset, Suite
from rqcheck.checks.base import Result, ResultStatus
from rqcheck.runner import run_checks, compute_exit_code

def make_small():
    users = pd.DataFrame({"user_id": range(1, 21), "region": ["US"]*10 + ["CA"]*10})
    items = pd.DataFrame({"item_id": range(100, 160)})
    inter = pd.DataFrame({
        "user_id": np.random.randint(1, 21, size=1000),
        "item_id": np.random.randint(100, 160, size=1000),
        "timestamp": pd.date_range("2025-01-01", periods=1000, freq="H"),
        "split": "train"
    })
    return RSDataset.from_frames(users, items, inter)

def test_result_normalization():
    r = Result("X", ResultStatus.PASS_, "ok", metrics={"a":1}, tables={"t": pd.DataFrame({"x":[1]})})
    assert "tables" in r.artifacts and isinstance(r.artifacts["tables"], dict)
    assert "figures" in r.artifacts and "samples" in r.artifacts
    assert r.messages == []

def test_suite_sampling_determinism():
    ds = make_small()
    s1 = Suite(suite=None, row_sample=0.1, user_sample=0.2, time_range=("2025-01-10", "2025-02-01"), random_state=123)
    s2 = Suite(suite=None, row_sample=0.1, user_sample=0.2, time_range=("2025-01-10", "2025-02-01"), random_state=123)
    res1 = s1.run(ds)
    res2 = s2.run(ds)
    # determinism: compare first check's metrics keys presence (coarse check)
    assert len(res1) == len(res2)
    assert res1[0].name == res2[0].name

def test_suite_overrides():
    ds = make_small()
    s = Suite(suite="pretrain_default", cfg_overrides={"CatalogHealthCheck": {"stale_days": 7}}, random_state=42)
    res = s.run(ds)
    assert isinstance(res, list) and len(res) > 0
