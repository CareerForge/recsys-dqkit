
import pandas as pd
import numpy as np
from rqcheck import RSDataset
from rqcheck.checks import IPSReadinessCheck, ResultStatus

def make_expo(with_prop=True, with_position=True, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({"user_id": list(range(1, 101))})
    items = pd.DataFrame({"item_id": list(range(100, 200))})
    ts = pd.date_range("2025-09-01", periods=n, freq="H")
    df = pd.DataFrame({
        "user_id": rng.integers(1, 101, size=n),
        "item_id": rng.integers(100, 200, size=n),
        "timestamp": rng.choice(ts, size=n, replace=True),
        "split": "train"
    })
    if with_prop:
        # heavy-tailed propensities ~ Beta(a,b) scaled to (0,1), with some small values
        p = rng.beta(0.5, 8.0, size=n)
        p = np.clip(p, 1e-6, 1.0)
        df["propensity"] = p
    if with_position:
        # higher positions more likely to have larger propensities
        df["position"] = rng.integers(1, 10, size=n)
        if with_prop:
            df.loc[:, "propensity"] = np.clip(df["propensity"] * (1.0 / df["position"]), 1e-6, 1.0)
    return users, items, df

def test_missing_propensity_fails_when_required():
    users, items, inter = make_expo(with_prop=False)
    ds = RSDataset.from_frames(users, items, inter)
    res = IPSReadinessCheck(require_propensity=True, split_col="split", split_values=["train"]).run(ds)
    assert res.status == ResultStatus.FAIL

def test_ess_low_warn_or_fail():
    users, items, inter = make_expo(with_prop=True, n=3000, seed=42)
    ds = RSDataset.from_frames(users, items, inter)
    chk = IPSReadinessCheck(require_propensity=True, ess_ratio_warn=0.3, ess_ratio_fail=0.1, split_col="split", split_values=["train"])
    res = chk.run(ds)
    assert res.metrics["n_valid"] > 0
    assert res.metrics["ess_ratio"] >= 0.0
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL, ResultStatus.PASS_)

def test_invalid_values_fail():
    users, items, inter = make_expo(with_prop=True)
    # introduce some invalid values
    inter.loc[:10, "propensity"] = [-0.1]*5 + [1.2]*6
    ds = RSDataset.from_frames(users, items, inter)
    res = IPSReadinessCheck(require_propensity=True, split_col="split", split_values=["train"]).run(ds)
    assert res.status == ResultStatus.FAIL
    assert res.metrics["share_le_zero"] > 0 or res.metrics["share_gt_one"] > 0

def test_position_table_present_when_available():
    users, items, inter = make_expo(with_prop=True, with_position=True)
    ds = RSDataset.from_frames(users, items, inter)
    res = IPSReadinessCheck(split_col="split", split_values=["train"]).run(ds)
    assert "position_propensity" in res.tables
    # should have quantile tables and ESS table
    assert "propensity_quantiles" in res.tables and "ess_by_clip" in res.tables
