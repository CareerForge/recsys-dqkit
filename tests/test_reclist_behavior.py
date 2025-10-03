
import numpy as np
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import RecListBehavioralCheck, ResultStatus

def make_ds_and_predictions(K=5, n_users=20, n_items=50, seed=0):
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({"user_id": list(range(1, n_users+1)), "region": rng.choice(["US","CA"], size=n_users)})
    items = pd.DataFrame({"item_id": list(range(100, 100+n_items)), "category": rng.choice(list("ABC"), size=n_items)})
    # interactions
    inter = []
    ts = pd.date_range("2025-09-01", periods=200, freq="H")
    for _ in range(400):
        inter.append({"user_id": int(rng.integers(1, n_users+1)), "item_id": int(rng.integers(100, 100+n_items)), "timestamp": rng.choice(ts)})
    inter = pd.DataFrame(inter)
    # predictions: top-K with some duplicates induced for a couple users
    rows = []
    for u in users["user_id"]:
        items_u = rng.choice(items["item_id"], size=K, replace=False)
        for r, it in enumerate(items_u, start=1):
            rows.append({"user_id": u, "item_id": int(it), "rank": r, "score": float(K - r + 1)})
    # Add a duplicate item in one user's list intentionally
    rows.append({"user_id": 1, "item_id": rows[0]["item_id"], "rank": K, "score": 0.01})
    pred = pd.DataFrame(rows)
    return RSDataset.from_frames(users, items, inter), pred

def test_behavioral_metrics_and_tables():
    ds, pred = make_ds_and_predictions()
    chk = RecListBehavioralCheck(k=5, split_col=None)
    res = chk.run(ds, predictions=pred)
    assert res.metrics["k"] == 5
    assert "per_user_list_issues" in res.tables and "top_recommended_items" in res.tables
    assert res.metrics["coverage_at_k"] >= 0.0
    assert res.metrics["user_coverage_at_k"] >= 0.0
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN, ResultStatus.FAIL)

def test_missing_predictions_warn_or_fail():
    ds, pred = make_ds_and_predictions()
    # default: require_predictions=False -> WARN
    res = RecListBehavioralCheck(split_col=None).run(ds)
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)
    # require -> FAIL
    res2 = RecListBehavioralCheck(require_predictions=True, split_col=None).run(ds)
    assert res2.status == ResultStatus.FAIL
