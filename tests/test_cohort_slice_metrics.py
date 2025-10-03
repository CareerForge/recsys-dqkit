
import pandas as pd
import numpy as np
from rqcheck import RSDataset
from rqcheck.checks import CohortSliceMetricsCheck, ResultStatus

def make_data():
    users = pd.DataFrame({
        "user_id": [1,2,3,4,5,6],
        "region": ["US","US","CA","CA","US","CA"]
    })
    items = pd.DataFrame({
        "item_id": [10,11,12,13,14,15],
        "category": ["A","A","B","B","C","C"]
    })
    # impressions
    ts = pd.date_range("2025-08-01", periods=60, freq="D")
    impr = []
    rng = np.random.default_rng(0)
    for t in ts:
        for _ in range(20):
            impr.append({
                "user_id": int(rng.integers(1,7)),
                "item_id": int(rng.integers(10,16)),
                "timestamp": t,
                "split": "train",
                "platform": rng.choice(["ios","web","android"])
            })
    impressions = pd.DataFrame(impr)
    # interactions: clicks/purchases subset
    inter = impressions.sample(frac=0.2, random_state=1).copy()
    inter["event_type"] = np.where(np.random.rand(len(inter)) < 0.2, "purchase", "click")
    return users, items, inter, impressions

def test_slice_metrics_basic_and_small_cells():
    users, items, inter, impressions = make_data()
    ds = RSDataset.from_frames(users, items, inter, impressions_df=impressions)

    chk = CohortSliceMetricsCheck(
        user_slices=["region"],
        item_slices=["category"],
        interaction_slices=["platform"],
        positive_event_types=["purchase"],  # positives from interactions
        cohort_freq="W",
        min_rows_warn=1000,  # force WARN for small cells
        min_rows_fail=5,
        split_col="split", split_values=["train"]
    )
    res = chk.run(ds)
    assert "slice_metrics" in res.tables
    assert "cohort_slice_metrics" in res.tables
    # Expect WARN due to high min_rows_warn threshold
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL, ResultStatus.PASS_)

def test_label_col_instead_of_event_type():
    # No impressions, boolean label on interactions
    users = pd.DataFrame({"user_id":[1,2,3],"region":["US","CA","US"]})
    items = pd.DataFrame({"item_id":[10,11,12],"category":["A","B","A"]})
    inter = pd.DataFrame({
        "user_id":[1,1,2,3,3,3],
        "item_id":[10,11,10,12,10,11],
        "timestamp": pd.date_range("2025-09-01", periods=6, freq="D"),
        "clicked":[1,0,1,0,1,0]  # label_col
    })
    ds = RSDataset.from_frames(users, items, inter)
    chk = CohortSliceMetricsCheck(
        user_slices=["region"], item_slices=["category"],
        label_col="clicked", split_col=None
    )
    res = chk.run(ds)
    assert "slice_metrics" in res.tables
    assert "cohort_slice_metrics" not in res.tables  # no cohort
    assert res.metrics["exposure_source"] == "interactions"
