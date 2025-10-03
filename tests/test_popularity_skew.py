
import numpy as np
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import PopularitySkewCheck, ResultStatus

def make_interactions_skewed(n_head=1, n_tail=9, head_count=90, tail_count=10, split=True):
    items = []
    counts = []
    # head items
    for i in range(n_head):
        items.append(i)
        counts.append(head_count)
    # tail items
    for j in range(n_tail):
        items.append(n_head + j)
        counts.append(tail_count)
    user_id = []
    item_id = []
    ts = []
    split_vals = []
    t = 0
    u = 1
    for item, c in zip(items, counts):
        for k in range(c):
            user_id.append(u)
            item_id.append(item)
            ts.append(t); t += 1
            split_vals.append("train" if split else "all")
    inter = pd.DataFrame({"user_id":user_id, "item_id": item_id, "timestamp": ts})
    if split:
        inter["split"] = split_vals
    users = pd.DataFrame({"user_id":[u]})
    items_df = pd.DataFrame({"item_id": items})
    return users, items_df, inter

def test_popularity_metrics_and_status():
    users, items, inter = make_interactions_skewed(n_head=1, n_tail=4, head_count=80, tail_count=5, split=True)
    ds = RSDataset.from_frames(users, items, inter)
    chk = PopularitySkewCheck(head_item_pct=0.2, top_k=3, head_share_warn=0.6, head_share_fail=0.8)
    res = chk.run(ds)
    assert "gini" in res.metrics and "hhi" in res.metrics
    assert res.metrics["head_item_count"] >= 1
    assert res.metrics["head_share"] > 0.6
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_longtail_quantile_and_catalog_coverage():
    # balanced-ish but with many items of small counts so tail exists
    users, items, inter = make_interactions_skewed(n_head=2, n_tail=8, head_count=20, tail_count=2, split=False)
    ds = RSDataset.from_frames(users, items, inter)
    chk = PopularitySkewCheck(split_col=None, longtail_method="count_quantile", longtail_q=0.5)
    res = chk.run(ds)
    assert res.metrics["tail_item_count"] > 0
    assert res.metrics["catalog_size"] == items["item_id"].nunique()
    assert 0 < res.metrics["catalog_coverage"] <= 1

def test_filter_by_split_and_event_type():
    # create clicks and purchases; only count clicks in train
    users, items, inter = make_interactions_skewed(n_head=1, n_tail=2, head_count=10, tail_count=5, split=True)
    inter["event_type"] = ["click"] * len(inter)
    # mark half as val; ensure filter works
    inter.loc[inter.index[::3], "split"] = "val"
    ds = RSDataset.from_frames(users, items, inter)
    chk = PopularitySkewCheck(split_col="split", split_values=["train"], positive_event_types=["click"])
    res = chk.run(ds)
    assert res.metrics["filters"]["split_col"] == "split"
    assert res.metrics["active_items"] <= items.shape[0]
