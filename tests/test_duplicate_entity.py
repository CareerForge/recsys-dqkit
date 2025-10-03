
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import DuplicateEntityCheck, ResultStatus

def test_exact_duplicate_item_ids_fail():
    items = pd.DataFrame({
        "item_id":[1,1,2,3],
        "title":["A","A","B","C"]
    })
    users = pd.DataFrame({"user_id":[10,11]})
    inter = pd.DataFrame({"user_id":[10,11], "item_id":[1,2], "timestamp":[1,2]})
    ds = RSDataset.from_frames(users, items, inter)
    res = DuplicateEntityCheck(entity="items").run(ds)
    assert res.status == ResultStatus.FAIL
    assert res.metrics["exact_dup_count"] == 1

def test_near_duplicates_token_jaccard():
    items = pd.DataFrame({
        "item_id":[101,102,103,104,105,106],
        "title":[
            "Apple iPhone 12 64GB Black",
            "Apple iPhone 12 - 64 GB (Black)",
            "Apple iPhone 13 128GB",
            "Samsung Galaxy S21",
            "iPhone12 64GB Black",
            "Case for iPhone 12"
        ],
        "category":["phone","phone","phone","phone","phone","accessory"]
    })
    users = pd.DataFrame({"user_id":[1,2]})
    inter = pd.DataFrame({"user_id":[1,2], "item_id":[101,102], "timestamp":[1,2]})
    ds = RSDataset.from_frames(users, items, inter)

    chk = DuplicateEntityCheck(entity="items", method="token_jaccard", text_cols=["title"], threshold=0.7, warn_pct=0.01, fail_pct=0.5)
    res = chk.run(ds)
    # Expect at least the two iPhone 12 entries (101,102) to link, and likely 105 joining cluster
    assert res.metrics["near_dup_pairs"] >= 2
    assert res.metrics["clusters_count"] >= 1
    assert res.metrics["largest_cluster"] >= 2
