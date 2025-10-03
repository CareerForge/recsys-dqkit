
import numpy as np
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import ContentNearDuplicateCheck, ResultStatus

def make_cluster_vectors(k=3, size=4, dim=16, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, dim))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    vectors = []
    labels = []
    for c in range(k):
        for _ in range(size):
            v = centers[c] + noise * rng.normal(size=dim)
            vectors.append(v)
            labels.append(c)
    # add some unique items
    for _ in range(5):
        v = rng.normal(size=dim); v = v / np.linalg.norm(v)
        vectors.append(v); labels.append(-1)
    X = np.vstack(vectors)
    return X, np.array(labels)

def test_near_duplicate_detection_pairs_and_clusters():
    X, labels = make_cluster_vectors(k=2, size=3, dim=12, noise=0.005, seed=123)
    n = X.shape[0]
    items = pd.DataFrame({"item_id": list(range(n)), "emb_"+pd.Series(range(12)).astype(str): list(range(12))})
    # expand embedding prefix columns
    for j in range(X.shape[1]):
        items[f"emb_{j}"] = X[:, j]
    users = pd.DataFrame({"user_id":[1,2,3]})
    # interactions with some items
    inter = pd.DataFrame({
        "user_id":[1]*50 + [2]*50,
        "item_id": list(range(5))*20,
        "timestamp": pd.date_range("2025-09-01", periods=100, freq="H")
    })
    ds = RSDataset.from_frames(users, items, inter)

    chk = ContentNearDuplicateCheck(embedding_prefix="emb_", similarity_threshold=0.97, topk=20, max_items=200, split_col=None)
    res = chk.run(ds)

    assert res.metrics["pairs_found"] > 0
    assert res.metrics["clusters"] >= 1
    assert res.metrics["dup_share"] > 0

def test_missing_embeddings_behaviour():
    items = pd.DataFrame({"item_id":[1,2,3], "title":["A","B","C"]})
    ds = RSDataset.from_frames(pd.DataFrame({"user_id":[1]}), items, None)
    res_fail = ContentNearDuplicateCheck(require_embeddings=True, split_col=None).run(ds)
    assert res_fail.status == ResultStatus.FAIL
    res_warn = ContentNearDuplicateCheck(require_embeddings=False, split_col=None).run(ds)
    assert res_warn.status == ResultStatus.WARN

