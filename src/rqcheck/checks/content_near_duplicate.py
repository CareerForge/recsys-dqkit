
from __future__ import annotations
from typing import Optional, List, Dict, Tuple, Iterable
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

# ---------- helpers ----------

def _ensure_2d(a: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        return a.reshape(1, -1)
    return a

def _normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = X.astype(float, copy=False)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.clip(norms, eps, None)
    return X / norms

def _pairs_from_block_cosine(X: np.ndarray, threshold: float, block: int = 2000, topk: Optional[int] = None) -> List[Tuple[int,int,float]]:
    """
    Compute cosine similarity pairs >= threshold.
    Uses block matrix multiplication to keep memory reasonable.
    Returns list of (i, j, sim) with i < j.
    """
    n, d = X.shape
    pairs: List[Tuple[int,int,float]] = []
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n)
        A = X[i0:i1]                          # (b, d)
        sims = A @ X.T                        # (b, n)
        # mask self-sim within the block
        for i in range(i0, i1):
            sims[i - i0, i] = -np.inf
        if topk is not None and topk < n:
            # keep only topk per row for efficiency
            idx_top = np.argpartition(-sims, kth=min(topk, sims.shape[1]-1), axis=1)[:, :topk]
            row_idx = np.arange(i1 - i0)[:, None]
            sel_vals = sims[row_idx, idx_top]
            mask = sel_vals >= threshold
            for r in range(sel_vals.shape[0]):
                cols = idx_top[r, mask[r]]
                vals = sel_vals[r, mask[r]]
                for c, v in zip(cols.tolist(), vals.tolist()):
                    ii = i0 + r; jj = c
                    if ii < jj:
                        pairs.append((ii, jj, float(v)))
        else:
            # dense threshold
            mask = sims >= threshold
            rr, cc = np.where(mask)
            for r, c in zip(rr.tolist(), cc.tolist()):
                ii = i0 + r; jj = c
                if ii < jj:
                    pairs.append((ii, jj, float(sims[r, c])))
    return pairs

def _connected_components(n: int, edges: Iterable[Tuple[int,int]]) -> List[List[int]]:
    parent = list(range(n))
    rank = [0]*n
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a,b):
        ra, rb = find(a), find(b)
        if ra == rb: return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
    for i,j in edges:
        union(i,j)
    comp_map: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        comp_map.setdefault(r, []).append(i)
    comps = [sorted(v) for v in comp_map.values() if len(v) >= 2]
    comps.sort(key=len, reverse=True)
    return comps

def _extract_matrix_from_items(items: pd.DataFrame, item_id_col: str, embedding_col: Optional[str], embedding_cols: Optional[List[str]], embedding_prefix: Optional[str]) -> Tuple[pd.DataFrame, Optional[np.ndarray], List[int]]:
    """
    Return (items_sub, X, row_indices) where X is (n,d) or None if not available.
    - If embedding_col is provided, expects sequences (list/np.array) per row. Drops rows with null/mismatched dims.
    - Else if embedding_cols provided, uses those numeric columns.
    - Else if embedding_prefix provided, uses all columns starting with the prefix (sorted).
    """
    df = items.copy()
    keep_idx = []
    X = None

    if embedding_col and embedding_col in df.columns:
        seqs = df[embedding_col]
        # find first non-null vector to determine dim
        dim = None
        for v in seqs:
            if isinstance(v, (list, tuple, np.ndarray)):
                arr = np.asarray(v, dtype=float)
                dim = int(arr.size)
                break
        if dim is not None:
            rows = []
            for i, v in seqs.items():
                if isinstance(v, (list, tuple, np.ndarray)):
                    arr = np.asarray(v, dtype=float).reshape(-1)
                    if arr.size == dim and np.isfinite(arr).all():
                        rows.append(arr)
                        keep_idx.append(i)
            if rows:
                X = np.vstack(rows)
    elif embedding_cols:
        cols = [c for c in embedding_cols if c in df.columns]
        if len(cols) >= 2:
            mat = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(mat).all(axis=1)
            X = mat[mask]
            keep_idx = np.where(mask)[0].tolist()
    elif embedding_prefix:
        cols = sorted([c for c in df.columns if c.startswith(embedding_prefix)])
        if len(cols) >= 2:
            mat = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(mat).all(axis=1)
            X = mat[mask]
            keep_idx = np.where(mask)[0].tolist()

    items_sub = df.iloc[keep_idx][[item_id_col] + [c for c in ["title","name"] if c in df.columns]].reset_index(drop=True)
    return items_sub, X, keep_idx

class ContentNearDuplicateCheck(Check):
    """
    Detect near-duplicate items using embedding cosine similarity.
    Accepts embeddings via:
      - `embedding_col`: a column with list/array vectors per row, or
      - `embedding_cols`: list of numeric columns, or
      - `embedding_prefix`: use all item columns starting with the prefix (sorted).
    Optionally uses interactions to compute popularity-weighted coverage.
    """
    name = "ContentNearDuplicateCheck"
    requires = ["items"]

    def __init__(
        self,
        embedding_col: Optional[str] = None,
        embedding_cols: Optional[List[str]] = None,
        embedding_prefix: Optional[str] = "emb_",
        similarity_threshold: float = 0.95,
        topk: Optional[int] = 50,
        max_items: int = 5000,
        sample_strategy: str = "popularity",   # "popularity" or "random"
        random_seed: int = 0,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,
        positive_event_types: Optional[List[str]] = None,
        require_embeddings: bool = True,
        dup_share_warn: float = 0.05,
        dup_share_fail: float = 0.15,
        max_cluster_warn: int = 5,
        max_cluster_fail: int = 10,
        sample_rows: int = 200,
    ) -> None:
        self.embedding_col = embedding_col
        self.embedding_cols = embedding_cols or []
        self.embedding_prefix = embedding_prefix
        self.similarity_threshold = float(similarity_threshold)
        self.topk = None if topk is None else int(topk)
        self.max_items = int(max_items)
        self.sample_strategy = sample_strategy
        self.random_seed = int(random_seed)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.require_embeddings = bool(require_embeddings)
        self.dup_share_warn = float(dup_share_warn)
        self.dup_share_fail = float(dup_share_fail)
        self.max_cluster_warn = int(max_cluster_warn)
        self.max_cluster_fail = int(max_cluster_fail)
        self.sample_rows = int(sample_rows)

    def _filter_interactions(self, inter: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if inter is None:
            return None
        df = inter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def _select_items_subset(self, items: pd.DataFrame, inter: Optional[pd.DataFrame], item_id_col: str) -> pd.Index:
        if items.shape[0] <= self.max_items:
            return items.index
        if self.sample_strategy == "popularity" and inter is not None and item_id_col in inter.columns:
            counts = inter.groupby(item_id_col).size().sort_values(ascending=False)
            top_ids = counts.head(self.max_items).index
            idx = items.index[items[item_id_col].isin(top_ids)]
            if idx.shape[0] >= min(self.max_items, items.shape[0]):
                return idx
            # fallback to random to fill remaining
        rng = np.random.default_rng(self.random_seed)
        idx_sample = rng.choice(items.index.to_numpy(), size=self.max_items, replace=False)
        return pd.Index(idx_sample)

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        items = ds.items
        idi = ds.schema.item_id
        ds.require_cols(items, [idi], "items")
        inter = self._filter_interactions(ds.interactions, ds)

        # Optional subset for scalability
        subset_idx = self._select_items_subset(items, inter, idi)
        items_sel = items.loc[subset_idx].copy()

        # Extract embeddings
        items_sub, X, keep_idx_global = _extract_matrix_from_items(items_sel, idi, self.embedding_col, self.embedding_cols, self.embedding_prefix)
        if X is None or X.size == 0:
            msg = "No usable embeddings found in items. Provide 'embedding_col' (list/array per row) or numeric 'embedding_cols' / 'embedding_prefix'."
            if self.require_embeddings:
                return Result(self.name, ResultStatus.FAIL, msg, metrics={"missing_embeddings": True})
            else:
                return Result(self.name, ResultStatus.WARN, msg + " Skipping check.", metrics={"missing_embeddings": True})

        # Normalize and compute pairs above threshold
        Xn = _normalize_rows(_ensure_2d(X))
        pairs = _pairs_from_block_cosine(Xn, threshold=self.similarity_threshold, block=2000, topk=self.topk)

        n = Xn.shape[0]
        edges = [(i, j) for (i, j, s) in pairs]
        comps = _connected_components(n, edges)
        # Map index to cluster id
        idx2cluster = {}
        for cid, comp in enumerate(comps):
            for i in comp:
                idx2cluster[i] = cid
        in_cluster = np.array([i in idx2cluster for i in range(n)])
        n_in_clusters = int(in_cluster.sum())

        # Metrics
        cluster_sizes = [len(c) for c in comps]
        cluster_count = int(len(comps))
        max_cluster = int(max(cluster_sizes) if cluster_sizes else 1)
        dup_share = float(n_in_clusters / max(n, 1))

        # Popularity-weighted share of interactions on duplicated items
        inter_share_dup = None
        if inter is not None and idi in inter.columns:
            dup_item_ids = items_sub.loc[in_cluster, idi]
            inter_sel = inter[inter[idi].isin(items_sub[idi])]
            denom = int(inter_sel.shape[0])
            if denom > 0:
                inter_share_dup = float(inter_sel[inter_sel[idi].isin(dup_item_ids)].shape[0] / denom)

        # Build tables
        tbl_pairs = None
        if pairs:
            df_pairs = pd.DataFrame(pairs, columns=["i","j","similarity"])
            df_pairs["item_id_i"] = items_sub.loc[df_pairs["i"], idi].values
            df_pairs["item_id_j"] = items_sub.loc[df_pairs["j"], idi].values
            keep_cols = ["item_id_i","item_id_j","similarity"]
            if "title" in items_sub.columns:
                df_pairs["title_i"] = items_sub.loc[df_pairs["i"], "title"].astype(str).values
                df_pairs["title_j"] = items_sub.loc[df_pairs["j"], "title"].astype(str).values
                keep_cols = ["item_id_i","title_i","item_id_j","title_j","similarity"]
            tbl_pairs = df_pairs[keep_cols].sort_values("similarity", ascending=False).head(self.sample_rows)

        # Cluster summaries
        cluster_rows = []
        if comps:
            # join interaction counts if available for representative selection
            pop = None
            if inter is not None and idi in inter.columns:
                pop = inter.groupby(idi).size()
            for cid, comp in enumerate(comps):
                item_ids = items_sub.loc[comp, idi].tolist()
                size = len(item_ids)
                rep = item_ids[0]
                if pop is not None:
                    # choose most popular as representative
                    rep = pd.Series(item_ids).map(pop).fillna(0).astype(float).idxmax()
                    rep = item_ids[rep] if isinstance(rep, (int, np.integer)) else item_ids[0]
                cluster_rows.append({"cluster_id": cid, "size": size, "representative_item_id": rep, "item_ids": item_ids[:50]})
        tbl_clusters = pd.DataFrame(cluster_rows).sort_values("size", ascending=False).head(self.sample_rows)

        # Category breakdown (optional)
        cat_tbl = None
        if ds.items is not None and "category" in ds.items.columns and not items_sub.empty:
            cat_map = ds.items.set_index(idi)["category"]
            dup_ids = items_sub.loc[in_cluster, idi]
            ser = dup_ids.map(cat_map)
            cat_tbl = ser.value_counts().rename("dup_items").reset_index().rename(columns={"index":"category"})

        # Status
        status = ResultStatus.PASS_
        reasons: List[str] = []
        if dup_share >= self.dup_share_fail:
            status = ResultStatus.FAIL; reasons.append("dup_share>=fail")
        elif dup_share >= self.dup_share_warn:
            status = ResultStatus.WARN; reasons.append("dup_share>=warn")
        if max_cluster >= self.max_cluster_fail:
            status = ResultStatus.FAIL; reasons.append("max_cluster>=fail")
        elif max_cluster >= self.max_cluster_warn and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("max_cluster>=warn")

        summary = (
            f"items={n}, pairs={len(pairs)}, clusters={cluster_count}, dup_share={dup_share:.1%}, "
            f"max_cluster={max_cluster}" +
            (f", inter_dup_share={inter_share_dup:.1%}" if inter_share_dup is not None else "") +
            ("; " + ", ".join(reasons) if reasons else " | OK")
        )

        metrics = {
            "n_items_selected": int(n),
            "pairs_found": int(len(pairs)),
            "clusters": int(cluster_count),
            "dup_share": float(dup_share),
            "max_cluster_size": int(max_cluster),
            "interaction_share_on_duplicates": None if inter_share_dup is None else float(inter_share_dup),
            "similarity_threshold": self.similarity_threshold,
            "topk": self.topk,
            "max_items": self.max_items,
            "sample_strategy": self.sample_strategy,
        }

        tables: Dict[str, pd.DataFrame] = {}
        if tbl_pairs is not None and not tbl_pairs.empty:
            tables["duplicate_pairs"] = tbl_pairs
        if not tbl_clusters.empty:
            tables["duplicate_clusters"] = tbl_clusters
        if cat_tbl is not None:
            tables["duplicates_by_category"] = cat_tbl

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
