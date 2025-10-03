
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import numpy as np
import pandas as pd
from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

DEFAULT_STOPWORDS = {
    "the","a","an","and","or","with","for","to","of","on","in","by","gb","tb","kb",
    "black","white","red","blue","green","gray","grey","silver"
}

def _normalize_tokens(s: str, min_len: int = 2, lower: bool = True) -> List[str]:
    if not isinstance(s, str) or not s.strip():
        return []
    if lower:
        s = s.lower()
    toks = [t for t in _TOKEN_SPLIT_RE.split(s) if len(t) >= min_len]
    return [t for t in toks if t not in DEFAULT_STOPWORDS]

def _jaccard(a: List[str], b: List[str]) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    return inter / float(len(sa | sb))

def _blocking_key(token_list: List[str], k: int = 1) -> str:
    # simple block by first token(s) to reduce pairwise comparisons
    if not token_list:
        return "__empty__"
    return "|".join(token_list[:k])

def _pairwise_near_dups(
    df: pd.DataFrame,
    id_col: str,
    text_cols: List[str],
    threshold: float = 0.85,
    block_by: Optional[List[str]] = None,
    max_pairs: int = 5000,
) -> Tuple[pd.DataFrame, Dict[int, List[int]]]:
    """Return pairs DataFrame [id1,id2,sim] and clusters (union-find as dict)."""
    work = df[[id_col] + text_cols].copy()
    # Build a combined normalized token list per row
    def row_tokens(row):
        toks: List[str] = []
        for c in text_cols:
            toks.extend(_normalize_tokens(row.get(c)))
        # dedupe within row to stabilize jaccard
        # preserve order
        seen = set()
        unique = []
        for t in toks:
            if t not in seen:
                unique.append(t); seen.add(t)
        return unique

    work["_tokens"] = work.apply(row_tokens, axis=1)

    # Build blocks
    blocks = defaultdict(list)
    if block_by:
        if not set(block_by).issubset(df.columns):
            missing = list(set(block_by) - set(df.columns))
            raise ValueError(f"block_by columns missing: {missing}")
        blk_series = df[block_by].astype(str).agg("|".join, axis=1)
        for idx, blk in blk_series.items():
            blocks[blk].append(idx)
    else:
        # derive simple block from tokens (first token); fallback to empty block
        for idx, toks in work["_tokens"].items():
            blocks[_blocking_key(toks, 1)].append(idx)

    # Pairwise within blocks
    pairs: List[Tuple] = []
    parent = {}  # union-find
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for blk, idxs in blocks.items():
        # map idx to tokens/id
        ids = work.loc[idxs, id_col].tolist()
        toks = work.loc[idxs, "_tokens"].tolist()
        for (i, j) in combinations(range(len(idxs)), 2):
            sim = _jaccard(toks[i], toks[j])
            if sim >= threshold:
                a, b = ids[i], ids[j]
                pairs.append((a, b, float(sim), blk))
                union(a, b)
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break

    pairs_df = pd.DataFrame(pairs, columns=[f"{id_col}1", f"{id_col}2", "similarity", "block"]).sort_values("similarity", ascending=False)
    # Build clusters from union-find
    clusters: Dict[int, List[int]] = {}
    if pairs_df.shape[0] > 0:
        # ensure all ids in pairs are present in union-find structure
        all_ids = set(pairs_df[f"{id_col}1"]).union(set(pairs_df[f"{id_col}2"]))
        for nid in all_ids:
            parent.setdefault(nid, nid)
        for nid in list(all_ids):
            root = parent[nid]
            # compress path
            while parent[root] != root:
                root = parent[root]
            # map
            clusters.setdefault(root, []).append(nid)
        # ensure uniqueness in clusters
        clusters = {k: sorted(list(set(v))) for k, v in clusters.items()}
    return pairs_df, clusters

class DuplicateEntityCheck(Check):
    """
    Detect exact duplicate IDs and near-duplicate entities for users or items using token-Jaccard.
    """
    name = "DuplicateEntityCheck"
    requires = []  # validated per-entity

    def __init__(
        self,
        entity: str = "items",
        method: str = "token_jaccard",
        text_cols: Optional[List[str]] = None,
        threshold: float = 0.85,
        block_by: Optional[List[str]] = None,
        warn_pct: float = 0.05,
        fail_pct: float = 0.10,
        max_pairs: int = 5000,
    ) -> None:
        assert entity in {"users", "items", "both"}
        self.entity = entity
        self.method = method
        self.text_cols = text_cols
        self.threshold = float(threshold)
        self.block_by = block_by
        self.warn_pct = float(warn_pct)
        self.fail_pct = float(fail_pct)
        self.max_pairs = int(max_pairs)

    def _run_one(self, df: pd.DataFrame, id_col: str, label: str) -> Result:
        # exact duplicate IDs
        dup_mask = df.duplicated([id_col])
        exact_dup_count = int(dup_mask.sum())
        exact_groups = int(df.loc[dup_mask, id_col].nunique()) if exact_dup_count > 0 else 0

        metrics = {
            "entity": label,
            "exact_dup_count": exact_dup_count,
            "exact_dup_groups": exact_groups,
        }
        tables = {}

        # near-duplicates via token jaccard on text columns
        if self.method == "token_jaccard":
            # determine text columns
            text_cols = self.text_cols
            if text_cols is None:
                # simple heuristic defaults
                candidates = [c for c in ["title","name","description","text"] if c in df.columns]
                text_cols = candidates or []
            if not text_cols:
                summary = f"Exact dupes only; no text columns available for near-dup ({label})."
                status = ResultStatus.FAIL if exact_dup_count > 0 else ResultStatus.WARN
                metrics.update({"near_dup_pairs": 0, "clusters_count": 0, "largest_cluster": 0, "pct_entities_flagged": 0.0})
                return Result(self.name + f"::{label}", status, summary, metrics=metrics, tables=tables)

            pairs_df, clusters = _pairwise_near_dups(
                df=df, id_col=id_col, text_cols=text_cols,
                threshold=self.threshold, block_by=self.block_by, max_pairs=self.max_pairs
            )
            tables["near_duplicate_pairs"] = pairs_df.head(200)
            clusters_list = [v for v in clusters.values() if len(v) > 1]
            clusters_count = len(clusters_list)
            largest_cluster = max([len(v) for v in clusters_list]) if clusters_list else 0
            flagged_ids = set([*pairs_df[f"{id_col}1"].tolist(), *pairs_df[f"{id_col}2"].tolist()])
            pct_flagged = (len(flagged_ids) / max(1, df[id_col].nunique()))
            metrics.update({
                "near_dup_pairs": int(pairs_df.shape[0]),
                "clusters_count": int(clusters_count),
                "largest_cluster": int(largest_cluster),
                "pct_entities_flagged": round(pct_flagged, 4),
            })
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # status logic
        status = ResultStatus.PASS_
        if exact_dup_count > 0:
            status = ResultStatus.FAIL
        else:
            if metrics["pct_entities_flagged"] >= self.fail_pct:
                status = ResultStatus.FAIL
            elif metrics["pct_entities_flagged"] >= self.warn_pct:
                status = ResultStatus.WARN

        summary = (
            f"Exact dupes={exact_dup_count}; near-dup pairs={metrics.get('near_dup_pairs', 0)}; "
            f"clusters={metrics.get('clusters_count', 0)}; pct_flagged={metrics.get('pct_entities_flagged', 0.0):.2%}."
        )
        return Result(self.name + f"::{label}", status, summary, metrics=metrics, tables=tables)

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        results = []
        if self.entity in {"items", "both"}:
            if dataset.items is None:
                raise ValueError("items table not provided")
            dataset.require_cols(dataset.items, [dataset.schema.item_id], "items")
            results.append(self._run_one(dataset.items, dataset.schema.item_id, "items"))
        if self.entity in {"users", "both"}:
            if dataset.users is None:
                raise ValueError("users table not provided")
            dataset.require_cols(dataset.users, [dataset.schema.user_id], "users")
            results.append(self._run_one(dataset.users, dataset.schema.user_id, "users"))

        # If 'both', aggregate summary into a single Result with sub-metrics merged
        if len(results) == 1:
            return results[0]
        else:
            # combine metrics: sum counts, max pct, worst status
            worst = max(results, key=lambda r: {"PASS":0,"WARN":1,"FAIL":2}[r.status])  # type: ignore
            combined_metrics = {}
            for r in results:
                for k, v in r.metrics.items():
                    combined_metrics[f"{r.metrics['entity']}.{k}"] = v
            summary = " | ".join([r.summary for r in results])
            tables = {}
            for r in results:
                for name, tbl in r.tables.items():
                    tables[f"{r.metrics['entity']}.{name}"] = tbl
            return Result(self.name + "::both", worst.status, summary, metrics=combined_metrics, tables=tables)
