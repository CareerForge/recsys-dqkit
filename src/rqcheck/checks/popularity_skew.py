
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import math
import numpy as np
import pandas as pd
from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _gini_from_counts(counts: np.ndarray) -> float:
    # counts must be non-negative
    if counts.size == 0:
        return 0.0
    x = np.sort(counts.astype(float))
    if x.sum() == 0:
        return 0.0
    n = x.size
    cum = np.cumsum(x)
    # Gini = 1 - 2 * sum((n - i + 0.5) * x_i) / (n * sum_x)
    # But use equivalent stable form:
    g = (2.0 * np.sum((np.arange(1, n + 1) * x))) / (n * x.sum()) - (n + 1) / n
    return float(g)

def _hhi_from_counts(counts: np.ndarray) -> float:
    if counts.size == 0:
        return 0.0
    s = counts.astype(float)
    tot = s.sum()
    if tot == 0:
        return 0.0
    shares = s / tot
    return float(np.sum(shares ** 2))

class PopularitySkewCheck(Check):
    """
    Quantify popularity bias in interaction logs.

    Metrics:
      - Gini coefficient of item interaction counts
      - HHI (Herfindahl–Hirschman Index) of item shares
      - Head share: fraction of interactions in top P% items (or top_k)
      - Top-k coverage: fraction of interactions in top-k items
      - Long-tail interaction share (by count-based threshold)
      - Catalog coverage (unique interacted items / catalog items) if items are provided

    Filters:
      - split_col with allowed values (e.g., train)
      - positive_event_types to filter event_type if present
    """
    name = "PopularitySkewCheck"
    requires = ["interactions"]

    def __init__(
        self,
        head_item_pct: float = 0.2,          # top 20% items as "head"
        top_k: int = 10,
        longtail_method: str = "count_quantile",  # or "fixed_count"
        longtail_q: float = 0.2,             # bottom 20% by item counts are "long tail" when method=count_quantile
        longtail_count: int = 5,             # used when method=fixed_count
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,  # e.g., ["train"]
        positive_event_types: Optional[List[str]] = None,
        head_share_warn: float = 0.80,
        head_share_fail: float = 0.90,
        gini_warn: float = 0.80,
        gini_fail: float = 0.90,
    ) -> None:
        self.head_item_pct = float(head_item_pct)
        self.top_k = int(top_k)
        self.longtail_method = str(longtail_method)
        self.longtail_q = float(longtail_q)
        self.longtail_count = int(longtail_count)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.head_share_warn = float(head_share_warn)
        self.head_share_fail = float(head_share_fail)
        self.gini_warn = float(gini_warn)
        self.gini_fail = float(gini_fail)

    def _filter_interactions(self, inter: pd.DataFrame, ds: RSDataset) -> pd.DataFrame:
        df = inter
        # optional split filter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        # optional event type filter
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.item_id], "interactions")

        work = self._filter_interactions(inter, ds)
        counts = work.groupby(ds.schema.item_id).size().sort_values(ascending=False)
        n_items_active = int(counts.size)
        total = int(counts.sum())

        if n_items_active == 0 or total == 0:
            return Result(self.name, ResultStatus.WARN, "No interactions found for the specified filters.", metrics={
                "active_items": n_items_active, "total_interactions": total
            })

        counts_arr = counts.to_numpy()

        gini = max(0.0, min(1.0, _gini_from_counts(counts_arr)))
        hhi = _hhi_from_counts(counts_arr)

        # Head share by head_item_pct (top % by item count rank)
        head_n = max(1, int(math.ceil(self.head_item_pct * n_items_active)))
        head_share = float(counts_arr[:head_n].sum() / total)

        # Top-k coverage
        k = min(self.top_k, n_items_active)
        topk_share = float(counts_arr[:k].sum() / total)

        # Long tail by threshold
        if self.longtail_method == "count_quantile":
            thr = int(np.quantile(counts_arr, self.longtail_q))
            tail_mask = counts_arr <= thr
        elif self.longtail_method == "fixed_count":
            thr = self.longtail_count
            tail_mask = counts_arr <= thr
        else:
            raise ValueError("longtail_method must be one of {'count_quantile','fixed_count'}")
        tail_interaction_share = float(counts_arr[tail_mask].sum() / total)
        tail_item_count = int(tail_mask.sum())
        tail_item_pct = float(tail_item_count / n_items_active)

        # Catalog coverage if items provided
        catalog_size = None
        catalog_coverage = None
        if ds.items is not None and ds.schema.item_id in ds.items.columns:
            catalog_size = int(ds.items[ds.schema.item_id].nunique())
            if catalog_size > 0:
                catalog_coverage = float(n_items_active / catalog_size)

        # Build artifacts
        # Top items table (id, count, share)
        top_tbl = counts.head(min(50, n_items_active)).rename("count").reset_index()
        top_tbl["share"] = top_tbl["count"] / float(total)

        # Distribution summary table (quantiles)
        qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
        quant_vals = np.quantile(counts_arr, qs)
        dist_tbl = pd.DataFrame({"quantile": qs, "count": quant_vals.astype(int)})

        metrics = {
            "active_items": n_items_active,
            "total_interactions": total,
            "gini": round(gini, 6),
            "hhi": round(hhi, 6),
            "head_item_pct": self.head_item_pct,
            "head_item_count": head_n,
            "head_share": round(head_share, 6),
            "top_k": k,
            "topk_share": round(topk_share, 6),
            "longtail_method": self.longtail_method,
            "longtail_threshold": int(thr),
            "tail_interaction_share": round(tail_interaction_share, 6),
            "tail_item_count": tail_item_count,
            "tail_item_pct": round(tail_item_pct, 6),
            "catalog_size": catalog_size,
            "catalog_coverage": None if catalog_coverage is None else round(catalog_coverage, 6),
            "filters": {
                "split_col": self.split_col if (self.split_col and self.split_col in inter.columns) else None,
                "split_values": self.split_values,
                "positive_event_types": self.positive_event_types,
            },
        }

        # Status logic
        status = ResultStatus.PASS_
        reasons: List[str] = []
        if head_share >= self.head_share_fail or gini >= self.gini_fail:
            status = ResultStatus.FAIL
            if head_share >= self.head_share_fail: reasons.append("head_share_high")
            if gini >= self.gini_fail: reasons.append("gini_high")
        elif head_share >= self.head_share_warn or gini >= self.gini_warn:
            status = ResultStatus.WARN
            if head_share >= self.head_share_warn: reasons.append("head_share_warn")
            if gini >= self.gini_warn: reasons.append("gini_warn")

        summary = f"Head@{int(self.head_item_pct*100)}%={head_share:.2%}, Gini={gini:.3f}, HHI={hhi:.3f}. " + ("; ".join(reasons) if reasons else "OK")

        tables = {
            "top_items": top_tbl,
            "count_distribution_quantiles": dist_tbl,
        }
        return Result(self.name, status, summary, metrics=metrics, tables=tables)
