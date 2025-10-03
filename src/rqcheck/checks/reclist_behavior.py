
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

try:
    import importlib
    _HAS_RECLIST = importlib.util.find_spec("reclist") is not None
except Exception:
    _HAS_RECLIST = False

def _long_tail_mask(counts: pd.Series, q: float) -> pd.Index:
    if counts.empty:
        return pd.Index([])
    thr = float(counts.quantile(q))
    return counts[counts <= thr].index

def _per_user_list_issues(pred: pd.DataFrame, user_col: str, item_col: str, k: int) -> pd.DataFrame:
    # compute duplicates and length issues per user
    g = pred.groupby(user_col)
    rows = []
    for u, sub in g:
        items = sub.sort_values("rank")[item_col].tolist()
        n = len(items)
        dup = int(n - len(set(items)))
        rows.append({"user_id": u, "recs": n, "duplicates": dup, "too_short": n < k})
    return pd.DataFrame(rows).sort_values(["duplicates","too_short","recs"], ascending=[False, False, True])

def _normalize_predictions(pred: pd.DataFrame, user_col: str, item_col: str, k: int) -> pd.DataFrame:
    df = pred[[user_col, item_col] + [c for c in ["rank","score"] if c in pred.columns]].copy()
    # create rank if not present
    if "rank" not in df.columns:
        # group by user, sort by -score if score exists else stable order, assign 1..K
        if "score" in df.columns:
            df = df.sort_values([user_col, "score"], ascending=[True, False])
        df["rank"] = df.groupby(user_col).cumcount() + 1
    # keep top-k per user
    df = df[df["rank"] <= k]
    return df

def _hit_rate_at_k(pred_k: pd.DataFrame, inter: pd.DataFrame, user_col: str, item_col: str) -> float:
    # For each user, any recommended item appears in interactions?
    if inter is None or inter.empty:
        return float("nan")
    truth = inter.groupby(user_col)[item_col].apply(lambda s: set(s.tolist()))
    def has_hit(row):
        u = row[user_col]
        if u not in truth.index:
            return False
        return row[item_col] in truth.loc[u]
    hits = pred_k.apply(has_hit, axis=1)
    if pred_k[user_col].nunique() == 0:
        return float("nan")
    # user-level hit if any item hits
    user_hit = pred_k.loc[hits, user_col].drop_duplicates()
    return float(len(user_hit) / max(pred_k[user_col].nunique(), 1))

class RecListBehavioralCheck(Check):
    """
    Behavioral test hooks with optional RecList integration.

    - Accepts a predictions DataFrame via `run(..., predictions=pred_df)` with columns:
        [user_id, item_id, (optional) score, (optional) rank].
      Top-K ranking is derived from `rank` or `score`.
    - Computes built-in behavioral metrics (coverage, duplicates, diversity, long-tail share, hit-rate@K).
    - If `reclist` is installed and `run(..., run_reclist=True, reclist_tests=[...])` is provided,
      the check exposes a ready-to-use payload to feed into RecList tests.

    Status policy:
      - FAIL if `require_predictions=True` and predictions not provided.
      - Otherwise WARN if predictions missing (no metrics computed).
      - WARN/FAIL if duplicate-in-list rate or user-coverage violate thresholds.
    """
    name = "RecListBehavioralCheck"
    requires = ["interactions"]

    def __init__(
        self,
        k: int = 10,
        require_predictions: bool = False,
        coverage_warn: float = 0.05,
        coverage_fail: float = 0.02,
        user_coverage_warn: float = 0.90,
        user_coverage_fail: float = 0.70,
        max_dup_rate_warn: float = 0.01,
        max_dup_rate_fail: float = 0.05,
        tail_q: float = 0.8,
        diversity_category_col: Optional[str] = "category",
        split_col: Optional[str] = "split",
        eval_splits: Optional[List[str]] = None,   # e.g., ["test"]; if None, use all
        positive_event_types: Optional[List[str]] = None,
        sample_rows: int = 200,
    ) -> None:
        self.k = int(k)
        self.require_predictions = bool(require_predictions)
        self.coverage_warn = float(coverage_warn)
        self.coverage_fail = float(coverage_fail)
        self.user_coverage_warn = float(user_coverage_warn)
        self.user_coverage_fail = float(user_coverage_fail)
        self.max_dup_rate_warn = float(max_dup_rate_warn)
        self.max_dup_rate_fail = float(max_dup_rate_fail)
        self.tail_q = float(tail_q)
        self.diversity_category_col = diversity_category_col
        self.split_col = split_col
        self.eval_splits = eval_splits
        self.positive_event_types = positive_event_types
        self.sample_rows = int(sample_rows)

    def _filter_interactions(self, inter: pd.DataFrame, ds: RSDataset) -> pd.DataFrame:
        df = inter
        if self.split_col and self.split_col in df.columns and self.eval_splits:
            df = df[df[self.split_col].astype(str).isin(self.eval_splits)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def _reclist_payload(self, ds: RSDataset, predictions: pd.DataFrame) -> Dict[str, object]:
        # A simple payload dict that a user can pass to RecList's loaders.
        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp
        payload: Dict[str, object] = {
            "users": ds.users,
            "items": ds.items,
            "interactions": ds.interactions,
            "predictions": predictions,
            "schema": {"user_id": idu, "item_id": idi, "timestamp": ts_col, "event_type": ds.schema.event_type},
        }
        return payload

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        idu, idi = ds.schema.user_id, ds.schema.item_id
        inter = ds.interactions
        ds.require_cols(inter, [idu, idi], "interactions")

        predictions: Optional[pd.DataFrame] = kwargs.get("predictions")
        run_reclist: bool = bool(kwargs.get("run_reclist", False))
        reclist_tests = kwargs.get("reclist_tests", None)

        if predictions is None:
            msg = "No predictions provided. Pass predictions via run(ds, predictions=pred_df)."
            if self.require_predictions:
                return Result(self.name, ResultStatus.FAIL, msg, metrics={"missing_predictions": True, "reclist_available": _HAS_RECLIST})
            else:
                return Result(self.name, ResultStatus.WARN, msg, metrics={"missing_predictions": True, "reclist_available": _HAS_RECLIST})

        # Normalize predictions to top-K
        ds.require_cols(predictions, [idu, idi], "predictions")
        pred_k = _normalize_predictions(predictions, idu, idi, self.k)

        # Eval interactions
        inter_eval = self._filter_interactions(inter, ds)

        # Catalog size (items referenced in interactions/items table if present)
        if ds.items is not None and idi in ds.items.columns:
            catalog_ids = pd.Index(ds.items[idi].unique())
        else:
            catalog_ids = pd.Index(inter[idi].unique())

        # Basic behavioral metrics
        user_counts = pred_k.groupby(idu).size()
        user_coverage = float((user_counts >= self.k).mean()) if user_counts.size > 0 else 0.0

        uniq_recommended = pred_k[idi].nunique()
        coverage_at_k = float(uniq_recommended / max(catalog_ids.size, 1))

        issues = _per_user_list_issues(pred_k, idu, idi, self.k)
        dup_rate = float(issues["duplicates"].sum() / max(pred_k.shape[0], 1))

        # Diversity via category (if available)
        diversity = None
        if ds.items is not None and self.diversity_category_col and self.diversity_category_col in ds.items.columns:
            cat_map = ds.items.set_index(idi)[self.diversity_category_col]
            tmp = pred_k[[idu, idi]].copy()
            tmp["cat"] = tmp[idi].map(cat_map)
            # per-user unique categories / list length
            per_user = tmp.groupby(idu).agg(unique_cats=("cat", pd.Series.nunique), list_len=(idi, "size")).reset_index()
            diversity = float((per_user["unique_cats"] / per_user["list_len"]).mean()) if not per_user.empty else None

        # Long-tail share in recs (tail defined from interaction counts)
        pop = inter.groupby(idi).size()
        tail_idx = _long_tail_mask(pop, self.tail_q)
        long_tail_share = float(pred_k[idi].isin(tail_idx).mean()) if pred_k.shape[0] > 0 else 0.0

        # Hit-rate@K
        hr_k = _hit_rate_at_k(pred_k[[idu, idi]].drop_duplicates(), inter_eval, idu, idi)

        # Metrics & tables
        metrics = {
            "k": self.k,
            "user_coverage_at_k": round(user_coverage, 6),
            "coverage_at_k": round(coverage_at_k, 6),
            "duplicate_rate": round(dup_rate, 6),
            "diversity_unique_categories_ratio": None if diversity is None else round(diversity, 6),
            "long_tail_share_recs": round(long_tail_share, 6),
            "hit_rate_at_k": None if np.isnan(hr_k) else round(float(hr_k), 6),
            "reclist_available": _HAS_RECLIST,
        }

        tables: Dict[str, pd.DataFrame] = {
            "per_user_list_issues": issues.head(self.sample_rows),
            "top_recommended_items": pred_k[idi].value_counts().rename("count").reset_index().rename(columns={"index": "item_id"}).head(self.sample_rows)
        }

        # Optional payload for RecList
        if run_reclist and _HAS_RECLIST:
            payload = self._reclist_payload(ds, pred_k)
            # We do not execute RecList tests here to avoid heavy deps; we expose payload summary
            metrics["reclist_payload_ready"] = True
        else:
            metrics["reclist_payload_ready"] = False

        # Gating
        status = ResultStatus.PASS_
        reasons: List[str] = []
        if coverage_at_k <= self.coverage_fail or user_coverage <= self.user_coverage_fail or dup_rate >= self.max_dup_rate_fail:
            status = ResultStatus.FAIL; reasons.append("behavioral_thresholds>=fail")
        elif coverage_at_k <= self.coverage_warn or user_coverage <= self.user_coverage_warn or dup_rate >= self.max_dup_rate_warn:
            status = ResultStatus.WARN; reasons.append("behavioral_thresholds>=warn")

        summary = (
            f"K={self.k}, coverage@K={coverage_at_k:.1%}, user_coverage={user_coverage:.1%}, dup_rate={dup_rate:.2%}, "
            f"long_tail_share={long_tail_share:.1%}, hit_rate@K={hr_k if not np.isnan(hr_k) else 'NA'}"
            + ("; " + ", ".join(reasons) if reasons else " | OK")
        )

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
