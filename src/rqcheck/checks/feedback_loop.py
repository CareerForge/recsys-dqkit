
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

# -------- helpers --------

def _to_dt(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=False)
    return pd.to_datetime(s, errors="coerce", utc=False)

def _bucket(df: pd.DataFrame, ts_col: str, freq: str) -> pd.Series:
    return _to_dt(df[ts_col]).dt.to_period(freq).dt.to_timestamp()

def _gini_from_counts(counts: pd.Series) -> float:
    # expects non-negative counts, possibly floats
    x = counts.to_numpy(dtype=float)
    if x.size == 0:
        return 0.0
    x = np.sort(x)
    if x.sum() <= 0:
        return 0.0
    n = x.size
    cum = np.cumsum(x)
    g = (n + 1 - 2 * np.sum(cum) / cum[-1]) / n
    return float(g)

def _herfindahl_shares(counts: pd.Series) -> float:
    tot = float(counts.sum())
    if tot <= 0:
        return 0.0
    s = (counts / tot).to_numpy(dtype=float)
    return float(np.sum(s * s))

def _spearman_rank_corr(a_counts: pd.Series, b_counts: pd.Series) -> float:
    # Spearman on ranks over union of items
    idx = a_counts.index.union(b_counts.index)
    a = a_counts.reindex(idx).fillna(0.0)
    b = b_counts.reindex(idx).fillna(0.0)
    # ranks (dense, descending so top popular has rank 1)
    a_rank = (-a).rank(method="dense")
    b_rank = (-b).rank(method="dense")
    ar = a_rank.to_numpy(dtype=float)
    br = b_rank.to_numpy(dtype=float)
    n = ar.size
    if n <= 1:
        return 1.0
    d2 = np.sum((ar - br) ** 2)
    rho = 1 - (6 * d2) / (n * (n*n - 1))
    return float(rho)

def _long_tail_mask_from_baseline(counts: pd.Series, tail_quantile: float) -> pd.Index:
    # define long-tail as items with baseline count <= quantile threshold
    if counts.empty:
        return pd.Index([])
    thr = float(counts.quantile(tail_quantile))
    tail_idx = counts[counts <= thr].index
    return tail_idx

# -------- main check --------

class FeedbackLoopRiskCheck(Check):
    """
    Heuristics indicating recommender feedback-loop risk.

    Windows:
      - Split interactions (or impressions if provided) into time buckets by `freq`.
      - CURRENT window = last `window_size` buckets; BASELINE = preceding `window_size` buckets.

    Signals (computed from exposure proxy; prefers `impressions`, else `interactions`):
      - **Exposure concentration trend**: Gini / Herfindahl change (current - baseline).
      - **Popularity lock-in**: Spearman rank correlation of item popularity across windows.
      - **Long-tail exposure share**: share of current exposure on items in the baseline long-tail (<= `tail_q`).
      - **New-item exposure share**: share of CURRENT exposure on items first-seen in CURRENT window (needs timestamps).
      - **User exposure diversity** (optional, needs `items` category): mean per-user category Herfindahl on exposures.

    Status:
      - FAIL if any risk metric crosses its `*_fail` threshold; WARN at `*_warn` (without failing).
      - WARN if insufficient periods to form windows; returns time series only.
    """
    name = "FeedbackLoopRiskCheck"
    requires = ["interactions"]

    def __init__(
        self,
        freq: str = "W",
        window_size: int = 4,
        use_impressions_if_available: bool = True,
        tail_q: float = 0.8,               # define baseline long-tail at this quantile of counts
        gini_increase_warn: float = 0.05,  # +5pp increase
        gini_increase_fail: float = 0.10,
        rank_lock_warn: float = 0.92,      # Spearman rho
        rank_lock_fail: float = 0.97,
        long_tail_share_warn: float = 0.12,
        long_tail_share_fail: float = 0.06,
        new_item_share_warn: float = 0.05, # too little exploration
        new_item_share_fail: float = 0.02,
        user_category_hhi_warn: float = 0.55,
        user_category_hhi_fail: float = 0.70,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,
        positive_event_types: Optional[List[str]] = None,
        category_col: Optional[str] = "category",    # in items table
        sample_rows: int = 200,
    ) -> None:
        self.freq = freq
        self.window_size = int(window_size)
        self.use_impressions_if_available = bool(use_impressions_if_available)
        self.tail_q = float(tail_q)
        self.gini_increase_warn = float(gini_increase_warn)
        self.gini_increase_fail = float(gini_increase_fail)
        self.rank_lock_warn = float(rank_lock_warn)
        self.rank_lock_fail = float(rank_lock_fail)
        self.long_tail_share_warn = float(long_tail_share_warn)
        self.long_tail_share_fail = float(long_tail_share_fail)
        self.new_item_share_warn = float(new_item_share_warn)
        self.new_item_share_fail = float(new_item_share_fail)
        self.user_category_hhi_warn = float(user_category_hhi_warn)
        self.user_category_hhi_fail = float(user_category_hhi_fail)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.category_col = category_col
        self.sample_rows = int(sample_rows)

    # ----- helpers -----
    def _filter(self, df: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if df is None: return None
        out = df
        if self.split_col is not None and self.split_col in out.columns and self.split_values:
            out = out[out[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in out.columns and self.positive_event_types:
            out = out[out[ds.schema.event_type].isin(self.positive_event_types)]
        return out

    def _choose_exposure_table(self, ds: RSDataset) -> pd.DataFrame:
        # Prefer impressions if available and configured; otherwise interactions
        base = self._filter(ds.impressions, ds) if (self.use_impressions_if_available and ds.impressions is not None) else None
        if base is None:
            base = self._filter(ds.interactions, ds)
        return base

    def _windows(self, df: pd.DataFrame, ts_col: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        buckets = _bucket(df, ts_col, self.freq)
        df = df.copy()
        df["_bucket"] = buckets
        uniq = df["_bucket"].sort_values().unique()
        if uniq.size < 2*self.window_size:
            return pd.DataFrame(), pd.DataFrame(), pd.Series(uniq)
        cur_bins = uniq[-self.window_size:]
        base_bins = uniq[-2*self.window_size:-self.window_size]
        cur = df[df["_bucket"].isin(cur_bins)]
        base = df[df["_bucket"].isin(base_bins)]
        return base, cur, pd.Series(uniq)

    # ----- main -----
    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp
        ds.require_cols(inter, [idu, idi, ts_col], "interactions")

        expo = self._choose_exposure_table(ds)
        ds.require_cols(expo, [idi, ts_col], "exposure (interactions or impressions)")

        base, cur, uniq = self._windows(expo, ts_col)
        if base.empty or cur.empty:
            ts_tbl = expo.groupby(_bucket(expo, ts_col, self.freq)).size().rename("exposures").reset_index().rename(columns={ts_col:"bucket"})
            return Result(self.name, ResultStatus.WARN, "Insufficient periods for baseline/current; reported time series only.", metrics={
                "periods_available": int(len(uniq)), "window_size": self.window_size
            }, tables={"exposure_time_series": ts_tbl})

        # ---- compute counts per item and gini/herfindahl ----
        base_item_counts = base.groupby(idi).size()
        cur_item_counts = cur.groupby(idi).size()

        gini_base = _gini_from_counts(base_item_counts)
        gini_cur = _gini_from_counts(cur_item_counts)
        gini_increase = float(gini_cur - gini_base)

        hhi_base = _herfindahl_shares(base_item_counts)
        hhi_cur = _herfindahl_shares(cur_item_counts)
        hhi_increase = float(hhi_cur - hhi_base)

        # Popularity lock-in (rank Spearman)
        rank_lock = _spearman_rank_corr(base_item_counts, cur_item_counts)

        # Long-tail exposure share (tail defined from baseline)
        tail_idx = _long_tail_mask_from_baseline(base_item_counts, self.tail_q)
        long_tail_share = 0.0
        if len(tail_idx) > 0:
            lt_counts = cur_item_counts.reindex(tail_idx).fillna(0.0)
            long_tail_share = float(lt_counts.sum() / max(cur_item_counts.sum(), 1.0))

        # New item exposure share (first seen within CURRENT window)
        first_seen = expo.groupby(idi)[ts_col].min()
        cur_min_ts = _to_dt(cur[ts_col]).min()
        cur_max_ts = _to_dt(cur[ts_col]).max()
        new_items = first_seen[first_seen >= cur_min_ts].index
        new_item_share = float(cur_item_counts.reindex(new_items).fillna(0.0).sum() / max(cur_item_counts.sum(), 1.0))

        # User exposure diversity via categories (if items table + category present)
        user_hhi = None
        user_hhi_mean = None
        if ds.items is not None and self.category_col and self.category_col in ds.items.columns:
            cat_map = ds.items.set_index(idi)[self.category_col]
            cur_uc = cur[[idu, idi]].copy()
            cur_uc["category"] = cur_uc[idi].map(cat_map)
            # per-user counts by category
            user_cat_counts = cur_uc.groupby([idu, "category"]).size().rename("count").reset_index()
            # compute HHI per user
            hhi_rows = []
            for u, sub in user_cat_counts.groupby(idu):
                hhi_rows.append({"user_id": u, "hhi": _herfindahl_shares(sub.set_index("category")["count"])})
            user_hhi = pd.DataFrame(hhi_rows)
            if not user_hhi.empty:
                user_hhi_mean = float(user_hhi["hhi"].mean())

        # Metrics
        metrics = {
            "freq": self.freq,
            "window_size": self.window_size,
            "gini_base": round(gini_base, 6),
            "gini_cur": round(gini_cur, 6),
            "gini_increase": round(gini_increase, 6),
            "hhi_base": round(hhi_base, 6),
            "hhi_cur": round(hhi_cur, 6),
            "hhi_increase": round(hhi_increase, 6),
            "rank_lock_spearman": round(rank_lock, 6),
            "long_tail_share_current": round(long_tail_share, 6),
            "long_tail_quantile": self.tail_q,
            "new_item_share_current": round(new_item_share, 6),
            "user_category_hhi_mean": None if user_hhi_mean is None else round(user_hhi_mean, 6),
            "exposure_table": "impressions" if (self.use_impressions_if_available and ds.impressions is not None) else "interactions",
        }

        # Status gating
        status = ResultStatus.PASS_
        reasons: List[str] = []

        def gate(val: Optional[float], warn: float, fail: float, invert: bool = False, tag: str = ""):
            nonlocal status, reasons
            if val is None: return
            v = float(val)
            cond_warn = (v <= warn) if invert else (v >= warn)
            cond_fail = (v <= fail) if invert else (v >= fail)
            if cond_fail:
                status = ResultStatus.FAIL; reasons.append(f"{tag}>=fail" if not invert else f"{tag}<=fail")
            elif cond_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append(f"{tag}>=warn" if not invert else f"{tag}<=warn")

        gate(gini_increase, self.gini_increase_warn, self.gini_increase_fail, invert=False, tag="gini_increase")
        gate(rank_lock, self.rank_lock_warn, self.rank_lock_fail, invert=False, tag="rank_lock")
        gate(long_tail_share, self.long_tail_share_warn, self.long_tail_share_fail, invert=True, tag="long_tail_share")
        gate(new_item_share, self.new_item_share_warn, self.new_item_share_fail, invert=True, tag="new_item_share")
        if user_hhi_mean is not None:
            gate(user_hhi_mean, self.user_category_hhi_warn, self.user_category_hhi_fail, invert=False, tag="user_category_hhi_mean")

        summary = (
            f"ΔGini={gini_increase:+.3f}, ρ_rank={rank_lock:.3f}, tail_share={long_tail_share:.3f}, "
            f"new_item_share={new_item_share:.3f}" +
            (f", user_cat_HHI={user_hhi_mean:.3f}" if user_hhi_mean is not None else "") +
            (f" | exposure={metrics['exposure_table']}, freq={self.freq}, win={self.window_size}") +
            ("; " + ", ".join(reasons) if reasons else " | OK")
        )

        # Tables
        tables: Dict[str, pd.DataFrame] = {
            "base_item_counts": base_item_counts.sort_values(ascending=False).rename("count").reset_index().rename(columns={ds.schema.item_id:"item_id"}),
            "cur_item_counts": cur_item_counts.sort_values(ascending=False).rename("count").reset_index().rename(columns={ds.schema.item_id:"item_id"}),
        }
        if user_hhi is not None and not user_hhi.empty:
            tables["user_category_hhi"] = user_hhi.sort_values("hhi", ascending=False)
        # Top tail examples
        if len(tail_idx) > 0:
            tail_df = pd.DataFrame({ds.schema.item_id: tail_idx})
            tables["baseline_long_tail_items"] = tail_df.head(self.sample_rows)

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
