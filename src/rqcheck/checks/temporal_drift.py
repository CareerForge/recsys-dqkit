
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

# ---------- helpers ----------

def _to_dt(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=False)
    return pd.to_datetime(s, errors="coerce", utc=False)

def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = p.astype(float); q = q.astype(float)
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def kl(a, b):
        a = np.clip(a, eps, 1.0)
        b = np.clip(b, eps, 1.0)
        return float(np.sum(a * np.log(a / b)))
    js = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return float(js / np.log(2.0))

def _psi_from_binned(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    # Population Stability Index, bins must align; p is expected/baseline, q is actual/current
    p = p.astype(float); q = q.astype(float)
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    ratio = np.clip(q, eps, None) / np.clip(p, eps, None)
    return float(np.sum((q - p) * np.log(ratio)))

def _bin_numeric_series(base: pd.Series, cur: pd.Series, bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Make quantile bins on baseline; return histogram counts for base/cur and edges
    if base.dropna().empty:
        edges = np.linspace(0, 1, bins + 1)
        return np.zeros(bins), np.zeros(bins), edges
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    # guard for duplicates in quantile edges -> make unique via rank-based bins
    edges = np.unique(base.dropna().quantile(quantiles).values)
    if edges.size <= 2:
        # fall back to linear bins between min and max
        mn, mx = float(base.min()), float(base.max())
        if mn == mx:
            mn -= 0.5; mx += 0.5
        edges = np.linspace(mn, mx, bins + 1)
    # histograms
    p_hist, _ = np.histogram(base.dropna().values, bins=edges)
    q_hist, _ = np.histogram(cur.dropna().values, bins=edges)
    return p_hist, q_hist, edges

def _tseries_bucket(df: pd.DataFrame, ts_col: str, freq: str) -> pd.Series:
    dt = _to_dt(df[ts_col])
    return dt.dt.to_period(freq).dt.to_timestamp()

def _safe_pct_change(cur: float, base: float) -> float:
    if base == 0:
        return np.inf if cur > 0 else 0.0
    return (cur - base) / base

# ---------- main check ----------

class TemporalDriftSeasonalityCheck(Check):
    \"\"\"
    Detect temporal drift & characterize seasonality.

    Drift windowing (default):
      - Bucket interactions by `freq` (e.g., 'D' or 'W').
      - Use the **last `window_size` buckets** as CURRENT window and the **preceding `window_size`** as BASELINE.
      - Compare volume (total interactions, active users/items) and distributions (event_type + configured user/item group columns).
      - For numeric columns (e.g., rating/score), compute PSI using baseline-quantile bins.

    Seasonality:
      - Aggregate by weekday and hour-of-day across the entire filtered range, report normalized profiles and amplitudes.

    Status:
      - FAIL if abs(volume_pct_change) >= volume_fail or JS/PSI exceeds fail thresholds.
      - WARN on thresholds at warn levels.
      - WARN if insufficient periods to form baseline/current windows.
    \"\"\"
    name = "TemporalDriftSeasonalityCheck"
    requires = ["interactions"]

    def __init__(
        self,
        freq: str = "D",
        window_size: int = 7,
        user_group_cols: Optional[List[str]] = None,   # columns in users to compare share drift
        item_group_cols: Optional[List[str]] = None,   # columns in items to compare share drift
        interactions_categorical_cols: Optional[List[str]] = None,  # e.g., ["event_type"]
        interactions_numeric_cols: Optional[List[str]] = None,      # e.g., ["rating","score"]
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,      # defaults to ["train"] if present
        positive_event_types: Optional[List[str]] = None,
        js_warn: float = 0.08, js_fail: float = 0.15,
        psi_warn: float = 0.1, psi_fail: float = 0.25,
        volume_warn: float = 0.25, volume_fail: float = 0.50,       # relative change thresholds
        topk_items_for_drift: int = 1000,
        sample_rows: int = 200,
        unknown_label: str = "__UNKNOWN__",
    ) -> None:
        self.freq = freq
        self.window_size = int(window_size)
        self.user_group_cols = user_group_cols or []
        self.item_group_cols = item_group_cols or []
        self.interactions_categorical_cols = interactions_categorical_cols or []
        self.interactions_numeric_cols = interactions_numeric_cols or []
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.js_warn = float(js_warn); self.js_fail = float(js_fail)
        self.psi_warn = float(psi_warn); self.psi_fail = float(psi_fail)
        self.volume_warn = float(volume_warn); self.volume_fail = float(volume_fail)
        self.topk_items_for_drift = int(topk_items_for_drift)
        self.sample_rows = int(sample_rows)
        self.unknown_label = unknown_label

    # ----- filters -----
    def _filter_interactions(self, inter: pd.DataFrame, ds: RSDataset) -> pd.DataFrame:
        df = inter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def _current_baseline_masks(self, periods: pd.Series) -> Tuple[pd.Series, pd.Series, List[pd.Timestamp]]:
        # periods is a datetime-like series representing bucket start timestamps
        uniq = periods.sort_values().unique()
        if uniq.size < 2 * self.window_size:
            return pd.Series(False, index=periods.index), pd.Series(False, index=periods.index), list(uniq)
        cur_bins = uniq[-self.window_size:]
        base_bins = uniq[-2*self.window_size:-self.window_size]
        cur_mask = periods.isin(cur_bins)
        base_mask = periods.isin(base_bins)
        return cur_mask, base_mask, list(uniq)

    # ----- distribution helpers -----
    def _js_on_column(self, base: pd.Series, cur: pd.Series) -> float:
        # Treat as categorical
        idx = base.value_counts().index.union(cur.value_counts().index)
        p = base.value_counts().reindex(idx).fillna(0.0).to_numpy()
        q = cur.value_counts().reindex(idx).fillna(0.0).to_numpy()
        return _js_divergence(p, q)

    def _js_on_item_pop(self, base_items: pd.Series, cur_items: pd.Series) -> float:
        # Item-level popularity drift (restrict to top-N by baseline+current)
        idx = base_items.value_counts().index.union(cur_items.value_counts().index)
        base_counts = base_items.value_counts().reindex(idx).fillna(0).astype(float)
        cur_counts = cur_items.value_counts().reindex(idx).fillna(0).astype(float)
        score = base_counts + cur_counts
        top = score.sort_values(ascending=False).head(self.topk_items_for_drift).index
        p = base_counts.reindex(top).fillna(0).to_numpy()
        q = cur_counts.reindex(top).fillna(0).to_numpy()
        return _js_divergence(p, q)

    def _psi_on_numeric(self, base: pd.Series, cur: pd.Series, bins: int = 10) -> float:
        p_hist, q_hist, _ = _bin_numeric_series(base, cur, bins=bins)
        return _psi_from_binned(p_hist, q_hist)

    # ----- seasonality -----
    def _seasonality_profiles(self, work: pd.DataFrame, ts_col: str) -> Dict[str, pd.DataFrame]:
        dt = _to_dt(work[ts_col])
        # weekday (0=Mon)
        w = dt.dt.weekday
        weekday_counts = w.value_counts().sort_index()
        weekday_share = (weekday_counts / max(int(weekday_counts.sum()), 1)).rename("share").reset_index().rename(columns={"index":"weekday"})
        weekday_amp = float(weekday_share["share"].max() - weekday_share["share"].min())
        # hour-of-day
        h = dt.dt.hour
        hour_counts = h.value_counts().sort_index()
        hour_share = (hour_counts / max(int(hour_counts.sum()), 1)).rename("share").reset_index().rename(columns={"index":"hour"})
        hour_amp = float(hour_share["share"].max() - hour_share["share"].min())
        # attach amplitudes
        weekday_share.attrs["amplitude"] = weekday_amp
        hour_share.attrs["amplitude"] = hour_amp
        return {"seasonality_weekday": weekday_share, "seasonality_hour": hour_share}

    # ----- main -----
    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp], "interactions")

        work = self._filter_interactions(inter, ds).copy()
        if work.empty:
            return Result(self.name, ResultStatus.WARN, "No interactions after filters.", metrics={"active_interactions": 0})

        # time buckets
        ts_col = ds.schema.timestamp
        periods = _tseries_bucket(work, ts_col, self.freq)
        work["_bucket"] = periods
        cur_mask, base_mask, uniq_bins = self._current_baseline_masks(work["_bucket"])

        if not cur_mask.any() or not base_mask.any():
            prof = self._seasonality_profiles(work, ts_col)
            tables = {**prof}
            tables["time_series"] = work.groupby("_bucket").size().rename("interactions").reset_index().sort_values("_bucket")
            return Result(self.name, ResultStatus.WARN, "Insufficient periods for baseline/current; reported seasonality and time series only.", metrics={
                "periods_available": len(uniq_bins), "window_size": self.window_size
            }, tables=tables)

        cur = work[cur_mask]
        base = work[base_mask]

        idu, idi = ds.schema.user_id, ds.schema.item_id

        # Volume drift
        vol_cur = int(cur.shape[0]); vol_base = int(base.shape[0])
        vol_pct_change = _safe_pct_change(vol_cur, vol_base)

        users_cur = int(cur[idu].nunique()); users_base = int(base[idu].nunique())
        items_cur = int(cur[idi].nunique()); items_base = int(base[idi].nunique())
        users_pct_change = _safe_pct_change(users_cur, users_base)
        items_pct_change = _safe_pct_change(items_cur, items_base)

        # Distribution drift: interactions categorical cols
        js_cats: Dict[str, float] = {}
        for c in self.interactions_categorical_cols:
            if c in work.columns:
                js_cats[c] = self._js_on_column(base[c].astype(str), cur[c].astype(str))

        # Distribution drift: user groups
        if ds.users is not None and self.user_group_cols:
            u = ds.users[[idu] + [c for c in self.user_group_cols if c in ds.users.columns]].copy()
            u = u.set_index(idu)
            base_u = base[[idu]].join(u, on=idu, how="left")
            cur_u = cur[[idu]].join(u, on=idu, how="left")
            for c in self.user_group_cols:
                if c in base_u.columns:
                    js_cats[f"user::{c}"] = self._js_on_column(base_u[c].fillna(self.unknown_label), cur_u[c].fillna(self.unknown_label))

        # Distribution drift: item groups
        if ds.items is not None and self.item_group_cols:
            it = ds.items[[idi] + [c for c in self.item_group_cols if c in ds.items.columns]].copy()
            it = it.set_index(idi)
            base_i = base[[idi]].join(it, on=idi, how="left")
            cur_i = cur[[idi]].join(it, on=idi, how="left")
            for c in self.item_group_cols:
                if c in base_i.columns:
                    js_cats[f"item::{c}"] = self._js_on_column(base_i[c].fillna(self.unknown_label), cur_i[c].fillna(self.unknown_label))

        # Item popularity drift
        js_item_pop = self._js_on_item_pop(base[idi], cur[idi])

        # Numeric PSI
        psi_nums: Dict[str, float] = {}
        for c in self.interactions_numeric_cols:
            if c in work.columns:
                psi_nums[c] = self._psi_on_numeric(base[c], cur[c])

        # Seasonality profiles (over all filtered data)
        prof = self._seasonality_profiles(work, ts_col)

        # Time series table (last 4*window_size periods)
        ts_tbl = work.groupby("_bucket").size().rename("interactions").reset_index().sort_values("_bucket")
        if ts_tbl.shape[0] > 4*self.window_size:
            ts_tbl = ts_tbl.tail(4*self.window_size)

        # Status gating
        def any_ge(d: Dict[str, float], thr: float) -> bool:
            return any(v >= thr for v in d.values()) if d else False

        status = ResultStatus.PASS_
        reasons: List[str] = []

        # Volume gates (use absolute relative change)
        for name, change in [("volume", vol_pct_change), ("active_users", users_pct_change), ("active_items", items_pct_change)]:
            if abs(change) >= self.volume_fail:
                status = ResultStatus.FAIL; reasons.append(f"{name}_change>=fail")
            elif abs(change) >= self.volume_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append(f"{name}_change>=warn")

        # JS/PSI gates
        if any_ge(js_cats, self.js_fail) or js_item_pop >= self.js_fail:
            status = ResultStatus.FAIL; reasons.append("js>=fail")
        elif (any_ge(js_cats, self.js_warn) or js_item_pop >= self.js_warn) and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("js>=warn")

        if any_ge(psi_nums, self.psi_fail):
            status = ResultStatus.FAIL; reasons.append("psi>=fail")
        elif any_ge(psi_nums, self.psi_warn) and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("psi>=warn")

        weekday_amp = float(prof["seasonality_weekday"].attrs.get("amplitude", 0.0))
        hour_amp = float(prof["seasonality_hour"].attrs.get("amplitude", 0.0))

        summary = (
            f"Window freq={self.freq}, size={self.window_size}. "
            f"Δvol={vol_pct_change:.1%}, Δusers={users_pct_change:.1%}, Δitems={items_pct_change:.1%}. "
            f"JS(item_pop)={js_item_pop:.3f}; "
            f"Seasonality amp: weekday={weekday_amp:.3f}, hour={hour_amp:.3f}. "
            + ("; ".join(reasons) if reasons else "OK")
        )

        metrics = {
            "freq": self.freq,
            "window_size": self.window_size,
            "volume_change": float(vol_pct_change),
            "active_users_change": float(users_pct_change),
            "active_items_change": float(items_pct_change),
            "js_item_pop": float(js_item_pop),
            "js_categorical": {k: float(v) for k, v in js_cats.items()},
            "psi_numeric": {k: float(v) for k, v in psi_nums.items()},
            "seasonality_weekday_amplitude": weekday_amp,
            "seasonality_hour_amplitude": hour_amp,
        }

        tables = {
            "time_series": ts_tbl,
            **prof
        }

        # Top changing categories/items (absolute share deltas) for a couple of keys
        top_tables = {}
        # Example: event_type drift table if event_type provided
        if "event_type" in self.interactions_categorical_cols and ds.schema.event_type in work.columns:
            base_sh = base[ds.schema.event_type].value_counts(normalize=True)
            cur_sh = cur[ds.schema.event_type].value_counts(normalize=True)
            idx = base_sh.index.union(cur_sh.index)
            delta = (cur_sh.reindex(idx).fillna(0) - base_sh.reindex(idx).fillna(0)).abs().sort_values(ascending=False)
            top_tables["drift_event_type"] = pd.DataFrame({
                "value": idx, "base_share": base_sh.reindex(idx).fillna(0).values,
                "cur_share": cur_sh.reindex(idx).fillna(0).values, "abs_delta": delta.values
            }).sort_values("abs_delta", ascending=False).head(50)

        # Item popularity deltas (top 50 by abs delta)
        base_item_sh = base[idi].value_counts(normalize=True)
        cur_item_sh = cur[idi].value_counts(normalize=True)
        idx_item = base_item_sh.index.union(cur_item_sh.index)
        item_delta = (cur_item_sh.reindex(idx_item).fillna(0) - base_item_sh.reindex(idx_item).fillna(0)).abs().sort_values(ascending=False).head(50)
        top_tables["drift_item_popularity"] = pd.DataFrame({
            idi: item_delta.index,
            "base_share": base_item_sh.reindex(item_delta.index).fillna(0).values,
            "cur_share": cur_item_sh.reindex(item_delta.index).fillna(0).values,
            "abs_delta": item_delta.values
        })

        tables.update(top_tables)

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
