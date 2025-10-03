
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

def _bucket(df: pd.DataFrame, ts_col: str, freq: str) -> pd.Series:
    return _to_dt(df[ts_col]).dt.to_period(freq).dt.to_timestamp()

def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen–Shannon divergence in log base 2, bounded in [0,1]."""
    p = p.astype(float); q = q.astype(float)
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def _kl(a, b):
        a = np.clip(a, eps, 1.0); b = np.clip(b, eps, 1.0)
        return np.sum(a * (np.log2(a) - np.log2(b)))
    return float(0.5 * _kl(p, m) + 0.5 * _kl(q, m))

def _psi(base_vals: np.ndarray, cur_vals: np.ndarray, bins: int = 10, eps: float = 1e-6) -> Tuple[float, pd.DataFrame]:
    """Population Stability Index using quantile bins from base distribution."""
    base_vals = base_vals[np.isfinite(base_vals)]
    cur_vals = cur_vals[np.isfinite(cur_vals)]
    if base_vals.size == 0 or cur_vals.size == 0:
        return float("nan"), pd.DataFrame(columns=["bin_lower","bin_upper","p_base","p_cur","psi_component"])
    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(base_vals, qs))
    # Ensure at least two edges
    if edges.size < 2:
        edges = np.array([base_vals.min(), base_vals.max() + eps])
    p_base, _ = np.histogram(base_vals, bins=edges)
    p_cur, _ = np.histogram(cur_vals, bins=edges)
    p_base = p_base.astype(float); p_cur = p_cur.astype(float)
    p_base = p_base / max(p_base.sum(), eps)
    p_cur  = p_cur  / max(p_cur.sum(), eps)
    comp = (p_cur - p_base) * np.log((p_cur + eps) / (p_base + eps))
    psi = float(np.sum(comp))
    tbl = pd.DataFrame({
        "bin_lower": edges[:-1],
        "bin_upper": edges[1:],
        "p_base": p_base,
        "p_cur": p_cur,
        "psi_component": comp
    })
    return psi, tbl

def _value_share(series: pd.Series, topn: int = 20) -> pd.DataFrame:
    vc = series.value_counts(normalize=True, dropna=False)
    df = vc.head(topn).rename("share").reset_index().rename(columns={"index": "value"})
    return df

# ---------- main check ----------

class ProfileDriftMonitorCheck(Check):
    """
    Time-series profiling & drift monitor for RecSys logs.

    - Buckets a target table by time (default: interactions) with `freq` (D/W/M).
    - Defines CURRENT window as last `window_size` buckets; BASELINE as the preceding `window_size`.
    - Profiles volume, active users/items, missingness, and cardinality per configured columns.
    - Detects distribution drift:
        * Categorical: Jensen–Shannon divergence (JS, base 2).
        * Numeric: Population Stability Index (PSI) with base-window quantile bins.

    Status:
      - FAIL if |volume_change| >= volume_fail or any JS>=js_fail or PSI>=psi_fail.
      - WARN at corresponding warn thresholds; WARN if insufficient periods (time series still returned).
    """
    name = "ProfileDriftMonitorCheck"
    requires = ["interactions"]

    def __init__(
        self,
        table: str = "interactions",              # "interactions" | "impressions" | "users" | "items"
        freq: str = "W",
        window_size: int = 4,
        categorical_cols: Optional[List[str]] = None,
        numeric_cols: Optional[List[str]] = None,
        id_cols_for_counts: Optional[List[str]] = None,       # e.g., ["user_id","item_id"] when table=interactions
        topn_categorical: int = 20,
        psi_bins: int = 10,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,             # defaults to ["train"] if present
        positive_event_types: Optional[List[str]] = None,     # optional filtering for interactions/impressions
        js_warn: float = 0.08, js_fail: float = 0.15,
        psi_warn: float = 0.10, psi_fail: float = 0.25,
        volume_warn: float = 0.25, volume_fail: float = 0.50,
        sample_rows: int = 200,
    ) -> None:
        self.table = table
        self.freq = freq
        self.window_size = int(window_size)
        self.categorical_cols = categorical_cols or []
        self.numeric_cols = numeric_cols or []
        self.id_cols_for_counts = id_cols_for_counts  # can be None -> infer
        self.topn_categorical = int(topn_categorical)
        self.psi_bins = int(psi_bins)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.js_warn = float(js_warn); self.js_fail = float(js_fail)
        self.psi_warn = float(psi_warn); self.psi_fail = float(psi_fail)
        self.volume_warn = float(volume_warn); self.volume_fail = float(volume_fail)
        self.sample_rows = int(sample_rows)

    # ----- helpers -----
    def _select_table(self, ds: RSDataset) -> Tuple[pd.DataFrame, str]:
        if self.table == "impressions" and ds.impressions is not None:
            return ds.impressions, "impressions"
        if self.table == "users" and ds.users is not None:
            return ds.users, "users"
        if self.table == "items" and ds.items is not None:
            return ds.items, "items"
        # default
        return ds.interactions, "interactions"

    def _filter(self, df: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if df is None: return None
        out = df
        if self.split_col is not None and self.split_col in out.columns and self.split_values:
            out = out[out[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in out.columns and self.positive_event_types:
            out = out[out[ds.schema.event_type].isin(self.positive_event_types)]
        return out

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
        df, src = self._select_table(ds)
        if df is None:
            return Result(self.name, ResultStatus.FAIL, f"Table '{self.table}' not available.", metrics={"missing_table": self.table})
        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp

        # sanity requirement for timestamp when table is temporal
        if self.table in ("interactions", "impressions"):
            ds.require_cols(df, [ts_col], src)

        df = self._filter(df, ds)

        # infer id_cols_for_counts if not provided
        id_cols = list(self.id_cols_for_counts) if self.id_cols_for_counts else []
        if not id_cols and self.table in ("interactions", "impressions"):
            # By default track unique users/items if columns exist
            if idu in df.columns: id_cols.append(idu)
            if idi in df.columns: id_cols.append(idi)

        # Build time series base
        base, cur, uniq = self._windows(df, ts_col if ts_col in df.columns else ts_col)
        if base.empty or cur.empty:
            # produce minimal time series (volume, active ids, missingness)
            ts = df.copy()
            if ts_col in ts.columns:
                ts["_bucket"] = _bucket(ts, ts_col, self.freq)
            else:
                ts["_bucket"] = pd.NaT
            # aggregate
            agg = ts.groupby("_bucket").size().rename("rows").reset_index().rename(columns={"_bucket":"bucket"})
            # unique counts
            for c in id_cols:
                agg[f"unique_{c}"] = ts.groupby("_bucket")[c].nunique().values
            # per-column missingness (long form)
            miss_rows = []
            for c in self.categorical_cols + self.numeric_cols:
                if c in ts.columns:
                    m = ts.groupby("_bucket")[c].apply(lambda s: float(s.isna().mean())).rename("missing_rate").reset_index()
                    m = m.rename(columns={"_bucket":"bucket"}); m["column"] = c
                    miss_rows.append(m)
            miss_tbl = pd.concat(miss_rows, ignore_index=True) if miss_rows else pd.DataFrame(columns=["bucket","column","missing_rate"])
            tables = {"time_series": agg.head(self.sample_rows), "missingness_time_series": miss_tbl.head(self.sample_rows*2)}
            return Result(self.name, ResultStatus.WARN, "Insufficient periods for baseline/current; reported time series only.", metrics={
                "periods_available": int(len(uniq)), "window_size": self.window_size, "table": src
            }, tables=tables)

        # Volume and uniques
        base_rows = int(base.shape[0]); cur_rows = int(cur.shape[0])
        volume_change = 0.0 if base_rows == 0 else (cur_rows - base_rows) / max(base_rows, 1)
        # Active counts
        active_counts = {}
        for c in id_cols:
            active_counts[f"active_{c}_base"] = int(base[c].nunique())
            active_counts[f"active_{c}_cur"]  = int(cur[c].nunique())

        # Missingness over time (full df)
        miss_rows = []
        for c in self.categorical_cols + self.numeric_cols:
            if c in df.columns:
                m = df.groupby(_bucket(df, ds.schema.timestamp, self.freq))[c].apply(lambda s: float(s.isna().mean())).rename("missing_rate").reset_index()
                m = m.rename(columns={ds.schema.timestamp:"bucket"}); m["column"] = c
                miss_rows.append(m)
        miss_tbl = pd.concat(miss_rows, ignore_index=True) if miss_rows else pd.DataFrame(columns=["bucket","column","missing_rate"])

        # Categorical drift (JS)
        cat_metrics: Dict[str, float] = {}
        cat_tables: Dict[str, pd.DataFrame] = {}
        for c in self.categorical_cols:
            if c not in df.columns: continue
            base_counts = base[c].value_counts()
            cur_counts  = cur[c].value_counts()
            idx = base_counts.index.union(cur_counts.index)
            p = base_counts.reindex(idx).fillna(0).to_numpy(dtype=float)
            q = cur_counts.reindex(idx).fillna(0).to_numpy(dtype=float)
            js = _js_divergence(p, q)
            cat_metrics[c] = float(js)
            # detail table (top values by current share)
            cur_share = (cur_counts / max(cur_counts.sum(), 1.0)).reindex(idx).fillna(0.0)
            base_share = (base_counts / max(base_counts.sum(), 1.0)).reindex(idx).fillna(0.0)
            detail = pd.DataFrame({"value": idx, "base_share": base_share.values, "cur_share": cur_share.values})
            detail["abs_delta"] = (detail["cur_share"] - detail["base_share"]).abs()
            cat_tables[c] = detail.sort_values("abs_delta", ascending=False).head(self.topn_categorical)

        # Numeric drift (PSI)
        num_metrics: Dict[str, float] = {}
        num_tables: Dict[str, pd.DataFrame] = {}
        for c in self.numeric_cols:
            if c not in df.columns: continue
            psi, tbl = _psi(base[c].to_numpy(dtype=float), cur[c].to_numpy(dtype=float), bins=self.psi_bins)
            num_metrics[c] = float(psi) if np.isfinite(psi) else np.nan
            num_tables[c] = tbl

        # Assemble tables
        ts_df = df.copy()
        ts_df["_bucket"] = _bucket(ts_df, ds.schema.timestamp, self.freq)
        ts_agg = ts_df.groupby("_bucket").size().rename("rows").reset_index().rename(columns={"_bucket":"bucket"})
        for c in id_cols:
            ts_agg[f"unique_{c}"] = ts_df.groupby("_bucket")[c].nunique().values

        tables = {"time_series": ts_agg.head(self.sample_rows), "missingness_time_series": miss_tbl.head(self.sample_rows*2)}
        # attach per-column drift details
        for k, v in cat_tables.items():
            tables[f"cat_drift::{k}"] = v
        for k, v in num_tables.items():
            tables[f"num_drift_bins::{k}"] = v

        # Metrics
        metrics: Dict[str, object] = {
            "table": src,
            "freq": self.freq,
            "window_size": self.window_size,
            "volume_change": round(float(volume_change), 6),
        }
        metrics.update(active_counts)
        # flatten categorical and numeric drift scores
        for k, v in cat_metrics.items():
            metrics[f"js::{k}"] = round(float(v), 6)
        for k, v in num_metrics.items():
            if np.isnan(v):
                metrics[f"psi::{k}"] = None
            else:
                metrics[f"psi::{k}"] = round(float(v), 6)

        # Status
        status = ResultStatus.PASS_
        reasons: List[str] = []
        # volume
        if abs(volume_change) >= self.volume_fail:
            status = ResultStatus.FAIL; reasons.append("volume_change>=fail")
        elif abs(volume_change) >= self.volume_warn and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("volume_change>=warn")
        # categorical
        if cat_metrics:
            mx = max(cat_metrics.values())
            if mx >= self.js_fail:
                status = ResultStatus.FAIL; reasons.append("js>=fail")
            elif mx >= self.js_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append("js>=warn")
        # numeric
        if num_metrics:
            mx = np.nanmax(list(num_metrics.values()))
            if np.isfinite(mx):
                if mx >= self.psi_fail:
                    status = ResultStatus.FAIL; reasons.append("psi>=fail")
                elif mx >= self.psi_warn and status != ResultStatus.FAIL:
                    status = ResultStatus.WARN; reasons.append("psi>=warn")

        summary = (
            f"table={src}, Δvol={volume_change:+.1%}, "
            f"maxJS={max(cat_metrics.values()) if cat_metrics else 'NA'}, "
            f"maxPSI={np.nanmax(list(num_metrics.values())) if num_metrics else 'NA'}"
            + ("; " + ", ".join(reasons) if reasons else " | OK")
        )

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
