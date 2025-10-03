
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _to_int_ts(s: pd.Series) -> pd.Series:
    if np.issubdtype(s.dtype, np.datetime64):
        return s.view('int64')
    if s.dtype == object:
        try:
            dt = pd.to_datetime(s, errors="raise")
            return dt.view('int64')
        except Exception:
            pass
    return pd.to_numeric(s, errors="coerce").astype("Int64") * (10**9)

def _spearman_from_series(x: pd.Series, y: pd.Series) -> float:
    # Spearman = Pearson of ranks
    xr = x.rank(method="average")
    yr = y.rank(method="average")
    if xr.nunique() < 2 or yr.nunique() < 2:
        return 0.0
    return float(np.corrcoef(xr, yr)[0,1])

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
    # normalize to [0,1] by dividing by ln(2)
    return float(js / np.log(2.0))

class ExposureBiasCheck(Check):
    """
    Analyze exposure/logging bias using impressions (preferred) and interactions.

    Capabilities:
      - CTR vs position curve and monotonicity checks.
      - Spearman correlation between position and CTR (should be negative).
      - Exposure vs interaction divergence (Jensen-Shannon) at item level, and optionally at a group level (e.g., item category).
      - Field presence checks (position/source).

    Requirements:
      - Impressions table strongly recommended (user_id, item_id, timestamp, position).
      - Interactions used to compute clicks (filter by positive_event_types if available).

    Status:
      - FAIL if impressions present but required columns missing OR CTR monotonicity badly violated OR JS divergence >= fail threshold.
      - WARN if mild monotonicity issues or JS divergence >= warn threshold.
    """
    name = "ExposureBiasCheck"
    requires: List[str] = []  # validated dynamically

    def __init__(
        self,
        position_col: str = "position",
        source_cols: Optional[List[str]] = None,
        max_position: Optional[int] = None,
        ctr_expected_curve: Optional[Dict[int, float]] = None,  # optional expected CTR by position
        ctr_monotonic_tolerance: float = 0.02,   # 2% upward wiggle allowed
        min_impressions_per_pos: int = 20,
        positive_event_types: Optional[List[str]] = None,       # e.g., ["click","purchase"]
        require_impressions: bool = False,
        require_position: bool = True,
        js_warn: float = 0.10,
        js_fail: float = 0.20,
        group_by_item_col: Optional[str] = None,  # e.g., "category" (must be in items)
        topn_for_divergence: int = 1000,          # limit to top-N by exposure+interactions
    ) -> None:
        self.position_col = position_col
        self.source_cols = source_cols or []
        self.max_position = max_position
        self.ctr_expected_curve = ctr_expected_curve
        self.ctr_monotonic_tolerance = float(ctr_monotonic_tolerance)
        self.min_impressions_per_pos = int(min_impressions_per_pos)
        self.positive_event_types = positive_event_types
        self.require_impressions = bool(require_impressions)
        self.require_position = bool(require_position)
        self.js_warn = float(js_warn)
        self.js_fail = float(js_fail)
        self.group_by_item_col = group_by_item_col
        self.topn_for_divergence = int(topn_for_divergence)

    def _ctr_by_position(self, ds: RSDataset) -> Tuple[pd.DataFrame, Dict[str, float]]:
        if ds.impressions is None:
            return pd.DataFrame(), {"has_impressions": 0}
        imp = ds.impressions
        idu, idi = ds.schema.user_id, ds.schema.item_id
        required = [idu, idi, self.position_col]
        if self.require_position:
            required += []
        ds.require_cols(imp, required, "impressions")
        if self.require_position and self.position_col not in imp.columns:
            raise ValueError(f"Impressions missing required column: {self.position_col}")

        df = imp.copy()
        if self.max_position is not None:
            df = df[df[self.position_col] <= self.max_position]

        # clicks from interactions joined to impressions (approx: count any interaction as click for (u,i))
        clicks = None
        if ds.interactions is not None:
            it = ds.interactions.copy()
            if ds.schema.event_type and ds.schema.event_type in it.columns and self.positive_event_types:
                it = it[it[ds.schema.event_type].isin(self.positive_event_types)]
            # reduce to (u,i) pairs to avoid double counting per impression
            clicks = it.groupby([idu, idi]).size().rename("clicks").reset_index()

        agg = df.groupby(self.position_col).size().rename("impressions").reset_index()
        if clicks is not None:
            # join back positions via impressions (approximate per (u,i) click attribution)
            pos_pairs = df.groupby([idu, idi])[self.position_col].min().reset_index()
            clicks_pos = clicks.merge(pos_pairs, on=[idu, idi], how="left").dropna()
            c_by_pos = clicks_pos.groupby(self.position_col)["clicks"].sum().rename("clicks").reset_index()
            agg = agg.merge(c_by_pos, on=self.position_col, how="left")
        else:
            agg["clicks"] = 0

        agg["clicks"] = agg["clicks"].fillna(0).astype(int)
        agg["ctr"] = np.where(agg["impressions"] > 0, agg["clicks"] / agg["impressions"], 0.0)

        # filter low-sample positions
        agg = agg.sort_values(self.position_col)
        agg_filt = agg[agg["impressions"] >= self.min_impressions_per_pos].copy()

        # Spearman correlation: position vs CTR (expect negative)
        if agg_filt.empty:
            rho = 0.0
            violations = 0
        else:
            rho = _spearman_from_series(agg_filt[self.position_col].astype(float), agg_filt["ctr"].astype(float))
            # monotonic check: CTR should not increase as position number increases (within tolerance)
            ctr = agg_filt["ctr"].to_numpy()
            violations = int(np.sum(ctr[1:] > (1.0 + self.ctr_monotonic_tolerance) * ctr[:-1]))

        metrics = {
            "has_impressions": 1,
            "positions_covered": int(agg[self.position_col].nunique()),
            "positions_used_for_ctr": int(agg_filt.shape[0]),
            "pos_ctr_spearman": float(rho),
            "ctr_monotonic_violations": int(violations),
        }
        return agg_filt.reset_index(drop=True), metrics

    def _divergence_item_or_group(self, ds: RSDataset) -> Tuple[pd.DataFrame, Dict[str, float]]:
        idu, idi = ds.schema.user_id, ds.schema.item_id
        if ds.impressions is None or ds.interactions is None:
            return pd.DataFrame(), {"js_item": None, "js_group": None}

        imp = ds.impressions
        it = ds.interactions

        # exposures per item
        exp_item = imp.groupby(idi).size().rename("exposures")
        # interactions per item (optionally filter by event type)
        if ds.schema.event_type and ds.schema.event_type in it.columns and self.positive_event_types:
            it = it[it[ds.schema.event_type].isin(self.positive_event_types)]
        int_item = it.groupby(idi).size().rename("interactions")

        # restrict to top-N items for stability
        union_index = exp_item.index.union(int_item.index)
        df = pd.DataFrame(index=union_index)
        df["exposures"] = exp_item.reindex(union_index).fillna(0).astype(float)
        df["interactions"] = int_item.reindex(union_index).fillna(0).astype(float)
        # keep top-N by exposures+interactions
        df["score"] = df["exposures"] + df["interactions"]
        df = df.sort_values("score", ascending=False).head(self.topn_for_divergence)
        # JS divergence across items
        js_item = _js_divergence(df["exposures"].to_numpy(), df["interactions"].to_numpy())

        rows = []
        # top divergent items by absolute share delta
        exp_share = df["exposures"] / max(df["exposures"].sum(), 1.0)
        int_share = df["interactions"] / max(df["interactions"].sum(), 1.0)
        rows = pd.DataFrame({
            idi: df.index,
            "exposure_share": exp_share.values,
            "interaction_share": int_share.values,
            "abs_diff": (exp_share - int_share).abs().values
        }).sort_values("abs_diff", ascending=False).head(50)

        js_group = None
        group_tbl = None
        if self.group_by_item_col and ds.items is not None and self.group_by_item_col in ds.items.columns:
            # map item -> group
            mapping = ds.items[[idi, self.group_by_item_col]].drop_duplicates().set_index(idi)[self.group_by_item_col]
            df["group"] = mapping.reindex(df.index)
            g_agg = df.groupby("group")[["exposures","interactions"]].sum().reset_index()
            js_group = _js_divergence(g_agg["exposures"].to_numpy(), g_agg["interactions"].to_numpy())
            group_tbl = g_agg.copy()
            group_tbl["exp_share"] = g_agg["exposures"] / max(g_agg["exposures"].sum(), 1.0)
            group_tbl["int_share"] = g_agg["interactions"] / max(g_agg["interactions"].sum(), 1.0)
            group_tbl["abs_diff"] = (group_tbl["exp_share"] - group_tbl["int_share"]).abs()

        metrics = {"js_item": float(js_item), "js_group": None if js_group is None else float(js_group)}
        # Pack tables
        tables = {
            "divergent_items": rows
        }
        if group_tbl is not None:
            tables["divergent_groups"] = group_tbl.sort_values("abs_diff", ascending=False)
        # Return both merged table and metrics; caller will attach tables separately
        out_tbl = rows
        if group_tbl is not None:
            # merge item and group top lines (optional)
            pass
        return tables, metrics

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset

        # 1) CTR vs position analysis
        try:
            ctr_tbl, ctr_metrics = self._ctr_by_position(ds)
        except Exception as e:
            # Missing required columns
            if ds.impressions is not None and self.require_position:
                return Result(self.name, ResultStatus.FAIL, f"Impressions missing required fields: {e}", metrics={"error": str(e)})
            if self.require_impressions:
                return Result(self.name, ResultStatus.FAIL, f"Impressions required but not provided. {e}", metrics={"error": str(e)})
            # else degrade gracefully
            ctr_tbl, ctr_metrics = pd.DataFrame(), {"has_impressions": 0}

        # 2) Divergence between exposures and interactions
        div_tables, div_metrics = self._divergence_item_or_group(ds)

        # 3) Status logic
        status = ResultStatus.PASS_
        reasons: List[str] = []

        # CTR checks (only if we had impressions)
        if ctr_metrics.get("has_impressions", 0) == 1:
            rho = ctr_metrics.get("pos_ctr_spearman", 0.0)
            viol = ctr_metrics.get("ctr_monotonic_violations", 0)
            # Expect negative rho; thresholds:
            if rho >= 0.0 or viol >= 3:
                status = ResultStatus.FAIL; reasons.append("ctr_curve_non_decreasing")
            elif rho > -0.2 or viol >= 1:
                status = max(status, ResultStatus.WARN, key=lambda s: { "PASS":0,"WARN":1,"FAIL":2 }[s])  # type: ignore
                reasons.append("ctr_curve_weak")

        # Divergence thresholds
        js_item = div_metrics.get("js_item")
        if js_item is not None:
            if js_item >= self.js_fail:
                status = ResultStatus.FAIL; reasons.append("js_item_high")
            elif js_item >= self.js_warn:
                status = max(status, ResultStatus.WARN, key=lambda s: { "PASS":0,"WARN":1,"FAIL":2 }[s])  # type: ignore
                reasons.append("js_item_warn")
        js_group = div_metrics.get("js_group")
        if js_group is not None:
            if js_group >= self.js_fail:
                status = ResultStatus.FAIL; reasons.append("js_group_high")
            elif js_group >= self.js_warn:
                status = max(status, ResultStatus.WARN, key=lambda s: { "PASS":0,"WARN":1,"FAIL":2 }[s])  # type: ignore
                reasons.append("js_group_warn")

        if ds.impressions is None and self.require_impressions:
            status = ResultStatus.FAIL; reasons.append("impressions_missing")

        summary = " | ".join(filter(None, [
            "CTR by position analyzed" if ctr_metrics.get("has_impressions", 0) == 1 else "No impressions: CTR analysis skipped",
            f"JS(item)={div_metrics.get('js_item'):.3f}" if div_metrics.get('js_item') is not None else "JS(item)=n/a",
            f"JS(group)={div_metrics.get('js_group'):.3f}" if div_metrics.get('js_group') is not None else "JS(group)=n/a",
            ("Reasons: " + ", ".join(reasons)) if reasons else "OK"
        ]))

        metrics = {**ctr_metrics, **div_metrics}

        tables = {}
        if not ctr_tbl.empty:
            tables["ctr_by_position"] = ctr_tbl
        for k, v in div_tables.items():
            tables[k] = v

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
