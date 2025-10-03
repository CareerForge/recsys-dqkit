
from __future__ import annotations
from typing import Optional, List, Dict
import pandas as pd
import numpy as np

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _to_int_ts(s: pd.Series) -> pd.Series:
    # Convert to int64 nanoseconds if datetime-like; otherwise ensure numeric->ns
    if np.issubdtype(s.dtype, np.datetime64):
        return s.view('int64')
    if s.dtype == object:
        try:
            dt = pd.to_datetime(s, errors="raise")
            return dt.view('int64')
        except Exception:
            pass
    # assume numeric seconds if small magnitude
    s_num = pd.to_numeric(s, errors="coerce")
    # interpret as seconds if values look like seconds
    # multiply by 1e9 to convert to ns
    s_ns = (s_num * 1_000_000_000).astype("Int64")
    # fill missing with NaN int
    return s_ns.astype("Int64")

class NegativeSamplingCheck(Check):
    """
    Validate negative samples for recommender training:
      - Not exposed within a protected window around the sampling time (if impressions are available).
      - Not later becoming positives within a protected window after sampling time (if ref time is known).

    Expected negatives schema (minimum):
      - user_id, item_id
      - optional reference time column (default: 'ref_ts', aliases: 'pos_ts','sample_ts')
      - optional positive link: 'pos_id' or 'pos_ts' (same as ref_ts)
    """
    name = "NegativeSamplingCheck"
    requires: List[str] = ["interactions"]  # impressions optional

    def __init__(
        self,
        ref_col: Optional[str] = "ref_ts",
        ref_aliases: Optional[List[str]] = None,
        neg_window_days: float = 7.0,
        exposure_required: bool = False,
        warn_pct_later_positive: float = 0.02,
    ) -> None:
        self.ref_col = ref_col
        self.ref_aliases = ref_aliases or ["pos_ts", "sample_ts"]
        self.neg_window_days = float(neg_window_days)
        self.exposure_required = bool(exposure_required)
        self.warn_pct_later_positive = float(warn_pct_later_positive)

    def _resolve_ref_col(self, negs: pd.DataFrame) -> Optional[str]:
        if self.ref_col and self.ref_col in negs.columns:
            return self.ref_col
        for c in self.ref_aliases:
            if c in negs.columns:
                return c
        return None

    def run(self, dataset: RSDataset, negatives: Optional[pd.DataFrame] = None, negatives_path: Optional[str] = None, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.user_id, ds.schema.item_id], "interactions")
        if negatives is None and negatives_path is not None:
            negatives = pd.read_csv(negatives_path)
        if negatives is None:
            raise ValueError("NegativeSamplingCheck requires a 'negatives' DataFrame or 'negatives_path'.")

        idu, idi = ds.schema.user_id, ds.schema.item_id

        # basic validation
        for c in [idu, idi]:
            if c not in negatives.columns:
                raise ValueError(f"Negatives missing required column: {c}")

        n_total = int(negatives.shape[0])

        # Resolve reference time
        ref_col = self._resolve_ref_col(negatives)
        has_ref = ref_col is not None
        ref_ts = None
        if has_ref:
            ref_ts = _to_int_ts(negatives[ref_col])
            has_ref = ref_ts.notna().any()

        window_ns = int(self.neg_window_days * 24 * 3600 * 1_000_000_000)

        # ===== Exposure-based invalid negatives (requires impressions or fallback) =====
        pct_negatives_exposed = 0.0
        exposed_count = 0
        exposure_checked = 0
        exposed_samples = pd.DataFrame()

        if ds.impressions is not None:
            imp = ds.impressions
            ds.require_cols(imp, [idu, idi, ds.schema.timestamp], "impressions")
            imp_work = imp[[idu, idi, ds.schema.timestamp]].copy()
            imp_work["_imp_ts"] = _to_int_ts(imp_work[ds.schema.timestamp])

            if has_ref:
                # join on (u,i), compute |imp_ts - ref_ts| <= window
                neg_work = negatives[[idu, idi]].copy()
                neg_work["_idx"] = np.arange(len(negatives))
                if ref_ts is not None:
                    neg_work["_ref_ts"] = ref_ts.to_numpy()
                merged = neg_work.merge(imp_work, on=[idu, idi], how="left")
                merged["_diff"] = (merged["_imp_ts"] - merged["_ref_ts"]).abs()
                # mark violating rows where any within window
                viol = merged[(merged["_imp_ts"].notna()) & (merged["_diff"] <= window_ns)]["_idx"].drop_duplicates()
                exposed_count = int(viol.shape[0])
                exposure_checked = int(negatives.shape[0])
                if exposed_count > 0:
                    exposed_samples = negatives.loc[viol].head(200).copy()
            else:
                # no reference time → consider any exposure as violation if exposure_required=True
                if self.exposure_required:
                    exposed_pairs = imp_work.groupby([idu, idi]).size().reset_index()[[idu, idi]]
                    merged = negatives.merge(exposed_pairs, on=[idu, idi], how="inner")
                    exposed_count = int(merged.shape[0])
                    exposure_checked = int(negatives.shape[0])
                    exposed_samples = merged.head(200)
                else:
                    exposure_checked = 0
                    exposed_count = 0
        else:
            # No impressions table
            exposure_checked = 0
            exposed_count = 0

        pct_negatives_exposed = (exposed_count / n_total) if n_total > 0 else 0.0

        # ===== Later-positive invalid negatives (using interactions) =====
        laterpos_count = 0
        laterpos_checked = 0
        laterpos_samples = pd.DataFrame()
        if has_ref:
            inter_work = inter[[idu, idi, ds.schema.timestamp] + ([ds.schema.event_type] if ds.schema.event_type and ds.schema.event_type in inter.columns else [])].copy()
            inter_work["_i_ts"] = _to_int_ts(inter_work[ds.schema.timestamp])

            # Optionally filter to positive event types if event_type present
            if ds.schema.event_type and ds.schema.event_type in inter_work.columns:
                pos_types = kwargs.get("positive_event_types")
                if pos_types:
                    inter_work = inter_work[inter_work[ds.schema.event_type].isin(pos_types)]

            neg_work = negatives[[idu, idi]].copy()
            neg_work["_idx"] = np.arange(len(negatives))
            neg_work["_ref_ts"] = ref_ts.to_numpy()

            merged = neg_work.merge(inter_work, on=[idu, idi], how="left")
            cond = (merged["_i_ts"].notna()) & (merged["_i_ts"] >= merged["_ref_ts"]) & (merged["_i_ts"] <= merged["_ref_ts"] + window_ns)
            viol_idx = merged.loc[cond, "_idx"].drop_duplicates()
            laterpos_count = int(viol_idx.shape[0])
            laterpos_checked = int(negatives.shape[0])
            if laterpos_count > 0:
                laterpos_samples = negatives.loc[viol_idx].head(200).copy()

        pct_negatives_later_positive = (laterpos_count / n_total) if n_total > 0 else 0.0

        # ===== avg_k_per_pos estimation =====
        avg_k_per_pos = None
        # If negatives contain a positive reference grouping column, compute per-positive counts
        pos_group_cols = []
        if ref_col and ref_col in negatives.columns:
            pos_group_cols = [idu, ref_col]
        elif "pos_id" in negatives.columns:
            pos_group_cols = [idu, "pos_id"]
        if pos_group_cols:
            per_pos = negatives.groupby(pos_group_cols).size()
            if not per_pos.empty:
                avg_k_per_pos = float(per_pos.mean())

        # ===== status logic =====
        status = ResultStatus.PASS_
        reasons = []
        if pct_negatives_exposed > 0:
            status = ResultStatus.FAIL; reasons.append("pct_negatives_exposed>0")
        elif pct_negatives_later_positive > self.warn_pct_later_positive:
            status = ResultStatus.WARN; reasons.append("pct_negatives_later_positive>warn_threshold")

        if not has_ref and (ds.impressions is not None or inter is not None):
            # We couldn't perform time-window validations
            reasons.append("missing_ref_time")

        summary = f"Checked {n_total} negatives. Reasons: {', '.join(reasons) if reasons else 'none'}."

        metrics = {
            "negatives_count": n_total,
            "window_days": self.neg_window_days,
            "exposure_checked": int(exposure_checked),
            "exposed_count": int(exposed_count),
            "pct_negatives_exposed": round(float(pct_negatives_exposed), 6),
            "laterpos_checked": int(laterpos_checked),
            "laterpos_count": int(laterpos_count),
            "pct_negatives_later_positive": round(float(pct_negatives_later_positive), 6),
            "avg_k_per_pos": None if avg_k_per_pos is None else round(avg_k_per_pos, 4),
            "has_ref_time": bool(has_ref),
        }

        tables = {}
        if not exposed_samples.empty:
            tables["exposed_negatives_samples"] = exposed_samples
        if not laterpos_samples.empty:
            tables["later_positive_negatives_samples"] = laterpos_samples

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
