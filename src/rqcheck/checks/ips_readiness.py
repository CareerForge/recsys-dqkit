
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

# ---------- helpers ----------

def _select_first_present(candidates: List[str], df: pd.DataFrame) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _ess(weights: np.ndarray) -> float:
    """Effective sample size for importance weights."""
    w = weights.astype(float)
    w = w[np.isfinite(w)]
    if w.size == 0:
        return 0.0
    s1 = w.sum()
    s2 = np.sum(w * w)
    if s2 == 0:
        return float(w.size)
    return float((s1 * s1) / s2)

def _quantile_table(s: pd.Series, qs=(0,0.01,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99,1.0), name="value") -> pd.DataFrame:
    if s.empty:
        return pd.DataFrame({"quantile": list(qs), name: [np.nan]*len(qs)})
    vals = s.quantile(qs).values
    return pd.DataFrame({"quantile": list(qs), name: vals})

# ---------- main ----------

class IPSReadinessCheck(Check):
    """
    Propensity / Inverse Propensity Scoring (IPS) readiness.

    Prefers `impressions` as the exposure log; falls back to `interactions` if it contains a propensity column.

    What it verifies:
      - Presence and validity of a propensity column in (0,1].
      - Heavy-tail diagnostics on weights w = 1/p: quantiles and **effective sample size (ESS)**.
      - **Clipping analysis**: ESS and mass affected at clip thresholds (e.g., τ ∈ {0.005, 0.01, 0.02, 0.05, 0.1}).
      - Optional **position bias** readout if rank/position exists: mean p by position, Spearman(pos, p).
      - Optional **group overlap** readout across user/item group columns (median p, share p<τ_min).

    Status:
      - **FAIL** if: no propensity when required; any p≤0 or p>1; ESS/N < ess_ratio_fail.
      - **WARN** if: propensity sparsity or ESS/N < ess_ratio_warn (without failing).
    """
    name = "IPSReadinessCheck"
    requires = ["interactions"]  # impressions optional

    def __init__(
        self,
        propensity_cols: Optional[List[str]] = None,
        position_cols: Optional[List[str]] = None,
        require_propensity: bool = True,
        clip_thresholds: Optional[List[float]] = None,
        ess_ratio_warn: float = 0.30,
        ess_ratio_fail: float = 0.10,
        min_overlap_tau: float = 0.01,          # used in group overlap readout
        user_groups: Optional[List[str]] = None,
        item_groups: Optional[List[str]] = None,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,  # defaults to ["train"] if present
        positive_event_types: Optional[List[str]] = None,
        sample_rows: int = 200,
    ) -> None:
        self.propensity_cols = propensity_cols or ["propensity", "p", "exposure_prob", "logged_prob", "logging_prob"]
        self.position_cols = position_cols or ["position", "rank", "slot"]
        self.require_propensity = bool(require_propensity)
        self.clip_thresholds = sorted(set(clip_thresholds or [0.005, 0.01, 0.02, 0.05, 0.1]))
        self.ess_ratio_warn = float(ess_ratio_warn)
        self.ess_ratio_fail = float(ess_ratio_fail)
        self.min_overlap_tau = float(min_overlap_tau)
        self.user_groups = user_groups or []
        self.item_groups = item_groups or []
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.sample_rows = int(sample_rows)

    # ----- data selection / filters -----
    def _filter(self, df: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if df is None:
            return None
        out = df
        if self.split_col is not None and self.split_col in out.columns and self.split_values:
            out = out[out[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in out.columns and self.positive_event_types:
            out = out[out[ds.schema.event_type].isin(self.positive_event_types)]
        return out

    def _choose_exposure(self, ds: RSDataset) -> Tuple[pd.DataFrame, str]:
        # Prefer impressions when available; else interactions
        expo = self._filter(ds.impressions, ds)
        src = "impressions"
        if expo is None:
            expo = self._filter(ds.interactions, ds)
            src = "interactions"
        return expo, src

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp
        ds.require_cols(inter, [idu, idi], "interactions")

        expo, src = self._choose_exposure(ds)
        ds.require_cols(expo, [idu, idi], f"{src}")

        # Resolve propensity & position columns
        prop_col = _select_first_present(self.propensity_cols, expo)
        pos_col = _select_first_present(self.position_cols, expo)

        if prop_col is None:
            msg = f"No propensity column found among {self.propensity_cols} in {src}."
            if self.require_propensity:
                return Result(self.name, ResultStatus.FAIL, msg, metrics={"missing_propensity": True, "exposure_table": src})
            else:
                return Result(self.name, ResultStatus.WARN, msg + " Proceeding without IPS diagnostics.", metrics={"missing_propensity": True, "exposure_table": src})

        # Basic propensity validation
        p = pd.to_numeric(expo[prop_col], errors="coerce")
        n_total = int(len(p))
        non_null = int(p.notna().sum())
        valid_range = p.between(0, 1, inclusive="both")
        le_zero = (p <= 0).sum(skipna=True)
        gt_one = (p > 1).sum(skipna=True)
        zero = (p == 0).sum(skipna=True)

        valid_mask = p.notna() & (p > 0) & (p <= 1)
        n_valid = int(valid_mask.sum())
        p_valid = p[valid_mask]

        # Weight diagnostics
        w = 1.0 / p_valid
        q_prop = _quantile_table(p_valid, name="propensity")
        q_w = _quantile_table(pd.Series(w), name="weight")

        ess_unclipped = _ess(w)
        ess_ratio = float(ess_unclipped / max(n_valid, 1))

        # Clipping sweep
        rows = []
        for tau in self.clip_thresholds:
            pv = p_valid.copy()
            clip_mass = float((pv < tau).mean())
            w_c = 1.0 / np.maximum(pv.to_numpy(dtype=float), tau)
            ess_c = _ess(w_c)
            rows.append({
                "tau": float(tau),
                "clip_mass": round(clip_mass, 6),
                "ESS": float(ess_c),
                "ESS_ratio": float(ess_c / max(n_valid, 1)),
                "mean_weight": float(np.mean(w_c)),
                "p01_weight": float(np.quantile(w_c, 0.01)),
                "p99_weight": float(np.quantile(w_c, 0.99)),
            })
        ess_tbl = pd.DataFrame(rows)

        # Position stats if available
        pos_tbl = None
        pos_spearman = None
        if pos_col is not None:
            # average propensity by position
            grp = expo.loc[valid_mask, [pos_col]].assign(propensity=p_valid.values).groupby(pos_col)["propensity"].agg(["count","mean","median"]).reset_index().sort_values(pos_col)
            pos_tbl = grp
            # Spearman between position and propensity
            # lower position (1) should have higher p; thus expect negative correlation between position and p
            try:
                from scipy.stats import spearmanr  # not guaranteed available; fallback below
                rho, _ = spearmanr(expo.loc[valid_mask, pos_col], p_valid)
                pos_spearman = float(rho)
            except Exception:
                # rank-based fallback
                r_pos = expo.loc[valid_mask, pos_col].rank(method="average")
                r_p = p_valid.rank(method="average")
                n = float(len(r_pos))
                if n > 1:
                    d2 = float(np.sum((r_pos - r_p) ** 2))
                    pos_spearman = 1.0 - (6.0 * d2) / (n * (n*n - 1.0))

        # Group overlap readout
        group_tables: Dict[str, pd.DataFrame] = {}
        if ds.users is not None and self.user_groups:
            u = ds.users[[idu] + [c for c in self.user_groups if c in ds.users.columns]].copy().set_index(idu)
            gdf = expo[[idu]].join(u, on=idu, how="left")
            for c in self.user_groups:
                if c in gdf.columns:
                    stats = gdf.loc[valid_mask, [c]].assign(propensity=p_valid.values).groupby(c)["propensity"].agg(
                        population="count", median="median", mean="mean"
                    ).reset_index()
                    stats["share_below_tau"] = (gdf.loc[valid_mask, [c]].assign(propensity=p_valid.values)
                                                .groupby(c)["propensity"].apply(lambda s: float((s < self.min_overlap_tau).mean()))).values
                    group_tables[f"user::{c}"] = stats.sort_values("share_below_tau", ascending=False)
        if ds.items is not None and self.item_groups:
            it = ds.items[[idi] + [c for c in self.item_groups if c in ds.items.columns]].copy().set_index(idi)
            gdf = expo[[idi]].join(it, on=idi, how="left")
            for c in self.item_groups:
                if c in gdf.columns:
                    stats = gdf.loc[valid_mask, [c]].assign(propensity=p_valid.values).groupby(c)["propensity"].agg(
                        population="count", median="median", mean="mean"
                    ).reset_index()
                    stats["share_below_tau"] = (gdf.loc[valid_mask, [c]].assign(propensity=p_valid.values)
                                                .groupby(c)["propensity"].apply(lambda s: float((s < self.min_overlap_tau).mean()))).values
                    group_tables[f"item::{c}"] = stats.sort_values("share_below_tau", ascending=False)

        # Low-p examples
        low_examples = None
        if n_valid > 0:
            idx_low = p_valid.nsmallest(min(self.sample_rows, n_valid)).index
            cols_keep = [c for c in [idu, idi, ts_col, prop_col] if c in expo.columns]
            low_examples = expo.loc[idx_low, cols_keep]

        # Status & metrics
        status = ResultStatus.PASS_
        reasons: List[str] = []

        if le_zero > 0 or gt_one > 0:
            status = ResultStatus.FAIL; reasons.append("invalid_propensity_values")

        if self.require_propensity and prop_col is None:
            status = ResultStatus.FAIL; reasons.append("missing_propensity")

        if n_valid == 0:
            status = ResultStatus.FAIL; reasons.append("no_valid_propensity_rows")

        if n_valid > 0:
            if ess_ratio < self.ess_ratio_fail:
                status = ResultStatus.FAIL; reasons.append("ess_ratio<fail")
            elif ess_ratio < self.ess_ratio_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append("ess_ratio<warn")

        metrics = {
            "exposure_table": src,
            "propensity_col": prop_col,
            "position_col": pos_col,
            "n_rows": n_total,
            "n_non_null": non_null,
            "n_valid": n_valid,
            "share_non_null": round(non_null / max(n_total,1), 6),
            "share_le_zero": round(float(le_zero) / max(n_total,1), 6),
            "share_eq_zero": round(float(zero) / max(n_total,1), 6),
            "share_gt_one": round(float(gt_one) / max(n_total,1), 6),
            "ess_unclipped": float(ess_unclipped),
            "ess_ratio": float(ess_ratio),
            "ess_ratio_warn": self.ess_ratio_warn,
            "ess_ratio_fail": self.ess_ratio_fail,
            "min_overlap_tau": self.min_overlap_tau,
            "pos_spearman": None if pos_spearman is None else float(pos_spearman),
        }

        summary = (
            f"prop_col={prop_col}, valid={n_valid}/{n_total}, ESS={ess_unclipped:.1f} (ratio={ess_ratio:.2f}). " +
            ("; ".join(reasons) if reasons else "OK")
        )

        tables: Dict[str, pd.DataFrame] = {
            "propensity_quantiles": q_prop,
            "weight_quantiles": q_w,
            "ess_by_clip": ess_tbl,
        }
        if pos_tbl is not None:
            tables["position_propensity"] = pos_tbl
        if low_examples is not None and not low_examples.empty:
            tables["low_propensity_examples"] = low_examples
        if group_tables:
            tables.update(group_tables)

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
