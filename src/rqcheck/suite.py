
from __future__ import annotations
from typing import Sequence, Dict, Optional, List, Tuple, Any
import importlib, inspect
import numpy as np
import pandas as pd

from .dataset import RSDataset
from .checks.base import Check, Result
from .runner import run_checks as _run_checks, discover_default_checks as _discover_default

# Preset names map to class names; missing ones are ignored gracefully
PRESETS: Dict[str, List[str]] = {
    "pretrain_default": [
        "ReferentialIntegrityCheck",
        "LeakageCheck",
        "NegativeSamplingDiagnosticsCheck",
        "PopularityBiasCheck",
        "ExposureLoggingBiasCheck",
        "RepresentativenessCheck",
        "GroupImbalanceCheck",
        "ColdStartRiskCheck",
        "DuplicateUserItemCheck",
        "ContentNearDuplicateCheck",
        "CatalogHealthCheck",
        "IdentityStabilityCheck",
        "FeedbackLoopRiskCheck",
        "IPSReadinessCheck",
        "CohortSliceMetricsCheck",
        "ProfileDriftMonitorCheck",
        "RecListBehavioralCheck",
    ]
}

def _instantiate_checks_by_names(names: Sequence[str]) -> List[Check]:
    checks_mod = importlib.import_module("rqcheck.checks")
    out: List[Check] = []
    for nm in names:
        cls = getattr(checks_mod, nm, None)
        if inspect.isclass(cls) and issubclass(cls, Check):
            try:
                out.append(cls())
            except Exception:
                # Skip if ctor fails with no args
                pass
    return out

def _apply_overrides(checks: Sequence[Check], cfg_overrides: Dict[str, Dict[str, Any]], random_state: Optional[int]) -> List[Check]:
    out: List[Check] = []
    for c in checks:
        name = c.__class__.__name__
        kwargs = cfg_overrides.get(name, {})
        # Try to re-instantiate with overrides if possible
        try:
            new = c.__class__(**kwargs)
        except Exception:
            new = c
            # Fall back to setting attributes
            for k, v in kwargs.items():
                setattr(new, k, v)
        # Propagate random_state/random_seed if present
        if random_state is not None:
            if hasattr(new, "random_state"):
                setattr(new, "random_state", random_state)
            if hasattr(new, "random_seed"):
                setattr(new, "random_seed", random_state)
        out.append(new)
    return out

def _sample_df_rows(df: Optional[pd.DataFrame], row_sample: Optional[float|int], rng: np.random.Generator) -> Optional[pd.DataFrame]:
    if df is None or row_sample is None:
        return df
    n = len(df)
    if n == 0:
        return df
    if isinstance(row_sample, float):
        row_sample = max(0, min(1.0, row_sample))
        return df.sample(frac=row_sample, random_state=rng.integers(0, 2**32-1))
    else:
        k = int(row_sample)
        if k >= n:
            return df
        return df.sample(n=k, random_state=rng.integers(0, 2**32-1))

def _filter_time_range(df: Optional[pd.DataFrame], ts_col: str, time_range: Optional[Tuple[str,str]]) -> Optional[pd.DataFrame]:
    if df is None or time_range is None:
        return df
    start, end = time_range
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= (ts >= pd.to_datetime(start))
    if end is not None:
        mask &= (ts <= pd.to_datetime(end))
    return df[mask]

def _sample_users(ds: RSDataset, user_sample: Optional[float|int], rng: np.random.Generator) -> RSDataset:
    if user_sample is None:
        return ds
    users = ds.users
    if users is None:
        return ds
    n = len(users)
    if n == 0:
        return ds
    if isinstance(user_sample, float):
        user_sample = max(0, min(1.0, user_sample))
        sel = users.sample(frac=user_sample, random_state=rng.integers(0, 2**32-1))[ds.schema.user_id]
    else:
        k = int(user_sample)
        if k >= n:
            sel = users[ds.schema.user_id]
        else:
            sel = users.sample(n=k, random_state=rng.integers(0, 2**32-1))[ds.schema.user_id]
    sel = sel.drop_duplicates()
    # filter interactions/impressions to selected users
    inter = ds.interactions
    impr = ds.impressions
    if inter is not None and ds.schema.user_id in inter.columns:
        inter = inter[inter[ds.schema.user_id].isin(sel)]
    if impr is not None and ds.schema.user_id in impr.columns:
        impr = impr[impr[ds.schema.user_id].isin(sel)]
    users_f = users[users[ds.schema.user_id].isin(sel)]
    return RSDataset(users_f, ds.items, inter, impr, ds.schema)

class Suite:
    """
    Orchestrates a set of checks with sampling, overrides, and determinism.
    """
    def __init__(
        self,
        checks: Optional[Sequence[Check]] = None,
        suite: Optional[str] = None,
        cfg_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        row_sample: Optional[float|int] = None,
        user_sample: Optional[float|int] = None,
        time_range: Optional[Tuple[str, str]] = None,
        random_state: Optional[int] = None,
    ) -> None:
        if checks is None:
            if suite is None:
                checks = _discover_default()
            else:
                names = PRESETS.get(suite, [])
                checks = _instantiate_checks_by_names(names)
        self.cfg_overrides = cfg_overrides or {}
        self.random_state = random_state
        self.row_sample = row_sample
        self.user_sample = user_sample
        self.time_range = time_range
        rng = np.random.default_rng(random_state)
        self.checks = _apply_overrides(list(checks), self.cfg_overrides, random_state)

    def _apply_sampling(self, ds: RSDataset) -> RSDataset:
        rng = np.random.default_rng(self.random_state)
        ds2 = ds
        # user sampling first
        if self.user_sample is not None:
            ds2 = _sample_users(ds2, self.user_sample, rng)
        # time range
        if self.time_range is not None:
            tr = self.time_range
            inter = _filter_time_range(ds2.interactions, ds2.schema.timestamp, tr)
            impr = _filter_time_range(ds2.impressions, ds2.schema.timestamp, tr)
            ds2 = RSDataset(ds2.users, ds2.items, inter, impr, ds2.schema)
        # row sampling on interactions/impressions
        inter = _sample_df_rows(ds2.interactions, self.row_sample, rng)
        impr = _sample_df_rows(ds2.impressions, self.row_sample, rng)
        return RSDataset(ds2.users, ds2.items, inter, impr, ds2.schema)

    def run(self, ds: RSDataset) -> List[Result]:
        sampled = self._apply_sampling(ds)
        return _run_checks(sampled, self.checks)
