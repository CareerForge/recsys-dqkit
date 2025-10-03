
from __future__ import annotations
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd

def prepare(raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """
    Expect KuaiRand-like files in raw_dir with at least: log.csv containing user_id, item_id, timestamp, position, propensity, click
    """
    raw = Path(raw_dir)
    log = raw / "log.csv"
    items_p = raw / "items.csv"
    users_p = raw / "users.csv"
    if not log.exists():
        raise SystemExit(f"Missing log.csv in {raw}. Place KuaiRand logs there.")
    df = pd.read_csv(log)
    # Normalize column names if needed
    rename = {}
    for c in df.columns:
        lc = c.lower()
        if lc in ("userid","user"): rename[c] = "user_id"
        if lc in ("itemid","videoid","item"): rename[c] = "item_id"
        if lc in ("time","timestamp"): rename[c] = "timestamp"
    if rename: df = df.rename(columns=rename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # impressions = exposures
    impressions = df.rename(columns={"click":"clicked"})[["user_id","item_id","timestamp","position","propensity","clicked"]]
    # interactions = clicked only
    inter = impressions[impressions["clicked"]==1].copy()
    inter["event_type"] = "click"
    cutoff = inter["timestamp"].quantile(0.9) if not inter.empty else pd.Timestamp.min
    inter["split"] = (inter["timestamp"] >= cutoff).map({True:"test", False:"train"})
    impressions["split"] = (impressions["timestamp"] >= cutoff).map({True:"test", False:"train"})
    # items/users (optional)
    items = pd.read_csv(items_p) if items_p.exists() else pd.DataFrame({"item_id": df["item_id"].unique()})
    users = pd.read_csv(users_p) if users_p.exists() else pd.DataFrame({"user_id": df["user_id"].unique()})
    w = Path(work_dir); w.mkdir(parents=True, exist_ok=True)
    up = w / "users.parquet"; ip = w / "items.parquet"; xp = w / "interactions.parquet"; mp = w / "impressions.parquet"
    users.to_parquet(up); items.to_parquet(ip); inter.to_parquet(xp); impressions.to_parquet(mp)
    return str(up), str(ip), str(xp), str(mp)
