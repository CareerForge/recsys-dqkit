
from __future__ import annotations
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd

def prepare(raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """
    Expect RetailRocket in raw_dir with: events.csv, item_properties_part1.csv, item_properties_part2.csv
    """
    raw = Path(raw_dir)
    ev = raw / "events.csv"
    if not ev.exists():
        raise SystemExit(f"Missing events.csv in {raw}.")
    events = pd.read_csv(ev)
    # Normalize column names
    events = events.rename(columns={"visitorid":"user_id","itemid":"item_id","event":"event_type","timestamp":"timestamp"})
    # timestamp is in ms
    events["timestamp"] = pd.to_datetime(events["timestamp"], unit="ms")
    # Dumb split by time
    cutoff = events["timestamp"].quantile(0.9)
    events["split"] = (events["timestamp"] >= cutoff).map({True:"test", False:"train"})
    # Items (optional): last known category if available
    ip1 = raw / "item_properties_part1.csv"
    ip2 = raw / "item_properties_part2.csv"
    items = pd.DataFrame({"item_id": events["item_id"].dropna().unique()})
    if ip1.exists() and ip2.exists():
        prop = pd.concat([pd.read_csv(ip1), pd.read_csv(ip2)], ignore_index=True)
        prop = prop.sort_values("timestamp").drop_duplicates(["itemid","property"], keep="last")
        cat = prop[prop["property"]=="categoryid"][["itemid","value"]].rename(columns={"itemid":"item_id","value":"category"})
        cat["item_id"] = cat["item_id"].astype(int)
        items = items.merge(cat, on="item_id", how="left")
    # Users
    users = pd.DataFrame({"user_id": events["user_id"].dropna().unique()})
    # Materialize
    w = Path(work_dir); w.mkdir(parents=True, exist_ok=True)
    up = w / "users.parquet"; ip = w / "items.parquet"; xp = w / "interactions.parquet"
    users.to_parquet(up); items.to_parquet(ip); events.to_parquet(xp)
    return str(up), str(ip), str(xp), None
