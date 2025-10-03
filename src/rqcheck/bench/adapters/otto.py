
from __future__ import annotations
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd
import json

def prepare(raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """
    Expect OTTO Kaggle train.jsonl in raw_dir.
    """
    raw = Path(raw_dir)
    train_jsonl = raw / "train.jsonl"
    if not train_jsonl.exists():
        raise SystemExit(f"Missing train.jsonl in {raw}.")
    rows = []
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            sid = obj.get("session", None)
            for ev in obj.get("events", []):
                ts = pd.to_datetime(ev["ts"], unit="ms")
                aids = ev.get("aid")
                if isinstance(aids, list):
                    for aid in aids:
                        rows.append({"user_id": sid, "item_id": aid, "timestamp": ts, "event_type": ev["type"]})
                else:
                    rows.append({"user_id": sid, "item_id": aids, "timestamp": ts, "event_type": ev["type"]})
    inter = pd.DataFrame(rows)
    cutoff = inter["timestamp"].quantile(0.9) if not inter.empty else pd.Timestamp.min
    inter["split"] = (inter["timestamp"] >= cutoff).map({True:"test", False:"train"})
    users = pd.DataFrame({"user_id": inter["user_id"].unique()})
    items = pd.DataFrame({"item_id": inter["item_id"].unique()})
    w = Path(work_dir); w.mkdir(parents=True, exist_ok=True)
    up = w / "users.parquet"; ip = w / "items.parquet"; xp = w / "interactions.parquet"
    users.to_parquet(up); items.to_parquet(ip); inter.to_parquet(xp)
    return str(up), str(ip), str(xp), None
