
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any
import pandas as pd

@dataclass
class SchemaConfig:
    user_id: str = "user_id"
    item_id: str = "item_id"
    timestamp: str = "timestamp"
    event_type: Optional[str] = "event_type"
    rating: Optional[str] = "rating"
    session_id: Optional[str] = "session_id"

class RSDataset:
    def __init__(
        self,
        users: Optional[pd.DataFrame],
        items: Optional[pd.DataFrame],
        interactions: pd.DataFrame,
        impressions: Optional[pd.DataFrame] = None,
        schema_cfg: Optional[SchemaConfig] = None,
    ) -> None:
        self.users = users
        self.items = items
        self.interactions = interactions
        self.impressions = impressions
        self.schema = schema_cfg or SchemaConfig()

    @classmethod
    def from_frames(cls, users, items, interactions, impressions=None, schema_cfg=None) -> "RSDataset":
        return cls(users, items, interactions, impressions, schema_cfg)

    def require_cols(self, df: Optional[pd.DataFrame], cols: list[str], name: str) -> None:
        if df is None:
            raise ValueError(f"Expected dataframe '{name}' to be provided")
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in {name}: {missing}")
