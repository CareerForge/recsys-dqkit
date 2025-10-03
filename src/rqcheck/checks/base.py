
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, List
import pandas as pd

class ResultStatus(Enum):
    PASS_ = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"

@dataclass
class Result:
    name: str
    status: ResultStatus
    summary: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    # New canonical structure
    artifacts: Dict[str, Any] = field(default_factory=dict)  # {"tables": List[pd.DataFrame], "figures": List[PlotSpec], "samples": Dict[str, pd.DataFrame]}
    messages: List[str] = field(default_factory=list)
    elapsed_ms: Optional[float] = None

    # Back-compat convenience: allow passing `tables=` directly
    def __init__(self, name: str, status: ResultStatus, summary: str = "", metrics: Optional[Dict[str, Any]] = None, tables: Optional[Dict[str, pd.DataFrame]] = None, artifacts: Optional[Dict[str, Any]] = None, messages: Optional[List[str]] = None, elapsed_ms: Optional[float] = None):
        self.name = name
        self.status = status
        self.summary = summary or ""
        self.metrics = dict(metrics or {})
        # Normalize artifacts
        if artifacts is None:
            artifacts = {}
        # Inject tables if provided via legacy kw
        if tables is not None:
            artifacts = dict(artifacts)
            artifacts["tables"] = tables
        # Ensure keys exist
        artifacts.setdefault("tables", {})
        artifacts.setdefault("figures", [])
        artifacts.setdefault("samples", {})
        self.artifacts = artifacts
        self.messages = list(messages or [])
        self.elapsed_ms = elapsed_ms

class Check:
    """Abstract base class for all checks."""
    name: str = "Check"
    requires: List[str] = []  # e.g., ["interactions"], ["items"], etc.

    def run(self, dataset, **kwargs) -> Result:  # pragma: no cover - to be implemented by subclasses
        raise NotImplementedError
