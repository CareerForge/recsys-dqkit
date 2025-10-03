
from __future__ import annotations
from typing import List
import os, json
from jinja2 import Template
from .checks.base import Result, ResultStatus

_HTML = """
<!doctype html>
<html><head><meta charset="utf-8"><title>rqcheck report</title>
<style>
body{font-family:system-ui,Segoe UI,Roboto,Arial; margin:24px}
.badge{display:inline-block; padding:2px 8px; border-radius:8px; font-size:12px}
.PASS{background:#e6ffed} .WARN{background:#fff5e6} .FAIL{background:#ffe6e6}
table{border-collapse:collapse; width:100%; margin:12px 0}
td,th{border:1px solid #ddd; padding:6px 8px; text-align:left}
.code{font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size:12px}
</style>
</head><body>
<h1>rqcheck report</h1>
<p>Checks: {{ results|length }}</p>
<table>
  <tr><th>Name</th><th>Status</th><th>Summary</th><th>Metrics</th></tr>
  {% for r in results %}
  <tr>
    <td>{{ r.name }}</td>
    <td><span class="badge {{ r.status }}">{{ r.status }}</span></td>
    <td>{{ r.summary }}</td>
    <td class="code">{{ r.metrics }}</td>
  </tr>
  {% endfor %}
</table>
</body></html>
"""

class HTMLReporter:
    def save(self, results: List[Result], out_dir: str = "artifacts") -> str:
        os.makedirs(out_dir, exist_ok=True)
        html = Template(_HTML).render(results=results)
        path = os.path.join(out_dir, "report.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

class JSONReporter:
    def save(self, results: List[Result], out_dir: str = "artifacts") -> str:
        os.makedirs(out_dir, exist_ok=True)
        payload = [r.__dict__ for r in results]
        path = os.path.join(out_dir, "results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return path
