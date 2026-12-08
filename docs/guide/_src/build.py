#!/usr/bin/env python3
"""Build docs/guide/index.html from docs/guide/_src/*.html (sorted). Edit the parts, never index.html.

Inlines _src/data/toy.json as window.N23 right before the runtime script (90-*.html):
  kf2d    · toy 2-D constant-velocity track streams for the "khi phép đo biến mất" board
  metrics · MOTA / IDF1 / HOTA for every toggle combination of the metric toy, computed with
            src/day23_common/metrics.py (the lab's TrackEval port)
toy.json is generated outside the student repo (it needs a Kalman filter, i.e. TODO 1-2), so keep the file
as is unless you regenerate it with the coach-side script. Images stay as relative files in docs/guide/assets/.
"""
import json
from pathlib import Path

src = Path(__file__).resolve().parent
parts = sorted(src.glob("*.html"))
d = src / "data" / "toy.json"
data = json.loads(d.read_text(encoding="utf-8")) if d.exists() else {}
inject = f"<script>window.N23={json.dumps(data, ensure_ascii=False, separators=(',', ':'))};</script>\n"
html = ""
for p in parts:
    if p.name.startswith("90-"):
        html += inject
    html += p.read_text(encoding="utf-8")
out = src.parent / "index.html"
out.write_text(html, encoding="utf-8")
print(f"{out}  ({len(parts)} parts, {len(html) // 1024} KB, data: {', '.join(data) or 'none'})")
