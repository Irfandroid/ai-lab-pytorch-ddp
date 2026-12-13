"""Two-process PyTorch DDP with a one-click job.

Run: python app.py  ->  http://127.0.0.1:8800
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import ui  # noqa: E402
import weblab  # noqa: E402

REPO = "https://github.com/Irfandroid/ai-lab-pytorch-ddp"


def chart(ranks: list[dict], width: int = 600, height: int = 140) -> str:
    series = [rank["losses"] for rank in ranks]
    values = [value for line in series for value in line]
    low, high = min(values), max(values)
    pad = 18

    def point(value: float, index: int, total: int) -> tuple[float, float]:
        x = pad + (index / max(total - 1, 1)) * (width - pad * 2)
        y = height - pad - ((value - low) / max(high - low, 0.0001)) * (height - pad * 2)
        return x, y

    colors = ["var(--clay)", "var(--sage)"]
    lines = []
    for series_index, line in enumerate(series):
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                          (point(value, i, len(line)) for i, value in enumerate(line)))
        lines.append(f'<polyline points="{points}" fill="none" stroke="{colors[series_index % 2]}" stroke-width="2"/>')
        for i, value in enumerate(line):
            x, y = point(value, i, len(line))
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{colors[series_index % 2]}"/>')
    return f"""<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Loss per epoch for two ranks">
      <line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="var(--line)"/>
      {''.join(lines)}
      <text x="{pad}" y="12" font-family="Consolas" font-size="9" fill="var(--muted)">loss {high:.2f}</text>
      <text x="{pad}" y="{height-5}" font-family="Consolas" font-size="9" fill="var(--muted)">{low:.2f}</text>
    </svg>
    <div class="legend"><span><i style="background:var(--clay)"></i>rank 0</span><span><i style="background:var(--sage)"></i>rank 1</span></div>"""


def handler(values: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="lab-ddp-") as tmp:
        out = Path(tmp) / "result.json"
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "train.py", "--procs", "2", "--out", str(out)],
                                cwd=str(ROOT), capture_output=True, text=True, timeout=240)
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-1000:] or "training failed")
        payload = json.loads(out.read_text(encoding="utf-8"))
    elapsed = payload.get("seconds") or (time.perf_counter() - started)
    metrics = ui.metrics([("ranks", str(payload["world_size"])),
                          ("wall time", f"{elapsed:.1f}s"),
                          ("samples / s", f"{payload['samples_per_second']:,.0f}")])
    checksums = " / ".join(str(rank["checksum"]) for rank in payload["ranks"])
    return {
        "result": metrics + chart(payload["ranks"]) +
                  f'<p class="small" style="margin-top:10px">Final checksums {checksums}. Identical means the ranks stayed in sync.</p>',
        "note": "One machine, two CPU processes. It proves the distributed loop and synchronization, not cluster performance.",
    }


app: FastAPI = weblab.build_app(
    number="10", level="Advanced", title="PyTorch distributed",
    summary="A tiny CNN trained with DistributedDataParallel over gloo. Two processes, one dataset split by rank, and a checksum after training to prove the weights match.",
    stack=["PyTorch", "DDP", "gloo"],
    repo=REPO, fields=[], handler=handler,
    evidence=[("World size", "2"), ("Backend", "gloo"), ("Samples", "768"), ("Epochs", "2")],
    note="The job takes about fifteen seconds on CPU. It runs as a subprocess, so the web app never imports torch.",
    action="Run 2-process training", port=8800,
)

if __name__ == "__main__":
    weblab.serve(app, 8800)
