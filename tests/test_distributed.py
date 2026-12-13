import json
import subprocess
import sys
from pathlib import Path


def test_two_processes_sync_and_train(tmp_path):
    out = tmp_path / "distributed.json"
    result = subprocess.run(
        [sys.executable, "train.py", "--procs", "2", "--out", str(out)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=240,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["world_size"] == 2
    assert payload["backend"] == "gloo"
    assert payload["samples"] == 768
    assert sum(rank["samples"] for rank in payload["ranks"]) == payload["samples"]
    assert payload["seconds"] > 0
    assert len({rank["checksum"] for rank in payload["ranks"]}) == 1, "ranks diverged"
    for rank in payload["ranks"]:
        assert len(rank["losses"]) == 2
        assert all(isinstance(loss, float) and loss == loss for loss in rank["losses"])
