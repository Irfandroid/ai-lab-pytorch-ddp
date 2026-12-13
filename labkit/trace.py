"""Append-only JSONL traces. One line per span; no service, no dependency."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path


class Trace:
    def __init__(self, path: str | Path, run_id: str = "run"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id

    def _write(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    @contextmanager
    def span(self, name: str, **attributes):
        started = time.perf_counter()
        self._write({"run": self.run_id, "event": "start", "name": name,
                     "at": time.time(), "attributes": attributes})
        status, error = "ok", None
        try:
            yield self
        except Exception as exc:  # trace the failure, then re-raise
            status, error = "error", repr(exc)
            raise
        finally:
            self._write({"run": self.run_id, "event": "end", "name": name,
                         "at": time.time(), "status": status, "error": error,
                         "ms": round((time.perf_counter() - started) * 1000, 3)})

    def event(self, name: str, **payload) -> None:
        self._write({"run": self.run_id, "event": name, "at": time.time(), **payload})

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
