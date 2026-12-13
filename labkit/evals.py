"""Golden-case runner. Gates a release on measurable behavior, not vibes."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Case:
    name: str
    payload: str
    check: Callable[[str], bool]
    tags: tuple[str, ...] = ()


@dataclass
class Result:
    case: str
    passed: bool
    ms: float
    output: str
    tags: tuple[str, ...] = ()


@dataclass
class Report:
    results: list[Result] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def latency_p50_ms(self) -> float:
        return statistics.median(r.ms for r in self.results) if self.results else 0.0

    def by_tag(self) -> dict[str, float]:
        tags: dict[str, list[bool]] = {}
        for result in self.results:
            for tag in result.tags:
                tags.setdefault(tag, []).append(result.passed)
        return {tag: round(sum(v) / len(v), 3) for tag, v in tags.items()}

    def gate(self, minimum: float = 0.9) -> None:
        if self.pass_rate < minimum:
            failures = [r.case for r in self.results if not r.passed]
            raise AssertionError(f"eval gate failed: {self.pass_rate:.0%} < {minimum:.0%}; {failures}")


def run_cases(cases: list[Case], agent: Callable[[str], str]) -> Report:
    report = Report()
    for case in cases:
        started = time.perf_counter()
        try:
            output = agent(case.payload)
            passed = bool(case.check(output))
        except Exception as exc:  # a crash is a failed case, not a crashed suite
            output, passed = f"ERROR: {exc!r}", False
        report.results.append(Result(case.name, passed,
                                     round((time.perf_counter() - started) * 1000, 2),
                                     output, case.tags))
    return report
