"""Seeded generator of synthetic runs, logs, past incidents and labels."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

CONTENT = json.loads(Path(__file__).with_name("templates.json").read_text("utf-8"))
CAUSES = tuple(CONTENT["development"]["fault"])
CONTROLS = ("control", "noisy_control")
COMPOSITION = dict.fromkeys(CAUSES, 5) | {
    "control": 5, "noisy_control": 4, "no_evidence": 3, "conflicting": 3}
MAX_CASES = sum(COMPOSITION.values())
SEEDS = {"development": 101, "heldout": 202}
HARDWARE = ("hw-a", "hw-b", "hw-c")
FRAMES = 300


@dataclass(frozen=True)
class Dataset:
    """Generated tables; the labels never enter the database that the tools read."""

    runs: list[dict] = field(default_factory=list)
    frames: dict[str, list[float]] = field(default_factory=dict)
    logs: list[dict] = field(default_factory=list)
    incidents: list[dict] = field(default_factory=list)
    labels: dict[str, dict] = field(default_factory=dict)

    def digest(self) -> str:
        """Return a hash of the complete content."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def generate(split: str, cases: int = MAX_CASES, seed: int | None = None) -> Dataset:
    """Generate one split; the first nine kinds of cases are all different."""
    if not 1 <= cases <= MAX_CASES:
        raise ValueError(f"cases must be between 1 and {MAX_CASES}")
    rng = np.random.default_rng(SEEDS[split] if seed is None else seed)
    dataset = Dataset()
    names = ("incident_id", "cause", "title", "summary", "next_check", "source")
    for number, row in enumerate(CONTENT["incidents"], start=1):
        values = (f"I{number:03d}", *row, "history")
        dataset.incidents.append(dict(zip(names, values, strict=True)))
    kinds = [kind for r in range(5) for kind, count in COMPOSITION.items() if r < count][:cases]
    rng.shuffle(kinds)
    for number, kind in enumerate(kinds, start=1):
        _add_case(dataset, rng, CONTENT[split], f"C{number:03d}", kind)
    return dataset


def _add_case(
    dataset: Dataset, rng: np.random.Generator, content: dict, case_id: str, kind: str
) -> None:
    """Add three hardware configurations, each with a baseline and two candidate runs."""
    build, driver = int(rng.integers(100, 900)), int(rng.integers(400, 600))
    target, effect = rng.choice(HARDWARE), rng.uniform(0.10, 0.30)
    causes = [kind] if kind in CAUSES else []
    if kind == "conflicting":
        causes = list(rng.choice(CAUSES, size=2, replace=False))
    wording = [content["fault"][cause][rng.integers(2)] for cause in causes]
    evidence: list[str] = []
    for hardware in HARDWARE:
        base_ms = rng.uniform(9, 18)
        for variant, (new_build, new_driver) in enumerate([(0, 0), (1, 0), (1, 1)]):
            affected = variant > 0 and kind not in CONTROLS
            if kind == "driver_change":
                affected = variant == 2
            elif kind == "affected_configuration":
                affected = affected and hardware == target
            run_id = f"R{len(dataset.runs) + 1:05d}"
            frames = _frame_times(rng, kind, base_ms, effect if affected else 0)
            waiting = 200 if affected and kind == "service_timeout" else 0
            dataset.frames[run_id] = [round(float(value), 4) for value in frames]
            dataset.runs.append({
                "run_id": run_id, "case_id": case_id, "build": f"build-{build + new_build}",
                "driver": f"driver-{driver + new_driver}", "hardware": hardware,
                "role": "candidate" if variant else "baseline",
                "latency_ms": round(float(rng.normal(40, 2)) + waiting, 1),
                "throughput_fps": round(1000 / float(frames.mean()), 1)})
            lost = range(8, 20) if affected and kind == "missing_log_events" else range(0)
            evidence += _add_logs(
                dataset, rng, content, run_id, wording if affected else [], lost)
    verdict = "no_regression" if kind in CONTROLS else "review"
    dataset.labels[case_id] = {
        "kind": kind, "verdict": "regression" if kind in CAUSES else verdict,
        "cause": kind if kind in CAUSES else "none",
        "evidence": evidence if kind in CAUSES else []}


def _frame_times(
    rng: np.random.Generator, kind: str, base_ms: float, effect: float
) -> np.ndarray:
    """Return log-normal frame times, slower as a whole or only in the tail."""
    sigma = 0.20 if kind == "noisy_control" else 0.08
    frames = base_ms * rng.uniform(0.99, 1.01) * rng.lognormal(0, sigma, FRAMES)
    if effect and kind == "service_timeout":
        frames[rng.choice(FRAMES, size=12, replace=False)] *= rng.uniform(2, 3, size=12)
    elif effect and kind == "missing_log_events":
        start = rng.integers(0, FRAMES - 24)
        frames[start : start + 24] *= rng.uniform(1.5, 2)
    else:
        frames *= 1 + effect
    return frames


def _add_logs(
    dataset: Dataset, rng: np.random.Generator, content: dict, run_id: str,
    faults: list[list[str]], lost: range,
) -> list[str]:
    """Append the log of one run and return the ids of the injected lines."""
    lines = [(beat * 2.5, ("engine", "INFO", f"heartbeat {beat}"), False)
             for beat in range(24) if beat not in lost]
    others = [content["routine"]] * 3
    if rng.random() < 0.5:
        others.append(content["harmless"][rng.integers(2)])
    lines += [(rng.uniform(0, 60), template, False) for template in others]
    lines += [(rng.uniform(20, 48), template, True)
              for template in faults for _ in range(rng.integers(2, 4))]
    started = datetime(2026, 1, 5) + timedelta(minutes=10 * len(dataset.runs))
    injected = []
    for offset, (service, level, text), is_fault in sorted(lines, key=lambda line: line[0]):
        log_id = f"L{len(dataset.logs) + 1:05d}"
        stamp = (started + timedelta(seconds=float(offset))).isoformat(timespec="milliseconds")
        dataset.logs.append({
            "log_id": log_id, "run_id": run_id, "ts": stamp, "service": service,
            "level": level, "message": text.format(n=rng.integers(120, 900))})
        if is_fault:
            injected.append(log_id)
    return injected
