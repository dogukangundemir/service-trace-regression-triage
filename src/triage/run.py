"""Command line, evaluation and report of the study."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from triage import agent, store
from triage.data import CAUSES, MAX_CASES, SEEDS, generate
from triage.server import TOOLS, McpClient, server_command
from triage.stats import bootstrap_mean

TIME_LIMIT_SECONDS = 900
TOOL_NAMES = [tool["name"] for tool in TOOLS]
MODEL_FOLDERS = ("Qwen--Qwen2.5-0.5B-Instruct", "BAAI--bge-small-en-v1.5")
SHARES = {
    "false_alarm_rate": "False alarms on control cases",
    "missed_incident_rate": "Missed incidents",
    "correct_cause_rate": "Correct cause",
    "evidence_precision": "Cited lines that belong to the fault",
    "review_rate": "Sent to review, for any reason",
    "fallback_review_rate": "Sent to review without a request",
    "accuracy_when_answered": "Accuracy on answered cases",
    "ambiguous_sent_to_review": "Ambiguous cases, review requested",
}
MEANS = {
    "seconds_per_case": "Seconds per attempted case",
    "tool_calls_per_case": "Tool calls per attempted case",
    "confidence_when_correct": "Stated confidence, correct decisions",
    "confidence_when_wrong": "Stated confidence, wrong decisions",
}


def is_correct(outcome: dict, label: dict) -> bool:
    """Check verdict and cause; an ambiguous case needs a review that the system requested."""
    if label["verdict"] == "review":
        return outcome["reason"] == agent.REQUESTED
    return outcome["status"] == "answered" and all(
        outcome["answer"][name] == label[name] for name in ("verdict", "cause"))


def count_reviews(pairs: list[tuple[dict, dict]]) -> dict[str, dict[str, int]]:
    """Count requested and fallback reviews for each kind of case."""
    kinds: dict[str, dict[str, int]] = {}
    for outcome, label in pairs:
        row = kinds.setdefault(label["kind"], {"cases": 0, "requested": 0, "fallback": 0})
        row["cases"] += 1
        if outcome["status"] == "review":
            row["requested" if outcome["reason"] == agent.REQUESTED else "fallback"] += 1
    return dict(sorted(kinds.items()))


def score(outcomes: list[dict], labels: dict[str, dict], traces: Iterable[dict] = ()) -> dict:
    """Compute every measure for one system as (mean, low, high), or None without cases."""
    pairs = [(outcome, labels[outcome["case_id"]]) for outcome in outcomes]
    answered = [pair for pair in pairs if pair[0]["status"] == "answered"]
    attempted = [o for o in outcomes if o["reason"] != agent.NOT_STARTED]
    confidence: dict[bool, list[float]] = {True: [], False: []}
    for outcome, label in pairs:
        if outcome["answer"]:
            confidence[is_correct(outcome, label)].append(outcome["answer"]["confidence"])

    def answered_as(verdict: str, truth: str) -> list[bool]:
        return [o["status"] == "answered" and o["answer"]["verdict"] == verdict
                for o, label in pairs if label["verdict"] == truth]

    values = {
        "false_alarm_rate": answered_as("regression", "no_regression"),
        "missed_incident_rate": answered_as("no_regression", "regression"),
        "correct_cause_rate": [is_correct(*p) for p in pairs if p[1]["verdict"] == "regression"],
        "evidence_precision": [log_id in label["evidence"] for o, label in answered
                               for log_id in o["answer"]["cited_log_ids"]],
        "review_rate": [o["status"] == "review" for o in outcomes],
        "fallback_review_rate": [
            o["status"] == "review" and o["reason"] != agent.REQUESTED for o in outcomes],
        "accuracy_when_answered": [is_correct(*pair) for pair in answered],
        "ambiguous_sent_to_review": [is_correct(*p) for p in pairs if p[1]["verdict"] == "review"],
        "seconds_per_case": [o["seconds"] for o in attempted],
        "tool_calls_per_case": [o["tool_calls"] for o in attempted],
        "confidence_when_correct": confidence[True],
        "confidence_when_wrong": confidence[False],
    }
    calls = Counter(t["tool"] if t["tool"] in TOOL_NAMES else "unknown" for t in traces)
    return {name: bootstrap_mean(sample) for name, sample in values.items()} | {
        "review_reasons": dict(Counter(o["reason"] for o in outcomes if o["reason"])),
        "reviews_by_kind": count_reviews(pairs), "tool_calls_by_name": dict(calls)}


def system_info() -> dict:
    """Return processor name, core and thread count, Python version and Git commit."""
    import torch

    cpu = Path("/proc/cpuinfo")
    lines = cpu.read_text("utf-8").splitlines() if cpu.exists() else []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        commit = git.stdout.strip() if git.returncode == 0 else None
    except OSError:
        commit = None
    return {"processor": names[0] if names else platform.processor(), "git_commit": commit,
            "logical_cores": os.cpu_count(), "model_threads": torch.get_num_threads(),
            "python": platform.python_version()}


def run_study(
    results: Path, work: Path, model: agent.ChatModel, embedder: str, split: str = "heldout",
    cases: int = MAX_CASES, agent_seconds: float = 600, reviewed: list[dict] | None = None,
    started: float | None = None,
) -> dict:
    """Run both systems on the same cases and write the report; time counts from `started`."""
    started = time.monotonic() if started is None else started
    dataset = generate(split, cases)
    labels = dataset.labels
    database = work / f"{split}.sqlite"
    store.build_database(database, dataset, reviewed or [])
    (work / f"{split}_labels.json").write_text(json.dumps(labels, indent=1), "utf-8")
    connection = store.connect_read_only(database)
    find_owners = partial(store.log_owners, connection)
    outcomes: dict[str, list[dict]] = {"rules": [], "agent": []}
    traces: dict[str, list[dict]] = {"rules": [], "agent": []}
    with McpClient(server_command(database, embedder)) as client:
        for system, records in outcomes.items():
            decide = agent.decide_with_rules
            if system == "agent":
                deadline = time.monotonic() + agent_seconds
                decide = partial(agent.decide_with_agent, model=model, deadline=deadline)
            for case_id in labels:
                session = agent.ToolSession(client, case_id)
                outcome = agent.decide_case(session, decide, find_owners)
                records.append(outcome)
                traces[system] += [{"system": system, **trace} for trace in session.traces]
                print(system, case_id, outcome["status"], f"{outcome['seconds']:.1f} s", flush=True)
    cited = {log_id for records in outcomes.values() for o in records
             if o["status"] == "answered" for log_id in o["answer"]["cited_log_ids"]}
    correct = [[is_correct(o, labels[o["case_id"]]) for o in r] for r in outcomes.values()]
    report = {
        "split": split, "seed": SEEDS[split], "cases": cases, "data_sha256": dataset.digest(),
        "reviewed_incidents_used": len(reviewed or []), "system": system_info(),
        "measures": {name: score(r, labels, traces[name]) for name, r in outcomes.items()},
        "agent_minus_rules_correct": bootstrap_mean(
            [int(a) - int(r) for r, a in zip(*correct, strict=True)]),
        "unknown_ids_in_accepted_answers": len(cited - set(find_owners(cited))),
        "wall_seconds": time.monotonic() - started, "outcomes": outcomes}
    report["within_time_limit"] = report["wall_seconds"] < TIME_LIMIT_SECONDS
    connection.close()
    results.mkdir(parents=True, exist_ok=True)
    (results / "report.json").write_text(json.dumps(report, indent=2), "utf-8")
    (results / "report.md").write_text(render_markdown(report), "utf-8")
    lines = [json.dumps(trace) + "\n" for calls in traces.values() for trace in calls]
    (results / "traces.jsonl").write_text("".join(lines), "utf-8")
    draw_figure(report["measures"], results / "comparison.png")
    return report


def render_markdown(report: dict) -> str:
    """Return the report with both systems side by side."""
    def cell(value: tuple | None) -> str:
        if value is None:
            return "n/a"
        text = "{:.2f} [{:.2f}, {:.2f}]".format(*value)
        return f"{text} (all equal)" if value[1] == value[2] else text

    def counts(values: dict[str, int]) -> str:
        return "; ".join(f"{name}: {number}" for name, number in values.items()) or "none"

    systems = report["measures"].values()
    rows = [[title, *(cell(m[key]) for m in systems)] for key, title in (SHARES | MEANS).items()]
    rows.append(["Reasons for review", *(counts(m["review_reasons"]) for m in systems)])
    rows.append(["Calls per tool", *(counts(m["tool_calls_by_name"]) for m in systems)])
    kinds = [[kind, *(counts(m["reviews_by_kind"][kind]) for m in systems)]
             for kind in report["measures"]["rules"]["reviews_by_kind"]]
    limit = "passed" if report["within_time_limit"] else "failed"
    return "\n".join([
        "# Triage report", "",
        f"Synthetic {report['split']} data, {report['cases']} cases, seed {report['seed']}.",
        f"Processor: {report['system']['processor']}. Time: {report['wall_seconds']:.0f} s.",
        f"Time limit of {TIME_LIMIT_SECONDS} s: {limit}.", "",
        "Each cell is a mean with its 95 percent bootstrap interval; shares are from 0 to 1.",
        "Intervals resample cases, except for cited lines, where they resample lines.",
        "An interval marked (all equal) has no width because all values agree; it does not",
        "show certainty, above all with few cases.", "",
        "| Measure | Rules | Agent |", "|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in rows), "",
        f"Correct decisions, agent minus rules: {cell(report['agent_minus_rules_correct'])}.",
        f"Unknown ids in accepted answers: {report['unknown_ids_in_accepted_answers']}.", "",
        "## Reviews by kind of case", "",
        "A requested review is a decision of the system. A fallback review follows an invalid",
        "answer, rejected evidence or a used-up time budget and never counts as correct.", "",
        "| Kind of case | Rules | Agent |", "|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in kinds), ""])


def draw_figure(measures: dict[str, dict], path: Path) -> None:
    """Draw every share for both systems; a measure without cases is marked."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    for offset, (name, values) in zip((-0.2, 0.2), measures.items(), strict=True):
        means = [values[key].estimate if values[key] else None for key in SHARES]
        bars = axis.barh([place + offset for place in range(len(SHARES))],
                         [100 * (mean or 0) for mean in means], height=0.38, label=name)
        axis.bar_label(bars, ["n/a" if m is None else f"{100 * m:.0f}" for m in means], padding=3)
    axis.set_yticks(range(len(SHARES)), list(SHARES.values()))
    axis.set(xlim=(0, 110), xlabel="percent")
    axis.invert_yaxis()
    figure.legend(loc="outside upper center", ncols=2)
    figure.savefig(path, dpi=130)


def load_feedback(path: Path) -> list[dict]:
    """Return all stored reviewer decisions."""
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    return [json.loads(line) for line in lines]


def add_feedback(path: Path, case_id: str, cause: str, note: str) -> None:
    """Append a reviewer decision that later runs can load as a past incident."""
    number = len(load_feedback(path)) + 1
    incident = {"incident_id": f"F{number:03d}", "cause": cause, "source": "reviewer",
                "title": f"Reviewed case {case_id}", "summary": note, "next_check": note}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(incident) + "\n")


def main(arguments: list[str] | None = None) -> int:
    """Run the study or store a reviewer decision."""
    started = time.monotonic()
    parser = argparse.ArgumentParser(prog="triage", description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--all", action="store_true", help="run the complete study")
    action.add_argument("--feedback", nargs=3, metavar=("CASE_ID", "CAUSE", "NOTE"),
                        help="store a reviewer decision as a past incident")
    parser.add_argument("--with-feedback", action="store_true",
                        help="add stored reviewer decisions to the past incidents")
    parser.add_argument("--split", choices=list(SEEDS), default="heldout")
    parser.add_argument("--agent-seconds", type=float, default=600,
                        help="time budget of the agent; later cases go to review")
    for name in ("assets", "results", "work"):
        parser.add_argument(f"--{name}", type=Path, default=Path(name))
    options = parser.parse_args(arguments)
    feedback = options.work / "feedback.jsonl"
    if options.feedback:
        if options.feedback[1] not in (*CAUSES, "none"):
            parser.error(f"CAUSE must be one of {', '.join(CAUSES)} or none")
        add_feedback(feedback, *options.feedback)
        return 0
    language_model, embedder = (options.assets.resolve() / name for name in MODEL_FOLDERS)
    if not (language_model.is_dir() and embedder.is_dir()):
        parser.error(f"model folders are missing in {options.assets}; see the README")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    run_study(options.results, options.work, agent.LocalModel(language_model), str(embedder),
              options.split, agent_seconds=options.agent_seconds, started=started,
              reviewed=load_feedback(feedback) if options.with_feedback else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
