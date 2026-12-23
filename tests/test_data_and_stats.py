"""Generator, statistics, queries and retrieval against independent references."""

import sqlite3
from collections import Counter

import numpy as np
import pytest
from scipy import stats as scipy_stats

from triage import store
from triage.data import CAUSES, COMPOSITION, CONTENT, generate
from triage.retrieval import IncidentIndex, hashing_embedder
from triage.stats import bootstrap_mean, classify_shift, compare_samples


def test_generator_is_reproducible_and_balanced(dataset):
    assert generate("development").digest() == dataset.digest() != generate("heldout").digest()
    assert Counter(label["kind"] for label in dataset.labels.values()) == COMPOSITION
    texts = [{line[2] for lines in CONTENT[split]["fault"].values() for line in lines}
             for split in ("development", "heldout")]
    assert not texts[0] & texts[1]


def test_injected_faults_are_present_in_the_raw_data(dataset):
    logs = {row["log_id"]: row for row in dataset.logs}
    for case_id, label in dataset.labels.items():
        runs = [run for run in dataset.runs if run["case_id"] == case_id]
        baselines = {run["run_id"] for run in runs if run["role"] == "baseline"}
        faulty = {logs[log_id]["run_id"] for log_id in label["evidence"]}
        assert bool(faulty) == (label["kind"] in CAUSES) and not faulty & baselines
        for run_id in faulty:
            beats = sum(row["run_id"] == run_id and row["message"].startswith("heartbeat")
                        for row in dataset.logs)
            assert beats == (12 if label["kind"] == "missing_log_events" else 24)


def test_comparison_matches_scipy_bootstrap():
    rng = np.random.default_rng(3)
    before, after = rng.lognormal(2, 0.1, 300), 1.2 * rng.lognormal(2, 0.1, 300)
    ours = compare_samples(before, after, resamples=4000)[50]
    reference = scipy_stats.bootstrap(
        (before, after), lambda x, y, axis: np.median(y, axis) / np.median(x, axis) - 1,
        method="percentile", n_resamples=4000, random_state=1).confidence_interval
    assert ours.estimate == pytest.approx(np.median(after) / np.median(before) - 1)
    assert (ours.low, ours.high) == pytest.approx((reference.low, reference.high), abs=0.005)


def test_shift_classes_and_mean_interval():
    base = np.random.default_rng(4).lognormal(2, 0.08, 300)
    spikes = base * np.where(np.arange(300) % 25 == 0, 3, 1)
    found = [classify_shift(compare_samples(base, other)) for other in (base, 1.2 * base, spikes)]
    assert found == ["none", "typical", "tail"]
    mean = bootstrap_mean([1] * 30 + [0] * 10)
    binomial = scipy_stats.binom(40, 0.75).ppf([0.025, 0.975]) / 40
    assert mean.estimate == 0.75 and mean[1:] == pytest.approx(tuple(binomial), abs=0.026)
    assert bootstrap_mean([]) is None


def test_queries_match_plain_filtering(dataset, database):
    connection = store.connect_read_only(database)
    runs = [run["run_id"] for run in dataset.runs if run["case_id"] == "C002"]
    assert [run["run_id"] for run in store.list_runs(connection, "C002")] == runs
    assert store.frame_times(connection, runs[0]) == dataset.frames[runs[0]]
    expected = [row for row in dataset.logs if row["run_id"] in runs and row["level"] != "INFO"]
    expected.sort(key=lambda row: (row["level"] != "ERROR", row["log_id"]))
    assert store.query_logs(connection, "C002", limit=50) == expected[:50]
    beats = store.query_logs(connection, "C002", runs[0], "INFO", "HEARTBEAT 7")
    assert [row["message"] for row in beats] == ["heartbeat 7"]
    assert len(store.query_logs(connection, "C002", min_level="INFO", limit=9999)) == 50
    assert store.query_logs(connection, "C002' OR '1'='1") == []
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM logs")


def test_incident_search_matches_exact_cosine_order(dataset):
    query = "session store connection timeout"
    texts = [f"{item['title']}. {item['summary']}" for item in dataset.incidents]
    scores = hashing_embedder(texts) @ hashing_embedder([query])[0]
    hits = IncidentIndex(dataset.incidents, hashing_embedder).search(query, 3)
    assert [hit["score"] for hit in hits] == pytest.approx(sorted(scores)[:-4:-1], abs=0.002)
    assert hits[0]["incident_id"] == dataset.incidents[int(scores.argmax())]["incident_id"]
