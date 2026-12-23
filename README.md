# Service Trace and Regression Triage

Does a small tool-using agent explain a performance regression from service logs
more reliably than fixed rules, and does it hand over to a person when the evidence
is not enough? This repository compares both on the same synthetic test runs and
logs, through the same read-only tools, on a CPU.

## Status

The study is implemented and tested, but it has not been run in full yet;
`python run.py` writes the results to `results/`.

## How it works

1. **Data.** A seeded generator writes test runs, frame times, logs and past
   incidents into SQLite. It injects five causes and adds controls and ambiguous
   cases. The labels are stored in a separate file that no tool can read.
2. **Tools.** A read-only MCP server over stdio offers `list_runs`, `compare_runs`,
   `query_logs` and `search_incidents`. Comparisons use the median, 95th and 99th
   percentile with bootstrap intervals. Incident search uses embeddings and Qdrant.
3. **Decision.** Fixed rules and a small language model get the same tools, four calls
   per case and 50 rows per call. Both return one JSON format; invalid JSON gets one retry.
4. **Check.** Plain code accepts a cited log id only if it exists, belongs to the
   case and was returned by a tool. Every other answer goes to human review.

The report compares false alarms, missed incidents, correct causes, cited evidence,
confidence, time and calls per tool. It separates reviews that a system requested from
fallback reviews after a failure; only requested ones count as a correct handover.
Every tool call is traced in `traces.jsonl`.

## How to reproduce

Python 3.12 is needed. Install the package and run the tests, which need no models:

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Download the two models once, then run the study offline:

```
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --local-dir assets/Qwen--Qwen2.5-0.5B-Instruct
hf download BAAI/bge-small-en-v1.5 \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --local-dir assets/BAAI--bge-small-en-v1.5
python run.py
```

`python -m triage.run --all` does the same. The report records the processor name.
A reviewer decision is stored outside the MCP server and used only on request:

```
python -m triage.run --feedback C004 driver_change "The old driver is fast."
python -m triage.run --all --with-feedback
```

## Limits

- All data is synthetic. The author wrote both the faults and the rules, so the
  results will not show how either system behaves on real services.
- The rules use the wording of the development data. Held-out messages are worded
  differently on purpose; how differently is a choice that affects the comparison.
- With 40 cases, intervals are wide and small differences mean little.
- The past incidents describe the same faults as the held-out messages, and a search
  returns their cause. Retrieval is therefore easier here than in practice.
- The agent has a time budget of 600 seconds. Later cases count as fallback reviews
  and are left out of the averages for time and tool calls.
- Feedback on held-out cases makes a later run with `--with-feedback` no longer
  held out.
- The MCP part is a small hand-written version of the tools subset of revision
  2025-06-18, because the official library is not in the project's fixed package list.

License: MIT.
