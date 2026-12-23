CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    build TEXT NOT NULL,
    driver TEXT NOT NULL,
    hardware TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('baseline', 'candidate')),
    latency_ms REAL NOT NULL,
    throughput_fps REAL NOT NULL
);
CREATE TABLE frames (
    run_id TEXT NOT NULL REFERENCES runs,
    frame INTEGER NOT NULL,
    ms REAL NOT NULL,
    PRIMARY KEY (run_id, frame)
);
CREATE TABLE logs (
    log_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs,
    ts TEXT NOT NULL,
    service TEXT NOT NULL,
    level TEXT NOT NULL CHECK (level IN ('INFO', 'WARN', 'ERROR')),
    message TEXT NOT NULL
);
CREATE TABLE incidents (
    incident_id TEXT PRIMARY KEY,
    cause TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    next_check TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('history', 'reviewer'))
);
CREATE INDEX runs_by_case ON runs (case_id);
CREATE INDEX logs_by_run ON logs (run_id);
