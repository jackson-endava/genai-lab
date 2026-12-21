CREATE TABLE lab_runs (
    run_id uuid PRIMARY KEY,
    trace_id uuid NOT NULL UNIQUE,
    request_id uuid NOT NULL UNIQUE,
    status text NOT NULL CHECK (status IN ('running', 'succeeded', 'failed', 'cancelled')),
    config_snapshot jsonb NOT NULL,
    started_at timestamptz NOT NULL,
    ended_at timestamptz
);

CREATE TABLE lab_trace_events (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES lab_runs (run_id) ON DELETE CASCADE,
    payload jsonb NOT NULL
);

CREATE INDEX lab_trace_events_by_run ON lab_trace_events (run_id, sequence);