CREATE TABLE lab_workflow_worker (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    lease_pid integer NOT NULL CHECK (lease_pid > 0),
    seen_at timestamptz NOT NULL,
    evaluations_configured boolean NOT NULL
);