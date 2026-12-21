CREATE TABLE lab_chat_replay_inputs (
    run_id uuid PRIMARY KEY REFERENCES lab_runs (run_id) ON DELETE CASCADE,
    input_verifier bytea NOT NULL CHECK (octet_length(input_verifier) = 32),
    replay_key uuid UNIQUE
);