ALTER TABLE lab_training_artifacts
    ADD COLUMN approved_at timestamptz,
    ADD COLUMN deleted_at timestamptz;