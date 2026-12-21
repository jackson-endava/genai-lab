ALTER TABLE lab_training_artifacts
    ADD COLUMN imported_at timestamptz CHECK (imported_at IS NULL OR approved_at IS NOT NULL);