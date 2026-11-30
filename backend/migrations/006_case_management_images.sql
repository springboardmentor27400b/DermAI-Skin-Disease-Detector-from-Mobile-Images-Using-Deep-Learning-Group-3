ALTER TABLE prediction_history
    ADD COLUMN IF NOT EXISTS image_data BYTEA;

ALTER TABLE prediction_history
    ADD COLUMN IF NOT EXISTS image_media_type TEXT;
     