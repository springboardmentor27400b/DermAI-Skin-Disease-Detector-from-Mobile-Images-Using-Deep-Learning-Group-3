BEGIN;

ALTER TABLE prescription_items
ADD COLUMN IF NOT EXISTS is_current BOOLEAN NOT NULL DEFAULT TRUE;

CREATE INDEX IF NOT EXISTS idx_prescription_items_current
ON prescription_items (prescription_id, item_id)
WHERE is_current = TRUE;

CREATE OR REPLACE FUNCTION prevent_prescription_record_delete()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'Prescription records cannot be permanently deleted';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS prevent_prescriptions_delete ON prescriptions;
CREATE TRIGGER prevent_prescriptions_delete
BEFORE DELETE ON prescriptions
FOR EACH ROW
EXECUTE FUNCTION prevent_prescription_record_delete();

DROP TRIGGER IF EXISTS prevent_prescription_items_delete ON prescription_items;
CREATE TRIGGER prevent_prescription_items_delete
BEFORE DELETE ON prescription_items
FOR EACH ROW
EXECUTE FUNCTION prevent_prescription_record_delete();

DROP TRIGGER IF EXISTS prevent_prescription_history_delete ON prescription_history;
CREATE TRIGGER prevent_prescription_history_delete
BEFORE DELETE ON prescription_history
FOR EACH ROW
EXECUTE FUNCTION prevent_prescription_record_delete();
COMMIT;
