-- Module 8: Skin Disease Severity & Risk Assessment
-- Adds assessment information to existing case records.

ALTER TABLE case_information
    ADD COLUMN IF NOT EXISTS itch TEXT NOT NULL DEFAULT 'unknown'
        CHECK (itch IN ('yes', 'no', 'unknown')),

    ADD COLUMN IF NOT EXISTS grew TEXT NOT NULL DEFAULT 'unknown'
        CHECK (grew IN ('yes', 'no', 'unknown')),

    ADD COLUMN IF NOT EXISTS hurt TEXT NOT NULL DEFAULT 'unknown'
        CHECK (hurt IN ('yes', 'no', 'unknown')),

    ADD COLUMN IF NOT EXISTS changed TEXT NOT NULL DEFAULT 'unknown'
        CHECK (changed IN ('yes', 'no', 'unknown')),

    ADD COLUMN IF NOT EXISTS bleed TEXT NOT NULL DEFAULT 'unknown'
        CHECK (bleed IN ('yes', 'no', 'unknown')),

    ADD COLUMN IF NOT EXISTS elevation TEXT NOT NULL DEFAULT 'unknown'
        CHECK (elevation IN ('yes', 'no', 'unknown')),

    ADD COLUMN IF NOT EXISTS image_quality_status TEXT
        NOT NULL DEFAULT 'not_assessed'
        CHECK (
            image_quality_status IN (
                'not_assessed',
                'acceptable',
                'review_required',
                'rejected'
            )
        ),

    ADD COLUMN IF NOT EXISTS image_quality_details JSONB
        NOT NULL DEFAULT '{}'::jsonb,

    ADD COLUMN IF NOT EXISTS historical_analysis_status TEXT
        NOT NULL DEFAULT 'not_assessed'
        CHECK (
            historical_analysis_status IN (
                'not_assessed',
                'no_previous_cases',
                'previous_cases_available',
                'same_lesion_not_confirmed'
            )
        ),

    ADD COLUMN IF NOT EXISTS dataset_evidence_status TEXT
        NOT NULL DEFAULT 'not_assessed'
        CHECK (
            dataset_evidence_status IN (
                'not_assessed',
                'reference_metadata_available',
                'validated_risk_labels_unavailable'
            )
        ),

    ADD COLUMN IF NOT EXISTS risk_category TEXT
        NOT NULL DEFAULT 'not_established'
        CHECK (
            risk_category IN (
                'low_risk',
                'moderate_risk',
                'high_risk',
                'requires_clinical_review',
                'not_established'
            )
        ),

    ADD COLUMN IF NOT EXISTS assessment_details JSONB
        NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS case_information_risk_category_idx
    ON case_information (risk_category);

CREATE INDEX IF NOT EXISTS case_information_quality_status_idx
    ON case_information (image_quality_status);