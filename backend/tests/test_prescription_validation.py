import unittest
from datetime import date

from pydantic import ValidationError

import main


class PrescriptionRequestValidationTests(unittest.TestCase):
    def setUp(self):
        self.valid_item = {
            "medicine_name": "Example Medicine",
            "dosage": "One tablet",
            "frequency": "Twice daily",
            "duration": "5 days",
            "instructions": "After food",
        }

    def test_valid_prescription_item(self):
        item = main.PrescriptionItemRequest(**self.valid_item)
        self.assertEqual(item.medicine_name, "Example Medicine")
        self.assertEqual(item.dosage, "One tablet")

    def test_text_fields_are_trimmed(self):
        data = dict(self.valid_item)
        data["medicine_name"] = "  Example Medicine  "
        item = main.PrescriptionItemRequest(**data)
        self.assertEqual(item.medicine_name, "Example Medicine")

    def test_empty_instructions_are_allowed(self):
        data = dict(self.valid_item)
        data["instructions"] = ""
        item = main.PrescriptionItemRequest(**data)
        self.assertEqual(item.instructions, "")

    def test_required_text_fields_reject_whitespace(self):
        for field in ("medicine_name", "dosage", "frequency", "duration"):
            with self.subTest(field=field):
                data = dict(self.valid_item)
                data[field] = "   "
                with self.assertRaises(ValidationError):
                    main.PrescriptionItemRequest(**data)

    def test_unexpected_item_field_is_rejected(self):
        data = dict(self.valid_item)
        data["patient_id"] = 42
        with self.assertRaises(ValidationError):
            main.PrescriptionItemRequest(**data)

    def test_prescription_requires_at_least_one_item(self):
        with self.assertRaises(ValidationError):
            main.PrescriptionCreateRequest(items=[])

    def test_prescription_accepts_multiple_items(self):
        request = main.PrescriptionCreateRequest(
            items=[self.valid_item, self.valid_item]
        )
        self.assertEqual(len(request.items), 2)

    def test_prescription_rejects_more_than_30_items(self):
        with self.assertRaises(ValidationError):
            main.PrescriptionCreateRequest(
                items=[self.valid_item] * 31
            )

    def test_prescription_date_defaults_to_today(self):
        request = main.PrescriptionCreateRequest(
            items=[self.valid_item]
        )
        self.assertEqual(request.prescription_date, date.today())

    def test_cancellation_reason_is_trimmed(self):
        request = main.PrescriptionCancelRequest(
            cancellation_reason="  Treatment stopped  "
        )
        self.assertEqual(request.cancellation_reason, "Treatment stopped")

    def test_blank_cancellation_reason_is_rejected(self):
        for reason in ("", "   "):
            with self.subTest(reason=reason):
                with self.assertRaises(ValidationError):
                    main.PrescriptionCancelRequest(
                        cancellation_reason=reason
                    )

    def test_unexpected_cancellation_field_is_rejected(self):
        with self.assertRaises(ValidationError):
            main.PrescriptionCancelRequest(
                cancellation_reason="Reason",
                patient_id=42,
            )

    def test_update_request_uses_prescription_validation(self):
        request = main.PrescriptionUpdateRequest(
            items=[self.valid_item]
        )
        self.assertEqual(len(request.items), 1)


if __name__ == "__main__":
    unittest.main()