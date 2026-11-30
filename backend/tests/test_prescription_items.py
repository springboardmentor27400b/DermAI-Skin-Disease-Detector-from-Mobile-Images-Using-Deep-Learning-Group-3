import unittest
from unittest.mock import Mock

import main


class PrescriptionItemHelperTests(unittest.TestCase):
    def test_retrieval_returns_only_current_items(self):
        cursor = Mock()
        cursor.fetchall.return_value = [
            (1, "Medicine A", "1 tablet", "Twice daily", "5 days", "After food")
        ]

        result = main._get_prescription_items(cursor, 10)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["medicine_name"], "Medicine A")
        self.assertEqual(result[0]["instructions"], "After food")
        query = cursor.execute.call_args[0][0]
        self.assertIn("is_current = TRUE", query)

    def test_retrieval_uses_requested_prescription_id(self):
        cursor = Mock()
        cursor.fetchall.return_value = []

        main._get_prescription_items(cursor, 25)

        self.assertEqual(cursor.execute.call_args[0][1], (25,))

    def test_insert_stores_all_medicine_fields(self):
        cursor = Mock()
        item = main.PrescriptionItemRequest(
            medicine_name="Medicine B",
            dosage="500 mg",
            frequency="Once daily",
            duration="7 days",
            instructions="After meals",
        )

        main._insert_prescription_items(cursor, 12, [item])

        query, values = cursor.execute.call_args[0]
        self.assertIn("INSERT INTO prescription_items", query)
        self.assertEqual(
            values,
            (12, "Medicine B", "500 mg", "Once daily", "7 days", "After meals"),
        )

    def test_insert_supports_multiple_medicines(self):
        cursor = Mock()
        items = [
            main.PrescriptionItemRequest(
                medicine_name=name,
                dosage="1 tablet",
                frequency="Daily",
                duration="5 days",
            )
            for name in ("Medicine A", "Medicine B")
        ]

        main._insert_prescription_items(cursor, 15, items)

        self.assertEqual(cursor.execute.call_count, 2)


if __name__ == "__main__":
    unittest.main()
