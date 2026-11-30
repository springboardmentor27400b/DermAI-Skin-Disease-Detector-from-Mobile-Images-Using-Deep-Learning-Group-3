import unittest
from io import BytesIO
from datetime import date, datetime, timezone
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

import main


class FakeCursor:
    def __init__(self, one_results=(), all_results=()):
        self.one_results = iter(one_results)
        self.all_results = iter(all_results)
        self.executions = []
        self.closed = False

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))

    def fetchone(self):
        return next(self.one_results, None)

    def fetchall(self):
        return next(self.all_results, [])

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, one_results=(), all_results=()):
        self.cursor_instance = FakeCursor(one_results, all_results)
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


class CaseManagementTests(unittest.TestCase):
    patient = {
        "id": 42,
        "name": "Fictional Patient",
        "email": "patient@example.test",
        "role": "patient",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(main.get_current_user)
        main.app.dependency_overrides.pop(main.get_current_user, None)

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = self.previous_override

    def authenticate_as(self, role):
        user = {**self.patient, "role": role}
        main.app.dependency_overrides[main.get_current_user] = lambda: user

    def test_patient_prediction_history_returns_case_fields_and_newest_order(self):
        self.authenticate_as("patient")
        created_at = datetime(2026, 11, 16, tzinfo=timezone.utc)
        connection = FakeConnection(
            all_results=[
                [
                    (
                        91,
                        "lesion.jpg",
                        "MEL",
                        81.25,
                        created_at,
                        123,
                        date(2026, 11, 15),
                        "completed",
                        "resnet18-v1",
                        "mobile_camera",
                        True,
                    )
                ]
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/patient/predictions?limit=1&offset=2")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predictions"][0]["case_id"], 123)
        self.assertEqual(response.json()["predictions"][0]["model_version"], "resnet18-v1")
        self.assertTrue(response.json()["predictions"][0]["image_available"])
        self.assertEqual(response.json()["next_offset"], 3)
        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("WHERE p.user_id = %s", query)
        self.assertIn("ORDER BY p.created_at DESC, p.id DESC", query)
        self.assertEqual(parameters, (42, 1, 2))

    def test_patient_cannot_request_another_patients_image(self):
        self.authenticate_as("patient")
        connection = FakeConnection(one_results=[None])

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/predictions/91/image")

        self.assertEqual(response.status_code, 404)
        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("p.id = %s AND p.user_id = %s", query)
        self.assertEqual(parameters, (91, 42))

    def test_patient_can_load_own_image_with_private_cache_headers(self):
        self.authenticate_as("patient")
        image_bytes = b"fictional-image-bytes"
        connection = FakeConnection(
            one_results=[(image_bytes, "image/jpeg")],
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/predictions/91/image")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, image_bytes)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            (91, 42),
        )

    def test_clinician_image_access_is_patient_scoped_and_audited(self):
        self.authenticate_as("clinician")
        connection = FakeConnection(
            one_results=[(b"fictional-image-bytes", "image/png")],
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/predictions/91/image")

        self.assertEqual(response.status_code, 200)
        self.assertIn("u.role = 'patient'", connection.cursor_instance.executions[0][0])
        audit_query, audit_parameters = connection.cursor_instance.executions[1]
        self.assertIn("INSERT INTO audit_events", audit_query)
        self.assertEqual(audit_parameters[:4], (42, "clinician_analysis_image_viewed", "prediction", 91))
        self.assertEqual(connection.commits, 1)

    def test_researcher_cannot_load_patient_image(self):
        self.authenticate_as("researcher")
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized image request reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/predictions/91/image")

        self.assertEqual(response.status_code, 403)
        get_connection.assert_not_called()

    def test_unauthenticated_user_cannot_load_patient_image(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated request reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/predictions/91/image")

        self.assertEqual(response.status_code, 401)
        get_connection.assert_not_called()

    def test_clinician_prediction_history_supports_paging(self):
        self.authenticate_as("admin")
        created_at = datetime(2026, 11, 16, tzinfo=timezone.utc)
        connection = FakeConnection(
            all_results=[
                [
                    (
                        91,
                        42,
                        "Fictional Patient",
                        "patient@example.test",
                        "lesion.jpg",
                        "MEL",
                        81.25,
                        created_at,
                        123,
                        date(2026, 11, 15),
                        "completed",
                        "resnet18-v1",
                        "uploaded_image",
                        True,
                    )
                ]
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/clinician/predictions?limit=1&offset=5")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predictions"][0]["case_id"], 123)
        self.assertEqual(response.json()["next_offset"], 6)
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.cursor_instance.executions[0][1], (1, 5))

    def test_analysis_accepts_supported_image_types_and_rejects_other_types(self):
        client = TestClient(main.app)
        with patch.object(main, "model", None):
            for content_type in (
                "image/jpeg",
                "image/jpg",
                "image/png",
                "image/webp",
            ):
                with self.subTest(content_type=content_type):
                    image_format = {
                        "image/jpeg": "JPEG",
                        "image/jpg": "JPEG",
                        "image/png": "PNG",
                        "image/webp": "WEBP",
                    }[content_type]
                    image_buffer = BytesIO()
                    Image.new("RGB", (512, 512), "white").save(
                        image_buffer,
                        format=image_format,
                    )
                    response = client.post(
                        "/analyze",
                        files={"file": ("lesion", image_buffer.getvalue(), content_type)},
                        data={"body_location": "Left arm"},
                    )
                    self.assertEqual(response.status_code, 503)

            unsupported = client.post(
                "/analyze",
                files={"file": ("lesion.gif", b"image-bytes", "image/gif")},
                data={"body_location": "Left arm"},
            )

        self.assertEqual(unsupported.status_code, 400)

    def test_analysis_rejects_low_resolution_before_model_or_database_access(self):
        image_buffer = BytesIO()
        Image.new("RGB", (400, 800), "white").save(image_buffer, format="JPEG")
        with (
            patch.object(main, "model", None),
            patch.object(
                main,
                "get_db_connection",
                side_effect=AssertionError("Low resolution image reached database"),
            ) as get_connection,
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={"file": ("small.jpg", image_buffer.getvalue(), "image/jpeg")},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("512 × 512", response.json()["detail"])
        get_connection.assert_not_called()

    def test_analysis_rejects_corrupted_image_and_mime_mismatch(self):
        client = TestClient(main.app)
        with patch.object(main, "model", None):
            corrupted = client.post(
                "/analyze",
                files={"file": ("broken.jpg", b"not an image", "image/jpeg")},
            )
            jpeg = BytesIO()
            Image.new("RGB", (512, 512), "white").save(jpeg, format="JPEG")
            mismatch = client.post(
                "/analyze",
                files={"file": ("wrong.png", jpeg.getvalue(), "image/png")},
            )
            gif = BytesIO()
            Image.new("RGB", (512, 512), "white").save(gif, format="GIF")
            disguised_gif = client.post(
                "/analyze",
                files={"file": ("wrong.jpg", gif.getvalue(), "image/jpeg")},
            )

        self.assertEqual(corrupted.status_code, 400)
        self.assertIn("corrupted", corrupted.json()["detail"])
        self.assertEqual(mismatch.status_code, 400)
        self.assertIn("do not match", mismatch.json()["detail"])
        self.assertEqual(disguised_gif.status_code, 400)

    def test_analysis_relevance_outcomes_stop_before_prediction_and_database(self):
        image_buffer = BytesIO()
        Image.new("RGB", (512, 512), "white").save(image_buffer, format="JPEG")
        image_bytes = image_buffer.getvalue()

        class PreparedTensor:
            def unsqueeze(self, _dimension):
                return self

            def to(self, _device):
                return self

        for status, expected_code in (
            ("unrelated", 422),
            ("uncertain", 422),
            ("unavailable", 503),
        ):
            with self.subTest(status=status):
                disease_model = Mock()
                with (
                    patch.object(main, "image_transform", return_value=PreparedTensor()),
                    patch.object(
                        main,
                        "classify_image_relevance",
                        return_value={
                            "status": status,
                            "message": f"Mocked {status} image result.",
                        },
                    ) as relevance,
                    patch.object(main, "model", disease_model),
                    patch.object(
                        main,
                        "get_db_connection",
                        side_effect=AssertionError("Rejected image reached database"),
                    ) as get_connection,
                ):
                    response = TestClient(main.app).post(
                        "/analyze",
                        files={"file": ("unrelated.jpg", image_bytes, "image/jpeg")},
                    )

                self.assertEqual(response.status_code, expected_code)
                self.assertEqual(
                    response.json()["detail"]["validation_status"],
                    status,
                )
                self.assertIn("Mocked", response.json()["detail"]["message"])
                relevance.assert_called_once()
                disease_model.assert_not_called()
                get_connection.assert_not_called()

    def test_analysis_applies_exif_orientation_before_preprocessing(self):
        image_buffer = BytesIO()
        image = Image.new("RGB", (600, 900), "white")
        exif = image.getexif()
        exif[274] = 6
        image.save(image_buffer, format="JPEG", exif=exif)
        transformed_sizes = []

        class PreparedTensor:
            def unsqueeze(self, _dimension):
                return self

            def to(self, _device):
                return self

        def capture_transform(oriented_image):
            transformed_sizes.append(oriented_image.size)
            return PreparedTensor()

        with (
            patch.object(main, "model", None),
            patch.object(main, "image_transform", side_effect=capture_transform),
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={"file": ("oriented.jpg", image_buffer.getvalue(), "image/jpeg")},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(transformed_sizes, [(900, 600)])

    def test_analysis_applies_exif_orientation_before_minimum_dimension_check(self):
        image_buffer = BytesIO()
        image = Image.new("RGB", (500, 700), "white")
        exif = image.getexif()
        exif[274] = 6
        image.save(image_buffer, format="JPEG", exif=exif)

        with (
            patch.object(main, "model", None),
            patch.object(main, "image_transform") as image_transform,
            patch.object(
                main.ImageOps,
                "exif_transpose",
                wraps=main.ImageOps.exif_transpose,
            ) as exif_transpose,
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={"file": ("small-oriented.jpg", image_buffer.getvalue(), "image/jpeg")},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("512 × 512", response.json()["detail"])
        exif_transpose.assert_called_once()
        image_transform.assert_not_called()

    def test_analysis_enforces_ten_megabyte_limit(self):
        with patch.object(main, "model", object()):
            response = TestClient(main.app).post(
                "/analyze",
                files={
                    "file": (
                        "large.jpg",
                        b"x" * (10 * 1024 * 1024 + 1),
                        "image/jpeg",
                    )
                },
                data={"body_location": "Left arm"},
            )

        self.assertEqual(response.status_code, 413)
