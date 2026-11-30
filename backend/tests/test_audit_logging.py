import json
import unittest
from datetime import date, datetime, timezone
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import main


class FakeCursor:
    def __init__(self, one_results=(), all_results=(), fail_audit=False):
        self.one_results = iter(one_results)
        self.all_results = iter(all_results)
        self.executions = []
        self.fail_audit = fail_audit
        self.closed = False

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))
        if self.fail_audit and "INSERT INTO audit_events" in query:
            raise RuntimeError("audit insert failed")

    def fetchone(self):
        return next(self.one_results, None)

    def fetchall(self):
        return next(self.all_results, [])

    def close(self):
        self.closed = True


class FakeTensor:
    def unsqueeze(self, _dimension):
        return self

    def to(self, _device):
        return self


class FakeImage:
    format = "JPEG"
    size = (1024, 1024)

    @property
    def width(self):
        return self.size[0]

    @property
    def height(self):
        return self.size[1]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def load(self):
        return None

    def getexif(self):
        return {}

    def convert(self, mode):
        return Image.new(mode, self.size, 128)


class FakeScore:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeProbabilities:
    def __getitem__(self, index):
        return FakeScore((0.2, 0.8)[index])


class FakePredictionIndex:
    def item(self):
        return 1


class FakeModel:
    def __call__(self, _input_tensor):
        return object()


class FakeConnection:
    def __init__(self, one_results=(), all_results=(), fail_audit=False):
        self.cursor_instance = FakeCursor(
            one_results,
            all_results,
            fail_audit,
        )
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


class AuditLoggingTests(unittest.TestCase):
    user = {
        "id": 42,
        "name": "Test User",
        "email": "user@example.test",
        "role": "patient",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(
            main.get_current_user
        )
        self.previous_optional_override = main.app.dependency_overrides.get(
            main.get_optional_current_user
        )
        main.app.dependency_overrides.pop(main.get_current_user, None)
        main.app.dependency_overrides.pop(
            main.get_optional_current_user,
            None,
        )

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = (
                self.previous_override
            )
        if self.previous_optional_override is None:
            main.app.dependency_overrides.pop(
                main.get_optional_current_user,
                None,
            )
        else:
            main.app.dependency_overrides[main.get_optional_current_user] = (
                self.previous_optional_override
            )

    def authenticate_as(self, role="patient"):
        current_user = {**self.user, "role": role}
        main.app.dependency_overrides[main.get_current_user] = (
            lambda: current_user
        )

    def test_registration_audit_is_committed_with_new_user(self):
        connection = FakeConnection(
            one_results=[None, (55, 0)],
        )

        with (
            patch.object(
                main.password_hash,
                "hash",
                return_value="not-stored-in-audit",
            ),
            patch.object(main, "get_db_connection", return_value=connection),
        ):
            response = TestClient(main.app).post(
                "/auth/register",
                json={
                    "name": "New User",
                    "email": "new@example.com",
                    "password": "do-not-log-this",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user"]["role"], "patient")
        audit_query, audit_parameters = connection.cursor_instance.executions[-1]
        self.assertIn("INSERT INTO audit_events", audit_query)
        self.assertEqual(
            audit_parameters,
            (55, "user_registered", "user", 55, "{}"),
        )
        self.assertNotIn("do-not-log-this", str(audit_parameters))
        self.assertEqual(connection.commits, 1)

    def test_failed_login_is_audited_without_credentials(self):
        connection = FakeConnection(one_results=[None])

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).post(
                "/auth/login",
                json={
                    "email": "private@example.com",
                    "password": "secret-password",
                },
            )

        self.assertEqual(response.status_code, 401)
        audit_query, audit_parameters = connection.cursor_instance.executions[-1]
        self.assertIn("INSERT INTO audit_events", audit_query)
        self.assertEqual(
            audit_parameters[:4],
            (None, "login_failed", None, None),
        )
        self.assertEqual(
            json.loads(audit_parameters[4]),
            {"reason": "invalid_credentials"},
        )
        self.assertNotIn("private@example.com", str(audit_parameters))
        self.assertNotIn("secret-password", str(audit_parameters))
        self.assertEqual(connection.commits, 1)

    def test_successful_login_records_authenticated_actor(self):
        connection = FakeConnection(
            one_results=[
                (42, "Test User", "user@example.test", "stored-hash", "patient", True, 0),
            ],
        )

        with (
            patch.object(main.password_hash, "verify", return_value=True),
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main, "create_token", return_value="token"),
        ):
            response = TestClient(main.app).post(
                "/auth/login",
                json={
                    "email": "user@example.com",
                    "password": "secret-password",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["access_token"], "token")
        self.assertEqual(
            connection.cursor_instance.executions[-1][1],
            (42, "login_succeeded", "user", 42, "{}"),
        )
        self.assertEqual(connection.commits, 1)

    def test_incorrect_password_records_target_without_recording_password(self):
        connection = FakeConnection(
            one_results=[
                (42, "Test User", "user@example.com", "stored-hash", "patient", True, 0),
            ],
        )

        with (
            patch.object(main.password_hash, "verify", return_value=False),
            patch.object(main, "get_db_connection", return_value=connection),
        ):
            response = TestClient(main.app).post(
                "/auth/login",
                json={
                    "email": "user@example.com",
                    "password": "wrong-secret",
                },
            )

        self.assertEqual(response.status_code, 401)
        audit_parameters = connection.cursor_instance.executions[-1][1]
        self.assertEqual(
            audit_parameters[:4],
            (None, "login_failed", "user", 42),
        )
        self.assertNotIn("wrong-secret", str(audit_parameters))
        self.assertNotIn("user@example.com", str(audit_parameters))
        self.assertEqual(connection.commits, 1)

    def test_inactive_account_login_is_audited_and_stays_forbidden(self):
        connection = FakeConnection(
            one_results=[
                (42, "Test User", "user@example.com", "stored-hash", "patient", False, 0),
            ],
        )

        with (
            patch.object(main.password_hash, "verify", return_value=True),
            patch.object(main, "get_db_connection", return_value=connection),
        ):
            response = TestClient(main.app).post(
                "/auth/login",
                json={
                    "email": "user@example.com",
                    "password": "correct-password",
                },
            )

        self.assertEqual(response.status_code, 403)
        self.assertEqual(
            json.loads(connection.cursor_instance.executions[-1][1][4]),
            {"reason": "inactive_account"},
        )
        self.assertEqual(connection.commits, 1)

    def test_failed_login_audit_error_rolls_back_without_exposing_credentials(self):
        connection = FakeConnection(one_results=[None], fail_audit=True)

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).post(
                "/auth/login",
                json={
                    "email": "private@example.com",
                    "password": "secret-password",
                },
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Login failed")
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertNotIn("secret-password", response.text)

    def test_profile_update_rolls_back_if_audit_insert_fails(self):
        self.authenticate_as()
        connection = FakeConnection(
            one_results=[(42, "Updated Name", "user@example.test", "patient")],
            fail_audit=True,
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).patch(
                "/auth/me",
                json={"name": "Updated Name"},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)

    def test_password_change_audit_failure_rolls_back_password_update(self):
        self.authenticate_as()
        connection = FakeConnection(
            one_results=[("stored-hash",), (1,)],
            fail_audit=True,
        )

        with (
            patch.object(main.password_hash, "verify", return_value=True),
            patch.object(main.password_hash, "hash", return_value="new-hash"),
            patch.object(main, "get_db_connection", return_value=connection),
        ):
            response = TestClient(main.app).post(
                "/auth/change-password",
                json={
                    "current_password": "current-secret",
                    "new_password": "new-secret-password",
                },
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertNotIn("new-hash", response.text)

    def test_admin_role_change_and_audit_share_transaction(self):
        self.authenticate_as("admin")
        connection = FakeConnection(one_results=[("patient",)])

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).patch(
                "/admin/users/99/role",
                json={"role": "clinician"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "updated", "role": "clinician"})
        self.assertTrue(
            any(
                "INSERT INTO admin_audit_log" in query
                for query, _ in connection.cursor_instance.executions
            )
        )
        self.assertEqual(
            connection.cursor_instance.executions[-1][1],
            (
                42,
                "role_changed",
                "user",
                99,
                json.dumps({"old_value": "patient", "new_value": "clinician"}),
            ),
        )
        self.assertEqual(connection.commits, 1)

    def test_role_change_rolls_back_when_unified_audit_insert_fails(self):
        self.authenticate_as("admin")
        connection = FakeConnection(
            one_results=[("patient",)],
            fail_audit=True,
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).patch(
                "/admin/users/99/role",
                json={"role": "clinician"},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)

    def test_account_status_change_is_audited_atomically(self):
        self.authenticate_as("admin")
        connection = FakeConnection(one_results=[("patient", True)])

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).patch(
                "/admin/users/99/status",
                json={"is_active": False},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            connection.cursor_instance.executions[-1][1],
            (
                42,
                "account_status_changed",
                "user",
                99,
                json.dumps({"old_value": "true", "new_value": "false"}),
            ),
        )
        self.assertEqual(connection.commits, 1)

    def test_analysis_completion_audit_omits_image_content(self):
        connection = FakeConnection(one_results=[(0,), (81,), (91,), (123,)])
        main.app.dependency_overrides[main.get_optional_current_user] = (
            lambda: self.user
        )

        with (
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main.Image, "open", return_value=FakeImage()),
            patch.object(main.ImageOps, "exif_transpose", side_effect=lambda image: image),
            patch.object(main, "image_transform", return_value=FakeTensor()),
            patch.object(
                main,
                "classify_image_relevance",
                return_value={
                    "status": "suitable",
                    "message": "Image passed the image-suitability check.",
                },
            ),
            patch.object(main, "model", FakeModel()),
            patch.object(main, "class_names", ["other", "target"]),
            patch.object(
                main.torch,
                "softmax",
                return_value=[FakeProbabilities()],
            ),
            patch.object(
                main.torch,
                "topk",
                return_value=([FakeScore(0.8), FakeScore(0.2)], [FakeScore(1), FakeScore(0)]),
            ),
            patch.object(
                main.torch,
                "argmax",
                return_value=FakePredictionIndex(),
            ),
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={
                    "file": (
                        "private-image.jpg",
                        b"private-image-bytes",
                        "image/jpeg",
                    )
                },
                data={
                    "capture_date": "2026-03-01",
                    "body_location": "Left forearm",
                    "image_source": "mobile_camera",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["validation_status"], "suitable")
        self.assertEqual(response.json()["prediction"], "target")
        self.assertEqual(response.json()["case_id"], 123)
        self.assertEqual(response.json()["image_id"], 91)
        prediction_query, prediction_parameters = (
            connection.cursor_instance.executions[2]
        )
        self.assertIn("analysis_event_id", prediction_query)
        self.assertIn("image_data", prediction_query)
        stored_image_data = prediction_parameters[-2]
        self.assertNotEqual(stored_image_data, b"private-image-bytes")
        with Image.open(BytesIO(stored_image_data)) as stored_image:
            self.assertEqual(stored_image.format, "JPEG")
            self.assertEqual(stored_image.size, (1024, 1024))
        self.assertEqual(prediction_parameters[-1], "image/jpeg")
        case_query, case_parameters = connection.cursor_instance.executions[3]
        self.assertIn("INSERT INTO case_information", case_query)
        self.assertEqual(
            case_parameters[:12],
            (
                81,
                date(2026, 3, 1),
                "Left forearm",
                "mobile_camera",
                main.MODEL_VERSION,
                "target",
                "unknown",
                "unknown",
                "unknown",
                "unknown",
                "unknown",
                "unknown",
            ),
        )
        self.assertIsInstance(case_parameters[12], str)
        self.assertEqual(case_parameters[13], "no_previous_cases")
        self.assertEqual(
            case_parameters[14],
            "validated_risk_labels_unavailable",
        )
        self.assertEqual(case_parameters[15], "not_established")
        self.assertIn(
            '"risk_assessment_status": "not_established"',
            case_parameters[16],
        )
        audit_query, audit_parameters = connection.cursor_instance.executions[-1]
        self.assertIn("INSERT INTO audit_events", audit_query)
        self.assertEqual(
            audit_parameters,
            (42, "analysis_completed", "analysis", 81, "{}"),
        )
        self.assertNotIn("private-image.jpg", str(audit_parameters))
        self.assertNotIn("private-image-bytes", str(audit_parameters))
        self.assertEqual(connection.commits, 1)

    def test_analysis_stores_exif_oriented_image_without_rotation_metadata(self):
        image_buffer = BytesIO()
        source = Image.new("RGB", (600, 900), "white")
        exif = source.getexif()
        exif[274] = 6
        source.save(image_buffer, format="JPEG", exif=exif)
        original_image_data = image_buffer.getvalue()
        connection = FakeConnection(one_results=[(0,), (81,), (91,), (123,)])
        main.app.dependency_overrides[main.get_optional_current_user] = (
            lambda: self.user
        )

        with (
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main, "image_transform", return_value=FakeTensor()),
            patch.object(
                main,
                "classify_image_relevance",
                return_value={
                    "status": "suitable",
                    "message": "Image passed the image-suitability check.",
                },
            ),
            patch.object(main, "model", FakeModel()),
            patch.object(main, "class_names", ["other", "target"]),
            patch.object(
                main.torch,
                "softmax",
                return_value=[FakeProbabilities()],
            ),
            patch.object(
                main.torch,
                "topk",
                return_value=([FakeScore(0.8), FakeScore(0.2)], [FakeScore(1), FakeScore(0)]),
            ),
            patch.object(
                main.torch,
                "argmax",
                return_value=FakePredictionIndex(),
            ),
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={
                    "file": (
                        "oriented.jpg",
                        original_image_data,
                        "image/jpeg",
                    )
                },
                data={"body_location": "Left arm"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        stored_image_data = connection.cursor_instance.executions[2][1][-2]
        self.assertNotEqual(stored_image_data, original_image_data)
        with Image.open(BytesIO(stored_image_data)) as stored_image:
            self.assertEqual(stored_image.size, (900, 600))
            self.assertEqual(stored_image.getexif().get(274, 1), 1)
        self.assertEqual(connection.commits, 1)

    def test_analysis_audit_failure_rolls_back_analysis_records(self):
        connection = FakeConnection(
            one_results=[(0,), (81,), (91,), (123,)],
            fail_audit=True,
        )
        main.app.dependency_overrides[main.get_optional_current_user] = (
            lambda: self.user
        )

        with (
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main.Image, "open", return_value=FakeImage()),
            patch.object(main.ImageOps, "exif_transpose", side_effect=lambda image: image),
            patch.object(main, "image_transform", return_value=FakeTensor()),
            patch.object(
                main,
                "classify_image_relevance",
                return_value={
                    "status": "suitable",
                    "message": "Image passed the image-suitability check.",
                },
            ),
            patch.object(main, "model", FakeModel()),
            patch.object(main, "class_names", ["other", "target"]),
            patch.object(
                main.torch,
                "softmax",
                return_value=[FakeProbabilities()],
            ),
            patch.object(
                main.torch,
                "topk",
                return_value=([FakeScore(0.8), FakeScore(0.2)], [FakeScore(1), FakeScore(0)]),
            ),
            patch.object(
                main.torch,
                "argmax",
                return_value=FakePredictionIndex(),
            ),
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={
                    "file": (
                        "private-image.jpg",
                        b"private-image-bytes",
                        "image/jpeg",
                    )
                },
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertNotIn("private-image-bytes", response.text)

    def test_non_admin_cannot_read_unified_audit_feed(self):
        self.authenticate_as("patient")

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized audit read reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/admin/activity")

        self.assertEqual(response.status_code, 403)
        get_connection.assert_not_called()

    def test_admin_reads_actor_target_and_timestamp_from_unified_feed(self):
        self.authenticate_as("admin")
        occurred_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
        connection = FakeConnection(
            all_results=[
                [
                    (
                        "profile_updated",
                        42,
                        "user",
                        42,
                        {},
                        occurred_at,
                    )
                ]
            ],
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/admin/activity")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            (25,),
        )
        event = response.json()["events"][0]
        self.assertEqual(event["event_type"], "profile_updated")
        self.assertEqual(event["actor_user_id"], 42)
        self.assertEqual(event["target_type"], "user")
        self.assertEqual(event["target_id"], 42)
        self.assertEqual(event["created_at"], occurred_at.isoformat())

    def test_clinician_access_is_logged_and_unauthorized_access_is_not(self):
        self.authenticate_as("patient")
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized clinician read reached database"),
        ) as get_connection:
            denied = TestClient(main.app).get("/clinician/activity")
        self.assertEqual(denied.status_code, 403)
        get_connection.assert_not_called()

        self.authenticate_as("clinician")
        occurred = datetime(2026, 1, 2, tzinfo=timezone.utc)
        connection = FakeConnection(
            all_results=[[(77, "Patient Name", occurred)]],
        )
        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/clinician/activity")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["events"]), 1)
        audit_parameters = connection.cursor_instance.executions[-1][1]
        self.assertEqual(
            audit_parameters[:4],
            (42, "clinician_activity_viewed", "patient_collection", None),
        )
        self.assertEqual(connection.commits, 1)


if __name__ == "__main__":
    unittest.main()
