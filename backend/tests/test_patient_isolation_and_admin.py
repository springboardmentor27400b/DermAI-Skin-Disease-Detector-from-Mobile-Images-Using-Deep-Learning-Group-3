"""
DermAI - Patient Data Isolation & Administrator Governance Test Suite
Validates:
1. Strict patient isolation (User B cannot see or access User A's case records).
2. Role-based access control (Patients receive 403 Forbidden on admin routes).
3. Administrator dashboard telemetry from real PostgreSQL.
4. Active user tracking and login count tracking.
5. Structured recommendation generation and persistence.
"""

import io
import unittest
import uuid
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


class TestPatientIsolationAndAdmin(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _create_patient(self, prefix="patient"):
        uid = uuid.uuid4().hex[:8]
        email = f"{prefix}_{uid}@health.test"
        pwd = "TestPassword123!"
        reg_res = self.client.post("/api/auth/register", json={
            "email": email,
            "password": pwd,
            "full_name": f"Test Patient {uid}",
        })
        self.assertEqual(reg_res.status_code, 201)
        data = reg_res.json()
        token = data["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        return data["user"], headers

    def test_patient_data_isolation(self):
        """
        Verifies that Patient B cannot view Patient A's cases via list or direct ID access.
        """
        # 1. Create Patient A and Patient B
        user_a, headers_a = self._create_patient("user_a")
        user_b, headers_b = self._create_patient("user_b")

        # 2. Patient A uploads a skin image
        img = Image.new("RGB", (120, 120), color=(180, 100, 90))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        files = {"file": ("mole_a.jpg", buf.getvalue(), "image/jpeg")}
        data = {"anatomical_site": "back", "clinical_notes": "Patient A private lesion"}
        
        up_res = self.client.post("/api/cases/upload", files=files, data=data, headers=headers_a)
        self.assertEqual(up_res.status_code, 201)
        case_a_id = up_res.json()["case_id"]

        # 3. Patient A lists cases -> sees 1 case
        cases_a_res = self.client.get("/api/cases", headers=headers_a)
        self.assertEqual(cases_a_res.status_code, 200)
        cases_a = cases_a_res.json()
        self.assertTrue(any(c.get("case_id") == case_a_id or c.get("id") == case_a_id for c in cases_a))

        # 4. Patient B lists cases -> must NOT see Patient A's case
        cases_b_res = self.client.get("/api/cases", headers=headers_b)
        self.assertEqual(cases_b_res.status_code, 200)
        cases_b = cases_b_res.json()
        self.assertFalse(any(c.get("case_id") == case_a_id or c.get("id") == case_a_id for c in cases_b))

        # 5. Patient B attempts direct access to Patient A's case -> 403 Forbidden
        direct_res = self.client.get(f"/api/cases/{case_a_id}", headers=headers_b)
        self.assertEqual(direct_res.status_code, 403)
        self.assertIn("Access denied", direct_res.json()["detail"])

        # 6. Patient B attempts to trigger analyze on Patient A's case -> 403 Forbidden
        an_res = self.client.post(f"/api/cases/{case_a_id}/analyze", headers=headers_b)
        self.assertEqual(an_res.status_code, 403)

    def test_admin_access_control(self):
        """
        Verifies that non-admin patients receive 403 on admin endpoints,
        while authorized administrator can access telemetry and case oversight.
        """
        # 1. Standard patient attempts admin access -> 403
        _, patient_headers = self._create_patient("unauthorized_patient")
        res_stats = self.client.get("/api/admin/stats", headers=patient_headers)
        self.assertEqual(res_stats.status_code, 403)

        res_users = self.client.get("/api/admin/users", headers=patient_headers)
        self.assertEqual(res_users.status_code, 403)

        res_logs = self.client.get("/api/admin/audit-logs", headers=patient_headers)
        self.assertEqual(res_logs.status_code, 403)

        # 2. Administrator login via /api/auth/admin-login
        admin_login_res = self.client.post("/api/auth/admin-login", json={
            "email": "admin@dermai.health",
            "password": "Admin@DermAI2026!",
        })
        self.assertEqual(admin_login_res.status_code, 200)
        admin_data = admin_login_res.json()
        admin_token = admin_data["access_token"]
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        self.assertEqual(admin_data["user"]["role"], "admin")

        # 3. Administrator fetches system telemetry
        stats_res = self.client.get("/api/admin/stats", headers=admin_headers)
        self.assertEqual(stats_res.status_code, 200)
        stats = stats_res.json()
        self.assertGreater(stats["total_registered_users"], 0)
        self.assertGreaterEqual(stats["currently_active_users"], 1)
        self.assertGreater(stats["total_login_events"], 0)
        self.assertIn("completed_analyses", stats)
        self.assertIn("pending_analyses", stats)

        # 4. Administrator lists registered users
        users_res = self.client.get("/api/admin/users", headers=admin_headers)
        self.assertEqual(users_res.status_code, 200)
        users = users_res.json()
        self.assertGreater(len(users), 0)
        admin_entry = next((u for u in users if u["email"] == "admin@dermai.health"), None)
        self.assertIsNotNone(admin_entry)
        self.assertTrue(admin_entry["is_online"])

        # 5. Administrator lists all cases across patients
        all_cases_res = self.client.get("/api/admin/cases", headers=admin_headers)
        self.assertEqual(all_cases_res.status_code, 200)
        all_cases = all_cases_res.json()
        self.assertIsInstance(all_cases, list)

    def test_structured_recommendations_and_image_endpoint(self):
        """
        Verifies that uploaded cases generate structured clinical recommendations
        and that uploaded images are servable via /api/cases/image/{filename}.
        """
        user, headers = self._create_patient("rec_patient")
        img = Image.new("RGB", (100, 100), color=(140, 120, 110))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        files = {"file": ("rec_test.jpg", buf.getvalue(), "image/jpeg")}
        
        up_res = self.client.post("/api/cases/upload", files=files, headers=headers)
        self.assertEqual(up_res.status_code, 201)
        up_data = up_res.json()
        filename = up_data["filename"]

        # Check structured recommendation in response
        inference = up_data["inference"]
        self.assertIn("structured_recommendations", inference)
        recs = inference["structured_recommendations"]
        self.assertIn("skincare_guidance", recs)
        self.assertIn("things_to_avoid", recs)
        self.assertIn("when_to_consult", recs)
        self.assertIn("medical_disclaimer", recs)

        # Check image serving endpoint (401 without auth, 200 for case owner)
        self.assertEqual(self.client.get(f"/api/cases/image/{filename}").status_code, 401)
        img_res = self.client.get(f"/api/cases/image/{filename}", headers=headers)
        self.assertEqual(img_res.status_code, 200)
        self.assertEqual(img_res.headers["content-type"], "image/jpeg")
        self.assertGreater(len(img_res.content), 0)


if __name__ == "__main__":
    unittest.main()
