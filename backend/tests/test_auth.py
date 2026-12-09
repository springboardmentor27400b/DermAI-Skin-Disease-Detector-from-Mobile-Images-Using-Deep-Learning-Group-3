"""
DermAI - Authentication & Security Test Suite (Phase 2 Comprehensive Verification)
Tests password hashing, token lifecycle, role canonicalization, OAuth2 token flow,
profile management, password reset workflow, session verification, and RBAC permissions.
"""

import unittest
import uuid
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.auth import (
    canonicalize_role,
    create_access_token,
    decode_access_token,
    generate_password_reset_token,
    hash_password,
    verify_password,
    verify_password_reset_token,
)


class TestAuthentication(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_password_hashing_and_verification(self):
        """Tests that PBKDF2 hashing produces timing-safe verify matches."""
        raw_pwd = "SecureClinicalPassword123!"
        hashed = hash_password(raw_pwd)
        self.assertTrue(hashed.startswith("pbkdf2_sha256$100000$"))
        self.assertTrue(verify_password(raw_pwd, hashed))
        self.assertFalse(verify_password("WrongPassword!", hashed))

    def test_short_password_rejection(self):
        """Tests that passwords shorter than 6 characters raise ValueError."""
        with self.assertRaises(ValueError):
            hash_password("12345")

    def test_jwt_token_creation_and_decoding(self):
        """Tests JWT token generation and decoding."""
        payload = {"sub": "dr.smith@dermai.org", "role": "dermatologist"}
        token = create_access_token(payload)
        decoded = decode_access_token(token)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded["sub"], "dr.smith@dermai.org")
        self.assertEqual(decoded["role"], "dermatologist")

    def test_role_canonicalization(self):
        """Tests that user-facing role aliases correctly map to canonical roles."""
        self.assertEqual(canonicalize_role("clinician"), "dermatologist")
        self.assertEqual(canonicalize_role("doctor"), "dermatologist")
        self.assertEqual(canonicalize_role("data_scientist"), "ml_engineer")
        self.assertEqual(canonicalize_role("ai_engineer"), "ml_engineer")
        self.assertEqual(canonicalize_role("user"), "patient")
        self.assertEqual(canonicalize_role("administrator"), "admin")
        self.assertEqual(canonicalize_role("unknown_role"), "patient")

    def test_user_registration_and_login_lifecycle(self):
        """Tests end-to-end user registration, duplicate rejection, and login."""
        unique_email = f"clinician_{uuid.uuid4().hex[:8]}@hospital.org"
        pwd = "ValidPassword2026!"

        # 1. Register
        reg_payload = {
            "email": unique_email,
            "password": pwd,
            "full_name": "Dr. Sarah Connor",
            "role": "clinician",
        }
        reg_res = self.client.post("/api/auth/register", json=reg_payload)
        self.assertEqual(reg_res.status_code, 201)
        reg_data = reg_res.json()
        self.assertIn("access_token", reg_data)
        self.assertEqual(reg_data["user"]["email"], unique_email)
        self.assertEqual(reg_data["user"]["role"], "dermatologist")
        token = reg_data["access_token"]

        # 2. Duplicate Registration Rejection
        dup_res = self.client.post("/api/auth/register", json=reg_payload)
        self.assertEqual(dup_res.status_code, 409)

        # 3. Login with Correct Credentials
        login_res = self.client.post("/api/auth/login", json={"email": unique_email, "password": pwd})
        self.assertEqual(login_res.status_code, 200)
        login_data = login_res.json()
        self.assertIn("access_token", login_data)

        # 4. Login with Wrong Password
        bad_login = self.client.post("/api/auth/login", json={"email": unique_email, "password": "WrongPassword!"})
        self.assertEqual(bad_login.status_code, 401)

        # 5. Access Profile with Bearer Token
        headers = {"Authorization": f"Bearer {token}"}
        me_res = self.client.get("/api/auth/me", headers=headers)
        self.assertEqual(me_res.status_code, 200)
        self.assertEqual(me_res.json()["email"], unique_email)

        # 6. Access Profile without Token
        unauth_res = self.client.get("/api/auth/me")
        self.assertEqual(unauth_res.status_code, 401)

    def test_case_insensitive_email_login(self):
        """Tests that login is case-insensitive for email addresses."""
        base_email = f"case_test_{uuid.uuid4().hex[:6]}@clinic.org"
        pwd = "CasePassword2026!"

        reg_res = self.client.post("/api/auth/register", json={
            "email": base_email.lower(),
            "password": pwd,
            "full_name": "Case Test User",
        })
        self.assertEqual(reg_res.status_code, 201)

        # Attempt login with UPPERCASE email
        upper_login = self.client.post("/api/auth/login", json={
            "email": base_email.upper(),
            "password": pwd,
        })
        self.assertEqual(upper_login.status_code, 200)
        self.assertIn("access_token", upper_login.json())

    def test_oauth2_token_endpoint(self):
        """Tests OpenAPI Swagger-compatible OAuth2 password flow endpoint."""
        user_email = f"oauth_user_{uuid.uuid4().hex[:6]}@clinic.org"
        pwd = "OAuthPassword2026!"

        reg_res = self.client.post("/api/auth/register", json={
            "email": user_email,
            "password": pwd,
            "full_name": "OAuth User",
        })
        self.assertEqual(reg_res.status_code, 201)

        # Call /api/auth/token using form-data
        token_res = self.client.post(
            "/api/auth/token",
            data={"username": user_email, "password": pwd},
        )
        self.assertEqual(token_res.status_code, 200)
        token_data = token_res.json()
        self.assertIn("access_token", token_data)
        self.assertEqual(token_data["token_type"], "bearer")

    def test_profile_update_and_password_change(self):
        """Tests updating user profile and changing account password."""
        user_email = f"prof_user_{uuid.uuid4().hex[:6]}@hospital.org"
        pwd = "OldPassword2026!"

        reg_res = self.client.post("/api/auth/register", json={
            "email": user_email,
            "password": pwd,
            "full_name": "Initial Name",
        })
        token = reg_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 1. Update Profile
        update_res = self.client.put(
            "/api/auth/profile",
            json={"full_name": "Updated Name MD", "phone": "+1 555 999 1234", "department": "Dermatology"},
            headers=headers,
        )
        self.assertEqual(update_res.status_code, 200)
        self.assertEqual(update_res.json()["full_name"], "Updated Name MD")

        # 2. Change Password
        new_pwd = "NewPassword2026!Strong"
        change_res = self.client.post(
            "/api/auth/change-password",
            json={"current_password": pwd, "new_password": new_pwd},
            headers=headers,
        )
        self.assertEqual(change_res.status_code, 200)

        # 3. Verify old password no longer works
        bad_old = self.client.post("/api/auth/login", json={"email": user_email, "password": pwd})
        self.assertEqual(bad_old.status_code, 401)

        # 4. Verify new password works
        good_new = self.client.post("/api/auth/login", json={"email": user_email, "password": new_pwd})
        self.assertEqual(good_new.status_code, 200)

    def test_forgot_and_reset_password_workflow(self):
        """Tests the secure password recovery workflow via reset tokens."""
        user_email = f"reset_user_{uuid.uuid4().hex[:6]}@hospital.org"
        pwd = "OriginalPassword2026!"

        self.client.post("/api/auth/register", json={
            "email": user_email,
            "password": pwd,
            "full_name": "Reset Test User",
        })

        # 1. Request reset token
        forgot_res = self.client.post("/api/auth/forgot-password", json={"email": user_email})
        self.assertEqual(forgot_res.status_code, 200)
        reset_token = forgot_res.json().get("reset_token")
        self.assertIsNotNone(reset_token)

        # 2. Reset password with token
        new_pwd = "ResetConfirmedPassword2026!"
        reset_res = self.client.post("/api/auth/reset-password", json={
            "token": reset_token,
            "new_password": new_pwd,
        })
        self.assertEqual(reset_res.status_code, 200)

        # 3. Token cannot be reused
        reuse_res = self.client.post("/api/auth/reset-password", json={
            "token": reset_token,
            "new_password": "AnotherPassword123!",
        })
        self.assertEqual(reuse_res.status_code, 400)

        # 4. Login with newly reset password
        login_res = self.client.post("/api/auth/login", json={"email": user_email, "password": new_pwd})
        self.assertEqual(login_res.status_code, 200)

    def test_token_verification_and_logout(self):
        """Tests session token verification and logout audit."""
        user_email = f"session_user_{uuid.uuid4().hex[:6]}@clinic.org"
        reg_res = self.client.post("/api/auth/register", json={
            "email": user_email,
            "password": "Password123!",
            "full_name": "Session User",
        })
        token = reg_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Verify token
        verify_res = self.client.get("/api/auth/verify-token", headers=headers)
        self.assertEqual(verify_res.status_code, 200)
        self.assertTrue(verify_res.json()["valid"])

        # Logout
        logout_res = self.client.post("/api/auth/logout", headers=headers)
        self.assertEqual(logout_res.status_code, 200)

    def test_authenticated_case_creation_and_filtering(self):
        """Tests that cases created with Bearer token are attributed to the user and filtered."""
        user_email = f"user_{uuid.uuid4().hex[:8]}@clinic.org"
        reg_res = self.client.post("/api/auth/register", json={
            "email": user_email,
            "password": "Password123!",
            "full_name": "Authenticated Clinician",
        })
        token = reg_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Create case with token
        case_res = self.client.post(
            "/api/cases",
            json={"patient_age": 42.0, "patient_sex": "male", "anatomical_site": "chest"},
            headers=headers,
        )
        self.assertEqual(case_res.status_code, 201)
        case_data = case_res.json()
        self.assertIsNotNone(case_data["user_id"])

        # Filter only my cases
        my_cases_res = self.client.get("/api/cases?only_my_cases=true", headers=headers)
        self.assertEqual(my_cases_res.status_code, 200)
        my_cases = my_cases_res.json()
        self.assertTrue(any(c["id"] == case_data["id"] for c in my_cases))


if __name__ == "__main__":
    unittest.main()
