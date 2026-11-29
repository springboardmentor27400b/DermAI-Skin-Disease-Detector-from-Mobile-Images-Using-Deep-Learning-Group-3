"""
DermAI Hardened Model Provisioning Utility
==========================================
Provisions best_model.pth from an authenticated private artifact store.
Enforces HTTPS, authentication, timeouts, bounded file size, streaming SHA-256
verification before activation, and atomic replacement.
"""

import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from model_registry import (
        CANONICAL_PRODUCTION_VERSION,
        compute_sha256,
        validate_deployment_preflight,
    )
except ImportError as err:
    sys.stderr.write(f"[MODEL_PROVISION] Fatal import error: {err}\n")
    sys.exit(1)

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pth"

EXPECTED_SHA256 = "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"
EXACT_EXPECTED_BYTES = 44796235
MIN_ALLOWED_BYTES = 40 * 1024 * 1024   # 40 MB
MAX_ALLOWED_BYTES = 55 * 1024 * 1024   # 55 MB
CHUNK_SIZE = 64 * 1024                 # 64 KB read buffer
SOCKET_TIMEOUT = 30.0                  # 30 seconds timeout


def provision_production_model() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Check if model already exists and is valid
    if MODEL_PATH.is_file():
        actual_hash = compute_sha256(MODEL_PATH)
        actual_size = MODEL_PATH.stat().st_size
        if actual_hash == EXPECTED_SHA256 and actual_size == EXACT_EXPECTED_BYTES:
            preflight = validate_deployment_preflight(CANONICAL_PRODUCTION_VERSION)
            if preflight.get("preflight_passed"):
                print(f"[MODEL_PROVISION] Production model verified and ready: {MODEL_PATH.name}")
                return 0
            else:
                sys.stderr.write(f"[MODEL_PROVISION] Preflight failed for existing checkpoint: {preflight.get('error')}\n")
        else:
            sys.stderr.write("[MODEL_PROVISION] Warning: Existing checkpoint invalid or mismatched. Re-provisioning...\n")

    # 2. Check for download URL
    raw_url = os.environ.get("MODEL_DOWNLOAD_URL", "").strip()
    if not raw_url:
        is_prod = os.environ.get("ENVIRONMENT", "").strip().lower() == "production"
        if is_prod:
            sys.stderr.write(
                "[FATAL] Production model checkpoint missing and MODEL_DOWNLOAD_URL not set in production.\n"
                "[FATAL] Deployment cannot start without verified production model weights.\n"
            )
            return 1
        print("[MODEL_PROVISION] Notice: MODEL_DOWNLOAD_URL not configured. Development mode running without weights.")
        return 0

    # 3. Protocol enforcement: HTTPS strictly required
    parsed_url = urllib.parse.urlparse(raw_url)
    if parsed_url.scheme.lower() != "https":
        sys.stderr.write(f"[FATAL] Insecure protocol '{parsed_url.scheme}'. MODEL_DOWNLOAD_URL must use HTTPS.\n")
        return 1

    # 4. Prepare request with private bearer token authentication
    headers = {"User-Agent": "DermAI-Model-Provisioner/2.0"}
    auth_token = os.environ.get("MODEL_STORAGE_TOKEN", "").strip()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    req = urllib.request.Request(raw_url, headers=headers)
    print(f"[MODEL_PROVISION] Initiating secure HTTPS download from {parsed_url.netloc}...")

    # 5. Stream download to temporary file in same directory with size bounding
    temp_file = None
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False, prefix=".best_model_", suffix=".tmp") as tmp:
            temp_file = Path(tmp.name)
            temp_file.chmod(0o640)

            with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as response:
                content_len = response.headers.get("Content-Length")
                if content_len:
                    try:
                        content_len_int = int(content_len)
                        if content_len_int > MAX_ALLOWED_BYTES or content_len_int < MIN_ALLOWED_BYTES:
                            raise ValueError(
                                f"Remote Content-Length ({content_len_int} bytes) outside bounds "
                                f"({MIN_ALLOWED_BYTES} to {MAX_ALLOWED_BYTES} bytes)"
                            )
                    except ValueError as ve:
                        sys.stderr.write(f"[MODEL_PROVISION] Invalid content length header: {ve}\n")
                        return 1

                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_ALLOWED_BYTES:
                        raise ValueError(f"Payload exceeded maximum allowed size of {MAX_ALLOWED_BYTES} bytes")
                    tmp.write(chunk)
                    hasher.update(chunk)

        # 6. Verify exact payload size
        if total_bytes != EXACT_EXPECTED_BYTES:
            sys.stderr.write(
                f"[FATAL] Downloaded payload size ({total_bytes} bytes) does not match expected size ({EXACT_EXPECTED_BYTES} bytes)\n"
            )
            if temp_file and temp_file.is_file():
                temp_file.unlink()
            return 1

        # 7. Pre-activation SHA-256 verification
        computed_hash = hasher.hexdigest().lower()
        if computed_hash != EXPECTED_SHA256:
            sys.stderr.write(
                f"[FATAL] Pre-activation SHA-256 checksum mismatch!\n"
                f"  Expected: {EXPECTED_SHA256}\n"
                f"  Computed: {computed_hash}\n"
            )
            if temp_file and temp_file.is_file():
                temp_file.unlink()
            return 1

        # 8. Atomic replacement and permissions
        temp_file.replace(MODEL_PATH)
        MODEL_PATH.chmod(0o640)

        # 9. Verify deployment preflight
        preflight = validate_deployment_preflight(CANONICAL_PRODUCTION_VERSION)
        if not preflight.get("preflight_passed"):
            sys.stderr.write(f"[FATAL] Post-download preflight verification failed: {preflight.get('error')}\n")
            MODEL_PATH.unlink(missing_ok=True)
            return 1

        print(f"[MODEL_PROVISION] Model provisioned and verified successfully ({total_bytes:,} bytes).")
        return 0

    except urllib.error.HTTPError as he:
        sys.stderr.write(f"[FATAL] HTTP Error {he.code} {he.reason} downloading model artifact.\n")
        if temp_file and temp_file.is_file():
            temp_file.unlink()
        return 1
    except urllib.error.URLError as ue:
        sys.stderr.write(f"[FATAL] Network error connecting to artifact store: {ue.reason}\n")
        if temp_file and temp_file.is_file():
            temp_file.unlink()
        return 1
    except Exception as exc:
        sys.stderr.write(f"[FATAL] Model provisioning error: {type(exc).__name__}: {exc}\n")
        if temp_file and temp_file.is_file():
            temp_file.unlink()
        return 1


if __name__ == "__main__":
    sys.exit(provision_production_model())
