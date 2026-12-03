"""
DermAI Hardened Model Provisioning Utility
==========================================
Provisions production (best_model.pth) and optional rollback (resnet18_weighted.pth)
checkpoints from authenticated private artifact stores. Enforces HTTPS,
authentication, timeouts, bounded file size, streaming SHA-256 verification
before activation, atomic replacement, and complete temporary-file cleanup.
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
        CANONICAL_ROLLBACK_VERSION,
        compute_sha256,
        validate_deployment_preflight,
    )
except ImportError as err:
    sys.stderr.write(f"[MODEL_PROVISION] Fatal import error: {err}\n")
    sys.exit(1)

MODEL_DIR = BASE_DIR / "models"
_DEFAULT_MODEL_PATH = MODEL_DIR / "best_model.pth"
MODEL_PATH = _DEFAULT_MODEL_PATH

_DEFAULT_ROLLBACK_MODEL_PATH = MODEL_DIR / "resnet18_weighted.pth"
ROLLBACK_MODEL_PATH = _DEFAULT_ROLLBACK_MODEL_PATH

EXPECTED_SHA256 = "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"
EXACT_EXPECTED_BYTES = 44796235

ROLLBACK_EXPECTED_SHA256 = "f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d"
ROLLBACK_EXACT_EXPECTED_BYTES = 44797131

MIN_ALLOWED_BYTES = 40 * 1024 * 1024   # 40 MB
MAX_ALLOWED_BYTES = 55 * 1024 * 1024   # 55 MB
CHUNK_SIZE = 64 * 1024                 # 64 KB read buffer
SOCKET_TIMEOUT = 30.0                  # 30 seconds timeout


def _resolve_target_path(configured_path: Path, default_path: Path, filename: str) -> Path:
    """Resolve target checkpoint path while honoring test monkeypatches on MODEL_DIR or explicit path."""
    if configured_path != default_path:
        return configured_path
    return MODEL_DIR / filename


def _safe_host_label(parsed_url: urllib.parse.ParseResult) -> str:
    """Return hostname/port without query strings, tokens, or embedded userinfo credentials."""
    host_part = parsed_url.netloc.split("@")[-1] if parsed_url.netloc else ""
    return host_part or (parsed_url.hostname or "unknown-host")


def _cleanup_temp_file(temp_file: Path | None) -> None:
    """Safely unlink any temporary provisioning artifact on failure."""
    if temp_file is not None:
        try:
            temp_file.unlink(missing_ok=True)
        except OSError:
            pass


def _restore_previous_checkpoint(target_path: Path, backup_file: Path | None) -> bool:
    """
    Restore a preserved previous checkpoint or remove an unverified newly activated artifact.
    Returns True if restoration/cleanup succeeded, or False if backup restoration failed.
    """
    if backup_file is not None:
        if not backup_file.is_file():
            return False
        try:
            backup_file.replace(target_path)
            return True
        except OSError:
            # Remove the unverified target so it cannot be mistaken for the previous checkpoint
            _cleanup_temp_file(target_path)
            try:
                backup_file.replace(target_path)
                return True
            except OSError:
                return False

    _cleanup_temp_file(target_path)
    return not target_path.exists()


def _origin_identity(parsed_url: urllib.parse.ParseResult) -> tuple[str, str, int]:
    """Return normalized (scheme, hostname, port) tuple for redirect origin comparison."""
    scheme = (parsed_url.scheme or "").lower()
    host = (parsed_url.hostname or "").lower()
    port = parsed_url.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


class _SafeHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS-only redirects and strip Authorization headers on cross-host hops."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed_orig = urllib.parse.urlparse(req.full_url)
        parsed_new = urllib.parse.urlparse(newurl)

        if parsed_new.scheme.lower() != "https":
            raise urllib.error.HTTPError(
                _safe_host_label(parsed_orig),
                code,
                f"Redirect blocked: insecure target protocol '{parsed_new.scheme or 'unknown'}' (HTTPS required).",
                headers,
                fp,
            )

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None

        if _origin_identity(parsed_orig) != _origin_identity(parsed_new):
            new_req.headers = {
                k: v for k, v in new_req.headers.items() if k.lower() != "authorization"
            }
            new_req.unredirected_hdrs = {
                k: v for k, v in new_req.unredirected_hdrs.items() if k.lower() != "authorization"
            }

        return new_req

    def http_error_302(self, req, fp, code, msg, headers):
        target_loc = headers.get("location") or headers.get("uri")
        if target_loc:
            resolved_loc = urllib.parse.urljoin(req.full_url, target_loc.strip())
            parsed_loc = urllib.parse.urlparse(resolved_loc)
            if parsed_loc.scheme.lower() != "https":
                parsed_orig = urllib.parse.urlparse(req.full_url)
                raise urllib.error.HTTPError(
                    _safe_host_label(parsed_orig),
                    code,
                    f"Redirect blocked: insecure target protocol '{parsed_loc.scheme or 'unknown'}' (HTTPS required).",
                    headers,
                    fp,
                )
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _build_https_opener() -> urllib.request.OpenerDirector:
    """Build a dedicated urllib opener enforcing HTTPS-only redirects without token leakage."""
    return urllib.request.build_opener(_SafeHTTPSRedirectHandler())


def _provision_checkpoint(
    *,
    role_label: str,
    model_version: str,
    target_path: Path,
    expected_sha256: str,
    exact_expected_bytes: int,
    url_env_var: str,
    token_env_var: str,
    temp_prefix: str,
    required_in_production: bool,
) -> int:
    """Provision and verify a single model checkpoint without altering unrelated artifacts."""
    dest_dir = target_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preserve valid existing checkpoint without unnecessary network download
    if target_path.is_file():
        actual_hash = compute_sha256(target_path)
        actual_size = target_path.stat().st_size
        if actual_hash == expected_sha256 and actual_size == exact_expected_bytes:
            preflight = validate_deployment_preflight(model_version)
            if preflight.get("preflight_passed"):
                print(f"[MODEL_PROVISION] {role_label} model verified and ready: {target_path.name}")
                return 0
            sys.stderr.write(
                f"[MODEL_PROVISION] Preflight failed for existing {role_label.lower()} checkpoint: "
                f"{preflight.get('error')}\n"
            )
        else:
            sys.stderr.write(
                f"[MODEL_PROVISION] Warning: Existing {role_label.lower()} checkpoint invalid or mismatched. "
                "Re-provisioning...\n"
            )

    # 2. Check for download URL
    raw_url = os.environ.get(url_env_var, "").strip()
    if not raw_url:
        is_prod = os.environ.get("ENVIRONMENT", "").strip().lower() == "production"
        if required_in_production and is_prod:
            sys.stderr.write(
                f"[FATAL] Production model checkpoint missing and {url_env_var} not set in production.\n"
                "[FATAL] Deployment cannot start without verified production model weights.\n"
            )
            return 1
        print(
            f"[MODEL_PROVISION] Notice: {url_env_var} not configured. "
            f"Skipping {role_label.lower()} checkpoint download."
        )
        return 0

    # 3. Protocol enforcement: HTTPS strictly required
    parsed_url = urllib.parse.urlparse(raw_url)
    if parsed_url.scheme.lower() != "https":
        sys.stderr.write(f"[FATAL] Insecure protocol '{parsed_url.scheme}'. {url_env_var} must use HTTPS.\n")
        return 1

    # 4. Prepare request with optional bearer token authentication (never logged)
    headers = {"User-Agent": "DermAI-Model-Provisioner/2.0"}
    auth_token = os.environ.get(token_env_var, "").strip()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    req = urllib.request.Request(raw_url, headers=headers)
    print(f"[MODEL_PROVISION] Initiating secure HTTPS download for {role_label.lower()} from {_safe_host_label(parsed_url)}...")

    # 5. Stream download to temporary file in destination directory with size bounding
    temp_file = None
    backup_file: Path | None = None
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False, prefix=temp_prefix, suffix=".tmp") as tmp:
            temp_file = Path(tmp.name)
            temp_file.chmod(0o640)

            opener = _build_https_opener()
            with opener.open(req, timeout=SOCKET_TIMEOUT) as response:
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
        if total_bytes != exact_expected_bytes:
            sys.stderr.write(
                f"[FATAL] Downloaded {role_label.lower()} payload size ({total_bytes} bytes) does not match "
                f"expected size ({exact_expected_bytes} bytes)\n"
            )
            return 1

        # 7. Pre-activation SHA-256 verification
        computed_hash = hasher.hexdigest().lower()
        if computed_hash != expected_sha256:
            sys.stderr.write(
                f"[FATAL] Pre-activation {role_label.lower()} SHA-256 checksum mismatch!\n"
                f"  Expected: {expected_sha256}\n"
                f"  Computed: {computed_hash}\n"
            )
            return 1

        # 8. Preserve any existing checkpoint before atomic replacement
        if target_path.is_file():
            with tempfile.NamedTemporaryFile(
                dir=dest_dir, delete=False, prefix=f"{temp_prefix}bak_", suffix=".tmp"
            ) as bak:
                candidate_backup = Path(bak.name)
            try:
                candidate_backup.chmod(0o640)
                target_path.replace(candidate_backup)
                backup_file = candidate_backup
            except Exception:
                _cleanup_temp_file(candidate_backup)
                raise

        temp_file.replace(target_path)
        temp_file = None
        target_path.chmod(0o640)

        # 9. Verify deployment preflight; restore previous checkpoint if verification fails
        try:
            preflight = validate_deployment_preflight(model_version)
        except Exception as exc:
            sys.stderr.write(
                f"[FATAL] Post-download preflight verification error: {type(exc).__name__}: {exc}\n"
            )
            if _restore_previous_checkpoint(target_path, backup_file):
                backup_file = None
            return 1

        if not preflight.get("preflight_passed"):
            sys.stderr.write(f"[FATAL] Post-download preflight verification failed: {preflight.get('error')}\n")
            if _restore_previous_checkpoint(target_path, backup_file):
                backup_file = None
            return 1

        _cleanup_temp_file(backup_file)
        backup_file = None
        print(f"[MODEL_PROVISION] {role_label} model provisioned and verified successfully ({total_bytes:,} bytes).")
        return 0

    except urllib.error.HTTPError as he:
        sys.stderr.write(f"[FATAL] HTTP Error {he.code} {he.reason} downloading {role_label.lower()} artifact.\n")
        return 1
    except urllib.error.URLError as ue:
        sys.stderr.write(f"[FATAL] Network error connecting to artifact store for {role_label.lower()}: {ue.reason}\n")
        return 1
    except Exception as exc:
        sys.stderr.write(f"[FATAL] {role_label} model provisioning error: {type(exc).__name__}: {exc}\n")
        return 1
    finally:
        # Runs after NamedTemporaryFile is closed so Windows/POSIX unlinking succeeds on every failure path
        _cleanup_temp_file(temp_file)
        if backup_file is not None:
            if not _restore_previous_checkpoint(target_path, backup_file):
                sys.stderr.write(
                    f"[FATAL] Failed to restore previous {role_label.lower()} checkpoint; "
                    f"backup preserved at: {backup_file}\n"
                )


def provision_production_model() -> int:
    """Provision and verify the canonical production model checkpoint."""
    target = _resolve_target_path(MODEL_PATH, _DEFAULT_MODEL_PATH, "best_model.pth")
    return _provision_checkpoint(
        role_label="Production",
        model_version=CANONICAL_PRODUCTION_VERSION,
        target_path=target,
        expected_sha256=EXPECTED_SHA256,
        exact_expected_bytes=EXACT_EXPECTED_BYTES,
        url_env_var="MODEL_DOWNLOAD_URL",
        token_env_var="MODEL_STORAGE_TOKEN",
        temp_prefix=".best_model_",
        required_in_production=True,
    )


def provision_rollback_model() -> int:
    """Provision and verify the optional designated rollback model checkpoint."""
    target = _resolve_target_path(ROLLBACK_MODEL_PATH, _DEFAULT_ROLLBACK_MODEL_PATH, "resnet18_weighted.pth")
    return _provision_checkpoint(
        role_label="Rollback",
        model_version=CANONICAL_ROLLBACK_VERSION,
        target_path=target,
        expected_sha256=ROLLBACK_EXPECTED_SHA256,
        exact_expected_bytes=ROLLBACK_EXACT_EXPECTED_BYTES,
        url_env_var="ROLLBACK_MODEL_DOWNLOAD_URL",
        token_env_var="ROLLBACK_MODEL_STORAGE_TOKEN",
        temp_prefix=".resnet18_weighted_",
        required_in_production=False,
    )


def provision_all_models() -> int:
    """
    Provision the required production checkpoint and optionally the designated rollback checkpoint.
    Production provisioning failure halts startup; optional rollback failure logs a warning only.
    """
    prod_code = provision_production_model()
    if prod_code != 0:
        return prod_code

    try:
        rb_code = provision_rollback_model()
        if rb_code != 0:
            sys.stderr.write(
                "[MODEL_PROVISION] Warning: Optional rollback checkpoint provisioning failed. "
                "Production startup will continue unaffected.\n"
            )
    except Exception as exc:
        sys.stderr.write(
            f"[MODEL_PROVISION] Warning: Optional rollback checkpoint provisioning raised "
            f"{type(exc).__name__}: {exc}. Production startup will continue unaffected.\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(provision_all_models())
