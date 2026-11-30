"""Browser verification for the React upload workflow.

Start the backend and Vite dev server as described in README.md, then run this
file with the project's Python environment. Screenshots are written beneath
deliverables/react_upload/screenshots.
"""
from pathlib import Path
import os
import secrets
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "deliverables" / "react_upload" / "screenshots"
OUTPUT.mkdir(parents=True, exist_ok=True)
BASE = os.environ.get("BASE", "http://127.0.0.1:5173/uploader/")
ASSETS = OUTPUT.parent / "test_assets"
ASSETS.mkdir(parents=True, exist_ok=True)
VALID = ASSETS / "sample-skin-photo.png"
REPLACEMENT = ASSETS / "replacement-photo.png"
CORRUPT = ASSETS / "corrupt-image.png"
UNSUPPORTED = ASSETS / "notes.txt"
OVERSIZED = ASSETS / "oversized.jpg"

rng = np.random.default_rng(18)
Image.fromarray(rng.integers(35, 220, size=(640, 640, 3), dtype=np.uint8)).save(VALID)
Image.new("RGB", (560, 560), (146, 83, 76)).save(REPLACEMENT)
CORRUPT.write_bytes(b"this is not a decodable PNG")
UNSUPPORTED.write_text("plain text", encoding="utf-8")
OVERSIZED.write_bytes(b"x" * (5 * 1024 * 1024 + 1))

checks = []
console_errors = []
expected_api_rejections = []

def check(name, ok):
    checks.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name}")
    if not ok:
        raise AssertionError(name)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    def on_console(message):
        if message.type != "error":
            return
        if "Failed to load resource" in message.text and "422" in message.text:
            expected_api_rejections.append(message.text)
        else:
            console_errors.append(message.text)
    page.on("console", on_console)
    page.on("pageerror", lambda error: console_errors.append(str(error)))

    page.goto(BASE, wait_until="networkidle")
    page.screenshot(path=str(OUTPUT / "upload-screen.png"), full_page=True)
    check("Upload screen renders after direct navigation", page.get_by_role("heading", name="Upload an image to a case").is_visible())

    file_input = page.locator('input[type="file"]')
    file_input.set_input_files(str(VALID))
    check("Selected image preview uses the selected file", page.locator(".preview-frame img").get_attribute("alt").endswith(VALID.name))
    file_input.set_input_files(str(REPLACEMENT))
    check("Selected image can be replaced", page.locator(".preview-meta strong").inner_text() == REPLACEMENT.name)
    page.get_by_role("button", name="Remove").click()
    check("Selected image can be removed", page.locator(".preview-frame img").count() == 0)

    file_input = page.locator('input[type="file"]')
    file_input.set_input_files(str(UNSUPPORTED))
    page.get_by_role("alert").wait_for()
    check("Unsupported file type is rejected with a clear message", "Choose a JPG, JPEG, or PNG" in page.get_by_role("alert").inner_text())
    page.screenshot(path=str(OUTPUT / "unsupported-format.png"), full_page=True)

    page.locator('input[type="file"]').set_input_files(str(OVERSIZED))
    check("Oversized file is rejected with the configured limit", "larger than the 5 MB" in page.get_by_role("alert").inner_text())
    page.screenshot(path=str(OUTPUT / "oversized-file.png"), full_page=True)

    # Browser-level failure state from the real backend's decoder validation.
    page.locator('input[type="file"]').set_input_files(str(CORRUPT))
    page.get_by_role("button", name="Upload and save case").click()
    page.get_by_role("alert").wait_for()
    check("Upload without credentials returns an authentication error", "Sign in before uploading" in page.get_by_role("alert").inner_text())
    page.get_by_role("link", name="Sign in").click()
    page.get_by_role("button", name="Create an account").click()
    page.get_by_label("Name").fill("React Upload QA")
    page.get_by_label("Email").fill(f"upload-{secrets.token_hex(4)}@example.com")
    page.get_by_label("Password").fill("securetest123")
    page.get_by_role("button", name="Create account").click()
    try:
        page.get_by_role("heading", name="Upload an image to a case").wait_for(timeout=10000)
    except Exception:
        print("Registration error state:", page.get_by_role("alert").all_inner_texts())
        raise

    page.locator('input[type="file"]').set_input_files(str(CORRUPT))
    page.get_by_role("button", name="Upload and save case").click()
    page.get_by_role("alert").wait_for()
    decoder_error = page.get_by_role("alert").inner_text()
    print("Backend upload error:", decoder_error)
    check("Backend decoding errors display a controlled upload error", "could not" in decoder_error.lower() or "image" in decoder_error.lower())
    page.screenshot(path=str(OUTPUT / "upload-error.png"), full_page=True)

    page.locator('input[type="file"]').set_input_files(str(VALID))
    # Slow the real upload briefly so the loading state can be inspected.
    cdp = page.context.new_cdp_session(page)
    cdp.send("Network.enable")
    cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": 120, "downloadThroughput": 500000, "uploadThroughput": 90000, "connectionType": "cellular3g"})
    page.get_by_role("button", name="Upload and save case").click()
    page.get_by_role("button", name="Uploading…").wait_for()
    check("Loading state disables submit while the API request is pending", page.get_by_role("button", name="Uploading…").is_disabled())
    page.screenshot(path=str(OUTPUT / "upload-loading.png"), full_page=True)
    page.get_by_text("Image saved to case", exact=False).wait_for(timeout=30000)
    success = page.locator(".notice-success").inner_text()
    case_id = success.split("case #", 1)[1].split(".", 1)[0]
    check("Successful upload shows a backend case ID and no analysis claim", case_id.isdigit() and "not been run" in success.lower())
    page.screenshot(path=str(OUTPUT / "upload-success.png"), full_page=True)

    page.get_by_role("button", name="View saved case").click()
    page.get_by_role("heading", name=f"Case #{case_id}").wait_for()
    page.locator(".stored-image img").wait_for()
    check("Created case and stored image are retrievable", page.locator(".stored-image img").evaluate("image => image.complete && image.naturalWidth > 0"))
    page.screenshot(path=str(OUTPUT / "case-detail.png"), full_page=True)
    page.reload(wait_until="networkidle")
    page.get_by_role("heading", name=f"Case #{case_id}").wait_for()
    check("Refresh preserves route and authenticated case retrieval", page.locator(".stored-image img").count() == 1)

    cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": 0, "downloadThroughput": -1, "uploadThroughput": -1})
    if console_errors:
        print("Console errors:", console_errors)
    check("No browser console or page errors", not console_errors)
    browser.close()

print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} browser checks passed")
