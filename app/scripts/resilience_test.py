"""Browser test of API failure and restart behaviour. It starts and kills its own API process.

Run with the frontend already serving on --base (its /api proxy must point at --api-port):
    python app/scripts/resilience_test.py --base http://127.0.0.1:3001
Scenarios: normal run, API killed (SIGKILL) mid-session, API restarted, page reload with the API
down, saved-run restore after restart, tampered run record, degraded API (unwritable runs folder).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
failures: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail and not ok else ''}", flush=True)
    if not ok:
        failures.append(name)


class Api:
    def __init__(self, port: int, runs: Path):
        self.port, self.runs, self.proc = port, runs, None

    def start(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PHYSCOPE_RUNS_DIR": str(self.runs), "PYTHONDONTWRITEBYTECODE": "1"}
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.backend.main:app", "--host", "127.0.0.1", "--port", str(self.port)],
                                     cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=1).read()
                return
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("API did not start")

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()

    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)


def state(page) -> str:
    return page.get_by_test_id("api-status").get_attribute("data-api-state")


def wait_state(page, want: str, seconds: float) -> float:
    t0 = time.time()
    while time.time() - t0 < seconds:
        if state(page) == want:
            return time.time() - t0
        page.wait_for_timeout(250)
    return -1.0


def current_run(page):
    loc = page.get_by_test_id("run-id")
    return loc.get_attribute("data-run-id") if loc.count() else None


def run_one(page) -> str:
    """Click Run and wait for a run id different from the one on screen (a stale id would pass a plain wait)."""
    prev = current_run(page)
    page.get_by_test_id("run-experiment").click()
    for _ in range(120):
        now = current_run(page)
        if now and now != prev:
            return now
        page.wait_for_timeout(250)
    return prev or ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:3001")
    ap.add_argument("--api-port", type=int, default=8012)
    args = ap.parse_args()
    runs = Path(tempfile.mkdtemp(prefix="physcope-resilience-"))
    api = Api(args.api_port, runs)
    api.start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)[:160]))

            # A. normal operation
            page.goto(args.base, wait_until="networkidle")
            page.get_by_role("button", name="Lab", exact=True).click()
            check(wait_state(page, "online", 10) >= 0, "A. API reported online with its checkpoint count", page.get_by_test_id("api-status").inner_text())
            run_id = run_one(page)
            check((runs / f"{run_id}.json").is_file(), "A. run record was persisted by the backend")

            # B. API killed hard while the page is open
            api.kill()
            took = wait_state(page, "offline", 25)
            check(0 <= took <= 25, "B. status flips to offline after SIGKILL", f"{took:.1f}s")
            check(page.get_by_test_id("offline-banner").is_visible(), "B. offline banner is shown")
            check(page.get_by_test_id("run-experiment").is_disabled(), "B. Run experiment is disabled while offline")
            check(page.get_by_test_id("experiment-board").is_visible() and page.get_by_test_id("position-rmse").inner_text().strip() != "", "B. the run already on screen stays usable")
            before = page.get_by_test_id("board-time").inner_text()
            page.get_by_test_id("experiment-board").focus()
            page.keyboard.press("ArrowRight")
            check(page.get_by_test_id("board-time").inner_text() != before, "B. charts and clock still respond with the API down")

            # C. API restarted: the page recovers without a reload
            api.start()
            took = wait_state(page, "online", 30)
            check(took >= 0, "C. status returns to online without a page reload", f"{took:.1f}s")
            page.wait_for_timeout(600)
            check(not page.get_by_test_id("offline-banner").is_visible(), "C. offline banner clears")
            check(page.get_by_test_id("run-experiment").is_enabled(), "C. Run experiment is enabled again")
            second = run_one(page)
            check(second != run_id and (runs / f"{second}.json").is_file(), "C. a new run executes and persists after the restart")

            # D. saved runs survive a restart and a reload
            page.reload(wait_until="networkidle")
            page.get_by_role("button", name="Runs", exact=True).click()
            listed = page.locator(".run-list button").count()
            check(listed >= 2, "D. saved runs are restored from the backend after reload", f"{listed} listed")

            # E. page loaded while the API is down
            api.kill()
            page.reload(wait_until="networkidle")
            check(wait_state(page, "offline", 25) >= 0 and page.get_by_test_id("offline-banner").is_visible(), "E. page opened with the API down shows the offline state, not a blank screen")
            check(page.locator("body").inner_text().strip() != "" and "Application error" not in page.locator("body").inner_text(), "E. no crash screen")
            api.start()
            check(wait_state(page, "online", 30) >= 0, "E. page recovers once the API starts")
            page.wait_for_timeout(800)
            page.get_by_role("button", name="Lab", exact=True).click()
            check(page.get_by_test_id("run-experiment").is_enabled() and page.locator("#model option").count() > 1, "E. models are reloaded after recovery")

            # F. tampered record is rejected and reported, not shown
            page.get_by_role("button", name="Lab", exact=True).click()
            target = run_one(page)
            record = runs / f"{target}.json"
            data = json.loads(record.read_text())
            data["metrics"]["position_rmse"] = 0.0
            record.write_text(json.dumps(data))
            page.get_by_role("tab", name="Evidence").click()
            page.get_by_test_id("verify-run").click()
            page.wait_for_selector("[role=alert]:has-text('integrity')", timeout=15000)
            alert = " | ".join(t.strip() for t in page.locator("[role=alert]").all_inner_texts())
            check("integrity" in alert, "F. verifying a tampered record shows the integrity rejection", "alerts=" + repr(alert[:200]))
            page.reload(wait_until="networkidle")
            page.wait_for_selector("[data-testid=missing-runs]", timeout=15000)
            check("could not be restored" in page.get_by_test_id("missing-runs").inner_text(), "F. reload reports saved runs that could not be restored")
            code = urllib.request.urlopen  # noqa: F841
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.api_port}/api/runs/{target}", timeout=5)
                status = 200
            except urllib.error.HTTPError as exc:
                status = exc.code
            check(status == 409, "F. the API itself returns 409 for the tampered record", str(status))

            # G. degraded API: runs folder not writable
            os.chmod(runs, 0o500)
            try:
                page.wait_for_timeout(100)
                got = wait_state(page, "degraded", 40)
                if os.geteuid() == 0:
                    print("[SKIP] G. running as root, permissions are not enforced")
                else:
                    check(got >= 0 and page.get_by_test_id("degraded-banner").is_visible(), "G. unwritable runs folder shows a degraded banner", f"{got:.1f}s")
            finally:
                os.chmod(runs, 0o700)
            check(wait_state(page, "online", 40) >= 0, "G. status returns to online once the fault is cleared")
            check(not errors, "no uncaught page errors during the outages", "; ".join(errors[:3]))
            browser.close()
    finally:
        api.kill()
        shutil.rmtree(runs, ignore_errors=True)
    print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'all resilience checks passed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
