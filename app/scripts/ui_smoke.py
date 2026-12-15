#!/usr/bin/env python3
"""Browser test: the rendered UI must show exactly what the backend recorded.

Needs the stack running (see run_physcope.command) and Playwright:
    python -m pip install playwright && python -m playwright install chromium
    python app/scripts/ui_smoke.py --base http://127.0.0.1:3001
It fails when the page loads but the main action cannot be clicked, when a displayed number
differs from the stored run, or when the browser logs an error.
"""
from __future__ import annotations

import argparse
import json
import sys

from playwright.sync_api import sync_playwright

failures: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def set_range(page, locator, value: int) -> None:
    locator.evaluate("""(el, v) => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, String(v));
        el.dispatchEvent(new Event('input', {bubbles: true}));
    }""", value)


def lab_checks(page, base: str, viewport: tuple[int, int], shots: str | None) -> None:
    label = f"{viewport[0]}x{viewport[1]}"
    page.set_viewport_size({"width": viewport[0], "height": viewport[1]})
    page.goto(base, wait_until="networkidle")
    page.get_by_role("button", name="Lab", exact=True).click()
    button = page.get_by_test_id("run-experiment")
    try:
        button.click(timeout=8000)
        check(True, f"[{label}] Run experiment can be clicked")
    except Exception as exc:  # intercepted pointer events, offscreen, disabled
        check(False, f"[{label}] Run experiment can be clicked", str(exc).splitlines()[0][:120])
        return
    page.wait_for_selector("[data-testid=run-id]", timeout=30000)
    run_id = page.get_by_test_id("run-id").get_attribute("data-run-id")
    stored = json.loads(page.evaluate("async id => JSON.stringify(await (await fetch('/api/runs/' + id)).json())", run_id))
    shown = page.get_by_test_id("position-rmse").inner_text().strip()
    check(shown == f"{stored['metrics']['position_rmse']:.6f}", f"[{label}] displayed position RMSE equals the stored run", f"{shown} vs {stored['metrics']['position_rmse']:.6f}")
    check(page.get_by_test_id("mode-pill").inner_text().strip() == "EXECUTED RUN", f"[{label}] run is labelled as an executed run, not live")
    check("matches frozen manifest" in page.get_by_test_id("verified-chip").inner_text(), f"[{label}] verified chip comes from the run's verification record")
    body = page.inner_text("body")
    check("TRAINED MODEL" in body and "NUMERICAL SOLVER" in body, f"[{label}] viewport labels trained model and numerical reference separately")
    if shots:
        page.screenshot(path=f"{shots}/lab_{label}.png")
    if viewport != (1440, 900):
        return

    # Node and time selection must drive the inspector, using values from the stored run.
    page.get_by_test_id("node-2").click()
    set_range(page, page.locator("input[aria-label='Time position']"), 25)
    page.wait_for_timeout(200)
    readout = page.get_by_test_id("node-readout")
    check("NODE 03" in readout.inner_text(), f"[{label}] clicking a cart selects that node")
    cells = [c.inner_text().strip() for c in readout.locator("tbody tr").first.locator("td").all()]
    t = stored["trajectory"]
    expect = [f"{t['prediction']['position'][25][2]:.5f}", f"{t['reference']['position'][25][2]:.5f}"]
    check(cells[1:3] == expect, f"[{label}] node 3, frame 25 position matches the stored trajectory", f"{cells[1:3]} vs {expect}")
    force_rows = readout.locator("tbody tr").all()[2:]
    got = [[c.inner_text().strip() for c in r.locator("td").all()] for r in force_rows]
    edges = [[a, b] for a, b in t["edges"] if 2 in (a, b)]
    want = [[f"{a + 1}–{b + 1}", f"{t['forces']['known'][25][t['edges'].index([a, b])]:.4f}", f"{t['forces']['learned'][25][t['edges'].index([a, b])]:.4f}"] for a, b in edges]
    check(got == want, f"[{label}] edge forces at frame 25 match the stored run", f"{got} vs {want}")


    board_checks(page, label, stored)

    # Evidence: verify and bundle.
    page.get_by_role("tab", name="Evidence").click()
    page.get_by_test_id("verify-run").click()
    page.wait_for_selector("[data-testid=verify-report]", timeout=30000)
    check("VERIFIED" in page.get_by_test_id("verify-report").inner_text(), f"[{label}] verify button recomputes and reports VERIFIED")
    href = page.get_by_test_id("bundle-link").get_attribute("href")
    status = page.evaluate("async u => (await fetch(u)).status", href)
    check(status == 200 and href.endswith("/bundle"), f"[{label}] evidence bundle link downloads", f"HTTP {status}")
    page.get_by_role("tab", name="Reproduce").click()
    check(stored["model_id"] in page.get_by_test_id("reproduce-curl").inner_text(), f"[{label}] reproduce command names the model")


def num(text: str) -> float:
    return float(text.strip().split()[0])


def chart_click(page, test_id: str, fraction: float) -> None:
    """Click a time chart at a fraction of its plot width (plot spans x=52..630 of a 640 wide viewBox)."""
    page.get_by_test_id(test_id).locator("svg").scroll_into_view_if_needed()
    box = page.get_by_test_id(test_id).locator("svg").bounding_box()
    page.mouse.click(box["x"] + (52 + fraction * (640 - 52 - 10)) / 640 * box["width"], box["y"] + box["height"] / 2)


def board_checks(page, label: str, stored: dict) -> None:
    t = stored["trajectory"]
    n = len(t["time"])

    # 1. Clicking a chart moves the shared clock, the scene counter and every other chart.
    chart_click(page, "chart-position", 0.5)
    frame = round(0.5 * (n - 1))
    check(page.get_by_test_id("board-time").inner_text().startswith(f"{t['time'][frame]:.2f}"), f"[{label}] clicking the position chart seeks the shared clock", page.get_by_test_id("board-time").inner_text())
    node = 2  # node 3 is still selected
    legend = num(page.get_by_test_id("chart-position-model").inner_text())
    want = t["prediction"]["position"][frame][node]
    check(abs(legend - want) <= 0.006 * abs(want) + 1e-9, f"[{label}] position chart legend equals stored model value at that frame", f"{legend} vs {want}")
    legend_v = num(page.get_by_test_id("chart-velocity-reference").inner_text())
    wantv = t["reference"]["velocity"][frame][node]
    check(abs(legend_v - wantv) <= 0.006 * abs(wantv) + 1e-9, f"[{label}] velocity chart legend equals stored reference velocity at the same frame", f"{legend_v} vs {wantv}")
    err_legend = num(page.get_by_test_id("chart-error-node-3").inner_text())
    werr = t["prediction"]["position"][frame][node] - t["reference"]["position"][frame][node]
    check(abs(err_legend - werr) <= 0.006 * abs(werr) + 1e-9, f"[{label}] error chart shows model minus reference for the selected node", f"{err_legend} vs {werr}")

    # 2. Heat map picks both node and time.
    page.get_by_test_id("error-heatmap").locator("svg").scroll_into_view_if_needed()
    box = page.get_by_test_id("error-heatmap").locator("svg").bounding_box()
    nn = len(t["prediction"]["position"][0])
    target_frame, target_node = int(0.75 * (n - 1)), 3
    cw = (640 - 52 - 10) / n
    px = box["x"] + (52 + (target_frame + 0.5) * cw) / 640 * box["width"]
    py = box["y"] + (3 + target_node * 17 + 8) / (nn * 17 + 22) * box["height"]
    page.mouse.click(px, py)
    check("NODE 04" in page.get_by_test_id("node-readout").inner_text(), f"[{label}] clicking the error heat map selects the node", page.get_by_test_id("node-readout").inner_text()[:20])
    check(page.get_by_test_id("board-time").inner_text().startswith(f"{t['time'][target_frame]:.2f}"), f"[{label}] clicking the error heat map seeks the clock")

    # 3. Edge selection drives the force chart and the raw edge table.
    page.get_by_test_id("edge-1").click(force=True)
    legend_k = num(page.get_by_test_id("chart-force-known").inner_text())
    wantk = t["forces"]["known"][target_frame][1]
    check(abs(legend_k - wantk) <= 0.006 * abs(wantk) + 1e-9, f"[{label}] clicking a spring selects that edge and the force chart shows its known force", f"{legend_k} vs {wantk}")
    total = num(page.get_by_test_id("chart-force-total").inner_text())
    wt = t["forces"]["known"][target_frame][1] + t["forces"]["learned"][target_frame][1]
    check(abs(total - wt) <= 0.006 * abs(wt) + 1e-9, f"[{label}] total edge force is known plus learned", f"{total} vs {wt}")

    # 4. The browser recomputes the headline metric from the plotted arrays.
    check("= stored value" in page.get_by_test_id("rmse-consistency").inner_text(), f"[{label}] RMSE recomputed from plotted arrays equals the stored metric")
    errs = [abs(t["prediction"]["position"][f][j] - t["reference"]["position"][f][j]) for f in range(n) for j in range(nn)]
    check(abs(num(page.get_by_test_id("peak-error").inner_text()) - max(errs)) < 1e-5, f"[{label}] peak error equals the stored maximum")

    # 5. Keyboard stepping.
    before = page.get_by_test_id("board-time").inner_text()
    page.get_by_test_id("experiment-board").focus()
    page.keyboard.press("ArrowRight")
    check(page.get_by_test_id("board-time").inner_text() != before, f"[{label}] arrow key steps the shared clock")

    # 6. Raw outputs match the stored arrays, and the CSV download holds every frame.
    page.get_by_role("tab", name="Raw outputs").click()
    f_now = round(float(page.get_by_test_id("board-time").inner_text().split("/")[0]) / (t["time"][1] - t["time"][0]))
    rows = [[c.inner_text().strip() for c in r.locator("td").all()] for r in page.get_by_test_id("raw-nodes").locator("tbody tr").all()]
    ok = len(rows) == nn and all(rows[j][1] == f"{t['prediction']['position'][f_now][j]:.6f}" and rows[j][2] == f"{t['reference']['position'][f_now][j]:.6f}" for j in range(nn))
    check(ok, f"[{label}] raw node table equals the stored arrays at the current frame", str(rows[:1]))
    with page.expect_download() as info:
        page.get_by_test_id("download-csv").click()
    text = open(info.value.path()).read().strip().split("\n")
    cells = text[1 + 7 * nn + 2].split(",")
    check(len(text) == 1 + n * nn and abs(float(cells[2]) - t["prediction"]["position"][7][2]) < 1e-9, f"[{label}] states CSV has every frame and node and matches the stored values", f"{len(text)} rows")
    with page.expect_download() as info:
        page.get_by_test_id("download-edges-csv").click()
    check(len(open(info.value.path()).read().strip().split("\n")) == 1 + n * len(t["edges"]), f"[{label}] edge force CSV has every frame and edge")
    page.get_by_role("tab", name="Model identity").click()
    ident = page.get_by_test_id("identity").inner_text()
    check(stored["metadata"]["checkpoint_sha256"] in ident and "DOP853" in ident and "k̂" in ident, f"[{label}] identity tab shows checkpoint hash, reference solver and the k̂ caveat")


def compare_checks(page, base: str, shots: str | None) -> None:
    page.goto(base, wait_until="networkidle")
    page.get_by_role("button", name="Lab", exact=True).click()
    ids = []
    for pick in (1, 2):
        page.locator("#model").select_option(index=pick)
        prev = page.get_by_test_id("run-id").get_attribute("data-run-id") if page.get_by_test_id("run-id").count() else None
        page.get_by_test_id("run-experiment").click()
        for _ in range(120):
            cur = page.get_by_test_id("run-id").get_attribute("data-run-id") if page.get_by_test_id("run-id").count() else None
            if cur and cur != prev:
                break
            page.wait_for_timeout(250)
        ids.append(cur)
    check(len(set(ids)) == 2, "two different runs executed for comparison", str(ids))
    page.get_by_role("button", name="Compare", exact=True).click()
    page.locator("#compare").select_option(index=1)
    page.wait_for_selector("[data-testid=compare-charts]", timeout=15000)
    runs = {i: json.loads(page.evaluate("async id => JSON.stringify(await (await fetch('/api/runs/' + id)).json())", i)) for i in ids}
    a, b = runs[ids[1]], runs[ids[0]]  # primary is the latest run, companion is the other
    ok = True
    for j in range(len(a["trajectory"]["prediction"]["position"][0])):
        def node_rmse(r):
            pr, rf = r["trajectory"]["prediction"]["position"], r["trajectory"]["reference"]["position"]
            return (sum((pr[f][j] - rf[f][j]) ** 2 for f in range(len(pr))) / len(pr)) ** 0.5
        shown = page.get_by_test_id(f"compare-node-{j + 1}").inner_text().replace(" ", "").split("/")
        ok &= abs(float(shown[0]) - node_rmse(a)) <= 0.006 * node_rmse(a) + 1e-12 and abs(float(shown[1]) - node_rmse(b)) <= 0.006 * node_rmse(b) + 1e-12
    check(ok, "per-node RMSE shown in Compare equals values recomputed from the stored runs")
    check(page.get_by_test_id("compare-error").is_visible(), "error-over-time overlay is drawn for the matched pair")
    if shots:
        page.screenshot(path=f"{shots}/compare.png", full_page=True)


def learn_checks(page, base: str) -> None:
    page.goto(base, wait_until="networkidle")
    page.get_by_role("button", name="Learn", exact=True).click()
    page.get_by_role("tab", name="R2").click()
    page.get_by_role("button", name="The prediction").click()
    page.wait_for_selector("svg[aria-label*='position RMSE']", timeout=15000)
    page.get_by_role("button", name="The parameter").click()
    page.wait_for_selector("svg[aria-label*='Fitted stiffness']", timeout=15000)
    study = json.loads(page.evaluate("async () => JSON.stringify(await (await fetch('/api/research/original/R2')).json())"))
    best = min(study["models"], key=lambda m: m["mean_q_rmse_50"])["model"]
    check(f"{best} forecasts best" in page.inner_text("[data-testid=learn-story]"), "story names the best forecaster computed from the frozen results", best)
    page.get_by_role("button", name="The evidence").click()
    page.get_by_test_id("story-live-run").click()
    page.wait_for_selector("[data-testid=story-live-table] tbody tr:nth-child(3)", timeout=60000)
    rows = [[c.inner_text().strip() for c in r.locator("td").all()] for r in page.locator("[data-testid=story-live-table] tbody tr").all()]
    runs = json.loads(page.evaluate("async () => JSON.stringify((await (await fetch('/api/runs')).json()).runs)"))
    ok = True
    for row in rows:
        match = next((r for r in runs if r["model_id"] == row[0]), None)
        ok &= match is not None and row[1] == f"{match['metrics']['position_rmse']:.6f}"
    check(ok and [r[0] for r in rows] == ["R2-M0-s11", "R2-M2-s11", "R2-M4-s11"], "story live table equals the stored runs", str(rows))


def studio_checks(page, base: str, shots: str | None) -> None:
    page.goto(base, wait_until="networkidle")
    page.get_by_role("button", name="Studio", exact=True).click()
    body = page.inner_text("body")
    check("NUMERICAL SIMULATION" in body and "NO TRAINED MODEL" in body, "[studio] labelled as numerical simulation with no trained model")

    def rows() -> dict[str, str]:
        return page.evaluate("() => Object.fromEntries([...document.querySelectorAll('.solver-card dl>div')].map(d => [d.querySelector('dt').innerText, d.querySelector('dd').innerText]))")

    def first_number(text: str) -> float:
        return float(text.split()[0])

    page.get_by_role("button", name="No damping").click()
    page.get_by_role("button", name="Pause motion").click()
    page.get_by_role("button", name="Reset").click()
    page.get_by_role("button", name="Play motion").click()
    page.wait_for_timeout(2500)
    page.get_by_role("button", name="Pause motion").click()
    r = rows()
    t_text = page.locator(".apparatus-time").text_content()
    check(float(t_text.split("=")[1].split()[0]) > 1.0, "[studio] simulation advances in time", t_text)
    check(first_number(r["Error vs closed form"]) < 1e-6, "[studio] RK4 spring agrees with the closed form", r["Error vs closed form"])
    check(abs(float(r["Energy change since start"].split()[0])) < 1e-3, "[studio] undamped RK4 conserves energy", r["Energy change since start"])
    page.get_by_role("button", name="Semi implicit Euler").click()
    page.get_by_role("button", name="Play motion").click()
    page.wait_for_timeout(2500)
    page.get_by_role("button", name="Pause motion").click()
    r2 = rows()
    check(first_number(r2["Error vs closed form"]) > 1e-4, "[studio] semi implicit Euler shows a measurably larger error", r2["Error vs closed form"])
    page.get_by_role("button", name="Reset").click()
    page.get_by_role("button", name="Step").click()
    check(page.locator(".apparatus-time").text_content().endswith("0.01 s"), "[studio] step advances exactly one 1/120 s solver step", page.locator(".apparatus-time").text_content())
    for _ in range(30):
        page.get_by_role("button", name="Step").click()
    before = float(page.locator(".apparatus-time").text_content().split("=")[1].split()[0])
    set_range(page, page.get_by_label("Rewind simulation"), 3)
    after = float(page.locator(".apparatus-time").text_content().split("=")[1].split()[0])
    check(after < before, "[studio] rewind returns to an earlier recorded state", f"{before} -> {after}")
    page.get_by_role("button", name="02 Pendulum").click()
    check("NONLINEAR PENDULUM" in page.inner_text("body") and "Error vs closed form" not in page.inner_text(".solver-card"), "[studio] pendulum has no closed form error, only the fine step reference")
    if shots:
        page.screenshot(path=f"{shots}/studio.png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:3001")
    parser.add_argument("--shots", default=None, help="directory for screenshots")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        problems: list[str] = []
        page.on("console", lambda m: problems.append(m.text[:160]) if m.type == "error" else None)
        page.on("pageerror", lambda e: problems.append(str(e)[:160]))
        for size in ((1440, 900), (1280, 720), (1024, 768)):
            lab_checks(page, args.base, size, args.shots)
        page.set_viewport_size({"width": 1440, "height": 900})
        compare_checks(page, args.base, args.shots)
        learn_checks(page, args.base)
        studio_checks(page, args.base, args.shots)
        check(not problems, "no browser console or page errors", "; ".join(problems[:3]))
        browser.close()
    print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'all UI checks passed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
