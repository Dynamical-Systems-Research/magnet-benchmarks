"""QA screenshots and the deterministic 10 s social loop for the motor-magnet viewer.

Usage (from the repository root or anywhere):
    python3 viewer/scripts/capture_media.py --qa-only
    FFMPEG_BIN=/path/to/ffmpeg python3 viewer/scripts/capture_media.py --video

The script builds the static app, serves it with `vite preview` on a free port,
drives headless Chromium through Playwright, and (for --video) encodes 600
deterministic frames with FFmpeg from a unique per-run frame directory. Binaries
come from FFMPEG_BIN / FFPROBE_BIN, defaulting to PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1]
QA_DIR = VIEWER / "qa_screenshots"
MEDIA_DIR = VIEWER / "media"
FRAMES = 600
FPS = 60
CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
STORY_FRAMES = (60, 270, 390, 540)
POSTER_FRAME = 270
READY_TIMEOUT_MS = 90_000
GL80_MANIFEST = VIEWER / "public" / "bundles" / "gl80_outrunner" / "manifest.json"

# Resolves with __viewerReady, or rejects on the page's own error or our timeout.
READY_JS = """
(ms) => Promise.race([
  window.__viewerReady,
  new Promise((_, reject) => setTimeout(() => reject(new Error(`__viewerReady timed out after ${ms} ms`)), ms)),
])
"""

# Above-the-fold contract at 1440 x 900: the whole HUD (every block) is visible
# with no inner scrolling, every row ends inside the visible scroll box, and the
# HUD ends above the dock.
FOLD_PROBE = """
() => {
  const scroll = document.querySelector('.mmv-hud__scroll');
  const hud = document.querySelector('.mmv-hud');
  const dock = document.querySelector('.mmv-dock');
  if (!scroll || !hud || !dock) return { ok: false, reason: 'missing HUD or dock' };
  const clipped = scroll.scrollHeight - scroll.clientHeight;
  const hudBottom = hud.getBoundingClientRect().bottom;
  const dockTop = dock.getBoundingClientRect().top;
  const visibleBottom = scroll.getBoundingClientRect().bottom;
  const rows = Array.from(scroll.querySelectorAll('.mmv-row'));
  const lastRowBottom = rows.length ? Math.max(...rows.map(r => r.getBoundingClientRect().bottom)) : 0;
  const rowClip = Math.max(0, lastRowBottom - visibleBottom);
  const labels = rows.map(r => r.querySelector('.mmv-row__label')?.textContent);
  return { ok: clipped <= 1 && rowClip <= 0.5 && hudBottom <= dockTop, clipped, rowClip, hudBottom, dockTop, labels };
}
"""

# GL80 rows that used to clip below the fold must all be present.
GL80_REQUIRED_ROWS = ("Phase current peak", "Peak reverse, 99th pct (3D / 2D)", "Equal-torque mass ledger")

# Raw code identifiers must never reach visible chrome text.
SNAKE_TOKENS = ("H_rev", "H_perp", "f_sw", "modeled_design_prior", "Hk90(T", "rotor_back_iron", "stator_shell")
SNAKE_PROBE = """
(tokens) => {
  const sel = '.mmv-hud, .mmv-colorbar, .mmv-dock, .mmv-capture, .mmv-spec, .mmv-instruments';
  const text = Array.from(document.querySelectorAll(sel)).map(e => e.innerText).join('\\n');
  return tokens.filter(t => text.includes(t));
}
"""

# Live triad and scale bar: present, labelled, inside the viewport, clear of the panels.
# The bar is never CSS-scaled: its rendered width must equal mm * pixelsPerMm at the
# orbit pivot (data-expected-px, written from the camera projection) within 1.5 px.
INSTRUMENT_PROBE = """
() => {
  const inst = document.querySelector('.mmv-instruments');
  const triad = document.querySelector('.mmv-triad');
  const label = document.querySelector('.mmv-scale__label');
  const bar = document.querySelector('.mmv-scale__bar');
  if (!inst || !triad || !label || !bar) return { ok: false, reason: 'missing triad or scale bar' };
  const r = inst.getBoundingClientRect();
  const vw = window.innerWidth, vh = window.innerHeight;
  const hit = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
  const overlaps = Array.from(document.querySelectorAll('.mmv-hud, .mmv-dock, .mmv-colorbar, .mmv-cap-hud, .mmv-cap-foot'))
    .filter(e => e.getBoundingClientRect().height > 0 && hit(r, e.getBoundingClientRect()))
    .map(e => e.className);
  const axes = Array.from(triad.querySelectorAll('text')).map(t => t.textContent);
  const scaleText = label.textContent;
  const barPx = bar.getBoundingClientRect().width;
  const expectedPx = parseFloat(bar.dataset.expectedPx || 'NaN');
  const scaleErr = Math.abs(barPx - expectedPx);
  const calibrated = Number.isFinite(scaleErr) && scaleErr <= 1.5;
  const inside = r.left >= 0 && r.top >= 0 && r.right <= vw && r.bottom <= vh;
  const ok = inside && calibrated && overlaps.length === 0 && axes.join('') .length === 3 && /^\\d+ mm$/.test(scaleText) && barPx > 8;
  return { ok, inside, calibrated, overlaps, axes, scaleText, barPx, expectedPx, scaleErr, rect: [r.left, r.top, r.right, r.bottom] };
}
"""

# Phones: the legend is a horizontal strip that sits fully above the dock.
LEGEND_PROBE = """
() => {
  const bar = document.querySelector('.mmv-colorbar');
  const dock = document.querySelector('.mmv-dock');
  if (!bar || !dock) return { ok: false, reason: 'missing legend or dock' };
  const b = bar.getBoundingClientRect();
  const d = dock.getBoundingClientRect();
  const horizontal = bar.classList.contains('is-horizontal');
  return { ok: horizontal && b.bottom <= d.top + 0.5 && b.height <= 80, horizontal, barTop: b.top, barBottom: b.bottom, barHeight: b.height, dockTop: d.top };
}
"""

# Capture card: every rendered glyph (text-node range rects, not boxes) stays inside the
# top-left card with at least 14 px of right padding, so no line overhangs the border.
CARD_PROBE = """
() => {
  const card = document.querySelector('.mmv-cap-hud');
  if (!card) return { ok: false, reason: 'missing capture card' };
  const c = card.getBoundingClientRect();
  const walker = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
  let maxRight = -Infinity, worst = '';
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (!n.textContent.trim()) continue;
    const range = document.createRange();
    range.selectNodeContents(n);
    for (const r of range.getClientRects()) {
      if (r.width && r.right > maxRight) { maxRight = r.right; worst = n.textContent.trim().slice(0, 60); }
    }
  }
  const padding = c.right - maxRight;
  return { ok: padding >= 14, padding, cardRight: c.right, maxRight, worst };
}
"""

ITALIC_PROBE = """
() => {
  const bad = [];
  let checked = 0;
  for (const el of document.querySelectorAll('body *')) {
    const own = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim());
    if (!own) continue;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none') continue;
    checked++;
    if (cs.fontStyle !== 'normal') bad.push(`${el.tagName.toLowerCase()}.${el.className}: ${cs.fontStyle}`);
  }
  return { checked, bad };
}
"""

OVERFLOW_PROBE = """
() => {
  const vw = window.innerWidth;
  const doc = Math.max(document.documentElement.scrollWidth, document.body.scrollWidth);
  const clipped = (el) => {
    for (let p = el.parentElement; p; p = p.parentElement) {
      const ox = getComputedStyle(p).overflowX;
      if (ox === 'auto' || ox === 'scroll' || ox === 'hidden' || ox === 'clip') {
        if (p === document.body || p === document.documentElement || p.id === 'root' || p.classList.contains('mmv-root')) continue;
        return true;
      }
    }
    return false;
  };
  const offenders = [];
  for (const el of document.querySelectorAll('.mmv-root *')) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    if ((r.right > vw + 0.5 || r.left < -0.5) && !clipped(el)) offenders.push(`${el.tagName.toLowerCase()}.${el.className} [${r.left.toFixed(1)}, ${r.right.toFixed(1)}]`);
  }
  return { vw, doc, offenders: offenders.slice(0, 20) };
}
"""


def log(msg: str) -> None:
    print(f"[capture] {msg}", flush=True)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    log(" ".join(cmd))
    return subprocess.run(cmd, check=True, **kw)


def build() -> None:
    run(["npm", "run", "build"], cwd=VIEWER)


def free_port() -> int:
    """An ephemeral localhost port (vite also gets --strictPort, so a race fails loudly)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Preview:
    """`vite preview` serving dist/ (with public/bundles copied in by the build).

    An HTTP 200 only counts while OUR child process is alive, so a stale server
    that already holds the port can never be mistaken for this build.
    """

    def __init__(self, port: int | None):
        self.port = port or free_port()
        self.url = f"http://127.0.0.1:{self.port}/"
        self.proc: subprocess.Popen | None = None
        self.output = tempfile.TemporaryFile()

    def _tail(self) -> str:
        self.output.flush()
        self.output.seek(0)
        return self.output.read().decode("utf-8", "replace")[-2000:]

    def _require_alive(self) -> None:
        assert self.proc is not None
        code = self.proc.poll()
        if code is not None:
            raise RuntimeError(f"vite preview exited with code {code} on port {self.port}:\n{self._tail()}")

    def __enter__(self) -> "Preview":
        self.proc = subprocess.Popen(
            ["npx", "vite", "preview", "--port", str(self.port), "--strictPort", "--host", "127.0.0.1"],
            cwd=VIEWER,
            stdout=self.output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            self._require_alive()
            try:
                with urllib.request.urlopen(self.url, timeout=2) as r:
                    if r.status == 200:
                        time.sleep(0.3)
                        self._require_alive()  # still ours after answering
                        log(f"preview ready at {self.url} (pid {self.proc.pid})")
                        return self
            except OSError:
                time.sleep(0.4)
        self.__exit__()
        raise RuntimeError(f"vite preview did not answer on port {self.port} within 60 s:\n{self._tail()}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, 15)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, 9)
        self.output.close()


def gl80_available(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "bundles/gl80_outrunner/manifest.json", timeout=5) as r:
            return json.loads(r.read().decode("utf-8")).get("benchmark_id") == "gl80_outrunner"
    except (OSError, ValueError):
        return False


class PageWatch:
    """Collect console errors and uncaught exceptions for one page."""

    def __init__(self, page, label: str):
        self.label = label
        self.errors: list[str] = []
        page.on("console", lambda m: m.type == "error" and self.errors.append(f"console: {m.text}"))
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        page.on("requestfailed", lambda r: self.errors.append(f"requestfailed: {r.url} {r.failure}"))


def await_capture_ready(page, timeout_ms: int = READY_TIMEOUT_MS) -> None:
    """Wait for ?capture=1 readiness; raise with the page's own error if it rejects or stalls."""
    page.wait_for_function("() => window.__viewerReady !== undefined", timeout=timeout_ms)
    try:
        ok = page.evaluate(READY_JS, timeout_ms)
    except Exception as exc:  # noqa: BLE001 - surface the page-side reason
        reason = page.evaluate("() => window.__viewerError || null")
        raise RuntimeError(f"capture page did not become ready: {reason or exc}") from exc
    if ok is not True:
        raise RuntimeError(f"capture page resolved __viewerReady with {ok!r}")


def find_pick_near_pin(page) -> dict | None:
    """Preset pins can sit on a silhouette edge; walk outward to the nearest pickable pixel."""
    pin = page.evaluate("() => window.__viewerDebug && window.__viewerDebug.projectProbe()")
    if not pin:
        return None
    for radius in (0, 4, 8, 12, 16, 24, 32):
        steps = max(1, radius // 2) * 4
        for k in range(steps):
            ang = 2 * math.pi * k / steps
            x = pin["x"] + radius * math.cos(ang)
            y = pin["y"] + radius * math.sin(ang)
            if page.evaluate("([x, y]) => window.__viewerDebug.pick(x, y)", [x, y]):
                return {"x": x, "y": y}
    return None


def click_probe(page) -> tuple[dict | None, bool, dict | None]:
    """Real mouse click on the magnet; returns (target, HUD shows a clicked reading, reading)."""
    target = find_pick_near_pin(page)
    if not target:
        return None, False, None
    page.mouse.click(target["x"], target["y"])
    page.wait_for_timeout(500)
    clicked = "Clicked point" in page.inner_text(".mmv-hud")
    reading = page.evaluate("() => window.__viewerDebug.reading()")
    return target, clicked, reading


def all_finite(values: dict | None) -> bool:
    return bool(values) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values())


def wait_ready(page, timeout_ms: int = 60000) -> None:
    page.wait_for_selector('.mmv-root[data-ready="1"]', timeout=timeout_ms)
    page.wait_for_function("() => !!window.__viewerSetState", timeout=timeout_ms)
    page.wait_for_timeout(1500)


def set_state(page, **state) -> None:
    page.evaluate("(s) => window.__viewerSetState(s)", state)


def shot(page, name: str, report: dict, settle_ms: int = 1100) -> Path:
    page.wait_for_timeout(settle_ms)
    path = QA_DIR / f"{name}.png"
    page.screenshot(path=str(path))
    italics = page.evaluate(ITALIC_PROBE)
    report["screens"].append({"name": path.name, "text_elements_checked": italics["checked"], "italic_offenders": italics["bad"]})
    if italics["bad"]:
        report["failures"].append(f"{name}: italic text {italics['bad'][:5]}")
    log(f"  {path.name} (checked {italics['checked']} text elements)")
    return path


def check_chrome(page, name: str, report: dict) -> None:
    """Snake-case identifiers and the live instruments, on whatever is on screen."""
    leaked = page.evaluate(SNAKE_PROBE, list(SNAKE_TOKENS))
    report["checks"][f"{name}_snake_case"] = leaked
    if leaked:
        report["failures"].append(f"{name}: raw code identifiers visible: {leaked}")
    inst = page.evaluate(INSTRUMENT_PROBE)
    report["checks"][f"{name}_instruments"] = inst
    if not inst["ok"]:
        report["failures"].append(f"{name}: triad or scale bar missing, clipped or overlapping chrome: {inst}")


def qa(base: str) -> int:
    from playwright.sync_api import sync_playwright

    QA_DIR.mkdir(exist_ok=True)
    for old in QA_DIR.glob("*.png"):
        old.unlink()
    report: dict = {"screens": [], "failures": [], "checks": {}}
    have_gl80 = gl80_available(base)
    report["checks"]["gl80_bundle_on_disk"] = have_gl80
    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        watches: list[PageWatch] = []

        # ---------------- Desktop 1440 x 900 ----------------
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page = ctx.new_page()
        watches.append(PageWatch(page, "desktop"))
        page.goto(base, wait_until="networkidle")
        wait_ready(page)
        renderer = page.evaluate(
            "() => { const g = document.querySelector('canvas').getContext('webgl2');"
            " const d = g && g.getExtension('WEBGL_debug_renderer_info');"
            " return d ? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : 'unknown'; }"
        )
        report["checks"]["webgl_renderer"] = renderer
        for grade, name in (("n52_catalog", "desktop_n52_finished_105C"), ("n49m_hree_free", "desktop_n49m_finished_105C")):
            set_state(page, grade=grade, condition="finished", frame=2, cutaway=False, preset="ground_skin")
            shot(page, name, report)
            check_chrome(page, name, report)
            fold = page.evaluate(FOLD_PROBE)
            report["checks"][f"{name}_above_fold"] = fold
            if not fold["ok"]:
                report["failures"].append(f"{name}: HUD not fully above the fold at 1440x900: {fold}")
        set_state(page, grade="n52_catalog", condition="finished", frame=4, cutaway=True, preset="worst_corner")
        shot(page, "desktop_cutaway_worst_corner_n52_peak", report, settle_ms=1600)
        hud = page.inner_text(".mmv-hud")
        if "Worst corner" not in hud or "KNEE VIOLATION" not in hud:
            report["failures"].append("worst-corner preset did not populate the HUD with a knee violation")
        set_state(page, grade="n52_catalog", condition="bulk", frame=2, cutaway=False, preset="ground_skin")
        shot(page, "desktop_n52_bulk_105C", report, settle_ms=1300)

        # Real click-to-probe: click on the projected pin, expect a "Clicked point" reading.
        set_state(page, grade="n52_catalog", condition="finished", frame=1, cutaway=False, preset="ground_skin")
        page.wait_for_timeout(900)
        target, clicked, reading = click_probe(page)
        report["checks"]["click_target"] = target
        report["checks"]["click_to_probe"] = clicked
        if not clicked or not all_finite(reading):
            report["failures"].append(f"clicking the magnet surface did not produce a finite probe reading: {reading}")
        shot(page, "desktop_click_probe_75C", report, settle_ms=300)

        page.click("text=Methods & Citations")
        shot(page, "desktop_methods_drawer", report, settle_ms=500)
        page.keyboard.press("Escape")

        if GL80_MANIFEST.exists() and not have_gl80:
            report["failures"].append("gl80_outrunner manifest is on disk but the preview does not serve a valid one")
        if have_gl80:
            set_state(page, benchmark="gl80_outrunner")
            page.wait_for_function(
                "() => document.querySelector('.mmv-hud__title')?.textContent?.includes('GL80')", timeout=90000
            )
            page.wait_for_timeout(1500)
            shot(page, "desktop_gl80_peak", report, settle_ms=800)
            check_chrome(page, "desktop_gl80_peak", report)
            fold = page.evaluate(FOLD_PROBE)
            report["checks"]["desktop_gl80_peak_above_fold"] = fold
            missing = [r for r in GL80_REQUIRED_ROWS if r not in (fold.get("labels") or [])]
            if not fold["ok"] or missing:
                report["failures"].append(f"desktop_gl80_peak: HUD clipped at 1440x900 or rows missing {missing}: {fold}")
            # Rotated rotor: the clicked hit must map back through the rotor angle to a finite reading.
            frames = json.loads(GL80_MANIFEST.read_text(encoding="utf-8"))["frames"]
            rotated = next((i for i, f in enumerate(frames) if abs(f.get("rotor_angle_deg", 0.0)) > 1e-6), None)
            report["checks"]["gl80_rotated_frame"] = rotated
            if rotated is None:
                report["failures"].append("gl80_outrunner has no keyframe with a nonzero rotor angle to probe")
            else:
                set_state(page, frame=rotated, cutaway=False, preset="ground_skin")
                page.wait_for_timeout(900)
                target, clicked, reading = click_probe(page)
                angle_ok = bool(reading) and abs(reading.get("rotor_angle_deg", 0.0) - frames[rotated]["rotor_angle_deg"]) < 1e-6
                report["checks"]["gl80_rotated_click"] = {"target": target, "clicked": clicked, "reading": reading}
                if not (clicked and all_finite(reading) and angle_ok):
                    report["failures"].append(f"GL80 rotated probe click failed (frame {rotated}): {reading}")
                shot(page, "desktop_gl80_rotated_click", report, settle_ms=300)
            set_state(page, benchmark="gl80_outrunner", frame=4, cutaway=True, preset="worst_corner")
            shot(page, "desktop_gl80_cutaway_worst_corner", report, settle_ms=1500)
        else:
            badge = page.inner_text(".mmv-dock")
            report["checks"]["gl80_generating_badge"] = "Bundle generating" in badge
            if "Bundle generating" not in badge:
                report["failures"].append("GL80 not on disk but no 'Bundle generating' badge shown")
        ctx.close()

        # ---------------- Mobile 390 x 844 ----------------
        ctx = browser.new_context(
            viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True
        )
        page = ctx.new_page()
        watches.append(PageWatch(page, "mobile"))
        page.goto(base, wait_until="networkidle")
        wait_ready(page)
        shot(page, "mobile_390_collapsed", report)
        check_chrome(page, "mobile_390_collapsed", report)
        legend = page.evaluate(LEGEND_PROBE)
        report["checks"]["mobile_legend"] = legend
        if not legend["ok"]:
            report["failures"].append(f"mobile legend is not a slim strip above the dock: {legend}")
        overflow = page.evaluate(OVERFLOW_PROBE)
        page.click(".mmv-hud__collapse")
        shot(page, "mobile_390_expanded", report, settle_ms=600)
        if page.evaluate("() => { const b = document.querySelector('.mmv-colorbar'); return !!b && b.getBoundingClientRect().height > 0; }"):
            report["failures"].append("mobile legend still renders underneath the expanded HUD")
        overflow2 = page.evaluate(OVERFLOW_PROBE)
        report["checks"]["mobile_overflow"] = [overflow, overflow2]
        for o in (overflow, overflow2):
            if o["doc"] > o["vw"] or o["offenders"]:
                report["failures"].append(f"mobile horizontal overflow: {o}")
        ctx.close()

        # ---------------- Tablet 680 x 900 (inside the shared 720 px breakpoint) ----------------
        ctx = browser.new_context(viewport={"width": 680, "height": 900}, device_scale_factor=1)
        page = ctx.new_page()
        watches.append(PageWatch(page, "tablet"))
        page.goto(base, wait_until="networkidle")
        wait_ready(page)
        shot(page, "tablet_680_collapsed", report)
        check_chrome(page, "tablet_680_collapsed", report)
        legend = page.evaluate(LEGEND_PROBE)
        report["checks"]["tablet_legend"] = legend
        if not legend["ok"]:
            report["failures"].append(f"tablet 680 px legend is not a slim strip above the dock: {legend}")
        ctx.close()

        # ---------------- Storyboard keyframes (capture mode) ----------------
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page = ctx.new_page()
        watches.append(PageWatch(page, "capture"))
        page.goto(base + "?capture=1", wait_until="networkidle")
        await_capture_ready(page)
        for f in STORY_FRAMES:
            page.evaluate("(i) => window.__setViewerFrame(i)", f)
            shot(page, f"story_frame_{f:03d}", report, settle_ms=50)
            check_chrome(page, f"story_frame_{f:03d}", report)
            card = page.evaluate(CARD_PROBE)
            report["checks"][f"story_frame_{f:03d}_card_text"] = card
            if not card["ok"]:
                report["failures"].append(f"story_frame_{f:03d}: capture card text overhangs its right edge: {card}")
        # Determinism: the same frame index must produce identical pixels.
        page.evaluate("() => window.__setViewerFrame(270)")
        a = hashlib.sha256(page.screenshot()).hexdigest()
        page.evaluate("() => window.__setViewerFrame(0)")
        page.evaluate("() => window.__setViewerFrame(270)")
        b = hashlib.sha256(page.screenshot()).hexdigest()
        report["checks"]["capture_deterministic"] = a == b
        if a != b:
            report["failures"].append("capture frame 270 is not pixel-deterministic")
        ctx.close()
        browser.close()

    errors = [f"{w.label}: {e}" for w in watches for e in w.errors]
    report["checks"]["console_and_page_errors"] = errors
    if errors:
        report["failures"].extend(errors)
    (QA_DIR / "qa_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"WebGL renderer: {report['checks'].get('webgl_renderer')}")
    log(f"screens: {len(report['screens'])}, console/page errors: {len(errors)}")
    if report["failures"]:
        for f in report["failures"]:
            log(f"FAIL {f}")
        return 1
    log("QA passed: zero console/page errors, zero mobile overflow, zero italics")
    return 0


def _render_range(base: str, frames_dir: str, start: int, stop: int) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(base + "?capture=1", wait_until="networkidle")
        await_capture_ready(page)
        for i in range(start, stop):
            got = page.evaluate("(i) => window.__setViewerFrame(i)", i)
            if got != i:
                raise RuntimeError(f"frame {i} returned {got}")
            page.screenshot(path=os.path.join(frames_dir, f"frame_{i:04d}.png"))
        browser.close()
        if errors:
            raise RuntimeError(f"errors while rendering {start}-{stop}: {errors[:3]}")


def probe_streams(ffprobe: str, path: Path) -> dict:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames:format=duration,size",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def video(base: str, workers: int, keep_frames: bool) -> int:
    ffmpeg = os.environ.get("FFMPEG_BIN", "ffmpeg")
    default_probe = str(Path(ffmpeg).with_name("ffprobe")) if os.sep in ffmpeg else "ffprobe"
    ffprobe = os.environ.get("FFPROBE_BIN", default_probe)
    MEDIA_DIR.mkdir(exist_ok=True)
    # A unique per-run directory (never a shared path that gets wiped), created
    # under media/ rather than /tmp: sandboxed FFmpeg builds may not see the host /tmp.
    if keep_frames:
        frames_dir = Path(tempfile.mkdtemp(prefix=".frames-", dir=MEDIA_DIR))
        log(f"keeping frames in {frames_dir}")
        return _encode(base, workers, frames_dir, ffmpeg, ffprobe)
    with tempfile.TemporaryDirectory(prefix=".frames-", dir=MEDIA_DIR) as tmp:
        return _encode(base, workers, Path(tmp), ffmpeg, ffprobe)


def _encode(base: str, workers: int, frames_dir: Path, ffmpeg: str, ffprobe: str) -> int:
    started = time.time()
    chunk = -(-FRAMES // workers)
    ranges = [(i, min(FRAMES, i + chunk)) for i in range(0, FRAMES, chunk)]
    log(f"rendering {FRAMES} frames at 1920x1080 with {len(ranges)} workers")
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(ranges)) as pool:
        pool.starmap(_render_range, [(base, str(frames_dir), a, b) for a, b in ranges])
    rendered = sorted(frames_dir.glob("frame_*.png"))
    if len(rendered) != FRAMES:
        raise RuntimeError(f"expected {FRAMES} frames, found {len(rendered)}")
    log(f"rendered {len(rendered)} frames in {time.time() - started:.1f} s")

    pattern = str(frames_dir / "frame_%04d.png")
    mp4 = MEDIA_DIR / "thin-arc-10s-loop.mp4"
    webm = MEDIA_DIR / "thin-arc-10s-loop.webm"
    poster = MEDIA_DIR / "thin-arc-10s-poster.png"
    run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
         "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high", "-pix_fmt", "yuv420p",
         "-r", str(FPS), "-movflags", "+faststart", str(mp4)])
    run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
         "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "28", "-pix_fmt", "yuv420p", "-row-mt", "1",
         "-deadline", "good", "-cpu-used", "2", "-r", str(FPS), str(webm)])
    shutil.copyfile(frames_dir / f"frame_{POSTER_FRAME:04d}.png", poster)

    summary = {}
    for path in (mp4, webm):
        info = probe_streams(ffprobe, path)
        summary[path.name] = info
        s = info["streams"][0]
        log(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB, {s['codec_name']} {s['pix_fmt']} "
            f"{s['width']}x{s['height']} @ {s['r_frame_rate']}, {s.get('nb_read_frames')} frames, "
            f"{float(info['format']['duration']):.3f} s")
        if (s["width"], s["height"]) != (1920, 1080) or s["pix_fmt"] != "yuv420p" or int(s["nb_read_frames"]) != FRAMES:
            raise RuntimeError(f"{path.name} stream check failed: {s}")
    summary[poster.name] = {"bytes": poster.stat().st_size, "frame": POSTER_FRAME}
    log(f"{poster.name}: {poster.stat().st_size / 1e6:.2f} MB (frame {POSTER_FRAME})")
    (MEDIA_DIR / "media_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--qa-only", action="store_true", help="QA screenshots and assertions only")
    mode.add_argument("--video", action="store_true", help="render the 600-frame loop and encode MP4, WebM, poster")
    parser.add_argument("--port", type=int, default=None, help="preview port (default: a free ephemeral port)")
    parser.add_argument("--skip-build", action="store_true", help="reuse the existing dist/")
    parser.add_argument("--workers", type=int, default=4, help="parallel headless browsers for --video")
    parser.add_argument("--keep-frames", action="store_true", help="keep the PNG frame sequence")
    args = parser.parse_args()
    if not args.skip_build or not (VIEWER / "dist" / "index.html").exists():
        build()
    with Preview(args.port) as server:
        if args.qa_only:
            return qa(server.url)
        return video(server.url, max(1, args.workers), args.keep_frames)


if __name__ == "__main__":
    sys.exit(main())
