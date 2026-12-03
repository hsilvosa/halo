"""Headless Chromium 2x (3200x1800) renderer & geometry checker modeled on `skills/visuals/scripts/check.sh`."""

import argparse
from pathlib import Path
import sys
import urllib.request

from PIL import Image
from playwright.sync_api import sync_playwright

SCRATCH_DIR = Path(r"C:\Users\Usuario\.gemini\antigravity\brain\1362698a-e0d9-4258-adce-dd2a92eb3a5f\scratch")

CHECK_JS = r"""
() => {
  const W = window.innerWidth;
  const H = document.body.scrollHeight || window.innerHeight;
  const side = W >= 1600 ? 64 : 48;
  const top = W >= 1600 ? 52 : 40;
  const bottom = W >= 1600 ? 48 : 36;
  const box = { l: side - 0.5, t: top - 0.5, r: W - side + 0.5, b: H - bottom + 0.5 };
  const minGap = 12 * W / 1600;
  const hidden = (n) => {
    for (let e = n; e && e.nodeType === 1; e = e.parentElement) {
      const s = getComputedStyle(e);
      if (s.display === "none" || s.visibility === "hidden" || s.opacity === "0") return true;
    }
    return false;
  };
  const blockOf = (n) => {
    for (let e = n.parentElement; e; e = e.parentElement) {
      const d = getComputedStyle(e).display;
      if (!d.startsWith("inline")) return e;
    }
    return document.body;
  };
  const name = (n) => (n.textContent || "").trim().replace(/\s+/g, " ").slice(0, 42);

  const items = [];
  for (const n of document.body.querySelectorAll("*")) {
    if (["SCRIPT", "STYLE"].includes(n.tagName) || hidden(n)) continue;
    const texts = [...n.childNodes].filter((c) => c.nodeType === 3 && c.textContent.trim() !== "");
    if (!texts.length) continue;
    const fs = parseFloat(getComputedStyle(n).fontSize) || 16;
    const slack = 0.16 * fs;
    for (const t of texts) {
      const range = document.createRange();
      range.selectNodeContents(t);
      for (const r of range.getClientRects()) {
        if (r.width < 1 || r.height < 1) continue;
        const inline = getComputedStyle(n).display.startsWith("inline");
        items.push({ n, fs, flow: inline ? blockOf(n) : n, l: r.left, r: r.right, t: r.top + slack, b: r.bottom - slack });
      }
    }
  }

  const bad = new Set();
  const report = (msg) => bad.add(msg);
  for (const msg of (window.__pageErrors || [])) report(`SCRIPT   ${msg}`);

  const opaque = (c) => {
    if (!c || c === "transparent") return false;
    const slash = c.match(/\/\s*([\d.]+)(%?)\s*\)$/);
    if (slash) return parseFloat(slash[1]) > 0;
    const rgba = c.match(/^rgba\(([^)]+)\)$/);
    if (rgba) return parseFloat(rgba[1].split(",")[3]) > 0;
    return true;
  };

  for (const n of document.body.querySelectorAll("*")) {
    if (hidden(n) || ["svg", "g", "defs", "marker", "text", "tspan"].includes(n.tagName)) continue;
    const s = getComputedStyle(n);
    const isMark = n instanceof SVGGraphicsElement;
    const isBox = !(n instanceof SVGElement) && !n.classList.contains("canvas")
      && (opaque(s.backgroundColor) || s.borderTopWidth !== "0px" || s.borderLeftWidth !== "0px");
    if (!isMark && !isBox) continue;
    const r = n.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    if (r.left < box.l || r.top < box.t || r.right > box.r || r.bottom > box.b) {
      report(`MARGIN   <${n.tagName.toLowerCase()} class="${n.getAttribute("class") || ""}"> "${name(n)}" [${Math.round(r.left)},${Math.round(r.top)} -> ${Math.round(r.right)},${Math.round(r.bottom)}]`);
    }
  }

  const related = (a, b) => a.n === b.n || a.n.contains(b.n) || b.n.contains(a.n);
  const shapeOf = (item) => {
    if (item.n instanceof SVGGraphicsElement && item.n.getScreenCTM()) {
      const b = item.n.getBBox(), m = item.n.getScreenCTM(), s = 0.16 * item.fs;
      return [[b.x + 1, b.y + s], [b.x + b.width - 1, b.y + s], [b.x + b.width - 1, b.y + b.height - s], [b.x + 1, b.y + b.height - s]]
        .map(([x, y]) => { const p = new DOMPoint(x, y).matrixTransform(m); return [p.x, p.y]; });
    }
    return [[item.l + 1, item.t], [item.r - 1, item.t], [item.r - 1, item.b], [item.l + 1, item.b]];
  };
  const rotated = (n) => { const m = n instanceof SVGGraphicsElement && n.getScreenCTM(); return !!m && (Math.abs(m.b) > 1e-6 || Math.abs(m.c) > 1e-6); };
  const polysOverlap = (P, Q) => {
    for (const poly of [P, Q]) {
      for (let i = 0; i < poly.length; i++) {
        const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % poly.length];
        const len = Math.hypot(x2 - x1, y2 - y1) || 1, nx = (y2 - y1) / len, ny = (x1 - x2) / len;
        const a = P.map(([x, y]) => x * nx + y * ny), b = Q.map(([x, y]) => x * nx + y * ny);
        if (Math.max(...a) < Math.min(...b) + 1 || Math.max(...b) < Math.min(...a) + 1) return false;
      }
    }
    return true;
  };

  for (const a of items) {
    if (a.l < box.l || a.r > box.r || a.t < box.t || a.b > box.b) report(`MARGIN   "${name(a.n)}" [${Math.round(a.l)},${Math.round(a.t)} -> ${Math.round(a.r)},${Math.round(a.b)}]`);
    const own = a.n instanceof SVGElement ? null : a.n.getBoundingClientRect();
    if (own && getComputedStyle(a.n).display !== "inline" && (a.r > own.right + 1 || a.l < own.left - 1)) {
      report(`SPILL    "${name(a.n)}" text ${Math.round(a.l)}-${Math.round(a.r)} past box ${Math.round(own.left)}-${Math.round(own.right)}`);
    }
  }

  for (let i = 0; i < items.length; i++) {
    for (let j = i + 1; j < items.length; j++) {
      const a = items[i], b = items[j];
      if (related(a, b)) continue;
      if (rotated(a.n) || rotated(b.n)) {
        if (polysOverlap(shapeOf(a), shapeOf(b))) report(`OVERLAP  "${name(a.n)}" x "${name(b.n)}"`);
        continue;
      }
      const vOverlap = Math.min(a.b, b.b) - Math.max(a.t, b.t);
      const hOverlap = Math.min(a.r, b.r) - Math.max(a.l, b.l);
      if (vOverlap > 1 && hOverlap > 1) { report(`OVERLAP  "${name(a.n)}" x "${name(b.n)}"`); continue; }
      const sameLine = vOverlap > 0.5 * Math.min(a.b - a.t, b.b - b.t);
      if (sameLine && a.flow !== b.flow && hOverlap <= 1 && -hOverlap < minGap) {
        report(`CROWD    "${name(a.n)}" | "${name(b.n)}" gap ${Math.round(-hOverlap)} px`);
      }
    }
  }

  const segments = [];
  for (const n of document.body.querySelectorAll("line, polyline, path")) {
    if (hidden(n) || n.closest("defs, pattern, marker, mask, clipPath")) continue;
    const s = getComputedStyle(n);
    if (s.stroke === "none" || parseFloat(s.strokeWidth) === 0 || s.strokeOpacity === "0") continue;
    const m = n.getScreenCTM();
    if (!m) continue;
    const pt = (x, y) => { const p = new DOMPoint(x, y).matrixTransform(m); return [p.x, p.y]; };
    let pts = [];
    if (n.tagName === "line") pts = [pt(n.x1.baseVal.value, n.y1.baseVal.value), pt(n.x2.baseVal.value, n.y2.baseVal.value)];
    else if (n.tagName === "polyline") pts = [...n.points].map((p) => pt(p.x, p.y));
    else {
      const len = n.getTotalLength(), k = Math.max(2, Math.ceil(len / 6));
      for (let i = 0; i <= k; i++) { const p = n.getPointAtLength((len * i) / k); pts.push(pt(p.x, p.y)); }
    }
    for (let i = 1; i < pts.length; i++) segments.push({ n, a: pts[i - 1], b: pts[i] });
  }
  for (const n of document.body.querySelectorAll("*")) {
    if (n instanceof SVGElement || hidden(n) || [...n.childNodes].some((c) => c.nodeType === 3 && c.textContent.trim())) continue;
    const r = n.getBoundingClientRect(), s = getComputedStyle(n);
    const painted = opaque(s.backgroundColor) || parseFloat(s.borderLeftWidth) > 0 || parseFloat(s.borderTopWidth) > 0;
    if (!painted) continue;
    if (r.width <= 2.5 && r.height > 6) segments.push({ n, a: [r.left + r.width / 2, r.top], b: [r.left + r.width / 2, r.bottom] });
    else if (r.height <= 2.5 && r.width > 6) segments.push({ n, a: [r.left, r.top + r.height / 2], b: [r.right, r.top + r.height / 2] });
  }

  const clip = ({ a: [x0, y0], b: [x1, y1] }, poly) => {
    const sign = Math.sign(poly.reduce((sum, [px, py], i) => { const [qx, qy] = poly[(i + 1) % poly.length]; return sum + (px * qy - qx * py); }, 0)) || 1;
    let t0 = 0, t1 = 1;
    for (let i = 0; i < poly.length; i++) {
      const [px, py] = poly[i], [qx, qy] = poly[(i + 1) % poly.length];
      const nx = sign * (qy - py), ny = -sign * (qx - px);
      const num = nx * (px - x0) + ny * (py - y0), den = nx * (x1 - x0) + ny * (y1 - y0);
      if (den === 0) { if (num < 0) return null; continue; }
      const t = num / den;
      if (den > 0) t1 = Math.min(t1, t); else t0 = Math.max(t0, t);
      if (t0 > t1) return null;
    }
    return t1 - t0 > 1e-6 ? [t0, t1] : null;
  };

  for (const item of items) {
    const poly = shapeOf(item);
    const hit = segments.find((seg) => !(seg.n === item.n || seg.n.contains(item.n) || item.n.contains(seg.n)) && clip(seg, poly));
    if (hit) report(`CROSS    line runs through "${name(item.n)}"`);
  }

  const dots = [...document.body.querySelectorAll("circle, ellipse")].filter((c) => !hidden(c) && !c.closest("defs, pattern, marker, mask, clipPath"));
  for (const item of items) {
    const poly = shapeOf(item);
    const dot = dots.find((c) => {
      const r = c.getBoundingClientRect();
      return polysOverlap(poly, [[r.left, r.top], [r.right, r.top], [r.right, r.bottom], [r.left, r.bottom]]);
    });
    if (dot) report(`COVERS   "${name(item.n)}" sits on <${dot.tagName}> mark`);
  }

  const fig = document.querySelector(".figure"), head = document.querySelector("header"), foot = document.querySelector("footer");
  const gaps = (fig && head)
    ? `gap above figure ${Math.round(fig.getBoundingClientRect().top - head.getBoundingClientRect().bottom)} px · below ${Math.round((foot ? foot.getBoundingClientRect().top : H - bottom) - fig.getBoundingClientRect().bottom)} px`
    : "";
  return { ok: bad.size === 0, issues: [...bad], gaps };
}
"""


def render_and_check(html_path: Path, out_png: Path, width: int = 1600, height: int = 900) -> bool:
    html_uri = html_path.resolve().as_uri()
    page_errors: list[str] = []

    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    launch_kwargs = {"headless": True}
    if chrome_exe.exists():
        launch_kwargs["executable_path"] = str(chrome_exe)
    else:
        launch_kwargs["channel"] = "msedge"

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_kwargs)
        context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=2)
        page = context.new_page()
        page.add_init_script("window.__pageErrors = []; addEventListener('error', (e) => window.__pageErrors.push(e.message));")
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.goto(html_uri, wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        page.wait_for_timeout(450)

        res = page.evaluate(CHECK_JS)
        if page_errors:
            res["issues"].extend([f"PAGEERR  {e}" for e in page_errors])
            res["ok"] = False

        out_png.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out_png), full_page=False)
        browser.close()

    # Optimize losslessly via Pillow and generate 600px preview in scratch/
    img = Image.open(out_png)
    img.save(out_png, format="PNG", optimize=True)
    size_mb = out_png.stat().st_size / (1024 * 1024)
    assert size_mb < 5.0, f"{out_png} exceeds 5 MB: {size_mb:.2f} MB"

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    thumb_path = SCRATCH_DIR / f"{out_png.stem}_600.png"
    w0, h0 = img.size
    thumb = img.resize((600, int(round(600 * h0 / w0))), Image.Resampling.LANCZOS)
    thumb.save(thumb_path, format="PNG", optimize=True)

    status = "ok" if res["ok"] else "FAIL"
    print(f"[{status}] {html_path.name} -> {out_png.name} ({w0}x{h0}, {size_mb * 1024:.1f} KB) | {res['gaps']}")
    for issue in res["issues"]:
        print("  ", issue)
    return bool(res["ok"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Render & geometry-check 1600x900 White Circle figures.")
    parser.add_argument("html_files", nargs="+", type=Path)
    args = parser.parse_args()
    all_ok = True
    for hp in args.html_files:
        png = hp.with_suffix(".png")
        ok = render_and_check(hp, png)
        all_ok = all_ok and ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
