"""Build/sync utility for the static Hugging Face Space / Lovable demo bundle.

Usage:
  # Sync active demo_ui.html, trace, and rebuild space/writeup.html from WRITEUP.md
  python -m projects.liveclaim.tools.sync_space

  # Promote one of the 10 themes in web/themes/ to standalone demo_ui.html + space/index.html
  python -m projects.liveclaim.tools.sync_space --apply-theme 02-control-room
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
from pathlib import Path

ROOT = Path("projects/liveclaim")
ARTIFACTS_TRACE = ROOT / "artifacts" / "video_demo_trace.json"
DEMO_UI = ROOT / "demo_ui.html"
WRITEUP_MD = ROOT / "WRITEUP.md"
SPACE_DIR = ROOT / "space"
WEB_DIR = ROOT / "web"


def _inline_fmt(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" target="_blank" rel="noreferrer">\1</a>', s)
    return s


def render_writeup_html(md_text: str) -> str:
    """Render WRITEUP.md to a standalone warm-editorial HTML page."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            out.append(f"<pre><code>{chr(10).join(code_lines)}</code></pre>")
            i += 1
            continue
        if (
            line.startswith("|")
            and i + 1 < len(lines)
            and set(lines[i + 1].replace("|", "").replace(":", "").replace("-", "").strip()) == set()
        ):
            headers = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            ths = "".join(f"<th>{_inline_fmt(h)}</th>" for h in headers)
            trs = "".join("<tr>" + "".join(f"<td>{_inline_fmt(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>')
            continue
        if line.startswith("### "):
            out.append(f"<h3>{_inline_fmt(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{_inline_fmt(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{_inline_fmt(line[2:])}</h1>")
        elif re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i]):
                items.append(f"<li>{_inline_fmt(re.sub(r'^\\d+\\.\\s+', '', lines[i]))}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline_fmt(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            para = [line]
            while (
                i + 1 < len(lines)
                and lines[i + 1].strip()
                and not lines[i + 1].startswith(("#", "-", "```", "|"))
                and not re.match(r"^\d+\.\s+", lines[i + 1])
            ):
                i += 1
                para.append(lines[i])
            out.append(f"<p>{_inline_fmt(' '.join(para))}</p>")
        i += 1

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LiveClaim — Technical Writeup</title>
  <style>
    :root {{
      --bg: #F6F4EF; --surface: #FFFFFF; --surface-soft: #FAF9F6; --border: #E5E2DA;
      --ink: #141518; --ink-2: #525660; --ink-3: #838690; --link: #1D4ED8;
      --serif: Georgia, "Iowan Old Style", "Times New Roman", serif;
      --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: var(--sans); background: var(--bg); color: var(--ink); line-height: 1.65; }}
    header {{ background: var(--surface); border-bottom: 1px solid var(--border); }}
    .hdr {{ max-width: 960px; margin: 0 auto; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
    .brand {{ font-family: var(--serif); font-size: 19px; font-weight: 700; text-decoration: none; color: var(--ink); }}
    .nav-btn {{ text-decoration: none; font-size: 13px; font-weight: 600; color: var(--ink); background: var(--surface-soft); border: 1px solid var(--border); padding: 6px 12px; border-radius: 7px; }}
    .nav-btn:hover {{ background: #EFECE5; }}
    article {{ max-width: 960px; margin: 26px auto 48px; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 30px 34px; box-shadow: 0 1px 3px rgba(20, 21, 24, 0.04); }}
    @media (max-width: 720px) {{ article {{ margin: 14px; padding: 20px; }} }}
    h1 {{ font-family: var(--serif); font-size: 26px; line-height: 1.25; margin: 0 0 16px; }}
    h2 {{ font-family: var(--serif); font-size: 20px; margin: 28px 0 10px; padding-top: 14px; border-top: 1px solid var(--border); }}
    h3 {{ font-family: var(--serif); font-size: 16.5px; margin: 20px 0 8px; color: var(--ink); }}
    p, li {{ font-size: 14.5px; color: var(--ink-2); }}
    strong {{ color: var(--ink); }}
    a {{ color: var(--link); }}
    code {{ font-family: var(--mono); font-size: 12.5px; background: var(--surface-soft); border: 1px solid var(--border); padding: 1px 5px; border-radius: 4px; color: var(--ink); }}
    pre {{ background: #181A1F; color: #E5E7EB; padding: 14px 16px; border-radius: 9px; overflow-x: auto; font-size: 12.5px; line-height: 1.5; }}
    pre code {{ background: transparent; border: 0; color: inherit; padding: 0; }}
    .table-wrap {{ overflow-x: auto; margin: 14px 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ background: var(--surface-soft); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-3); }}
  </style>
</head>
<body>
  <header>
    <div class="hdr">
      <a class="brand" href="./">LiveClaim · Technical Writeup</a>
      <a class="nav-btn" href="./">← Interactive Broadcast Demo</a>
    </div>
  </header>
  <article>
    {chr(10).join(out)}
  </article>
</body>
</html>
"""


def inline_theme_to_standalone(theme_name: str) -> str:
    """Bundle a modular theme HTML from web/themes/ into a self-contained single HTML file."""
    fname = theme_name if theme_name.endswith(".html") else f"{theme_name}.html"
    theme_path = WEB_DIR / "themes" / fname
    if not theme_path.is_file():
        raise FileNotFoundError(f"Theme not found: {theme_path}")
    raw = theme_path.read_text(encoding="utf-8")
    core_js = (WEB_DIR / "liveclaim-core.js").read_text(encoding="utf-8")
    # Strip the preview theme-switcher bar, normalize production title/writeup link, and inline liveclaim-core.js
    raw = re.sub(r'\s*<script src="/web/theme-switcher\.js"[^>]*></script>', "", raw)
    raw = re.sub(r"<title>.*?</title>", "<title>LiveClaim — Real-Time Broadcast Fact-Checking</title>", raw, count=1)
    raw = raw.replace('href="/writeup.html"', 'href="./writeup.html"')
    raw = raw.replace(
        '<script src="/web/liveclaim-core.js"></script>',
        f"<script>\n{core_js}\n  </script>",
    )
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync LiveClaim demo bundle and rebuild writeup.html.")
    parser.add_argument(
        "--apply-theme",
        default="",
        help="Optional theme slug from web/themes/ (e.g. 02-control-room) to promote into demo_ui.html + space/index.html.",
    )
    args = parser.parse_args()

    SPACE_DIR.mkdir(parents=True, exist_ok=True)
    if args.apply_theme:
        standalone = inline_theme_to_standalone(args.apply_theme.strip())
        DEMO_UI.write_text(standalone, encoding="utf-8")
        print(f"Promoted theme '{args.apply_theme}' -> {DEMO_UI} ({len(standalone)} bytes)")

    shutil.copy2(DEMO_UI, SPACE_DIR / "index.html")
    shutil.copy2(ARTIFACTS_TRACE, SPACE_DIR / "video_demo_trace.json")
    writeup_html = render_writeup_html(WRITEUP_MD.read_text(encoding="utf-8"))
    (SPACE_DIR / "writeup.html").write_text(writeup_html, encoding="utf-8")
    print(f"Synced space/index.html, space/video_demo_trace.json, and space/writeup.html ({len(writeup_html)} bytes)")


if __name__ == "__main__":
    main()
