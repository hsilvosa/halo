"""Export a LiveClaim theme (default: 03-swiss-grid) as a Lovable-ready Vite + React + TS app.

Preserves exact UI markup/CSS, shared `liveclaim-core.js` engine, Swiss-styled `writeup.html`,
and byte-identical `video_demo_trace.json` (zero trace or logic modifications).

Usage:
  python -m projects.liveclaim.tools.export_lovable \
      --out path/to/liveclaim-lovable \
      --zip path/to/liveclaim-lovable.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from projects.liveclaim.tools.sync_space import (
    ARTIFACTS_TRACE,
    WEB_DIR,
    WRITEUP_MD,
    render_writeup_html,
)


def _extract_theme_parts(theme_slug: str) -> tuple[str, str, str, str]:
    """Return (font_links_html, css_text, body_html, init_opts_js) from web/themes/<slug>.html."""
    fname = theme_slug if theme_slug.endswith(".html") else f"{theme_slug}.html"
    theme_path = WEB_DIR / "themes" / fname
    if not theme_path.is_file():
        raise FileNotFoundError(f"Theme not found: {theme_path}")
    raw = theme_path.read_text(encoding="utf-8")

    links = "\n  ".join(re.findall(r"<link\b[^>]*>", raw, flags=re.IGNORECASE))

    style_match = re.search(r"<style>(.*?)</style>", raw, flags=re.DOTALL | re.IGNORECASE)
    if not style_match:
        raise ValueError(f"Missing <style> block in {theme_path}")
    css_text = style_match.group(1).strip() + "\n"

    body_match = re.search(r"<body>(.*?)</body>", raw, flags=re.DOTALL | re.IGNORECASE)
    if not body_match:
        raise ValueError(f"Missing <body> block in {theme_path}")
    body_raw = body_match.group(1)

    init_match = re.search(r"LiveClaimApp\.init\((\{.*?\})\)", body_raw, flags=re.DOTALL)
    init_opts_js = init_match.group(1).strip() if init_match else "{}"

    body_html = re.sub(r"\s*<script\b[^>]*>.*?</script>", "", body_raw, flags=re.DOTALL | re.IGNORECASE)
    body_html = body_html.replace('href="/writeup.html"', 'href="./writeup.html"').strip()
    return links, css_text, body_html, init_opts_js


def export_lovable_project(
    out_dir: Path,
    *,
    theme: str = "03-swiss-grid",
    zip_path: Path | None = None,
) -> dict[str, str | int]:
    """Write a clean, dependency-minimal Vite + React + TS project ready for Lovable."""
    font_links, css_text, body_html, init_opts_js = _extract_theme_parts(theme)

    if out_dir.exists():
        # Preserve .git if updating an already-cloned Lovable repo
        for child in out_dir.iterdir():
            if child.name in (".git", "node_modules"):
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "src").mkdir(parents=True, exist_ok=True)
    (out_dir / "public").mkdir(parents=True, exist_ok=True)

    package_json = {
        "name": "liveclaim-demo",
        "private": True,
        "version": "1.0.0",
        "type": "module",
        "scripts": {
            "dev": "vite",
            "build": "vite build",
            "preview": "vite preview",
            "typecheck": "tsc --noEmit",
        },
        "dependencies": {
            "react": "^18.3.1",
            "react-dom": "^18.3.1",
        },
        "devDependencies": {
            "@types/react": "^18.3.12",
            "@types/react-dom": "^18.3.1",
            "@vitejs/plugin-react": "^4.3.4",
            "typescript": "^5.6.3",
            "vite": "^5.4.11",
        },
    }
    (out_dir / "package.json").write_text(json.dumps(package_json, indent=2) + "\n", encoding="utf-8")

    (out_dir / "vite.config.ts").write_text(
        """import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  server: {
    host: "::",
    port: 8080,
  },
  plugins: [react()],
});
""",
        encoding="utf-8",
    )

    (out_dir / "tsconfig.json").write_text(
        json.dumps(
            {
                "compilerOptions": {
                    "target": "ES2020",
                    "useDefineForClassFields": True,
                    "lib": ["ES2020", "DOM", "DOM.Iterable"],
                    "module": "ESNext",
                    "skipLibCheck": True,
                    "moduleResolution": "bundler",
                    "allowImportingTsExtensions": True,
                    "isolatedModules": True,
                    "moduleDetection": "force",
                    "noEmit": True,
                    "jsx": "react-jsx",
                    "strict": True,
                    "allowJs": True,
                },
                "include": ["src"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (out_dir / ".gitignore").write_text(
        "node_modules\ndist\n.env\n.env.local\n.DS_Store\n",
        encoding="utf-8",
    )

    (out_dir / "index.html").write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LiveClaim — Real-Time Broadcast Fact-Checking</title>
  <meta name="description" content="Real-time spoken claim triage and byte-exact multi-source fact verification with Gemma-4 26B-A4B (Halo SFT + SMPO), Firecrawl, Tavily, and White Circle." />
  {font_links}
</head>
<body>
  <div id="root"></div>
  <script type="module" src="/src/main.tsx"></script>
</body>
</html>
""",
        encoding="utf-8",
    )

    (out_dir / "src" / "theme.css").write_text(css_text, encoding="utf-8")
    shutil.copy2(WEB_DIR / "liveclaim-core.js", out_dir / "src" / "liveclaim-core.js")

    (out_dir / "src" / "vite-env.d.ts").write_text(
        """/// <reference types="vite/client" />

interface Window {
  LiveClaimApp?: {
    init: (opts?: Record<string, unknown>) => {
      selectClip: (idx: number, preserveClaimIdx?: number | null) => void;
      selectFlatClaim: (idx: number, shouldSeek?: boolean) => void;
      setActiveView: (view: "demo" | "telemetry") => void;
    };
  };
}
""",
        encoding="utf-8",
    )

    (out_dir / "src" / "templateHtml.ts").write_text(
        f"export const LIVECLAIM_BODY_HTML = {json.dumps(body_html, ensure_ascii=False)};\n",
        encoding="utf-8",
    )

    (out_dir / "src" / "App.tsx").write_text(
        f"""import {{ useEffect, useRef }} from "react";
import "./liveclaim-core.js";
import {{ LIVECLAIM_BODY_HTML }} from "./templateHtml";

export function App() {{
  const hostRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {{
    const el = hostRef.current;
    if (!el || el.dataset.lcMounted === "1") return;
    el.dataset.lcMounted = "1";
    window.LiveClaimApp?.init({init_opts_js});
  }}, []);

  return <div ref={{hostRef}} dangerouslySetInnerHTML={{{{ __html: LIVECLAIM_BODY_HTML }}}} />;
}}

export default App;
""",
        encoding="utf-8",
    )

    (out_dir / "src" / "main.tsx").write_text(
        """import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./theme.css";
import { App } from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
""",
        encoding="utf-8",
    )

    # Copy exact untouched trace + rendered Swiss writeup into public/
    dst_trace = out_dir / "public" / "video_demo_trace.json"
    shutil.copy2(ARTIFACTS_TRACE, dst_trace)
    trace_sha = hashlib.sha256(dst_trace.read_bytes()).hexdigest()

    writeup_html = render_writeup_html(WRITEUP_MD.read_text(encoding="utf-8"))
    (out_dir / "public" / "writeup.html").write_text(writeup_html, encoding="utf-8")

    (out_dir / "README.md").write_text(
        """# LiveClaim — Interactive Broadcast Fact-Checking Demo

Static Vite + React + TypeScript bundle of **LiveClaim** (`google/gemma-4-26B-A4B-it` fine-tuned with Halo SFT + SMPO, Tavily/Firecrawl evidence retrieval, and White Circle policy auditing).

- `/` — Interactive broadcast playback demo (`03-swiss-grid` design) synced with YouTube clips, proportional claim timeline, EN/ES toggle, and **Telemetry** view.
- `/writeup.html` — Full technical writeup.
- `/video_demo_trace.json` — Recorded inference trace (`3` clips, `37` turns, `66` verifications / `49` shown cards).

## Development & Build

```bash
npm install
npm run dev     # http://localhost:8080
npm run build   # outputs dist/
```
""",
        encoding="utf-8",
    )

    zip_bytes = 0
    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for fpath in sorted(out_dir.rglob("*")):
                if not fpath.is_file():
                    continue
                rel = fpath.relative_to(out_dir)
                if rel.parts[0] in (".git", "node_modules", "dist"):
                    continue
                zf.write(fpath, arcname=rel.as_posix())
        zip_bytes = zip_path.stat().st_size

    return {
        "theme": theme,
        "out_dir": str(out_dir),
        "trace_sha256": trace_sha,
        "writeup_bytes": len(writeup_html),
        "zip_path": str(zip_path) if zip_path else "",
        "zip_bytes": zip_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LiveClaim UI as a Lovable-ready Vite + React + TS project.")
    parser.add_argument("--theme", default="03-swiss-grid", help="Theme slug from web/themes/ (default: 03-swiss-grid).")
    parser.add_argument("--out", required=True, help="Output directory for the generated Vite project.")
    parser.add_argument("--zip", default="", help="Optional .zip output path (excludes node_modules/dist/.git).")
    args = parser.parse_args()

    info = export_lovable_project(
        Path(args.out),
        theme=args.theme.strip(),
        zip_path=Path(args.zip) if args.zip.strip() else None,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
