/* Floating Theme Comparison Bar for LiveClaim's 10 Interactive UI Designs.
 * Automatically stripped by `tools/sync_space.py --apply-theme <slug>` when promoted to production.
 */
(function () {
  "use strict";
  const THEMES = [
    { slug: "01-broadsheet", label: "01 · Broadsheet (FT / Press)" },
    { slug: "02-control-room", label: "02 · Broadcast Control Room" },
    { slug: "03-swiss-grid", label: "03 · Swiss Precision Grid" },
    { slug: "04-dossier-diff", label: "04 · Evidence Diff Dossier" },
    { slug: "05-brutalist-zine", label: "05 · Neo-Brutalist Zine" },
    { slug: "06-nordic-glass", label: "06 · Spatial Soft Glass" },
    { slug: "07-bloomberg-terminal", label: "07 · Quant / Fact Terminal" },
    { slug: "08-cinema-theater", label: "08 · Cinema Theater Band" },
    { slug: "09-archival-monograph", label: "09 · Archival Monograph" },
    { slug: "10-blueprint-riso", label: "10 · Blueprint & Risograph" },
  ];

  // Skip when embedded inside the gallery preview iframe (?embed=1)
  const sp = new URLSearchParams(window.location.search);
  if (sp.get("embed") === "1") return;

  const path = window.location.pathname;
  const curIdx = THEMES.findIndex(function (t) { return path.indexOf(t.slug) !== -1; });
  if (curIdx === -1) return;

  function goTo(slug) {
    window.location.href = "/themes/" + slug + ".html" + window.location.search;
  }

  const bar = document.createElement("div");
  bar.id = "lcThemeSwitcherBar";
  bar.style.cssText = [
    "position:fixed", "bottom:14px", "right:14px", "z-index:99999",
    "display:flex", "align-items:center", "gap:6px", "padding:6px 10px",
    "background:rgba(15,17,21,0.92)", "color:#F3F4F6",
    "border:1px solid rgba(255,255,255,0.18)", "border-radius:999px",
    "box-shadow:0 10px 28px rgba(0,0,0,0.32)", "backdrop-filter:blur(10px)",
    "font-family:ui-sans-serif,system-ui,-apple-system,sans-serif", "font-size:12px",
  ].join(";");

  const btnStyle = "background:rgba(255,255,255,0.1);color:#fff;border:0;border-radius:999px;padding:4px 9px;cursor:pointer;font-size:12px;font-weight:600;text-decoration:none;display:inline-flex;align-items:center;";
  const prevSlug = THEMES[(curIdx - 1 + THEMES.length) % THEMES.length].slug;
  const nextSlug = THEMES[(curIdx + 1) % THEMES.length].slug;

  const optsHtml = THEMES.map(function (t, i) {
    return '<option value="' + t.slug + '"' + (i === curIdx ? " selected" : "") + ' style="background:#111;color:#fff;">' + t.label + "</option>";
  }).join("");

  bar.innerHTML =
    '<a href="/gallery" style="' + btnStyle + '" title="Compare all 10 designs">All 10</a>' +
    '<button type="button" id="lcTsPrev" style="' + btnStyle + '" title="Previous theme">‹</button>' +
    '<select id="lcTsSel" style="background:transparent;color:#fff;border:0;font-size:12px;font-weight:600;outline:none;cursor:pointer;">' + optsHtml + "</select>" +
    '<button type="button" id="lcTsNext" style="' + btnStyle + '" title="Next theme">›</button>';

  document.body.appendChild(bar);
  document.getElementById("lcTsPrev").onclick = function () { goTo(prevSlug); };
  document.getElementById("lcTsNext").onclick = function () { goTo(nextSlug); };
  document.getElementById("lcTsSel").onchange = function (e) { goTo(e.target.value); };
})();
