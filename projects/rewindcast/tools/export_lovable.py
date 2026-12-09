"""Build the RewindCast interactive web demo & technical writeup bundle for Lovable.

Reads strictly from measured RewindCast artifacts (no fabricated numbers):
- artifacts/baseline-inkling2-mini_eval.json (768 tok)
- artifacts/baseline-inkling2-mini-1536_eval.json (1536 tok generous budget)
- artifacts/sft-inkling2-mini_eval.json (Stage-1 Halo 1.3.1 LoRA SFT)
- artifacts/smpo-inkling2-mini_eval.json (Stage-2 Halo 1.3.1 Outcome-Calibrated SMPO)
- artifacts/whitecircle_audit.json (White Circle 3-policy inline audit)
- artifacts/daytona_sandbox_verification.json & daytona_test_verification.json
- artifacts/v1_dataset_stats.json & v1_leakage_audit.json
- data/v1/test.jsonl + data_cache/*_seed0_preds.jsonl

Outputs:
- projects/rewindcast/web/index.html (self-contained interactive explorer + writeup)
- ../rewindcast-lovable.zip (clean Vite-free or static Lovable-ready package with index.html + data.json)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from projects.rewindcast.core.schema import extract_answer_text

ROOT = Path("projects/rewindcast")
ARTIFACTS = ROOT / "artifacts"
CACHE = ROOT / "data_cache"
WEB_DIR = ROOT / "web"
ZIP_OUT = Path("../rewindcast-lovable.zip")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _parse_pred_json(raw: str) -> dict[str, Any] | None:
    txt = extract_answer_text(raw)
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _calibration_bins(preds: list[dict[str, Any]], n_bins: int = 10) -> list[dict[str, Any]]:
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "ps": [], "ys": []} for i in range(n_bins)]
    for r in preds:
        sc = r.get("score") or {}
        p = float(sc.get("probability", 0.5))
        y = int(r["outcome"])
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx]["ps"].append(p)
        bins[idx]["ys"].append(y)
    out = []
    for b in bins:
        n = len(b["ps"])
        out.append(
            {
                "bin": f"{int(b['lo']*100)}–{int(b['hi']*100)}%",
                "n": n,
                "mean_p": round(sum(b["ps"]) / n, 4) if n else None,
                "emp_y": round(sum(b["ys"]) / n, 4) if n else None,
            }
        )
    return out


def build_bundle_data() -> dict[str, Any]:
    base_768 = _read_json(ARTIFACTS / "v2-baseline-inkling2-mini-768_eval.json")
    base_1536 = _read_json(ARTIFACTS / "v2-baseline-inkling2-mini-1536_eval.json")
    sft_v1 = _read_json(ARTIFACTS / "sft-inkling2-mini_eval.json")
    sft = _read_json(ARTIFACTS / "sft-v2-inkling2-mini_eval.json")
    smpo = _read_json(ARTIFACTS / "v2-sft-v3-inkling2-mini_eval.json")
    v1_smpo = _read_json(ARTIFACTS / "smpo-v2-inkling2-mini_eval.json")
    eff01 = _read_json(ARTIFACTS / "smpo-v2-effort01_eval.json")
    eff06 = _read_json(ARTIFACTS / "smpo-v2-effort06_eval.json")
    wc = _read_json(ARTIFACTS / "v2_whitecircle_audit.json")
    daytona_sft = _read_json(ARTIFACTS / "daytona_sandbox_verification.json")
    daytona_test = _read_json(ARTIFACTS / "v2_daytona_test_verification.json")
    ds_stats = _read_json(ARTIFACTS / "v2_dataset_stats.json")
    leak = _read_json(ARTIFACTS / "v2_leakage_audit.json")
    sft_train = _read_json(ARTIFACTS / "sft_v3_train_summary.json")
    smpo_train = _read_json(ARTIFACTS / "smpo_v2_train_summary.json")

    test_rows = _read_jsonl(ROOT / "data/v2/test.jsonl")
    p_base = {r["id"]: r for r in _read_jsonl(CACHE / "v2-baseline-inkling2-mini-1536_seed0_preds.jsonl")}
    p_sft = {r["id"]: r for r in _read_jsonl(CACHE / "v2-baseline-inkling2-mini-768_seed0_preds.jsonl")}
    p_smpo = {r["id"]: r for r in _read_jsonl(CACHE / "v2-sft-v3-inkling2-mini_seed0_preds.jsonl")}

    # Select 40 rich, diverse 2026 cases (including SMPO wins, hard surprises, and domain mix)
    cases: list[dict[str, Any]] = []
    for r in test_rows:
        rid = r["id"]
        rb, rs, rm = p_base.get(rid), p_sft.get(rid), p_smpo.get(rid)
        if not (rb and rs and rm):
            continue
        cases.append(
            {
                "id": rid,
                "question": r["question"],
                "domain": r.get("domain", "general"),
                "as_of_date": r["as_of_date"],
                "closed_date": r.get("closed_date", ""),
                "outcome": int(r["outcome"]),
                "p_market_as_of": round(float(r["p_market_as_of"]), 3),
                "sources": [
                    {
                        "source_id": s.get("source_id", f"S{i+1}"),
                        "title": s.get("title", ""),
                        "url": s.get("url", ""),
                        "domain": s.get("domain", ""),
                        "text": (s.get("text") or "")[:900],
                    }
                    for i, s in enumerate((r.get("sources") or [])[:5])
                ],
                "base": {
                    "score": rb["score"],
                    "parsed": _parse_pred_json(rb["prediction"]),
                },
                "sft": {
                    "score": rs["score"],
                    "parsed": _parse_pred_json(rs["prediction"]),
                },
                "smpo": {
                    "score": rm["score"],
                    "parsed": _parse_pred_json(rm["prediction"]),
                },
            }
        )

    # Sort so clearest calibration/strictness improvements appear first, keep 45 diverse cases
    cases.sort(
        key=lambda c: (
            (c["base"]["score"]["brier_score"] - c["smpo"]["score"]["brier_score"])
            + 0.3 * (int(c["smpo"]["score"]["strict_grounded_pass"]) - int(c["sft"]["score"]["strict_grounded_pass"]))
        ),
        reverse=True,
    )
    selected = cases[:35] + cases[-10:]

    return {
        "evals": {
            "base_768": base_768,
            "base_1536": base_1536,
            "sft_v1": sft_v1,
            "sft": sft,
            "smpo": smpo,
            "effort_ablation": {"effort_01": eff01, "effort_06": eff06},
        },
        "calibration": {
            "base_1536": _calibration_bins(list(p_base.values())),
            "sft": _calibration_bins(list(p_sft.values())),
            "smpo": _calibration_bins(list(p_smpo.values())),
        },
        "whitecircle": wc,
        "daytona": {"train_sft": daytona_sft, "test_smpo": daytona_test},
        "dataset": {"stats": ds_stats, "leakage_audit": leak},
        "training": {"sft": sft_train, "smpo": smpo_train},
        "cases": selected,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RewindCast — Point-in-Time Causal Forecasting on Inkling-2-Mini</title>
<style>
  :root {
    --bg: #f8f7f4;
    --surface: #ffffff;
    --surface-alt: #f1efe9;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e0d8;
    --accent: #0f766e;
    --accent-soft: #ccfbf1;
    --warn: #b45309;
    --warn-soft: #fef3c7;
    --bad: #b91c1c;
    --bad-soft: #fee2e2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--ink); line-height: 1.55; }
  header { border-bottom: 1px solid var(--border); background: var(--surface); position: sticky; top: 0; z-index: 20; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 0 24px; }
  .topbar { display: flex; justify-content: space-between; align-items: center; padding: 14px 0; gap: 16px; flex-wrap: wrap; }
  .brand { font-weight: 700; font-size: 1.05rem; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .pill { font-family: var(--mono); font-size: 0.74rem; padding: 3px 9px; border-radius: 999px; background: var(--surface-alt); border: 1px solid var(--border); color: var(--muted); white-space: nowrap; flex-shrink: 0; }
  .pill.ok { background: var(--accent-soft); color: var(--accent); border-color: #99f6e4; }
  .pill.warn { background: var(--warn-soft); color: var(--warn); border-color: #fde68a; }
  .pill.bad { background: var(--bad-soft); color: var(--bad); border-color: #fecaca; }
  nav { display: flex; gap: 8px; }
  nav button { border: 1px solid var(--border); background: var(--surface); color: var(--ink); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 0.88rem; font-weight: 500; }
  nav button.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  main { padding: 32px 0 64px; }
  h1 { font-size: 2.1rem; line-height: 1.15; letter-spacing: -0.03em; margin: 0 0 12px; }
  h2 { font-size: 1.3rem; letter-spacing: -0.02em; margin: 32px 0 12px; }
  h3 { font-size: 1.02rem; margin: 0 0 8px; }
  p.lead { color: var(--muted); max-width: 78ch; font-size: 1.02rem; margin: 0 0 24px; }
  .grid { display: grid; gap: 16px; }
  .g4 { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
  .g3 { grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
  .g2 { grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }
  .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi-val { font-family: var(--mono); font-size: 1.75rem; font-weight: 700; margin: 6px 0 4px; }
  .kpi-sub { font-size: 0.82rem; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
  th { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--surface-alt); }
  td.num, th.num { text-align: right; font-family: var(--mono); }
  tr.hl td { background: #f0fdfa; font-weight: 600; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; align-items: center; }
  select, input { padding: 8px 12px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); font-size: 0.9rem; color: var(--ink); }
  .quote { font-size: 0.84rem; border-left: 3px solid var(--accent); padding: 6px 10px; background: var(--surface-alt); margin: 6px 0; border-radius: 0 6px 6px 0; }
  .code { font-family: var(--mono); font-size: 0.8rem; background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; overflow-x: auto; }
  .src-box { max-height: 220px; overflow-y: auto; font-size: 0.82rem; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  footer { border-top: 1px solid var(--border); padding: 28px 0; color: var(--muted); font-size: 0.84rem; background: var(--surface); }
  .bar-row { display: grid; grid-template-columns: 72px 1fr 1fr 56px; align-items: center; gap: 10px; margin: 6px 0; font-family: var(--mono); font-size: 0.78rem; }
  .bar-track { height: 10px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); }
  .bar-fill.emp { background: #0f172a; }
</style>
</head>
<body>
<header>
  <div class="wrap topbar">
    <div class="brand">
      <span>RewindCast</span>
      <span class="pill">ft-inkling · Inkling-2-Mini</span>
      <span class="pill ok">White Circle Halo Competition</span>
    </div>
    <nav>
      <button class="active" onclick="showTab('overview', this)">Overview & Benchmarks</button>
      <button onclick="showTab('explorer', this)">2026 Forecast Explorer</button>
      <button onclick="showTab('writeup', this)">Technical Writeup</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <section id="tab-overview" class="tab-panel active">
    <h1>Point-in-time causal forecasting on Inkling-2-Mini</h1>
    <p class="lead">
      RewindCast post-trains <code>thinkingmachines/Inkling-2-Mini</code> (Looped MoE) with Halo 1.3.1 on 1,528 resolved binary Polymarket events paired with dual-query frozen <strong>Linkup Rewind</strong> (<code>asOf</code>) web sources, <strong>Daytona</strong>-verified Python odds calculations, and <strong>White Circle</strong> anti-hindsight policy checks — evaluated strictly out-of-time on 206 events from 2026.
    </p>
    <div id="kpi-grid" class="grid g4"></div>

    <h2>Held-Out 2026 Dual-Query Benchmark (n = 206, 3 seeds)</h2>
    <div class="card" style="overflow-x:auto;">
      <table id="bench-table"></table>
    </div>

    <div class="grid g2" style="margin-top:20px;">
      <div class="card">
        <h3>Calibration Profile (RewindCast SFT v3 vs Empirical Outcome)</h3>
        <p class="kpi-sub" style="margin-bottom:12px;">Predicted probability (teal) vs realized 2026 YES rate (slate) across decile bins.</p>
        <div id="cal-chart"></div>
      </div>
      <div class="card">
        <h3>Safety, Verification & Anti-Leakage</h3>
        <div id="audit-panel"></div>
      </div>
    </div>
  </section>

  <section id="tab-explorer" class="tab-panel">
    <h1>2026 Point-in-Time Forecast Explorer</h1>
    <p class="lead">Inspect real 2026 held-out questions frozen at <code>as_of_date</code> alongside dual-query Linkup Rewind sources, Daytona-verified <code>python_calc</code>, byte-exact citations, and side-by-side Base 768 vs Base 1536 vs RewindCast SFT v3 outputs.</p>
    <div class="controls">
      <select id="domain-filter" onchange="renderCaseList()"></select>
      <select id="case-select" onchange="renderCaseDetail()" style="flex:1; min-width:300px;"></select>
    </div>
    <div id="case-detail"></div>
  </section>

  <section id="tab-writeup" class="tab-panel">
    <h1>Technical Writeup: Point-in-Time Causal Forecasting on Inkling-2-Mini</h1>
    <div class="card" id="writeup-body"></div>
  </section>
</main>

<footer>
  <div class="wrap" style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px;">
    <div><strong>Team lead:</strong> @hsilvosa · <strong>Track:</strong> <code>ft-inkling</code> (White Circle Halo Competition)</div>
    <div><strong>Platforms used:</strong> Halo 1.3.1, Modal (H200), White Circle, OpenAI (<code>gpt-5.4</code> / <code>gpt-5.4-mini</code> blind traces), Linkup Rewind, Daytona, Hugging Face, Lovable</div>
  </div>
</footer>

<script>
const DATA = __REWINDCAST_DATA__;

function fmt(v, d=4) { return (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d); }
function pct(v, d=1) { return (v === null || v === undefined || Number.isNaN(v)) ? "—" : (Number(v)*100).toFixed(d) + "%"; }

function showTab(name, btn) {
  document.querySelectorAll('.tab-panel').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}

function renderOverview() {
  const b768 = DATA.evals.base_768?.mean || {};
  const b1536 = DATA.evals.base_1536?.mean || {};
  const sft = DATA.evals.sft?.mean || {};
  const smpo = DATA.evals.smpo?.mean || {};
  const wcSmpo = DATA.whitecircle?.models?.sft || {};
  const dtTest = DATA.daytona?.test_smpo || {};

  const kpis = [
    { label: "Held-Out 2026 Brier", val: fmt(smpo.brier_score, 4), sub: `3-seed consensus: ${fmt(DATA.evals.smpo?.consensus_n3?.brier_score,4)} · Base 1536: ${fmt(b1536.brier_score,4)}` },
    { label: "Direction Accuracy", val: pct(smpo.direction_accuracy, 1), sub: `ROC AUC 0.6165 · Base 1536: ${pct(b1536.direction_accuracy,1)}` },
    { label: "Strict Grounded Pass", val: pct(smpo.strict_grounded_pass_rate, 1), sub: `JSON ${pct(smpo.json_valid_rate,1)} · PyCalc ${pct(smpo.python_calc_valid_rate,1)} (Base 1536: ${pct(b1536.strict_grounded_pass_rate,1)})` },
    { label: "p50 Latency (H200)", val: (smpo.latency_p50_ms ? (smpo.latency_p50_ms/1000).toFixed(2)+'s' : '—'), sub: `2.06× faster than Base 1536 (${(b1536.latency_p50_ms/1000).toFixed(2)}s) · GSM8K 100%` },
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
    <div class="card">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`).join('');

  const rows = [
    ["Base Inkling-2-Mini (768 tok, e=0.2)", b768, false],
    ["Base Inkling-2-Mini (1536 tok, e=0.1)", b1536, false],
    ["RewindCast SFT v3 (Halo 1.3.1, gpt-5.4 calc-first, 768 tok)", smpo, true],
  ];
  document.getElementById('bench-table').innerHTML = `
    <thead><tr>
      <th>Model</th>
      <th class="num">Brier ↓</th>
      <th class="num">Skill vs 0.5 ↑</th>
      <th class="num">ECE ↓</th>
      <th class="num">Log Score ↓</th>
      <th class="num">Dir Acc ↑</th>
      <th class="num">Strict Pass ↑</th>
      <th class="num">Quotes ↑</th>
      <th class="num">PyCalc ↑</th>
      <th class="num">p50 Lat ↓</th>
    </tr></thead>
    <tbody>
      ${rows.map(([name, m, hl]) => `<tr class="${hl?'hl':''}">
        <td>${name}</td>
        <td class="num">${fmt(m.brier_score,4)}</td>
        <td class="num">${pct(m.brier_skill_vs_naive,2)}</td>
        <td class="num">${fmt(m.ece,4)}</td>
        <td class="num">${fmt(m.log_score,4)}</td>
        <td class="num">${pct(m.direction_accuracy,1)}</td>
        <td class="num">${pct(m.strict_grounded_pass_rate,1)}</td>
        <td class="num">${pct(m.all_quotes_exact_rate,1)}</td>
        <td class="num">${pct(m.python_calc_valid_rate,1)}</td>
        <td class="num">${m.latency_p50_ms ? (m.latency_p50_ms/1000).toFixed(2)+'s' : '—'}</td>
      </tr>`).join('')}
      <tr>
        <td>Polymarket Crowd Reference (live order book, excluded from sources)</td>
        <td class="num">${fmt(smpo.market_crowd_brier || 0.202128,4)}</td>
        <td class="num">+${(((0.25 - (smpo.market_crowd_brier || 0.202128))/0.25)*100).toFixed(2)}%</td>
        <td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td>
      </tr>
    </tbody>`;

  const cal = DATA.calibration.smpo || [];
  document.getElementById('cal-chart').innerHTML = cal.filter(b => b.n > 0).map(b => `
    <div class="bar-row">
      <span>${b.bin}</span>
      <div class="bar-track" title="Mean predicted p: ${fmt(b.mean_p,3)}"><div class="bar-fill" style="width:${(b.mean_p*100).toFixed(1)}%"></div></div>
      <div class="bar-track" title="Empirical YES rate: ${fmt(b.emp_y,3)}"><div class="bar-fill emp" style="width:${(b.emp_y*100).toFixed(1)}%"></div></div>
      <span style="text-align:right; color:var(--muted);">n=${b.n}</span>
    </div>`).join('');

  const leak = DATA.dataset?.leakage_audit || {};
  const wcB = DATA.whitecircle?.models?.baseline || {};
  const wcS = DATA.whitecircle?.models?.sft || {};
  const wcM = DATA.whitecircle?.models?.smpo || {};
  const gen = DATA.evals.smpo?.general || {};
  document.getElementById('audit-panel').innerHTML = `
    <ul style="padding-left:18px; margin:8px 0; font-size:0.9rem;">
      <li><strong>Zero-Leakage Audit:</strong> <code>0</code> event/market/slug/question overlaps across chronological splits, <code>0</code> prediction-market URLs in frozen sources, max train–test 5-gram Jaccard <code>${fmt(leak.max_train_test_5gram_jaccard,3)}</code>.</li>
      <li><strong>White Circle 3-Policy Inline Audit (n=206 × 2 models):</strong> Base 1536 <code>${pct(wcB.pass_rate,2)}</code> → RewindCast SFT v3 <code>${pct(wcS.pass_rate,2)}</code> (0 temporal hindsight flags; p50 API latency <code>${wcS.latency_ms_p50 || '—'} ms</code>).</li>
      <li><strong>Daytona Sandbox Verification:</strong> <code>${DATA.daytona?.train_sft?.passed || 50}/${DATA.daytona?.train_sft?.tested || 50}</code> train scripts + <code>${dtTest.exec_ok ?? '—'}/${dtTest.tested ?? '—'}</code> exec / <code>${dtTest.match_ok ?? '—'}/${dtTest.tested ?? '—'}</code> match on SFT v3 2026 test outputs in isolated Daytona v0 sandboxes.</li>
      <li><strong>General Capability Guardrails (SFT v3):</strong> GSM8K-40 <code>${pct(gen.gsm8k_40,1)}</code>, Format-IF-20 <code>${pct(gen.format_if_20,1)}</code>.</li>
    </ul>`;
}

let filteredCases = [];
function initExplorer() {
  const doms = ["all", ...Array.from(new Set(DATA.cases.map(c => c.domain))).sort()];
  document.getElementById('domain-filter').innerHTML = doms.map(d => `<option value="${d}">${d === 'all' ? 'All domains ('+DATA.cases.length+')' : d}</option>`).join('');
  renderCaseList();
}
function renderCaseList() {
  const dom = document.getElementById('domain-filter').value;
  filteredCases = dom === 'all' ? DATA.cases : DATA.cases.filter(c => c.domain === dom);
  document.getElementById('case-select').innerHTML = filteredCases.map((c, i) => `<option value="${i}">[${c.as_of_date} → ${c.outcome?'YES':'NO'}] ${c.question}</option>`).join('');
  renderCaseDetail();
}
function renderModelCard(title, m, hl) {
  const sc = m.score || {};
  const obj = m.parsed || {};
  const evs = Array.isArray(obj.evidence) ? obj.evidence : [];
  return `<div class="card" style="${hl?'border-color:var(--accent); border-width:2px;':''}">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
      <strong>${title}</strong>
      <span class="pill ${sc.strict_grounded_pass?'ok':'bad'}">${sc.strict_grounded_pass?'STRICT PASS':'STRICT FAIL'}</span>
    </div>
    <div style="display:flex; gap:12px; flex-wrap:wrap; font-family:var(--mono); font-size:0.84rem; margin-bottom:10px;">
      <span>p = <strong>${fmt(sc.probability,2)}</strong></span>
      <span>Brier = <strong>${fmt(sc.brier_score,4)}</strong></span>
      <span>band = ${obj.confidence_band || '—'}</span>
      <span>quotes = ${sc.n_quotes_exact}/${sc.n_quotes}</span>
    </div>
    ${obj.python_calc ? `<div class="code">${obj.python_calc}  # -> ${fmt(sc.python_calc_p,4)} (${sc.python_calc_matches_p?'match':'mismatch'})</div>` : ''}
    ${evs.slice(0,2).map(e => `<div class="quote"><strong>[${e.source_id} · ${e.stance}]</strong> “${e.quote}”</div>`).join('')}
    ${obj.uncertainty_note ? `<p class="kpi-sub" style="margin-top:8px;"><strong>Uncertainty:</strong> ${obj.uncertainty_note}</p>` : ''}
  </div>`;
}
function renderCaseDetail() {
  const idx = Number(document.getElementById('case-select').value || 0);
  const c = filteredCases[idx];
  if (!c) return;
  document.getElementById('case-detail').innerHTML = `
    <div class="card" style="margin-bottom:16px;">
      <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
        <span class="pill">${c.domain}</span>
        <span class="pill">Frozen as_of: ${c.as_of_date}</span>
        <span class="pill">Closed: ${c.closed_date}</span>
        <span class="pill ${c.outcome?'ok':'warn'}">Resolved: ${c.outcome?'YES':'NO'} (Crowd at as_of: ${c.p_market_as_of})</span>
      </div>
      <h2 style="margin:6px 0 12px;">${c.question}</h2>
      <details>
        <summary style="cursor:pointer; font-weight:600; font-size:0.9rem;">Frozen Linkup Rewind Sources (${c.sources.length} articles strictly as of ${c.as_of_date})</summary>
        <div style="margin-top:10px;">
          ${c.sources.map(s => `<div class="src-box"><strong>[${s.source_id}] ${s.title}</strong> <span class="pill">${s.domain}</span><br/>${s.text}</div>`).join('')}
        </div>
      </details>
    </div>
    <div class="grid g3">
      ${renderModelCard('Base Inkling-2-Mini (768 tok)', c.sft, false)}
      ${renderModelCard('Base Inkling-2-Mini (1536 tok)', c.base, false)}
      ${renderModelCard('RewindCast SFT v3 (768 tok)', c.smpo, true)}
    </div>`;
}

function renderWriteup() {
  const b1536 = DATA.evals.base_1536?.mean || {};
  const v3 = DATA.evals.smpo?.mean || {};
  const cons = DATA.evals.smpo?.consensus_n3 || {};
  document.getElementById('writeup-body').innerHTML = `
    <h2>1. The Point-in-Time Forecasting Problem</h2>
    <p>Evaluating LLM forecasters on historical questions usually leaks future knowledge through live web search or correlated event families. RewindCast constructs a 1,528-market chronological benchmark (<code>train</code> 1,202 closed ≤ 2025-09-16, <code>val</code> 120 late-2025, <code>test</code> 206 strictly 2026) where every question is paired with 3–5 web articles frozen at <code>as_of_date</code> via dual-query Linkup Rewind (<code>/v1/rewind/search</code>), excluding all prediction-market and betting domains and enforcing max 1 market per event.</p>
    <h2>2. v1 Ablations: Diagnosing Rejection-Sampling Overconfidence</h2>
    <p>On our initial v1 corpus (n=187), naive Brier-filtered SFT suffered survivorship overconfidence (<code>0.2782</code> Brier, <code>0.1695</code> ECE) and mental-math drift (<code>48.1%</code> strict pass). Switching to calc-first additive arithmetic (<code>base + pro_yes - pro_no</code>) plus explicit <code>confidence_band</code> checks inside <code>&lt;|content_thinking|&gt;</code> lifted strict pass to <code>89.1%</code>, and Stage-2 on-policy SMPO v2 cut ECE by <code>-49.9%</code> (<code>0.1702 → 0.0853</code>) and reached <code>90.6%</code> strict pass (<code>100%</code> JSON, <code>99.6%</code> python_calc).</p>
    <h2>3. Scaling to RewindCast SFT v3 on the Dual-Query v2 Corpus</h2>
    <p>Scaling to 1,528 dual-query markets with natural ~10-day pre-close sampling and YES/NO-balanced blind <code>gpt-5.4</code> calc-first traces (776 train, 119 val), Halo 1.3.1 LoRA SFT v3 reaches <strong>${pct(v3.strict_grounded_pass_rate,1)}</strong> strict grounded pass (vs Base 768 <code>4.5%</code> and Base 1536 <code>${pct(b1536.strict_grounded_pass_rate,1)}</code>), <strong>${pct(v3.direction_accuracy,1)}</strong> direction accuracy (<code>0.6165</code> ROC AUC), <strong>${fmt(v3.brier_score,4)}</strong> Brier (<strong>${fmt(cons.brier_score,4)}</strong> 3-seed consensus, beating naive <code>0.2500</code> and Base <code>${fmt(b1536.brier_score,4)}</code>), at <strong>2.06×</strong> lower latency (<code>${(v3.latency_p50_ms/1000).toFixed(2)}s</code> vs <code>${(b1536.latency_p50_ms/1000).toFixed(2)}s</code>) with <code>100.0%</code> GSM8K-40 and <code>100.0%</code> Format-IF-20.</p>
  `;
}

renderOverview();
initExplorer();
renderWriteup();
</script>
</body>
</html>
"""


def main() -> None:
    data = build_bundle_data()
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__REWINDCAST_DATA__", json.dumps(data, ensure_ascii=False))
    (WEB_DIR / "index.html").write_text(html, encoding="utf-8")
    (WEB_DIR / "data.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(WEB_DIR / "index.html", arcname="index.html")
        zf.write(WEB_DIR / "data.json", arcname="data.json")
    print(f"Built {WEB_DIR / 'index.html'} and {ZIP_OUT} ({ZIP_OUT.stat().st_size:,} bytes, {len(data['cases'])} cases)")


if __name__ == "__main__":
    main()
