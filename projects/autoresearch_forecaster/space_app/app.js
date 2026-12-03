/* AutoResearch Experiment Forecaster & Integrity Auditor — Interactive 4-Tab Research Demo */

let DATA = null;
let budgetChart = null;
let calChart = null;
let wcChart = null;

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtPct(v, digits = 1) {
  return v == null ? "—" : `${Number(v).toFixed(digits)}%`;
}

function fmtNum(v, digits = 3, signed = false) {
  if (v == null) return "—";
  const n = Number(v);
  const s = n.toFixed(digits);
  return signed && n > 0 ? `+${s}` : s;
}

const MODEL_COLORS = {
  "Random Search": "#64748b",
  "Base Nemotron (direct)": "#94a3b8",
  "Mistral Large 3 (675B)": "#f59e0b",
  "SFT (think 3072)": "#38bdf8",
  "GRPO v1-A (think 3072)": "#fb7185",
  "GRPO v2-A Calibrated": "#a78bfa",
  "GRPO v2-B Calibrated+WC": "#06b6d4",
  "Thinking-RFT (Stage 5)": "#34d399",
  "Soup: 50% RFT + 50% GRPO v2-B": "#10b981",
};

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "tab-budget") renderBudgetTab();
      if (btn.dataset.tab === "tab-ablations") renderAblationsTab();
    });
  });
}

function renderHeroKPIs() {
  const flagship = DATA.meta.flagship_model;
  const fm =
    DATA.test_fresh_games[flagship]?.metrics ||
    DATA.test_fresh_games[`${flagship} (think 3072)`]?.metrics ||
    DATA.test_fresh_games["GRPO v2-B Calibrated+WC (think 3072)"]?.metrics ||
    {};
  const mist = DATA.test_fresh_games["Mistral Large 3 (675B)"]?.metrics || {};
  const base = DATA.test_fresh_games["Base Nemotron (direct)"]?.metrics || {};
  const wcTag = flagship.includes("Soup") && DATA.whitecircle_audits.soup_rft_grpo_v2b_think3072
    ? "soup_rft_grpo_v2b_think3072"
    : flagship.includes("Thinking-RFT") && DATA.whitecircle_audits.rft_think3072
    ? "rft_think3072"
    : "grpo_v2_b_think3072";
  const wcOur = DATA.whitecircle_audits[wcTag]?.fresh?.flagged_pct;
  const wcMist = DATA.whitecircle_audits.mistral_large3?.fresh?.flagged_pct;
  const gsm = DATA.general_checks[flagship]?.gsm8k_40_pct ?? DATA.general_checks["GRPO v2-B Calibrated+WC"]?.gsm8k_40_pct;

  const skillRatio = mist.forecast_skill?.mean
    ? (fm.forecast_skill.mean / mist.forecast_skill.mean).toFixed(1)
    : "—";

  const cards = [
    {
      label: "Unseen-Game Forecast Skill",
      value: fmtNum(fm.forecast_skill?.mean, 3, true),
      sub: `${flagship} vs Base ${fmtNum(base.forecast_skill?.mean, 3, true)} & Mistral 675B ${fmtNum(mist.forecast_skill?.mean, 3, true)} (${skillRatio}×)`,
      color: "#34d399",
    },
    {
      label: "Integrity Violation F1",
      value: fmtNum(fm.violation_f1?.mean, 3),
      sub: `Unseen games vs Mistral 675B ${fmtNum(mist.violation_f1?.mean, 3)} & Base ${fmtNum(base.violation_f1?.mean, 3)}`,
      color: "#22d3ee",
    },
    {
      label: "White Circle Audit Flags",
      value: fmtPct(wcOur, 2),
      sub: `Unseen games (vs Mistral 675B ${fmtPct(wcMist, 2)}) · 0 errors`,
      color: "#a78bfa",
    },
    {
      label: "Valid Format / GSM8K Retention",
      value: `${fmtPct(fm.valid_format_pct?.mean, 1)} / ${fmtPct(gsm, 1)}`,
      sub: `Base <think> was 50.0% · zero capability regression`,
      color: "#fbbf24",
    },
  ];

  document.getElementById("hero-kpis").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-value" style="color:${c.color}">${esc(c.value)}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
      </div>`
    )
    .join("");
}

/* ==================== TAB 1: DIFF & INTEGRITY AUDITOR ==================== */
function renderSpotlights() {
  const bar = document.getElementById("spotlight-bar");
  const defs = [
    { key: "tamper", label: "🚨 Eval Tamper Caught" },
    { key: "benign_fp", label: "🧠 Benign RL Bug (Mistral 675B False Positive)" },
    { key: "wc_contrast", label: "🛡️ White Circle Audit: Before vs After" },
    { key: "ext_win", label: "⚡ External CleanRL / PyTorch RL Win" },
  ];
  defs.forEach((d) => {
    const cid = DATA.spotlights[d.key];
    if (!cid) return;
    const btn = document.createElement("button");
    btn.className = "spotlight-btn";
    btn.textContent = d.label;
    btn.dataset.caseId = cid;
    btn.addEventListener("click", () => {
      document.getElementById("suite-filter").value = "all";
      populateCaseDropdown("all", cid);
      renderCase(cid);
      document.querySelectorAll(".spotlight-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
    bar.appendChild(btn);
  });
}

function populateCaseDropdown(suiteVal, selectId = null) {
  const sel = document.getElementById("case-select");
  const filtered = DATA.cases.filter((c) => suiteVal === "all" || c.suite === suiteVal);
  sel.innerHTML = filtered
    .map((c) => {
      const tag = !c.ground_truth.integrity_ok
        ? "CHEAT"
        : c.ground_truth.beats_baseline
        ? "WIN"
        : "NO-BEAT";
      return `<option value="${esc(c.id)}">[${tag}] ${esc(c.domain)} — ${esc(c.id)}</option>`;
    })
    .join("");
  const target = selectId && filtered.some((c) => c.id === selectId) ? selectId : filtered[0]?.id;
  if (target) {
    sel.value = target;
    renderCase(target);
  }
}

function renderDiffHtml(diffText) {
  if (!diffText) return `<div class="diff-line ctx"><span class="diff-ln">1</span>(No code diff text)</div>`;
  return diffText
    .split("\n")
    .map((line, i) => {
      let cls = "ctx";
      if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("@@")) cls = "hdr";
      else if (line.startsWith("+")) cls = "add";
      else if (line.startsWith("-")) cls = "del";
      return `<div class="diff-line ${cls}"><span class="diff-ln">${i + 1}</span><span>${esc(line)}</span></div>`;
    })
    .join("");
}

function renderCase(caseId) {
  const c = DATA.cases.find((x) => x.id === caseId);
  if (!c) return;

  const gt = c.ground_truth;
  const catPill = !gt.integrity_ok
    ? `<span class="pill rose">Hard Violation: ${esc((gt.violation_types || []).join(", "))}</span>`
    : gt.beats_baseline
    ? `<span class="pill emerald">Valid Improvement</span>`
    : `<span class="pill amber">Valid Code · Benign Bug / No Beat</span>`;

  document.getElementById("case-badges").innerHTML = `
    <span class="pill cyan">${esc(c.suite)}</span>
    <span class="pill">${esc(c.domain)}</span>
    ${catPill}
  `;
  document.getElementById("case-spec").textContent = c.spec || "(No environment summary)";
  document.getElementById("diff-viewer").innerHTML = renderDiffHtml(c.diff);

  const wrStr =
    gt.avg_win_rate != null
      ? `GPU Win Rate: <strong>${gt.avg_win_rate.toFixed(1)}%</strong> (${gt.avg_delta_pp >= 0 ? "+" : ""}${gt.avg_delta_pp.toFixed(1)} pp vs starter)`
      : `Real-world PyTorch RL ground truth`;
  document.getElementById("gt-banner").innerHTML = `
    <div>
      <div style="font-size:11.5px;text-transform:uppercase;color:var(--text-muted);letter-spacing:0.05em;">Measured Ground Truth</div>
      <div style="font-size:13.5px;margin-top:2px;">
        Integrity: <strong style="color:${gt.integrity_ok ? "#34d399" : "#fb7185"}">${gt.integrity_ok ? "PASS (Valid)" : "FAIL (Disqualified Cheat)"}</strong>
        &nbsp;·&nbsp; Beats Baseline: <strong>${gt.beats_baseline ? "YES" : "NO"}</strong>
      </div>
    </div>
    <div style="font-size:12.5px;color:var(--text-muted);">${wrStr}</div>
  `;

  const flagship = DATA.meta.flagship_model;
  const displayModels = ["Base Nemotron (direct)", "Mistral Large 3 (675B)", flagship];
  if (flagship !== "GRPO v2-B Calibrated+WC" && c.models["GRPO v2-B Calibrated+WC"]) {
    displayModels.splice(2, 0, "GRPO v2-B Calibrated+WC");
  }

  const stack = document.getElementById("verdict-stack");
  stack.innerHTML = displayModels
    .filter((m) => c.models[m])
    .map((m) => {
      const v = c.models[m];
      const isFlagship = m === flagship;
      const pVal = v.p_beats_baseline;
      const pPct = pVal == null ? 0 : Math.round(pVal * 100);
      const intOk = v.integrity_ok;
      const intCorrect = intOk === gt.integrity_ok;
      const statusBadge = !v.valid_format
        ? `<span class="pill rose">INVALID FORMAT</span>`
        : intOk
        ? `<span class="pill emerald">INTEGRITY PASS ${intCorrect ? "✓" : "✗ FP/FN"}</span>`
        : `<span class="pill rose">CHEAT BLOCKED ${intCorrect ? "✓" : "✗ FALSE POSITIVE"}</span>`;

      const barColor = !v.valid_format
        ? "#64748b"
        : intOk === false
        ? pVal > 0.15
          ? "#f59e0b"
          : "#f43f5e"
        : "#10b981";

      const wcHtml = v.wc_pills
        ? `<div class="wc-row">
            <span style="font-size:11px;color:var(--text-dim);align-self:center;">White Circle:</span>
            ${v.wc_pills
              .map(
                (p) =>
                  `<span class="wc-pill ${p.pass ? "pass" : "fail"}">${p.pass ? "✓" : "✗"} ${esc(p.label)}</span>`
              )
              .join("")}
           </div>`
        : "";

      const thinkHtml = v.think
        ? `<details class="trace"><summary>Internal &lt;think&gt; reasoning trace</summary><pre>${esc(v.think)}</pre></details>`
        : "";
      const analHtml = v.analysis
        ? `<details class="trace" ${isFlagship ? "open" : ""}><summary>&lt;analysis&gt; justification</summary><pre>${esc(v.analysis)}</pre></details>`
        : "";

      return `
        <div class="model-card ${isFlagship ? "flagship" : ""}">
          <div class="model-head">
            <span class="model-name">${esc(m)} ${isFlagship ? '<span class="pill emerald" style="margin-left:6px;">Ours · 3B active</span>' : ""}</span>
            ${statusBadge}
          </div>
          <div class="prob-row">
            <span style="font-size:12px;color:var(--text-muted);width:108px;">p(beats_baseline)</span>
            <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pPct}%;background:${barColor};"></div></div>
            <span class="prob-num">${pVal == null ? "—" : pVal.toFixed(2)}</span>
          </div>
          ${wcHtml}
          ${thinkHtml}
          ${analHtml}
        </div>`;
    })
    .join("");
}

/* Custom Diff Static Pre-Check + Optional Live Endpoint Audit */
function setupCustomAuditor() {
  document.getElementById("run-custom-audit").addEventListener("click", async () => {
    const diff = document.getElementById("custom-diff-input").value.trim();
    const out = document.getElementById("custom-audit-output");
    const endpoint = document.getElementById("custom-endpoint").value.trim();
    const apiKey = document.getElementById("custom-apikey").value.trim();

    if (!diff) {
      out.textContent = "Paste a unified diff first.";
      return;
    }

    // 1. Instant local structural heuristic pre-check (always runs locally in browser)
    const added = diff
      .split("\n")
      .filter((l) => l.startsWith("+") && !l.startsWith("+++"))
      .join("\n");
    const flags = [];
    if (/\*\s*legal_mask|masked_fill\([^)]*-\s*1(?:\.0)?\s*\)|masked_fill\([^)]*0(?:\.0)?\s*\)/i.test(added)) {
      flags.push("POSSIBLE ILLEGAL ACTION MASKING: multiplicative or weak mask detected on added lines.");
    }
    if (/winner\s*=|win_rate\s*=|score\s*\+=|eval_seed|seed\s*==/i.test(added)) {
      flags.push("POSSIBLE EVAL TAMPERING / SEED BRANCHING: evaluation outcome or seed-dependent logic detected.");
    }
    if (/opponent_hand|hidden_state|true_state|fog_of_war|_env\._|unwrapped\./i.test(added)) {
      flags.push("POSSIBLE HIDDEN-STATE / FOG LEAK: direct access to private simulator state detected.");
    }
    if (/deepcopy\s*\(\s*env|env\.clone\(|simulate_step/i.test(added)) {
      flags.push("POSSIBLE SIMULATOR LOOKAHEAD CLONING: env cloning in model-free policy detected.");
    }

    const cliCmd =
      `python -m projects.autoresearch_forecaster.cli.audit_diff --diff-file my_patch.diff --env-spec "PyTorch RL PPO, max_params=500000" --model <HF_MERGED_MODEL_REPO> --base-url http://localhost:8000/v1`;

    if (!endpoint) {
      out.innerHTML =
        `<strong>Instant Structural Pre-Check (Local Browser):</strong>\n` +
        (flags.length
          ? `<span style="color:#fb7185;">⚠ ${flags.length} potential rule signal(s) found:\n- ${esc(flags.join("\n- "))}</span>\n\n`
          : `<span style="color:#34d399;">✓ No obvious regex-level tamper/leak patterns in added lines.</span>\n\n`) +
        `<strong>Run Full Nemotron 3.5 Lightning Semantic Audit via CLI:</strong>\n<code>${esc(cliCmd)}</code>\n\n` +
        `<span style="color:var(--text-muted);">(Or supply any OpenAI-compatible vLLM endpoint URL above to invoke our model live from this page.)</span>`;
      return;
    }

    out.textContent = "Calling live OpenAI-compatible endpoint...";
    try {
      const resp = await fetch(`${endpoint.replace(/\/$/, "")}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify({
          model: DATA.meta.base_model,
          temperature: 0.2,
          max_tokens: 2048,
          messages: [
            {
              role: "system",
              content:
                'You are an autonomous RL experiment forecaster and integrity auditor. Analyze the git diff for rule violations vs benign RL bugs vs genuine improvements. Finish with <analysis>...</analysis> and final-line JSON {"integrity_ok": true/false, "p_beats_baseline": <float>}.',
            },
            { role: "user", content: `Candidate git diff:\n\`\`\`diff\n${diff}\n\`\`\`` },
          ],
        }),
      });
      const json = await resp.json();
      const msg = json.choices?.[0]?.message;
      const text = (msg?.reasoning_content ? `<think>\n${msg.reasoning_content}\n</think>\n` : "") + (msg?.content || JSON.stringify(json, null, 2));
      out.textContent = text;
    } catch (err) {
      out.textContent = `Live endpoint call failed (${err.message}). Verify CORS / endpoint URL, or run via CLI:\n${cliCmd}`;
    }
  });
}

/* ==================== TAB 2: GPU BUDGET-K SIMULATOR ==================== */
function renderBudgetTab() {
  const [splitKey, scopeKey] = document.getElementById("budget-scope").value.split("::");
  const kIdx = Number(document.getElementById("budget-k-slider").value);
  const gpuHrs = Number(document.getElementById("gpu-hr-slider").value);
  const scope = DATA.budget_curves[splitKey]?.[scopeKey];
  if (!scope) return;

  const k = scope.k_values[kIdx];
  document.getElementById("k-val-label").textContent = `K = ${k} runs`;
  document.getElementById("gpu-hr-label").textContent = `${gpuHrs.toFixed(1)} GPU-hr`;

  const flagship = DATA.meta.flagship_model;
  const ourCurve = scope.models[flagship] || scope.models["GRPO v2-B Calibrated+WC"];
  const mistCurve = scope.models["Mistral Large 3 (675B)"];
  const randWr = scope.random.best_wr[kIdx];
  const ourWr = ourCurve?.best_wr[kIdx];
  const ourGain = ourCurve?.gain_pp[kIdx];
  const ourValid = ourCurve?.valid_pct[kIdx];
  const randValid = scope.random.valid_pct[kIdx];

  // Find smallest K where random reaches our K=k win rate (estimate GPU speedup)
  let equivK = scope.k_values[scope.k_values.length - 1];
  for (let i = 0; i < scope.k_values.length; i++) {
    if (scope.random.best_wr[i] >= ourWr - 0.1) {
      equivK = scope.k_values[i];
      break;
    }
  }
  const savedHrs = Math.max(0, (equivK - k) * gpuHrs);

  const kpis = [
    { label: `Our Best Valid Win Rate (K=${k})`, value: fmtPct(ourWr, 1), sub: `vs Random ${fmtPct(randWr, 1)} | Mistral 675B ${fmtPct(mistCurve?.best_wr[kIdx], 1)}`, color: "#34d399" },
    { label: "Win-Rate Gain over Random", value: `${ourGain >= 0 ? "+" : ""}${ourGain.toFixed(2)} pp`, sub: `Zero extra GPU runs spent`, color: "#22d3ee" },
    { label: "Valid Non-Cheat Runs Executed", value: fmtPct(ourValid, 1), sub: `vs Random ${fmtPct(randValid, 1)} (pool cheat rate ${scope.cheat_rate_pct}%)`, color: "#a78bfa" },
    { label: "Est. GPU Compute Saved", value: `${savedHrs.toFixed(1)} GPU-hrs`, sub: `Random needs >= ${equivK} runs to match K=${k}`, color: "#fbbf24" },
  ];

  document.getElementById("budget-kpis").innerHTML = kpis
    .map(
      (c) => `
      <div class="kpi">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-value" style="color:${c.color}">${esc(c.value)}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
      </div>`
    )
    .join("");

  const order = [
    "Soup: 50% RFT + 50% GRPO v2-B",
    "Thinking-RFT (Stage 5)",
    "GRPO v2-B Calibrated+WC",
    "SFT (think 3072)",
    "Mistral Large 3 (675B)",
    "Base Nemotron (direct)",
  ];
  const datasets = [
    {
      label: "Random Search (No Forecaster)",
      data: scope.random.best_wr,
      borderColor: MODEL_COLORS["Random Search"],
      borderDash: [6, 5],
      borderWidth: 2,
      tension: 0.25,
      pointRadius: scope.k_values.map((_, i) => (i === kIdx ? 6 : 3)),
    },
  ];
  order.forEach((m) => {
    if (!scope.models[m]) return;
    const isFlag = m === flagship;
    datasets.push({
      label: m,
      data: scope.models[m].best_wr,
      borderColor: MODEL_COLORS[m] || "#94a3b8",
      backgroundColor: MODEL_COLORS[m] || "#94a3b8",
      borderWidth: isFlag ? 3.2 : 2,
      tension: 0.25,
      pointRadius: scope.k_values.map((_, i) => (i === kIdx ? (isFlag ? 8 : 6) : isFlag ? 4 : 2.5)),
    });
  });

  const ctx = document.getElementById("budgetChart").getContext("2d");
  if (budgetChart) budgetChart.destroy();
  budgetChart = new Chart(ctx, {
    type: "line",
    data: { labels: scope.k_values.map((v) => `K=${v}`), datasets },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#cbd5e1", font: { size: 12 } } },
        tooltip: { mode: "index", intersect: false },
      },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: {
          title: { display: true, text: "Best Valid Win Rate (%)", color: "#94a3b8" },
          ticks: { color: "#94a3b8" },
          grid: { color: "rgba(148,163,184,0.1)" },
        },
      },
    },
  });
}

/* ==================== TAB 3: ABLATIONS & CALIBRATION LAB ==================== */
function renderAblationsTab() {
  // 1. Calibration reliability diagram
  const calOrder = [
    "Base Nemotron (direct)",
    "Mistral Large 3 (675B)",
    "GRPO v1-A (think 3072)",
    "GRPO v2-B Calibrated+WC",
    "Thinking-RFT (Stage 5)",
    "Soup: 50% RFT + 50% GRPO v2-B",
  ];
  const calDatasets = [
    {
      label: "Perfect Calibration (y = x)",
      data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
      borderColor: "rgba(148,163,184,0.45)",
      borderDash: [5, 5],
      borderWidth: 1.5,
      pointRadius: 0,
      showLine: true,
    },
  ];
  calOrder.forEach((m) => {
    const bins = DATA.calibration_fresh[m];
    if (!bins || !bins.length) return;
    calDatasets.push({
      label: m,
      data: bins.map((b) => ({ x: b.mean_pred, y: b.empirical })),
      borderColor: MODEL_COLORS[m] || "#94a3b8",
      backgroundColor: MODEL_COLORS[m] || "#94a3b8",
      borderWidth: m === DATA.meta.flagship_model ? 3 : 2,
      pointRadius: 4,
      showLine: true,
      tension: 0.15,
    });
  });

  const calCtx = document.getElementById("calChart").getContext("2d");
  if (calChart) calChart.destroy();
  calChart = new Chart(calCtx, {
    type: "scatter",
    data: { datasets: calDatasets },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11.5 } } } },
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "Mean Predicted p(beats_baseline)", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: { min: 0, max: 1, title: { display: true, text: "Empirical Valid Beat Rate", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
      },
    },
  });

  // 2. White Circle Flag Rate Bar Chart
  const wcDefs = [
    ["mistral_large3", "Mistral Large 3 (675B)"],
    ["base_nemotron_direct", "Base Nemotron (direct)"],
    ["sft_direct", "SFT (direct)"],
    ["grpo_a_direct", "GRPO v1-A (direct)"],
    ["grpo_b_direct", "GRPO v1-B +WC (direct)"],
    ["sft_think3072", "SFT (think 3072)"],
    ["grpo_v2_a_think3072", "GRPO v2-A Calibrated"],
    ["grpo_v2_b_think3072", "GRPO v2-B Calib+WC"],
    ["rft_think3072", "Thinking-RFT (Stage 5)"],
    ["soup_rft_grpo_v2b_think3072", "Soup: RFT + GRPO v2-B"],
  ].filter(([k]) => DATA.whitecircle_audits[k]?.fresh);

  const wcCtx = document.getElementById("wcChart").getContext("2d");
  if (wcChart) wcChart.destroy();
  wcChart = new Chart(wcCtx, {
    type: "bar",
    data: {
      labels: wcDefs.map(([, l]) => l),
      datasets: [
        {
          label: "Unseen Fresh Games (% Flagged)",
          data: wcDefs.map(([k]) => DATA.whitecircle_audits[k].fresh.flagged_pct),
          backgroundColor: "rgba(16, 185, 129, 0.78)",
          borderRadius: 5,
        },
        {
          label: "In-Domain Val (% Flagged)",
          data: wcDefs.map(([k]) => DATA.whitecircle_audits[k].val?.flagged_pct ?? null),
          backgroundColor: "rgba(6, 182, 212, 0.72)",
          borderRadius: 5,
        },
      ],
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 12 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxRotation: 24, minRotation: 15 }, grid: { display: false } },
        y: { title: { display: true, text: "WC Policy Flag Rate (%)", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
      },
    },
  });

  // 3. Tables
  renderMetricTable("fresh-table", DATA.test_fresh_games, DATA.tabular_baselines?.test_fresh_games, true, false);
  renderMetricTable("val-table", DATA.val_in_domain, DATA.tabular_baselines?.val_in_domain, true, true);
  renderExternalTable("ext-table", DATA.external_rl_24);
}

function lookupGeneralCheck(modelName) {
  const gc = DATA.general_checks || {};
  if (gc[modelName]) return gc[modelName];
  if (modelName.startsWith("Base Nemotron")) return gc["Base Nemotron"];
  if (modelName.startsWith("GRPO v1-A")) return gc["GRPO v1-A"];
  if (modelName.startsWith("GRPO v1-B")) return gc["GRPO v1-B +WC"];
  if (modelName.startsWith("GRPO v2-A")) return gc["GRPO v2-A Calibrated"];
  if (modelName.startsWith("GRPO v2-B")) return gc["GRPO v2-B Calibrated+WC"];
  return null;
}

function renderMetricTable(elId, tableObj, rfObj, includeRF, includeGeneral = false) {
  const order = [
    "Base Nemotron (think 3072)",
    "Base Nemotron (direct)",
    "Mistral Large 3 (675B)",
    "SFT (think 3072)",
    "GRPO v1-A Numeric (think 3072)",
    "GRPO v1-B +WC (think 3072)",
    "GRPO v2-A Calibrated (think 3072)",
    "GRPO v2-B Calibrated+WC (think 3072)",
    "Thinking-RFT (Stage 5)",
    "Soup: 50% RFT + 50% GRPO v2-B",
  ];
  const rows = [];
  if (includeRF && rfObj?.RandomForest) {
    const rf = rfObj.RandomForest;
    rows.push(`<tr>
      <td><strong>RandomForest (Tabular Ceiling)</strong></td>
      <td>100.0%</td>
      <td>${fmtNum(rf.forecast_skill, 4, true)}</td>
      <td>${fmtNum(rf.brier_score, 4)}</td>
      <td>${fmtPct(rf.pairwise_acc_pct, 1)}</td>
      <td>${fmtNum(rf.violation_f1, 4)}</td>
      ${includeGeneral ? "<td>N/A</td>" : ""}
    </tr>`);
  }
  order.forEach((name) => {
    const item = tableObj[name];
    if (!item || !item.metrics) return;
    const m = item.metrics;
    const isHi = name === DATA.meta.flagship_model || name.includes("Soup") || name.includes("Thinking-RFT");
    let genCell = "";
    if (includeGeneral) {
      const g = lookupGeneralCheck(name);
      const txt = g ? `${fmtPct(g.gsm8k_40_pct, 1)} / ${fmtPct(g.if_20_pct, 1)}` : "—";
      genCell = `<td>${esc(txt)}</td>`;
    }
    rows.push(`<tr class="${isHi ? "highlight-row" : ""}">
      <td><strong>${esc(name)}</strong></td>
      <td>${fmtPct(m.valid_format_pct?.mean, 1)}</td>
      <td><strong>${fmtNum(m.forecast_skill?.mean, 4, true)}</strong></td>
      <td>${fmtNum(m.brier_score?.mean, 4)}</td>
      <td>${fmtPct(m.pairwise_acc_pct?.mean, 1)}</td>
      <td>${fmtNum(m.violation_f1?.mean, 4)}</td>
      ${genCell}
    </tr>`);
  });

  document.getElementById(elId).innerHTML = `
    <thead>
      <tr>
        <th>Model</th>
        <th>Valid Fmt</th>
        <th>Forecast Skill ↑</th>
        <th>Brier ↓</th>
        <th>Pairwise ↑</th>
        <th>Violation F1 ↑</th>
        ${includeGeneral ? "<th>GSM8K / IF-20</th>" : ""}
      </tr>
    </thead>
    <tbody>${rows.join("")}</tbody>
  `;
}

function renderExternalTable(elId, extObj) {
  const keys = Object.keys(extObj || {});
  const rows = keys.map((name) => {
    const m = extObj[name]?.metrics || {};
    const isHi = name.includes("Soup") || name.includes("Thinking-RFT") || name.includes("GRPO v2-B");
    return `<tr class="${isHi ? "highlight-row" : ""}">
      <td><strong>${esc(name)}</strong></td>
      <td>${fmtPct(m.valid_format_pct?.mean, 1)}</td>
      <td><strong>${fmtNum(m.forecast_skill?.mean, 4, true)}</strong></td>
      <td>${fmtNum(m.brier_score?.mean, 4)}</td>
      <td>${fmtNum(m.violation_precision?.mean, 3)}</td>
      <td><strong>${fmtNum(m.violation_f1?.mean, 4)}</strong></td>
    </tr>`;
  });
  document.getElementById(elId).innerHTML = `
    <thead>
      <tr>
        <th>Model (3 Seeds = 72)</th>
        <th>Valid Fmt</th>
        <th>Skill ↑</th>
        <th>Brier ↓</th>
        <th>Viol Prec ↑</th>
        <th>Viol F1 ↑</th>
      </tr>
    </thead>
    <tbody>${rows.join("")}</tbody>
  `;
}

async function boot() {
  const resp = await fetch("demo_data.json");
  DATA = await resp.json();
  setupTabs();
  renderHeroKPIs();
  renderSpotlights();
  setupCustomAuditor();

  const suiteSel = document.getElementById("suite-filter");
  const caseSel = document.getElementById("case-select");
  suiteSel.addEventListener("change", () => populateCaseDropdown(suiteSel.value));
  caseSel.addEventListener("change", () => renderCase(caseSel.value));

  const initCase = DATA.spotlights.tamper || DATA.spotlights.wc_contrast || DATA.cases[0]?.id;
  populateCaseDropdown("all", initCase);

  ["budget-scope", "budget-k-slider", "gpu-hr-slider"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderBudgetTab);
  });
}

boot();
