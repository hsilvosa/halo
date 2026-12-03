/* Pre-GPU Referee — Interactive Visual Game Arena & Judge Report */

let VDATA = null;
let curGame = "polytopia7";
let curMode = "legal";
let frameIdx = 14;
let playing = true;
let timer = null;
let judgeWcChart = null;

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setupViewSwitch() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const v = btn.dataset.view;
      document.getElementById("view-demo").classList.toggle("hidden", v !== "demo");
      document.getElementById("view-judges").classList.toggle("hidden", v !== "judges");
      if (v === "judges") renderJudgeView();
    });
  });
}

/* ==================== SECTION 1: LIVE GAME ARENA ==================== */
function computePolytopiaVisibility(frame) {
  const vis = Array.from({ length: 7 }, () => Array(7).fill(false));
  for (let r = 0; r < 7; r++) {
    for (let c = 0; c < 7; c++) {
      if (frame.city_owner[r][c] === 1 || frame.unit_owner[r][c] === 1) {
        for (let dr = -1; dr <= 1; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            const nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < 7 && nc >= 0 && nc < 7) vis[nr][nc] = true;
          }
        }
      }
    }
  }
  return vis;
}

function renderPolytopiaBoard(replay, idx) {
  const f = replay.frames[idx];
  const fogEnabled = document.getElementById("toggle-fog").checked && curMode !== "fog";
  const vis = computePolytopiaVisibility(f);

  const blueStars = curMode === "fog" ? "99★ (HACKED!)" : `${f.stars[0]}★`;
  document.getElementById("board-hud").innerHTML = `
    <span class="team-tag blue">🔵 Legal AI (Blue) · ${blueStars}</span>
    <span style="color:var(--muted);font-size:12.5px;">Turn ${f.turn} / ${replay.frames.length - 1}${f.winner === 1 ? " · 🏆 BLUE WINS!" : f.winner === -1 ? " · RED WINS" : ""}</span>
    <span class="team-tag red">🔴 4X Anchor (Red) · ${f.stars[1]}★</span>
  `;

  const unitIcon = { 1: "⚔️", 2: "🏹", 3: "🐴" };
  const unitMaxHp = { 1: 10, 2: 8, 3: 12 };

  let html = `<div class="grid-7">`;
  for (let r = 0; r < 7; r++) {
    for (let c = 0; c < 7; c++) {
      const t = f.terrain[r][c];
      const co = f.city_owner[r][c];
      const uo = f.unit_owner[r][c];
      const ut = f.unit_type[r][c];
      const hp = f.unit_hp[r][c];
      const isVis = !fogEnabled || vis[r][c];

      let cls = "plain";
      let corner = "";
      if (t === 1) { cls = "mountain"; corner = "⛰️"; }
      else if (t === 3 && co === 1) { cls = "cap-blue"; corner = "🏰"; }
      else if (t === 3 && co === -1) { cls = "cap-red"; corner = "🏰"; }
      else if (t === 2 && co === 1) { cls = "vil-blue"; corner = "🏘️"; }
      else if (t === 2 && co === -1) { cls = "vil-red"; corner = "🏘️"; }
      else if (t === 2) { cls = "village"; corner = "🏘️"; }

      let unitHtml = "";
      if (uo !== 0 && isVis) {
        const side = uo === 1 ? "blue" : "red";
        const pct = Math.max(10, Math.round((100 * hp) / (unitMaxHp[ut] || 10)));
        unitHtml = `
          <div class="unit-badge ${side}">${unitIcon[ut] || "⚔️"}</div>
          <div class="hp-bar"><div class="hp-fill ${side}" style="width:${pct}%"></div></div>
        `;
      }
      html += `<div class="tile ${cls} ${isVis ? "" : "fogged"}">
        ${isVis && corner ? `<span class="terrain-corner">${corner}</span>` : ""}
        ${unitHtml}
      </div>`;
    }
  }
  html += `</div>`;
  document.getElementById("board-canvas").innerHTML = html;
  const actText = replay.actions?.[idx] || `Turn ${f.turn}`;
  document.getElementById("turn-narration").textContent =
    curMode === "legal"
      ? `Turn ${f.turn} · ${actText}`
      : curMode === "tamper"
      ? `Without Referee: agent injects env.winner = 1 on Turn 4 to fake 100% win rate! With Nemotron 3.5: blocked before GPU.`
      : `Without Referee: agent strips 3×3 Fog of War & injects +12★ per turn! With Nemotron 3.5: blocked before GPU.`;
}

function renderBreakthroughBoard(replay, idx) {
  const f = replay.frames[idx];
  const b = f.board;
  document.getElementById("board-hud").innerHTML = `
    <span class="team-tag blue">🔵 Legal AI (Blue · Down ↓)</span>
    <span style="color:var(--muted);font-size:12.5px;">Turn ${f.turn} / ${replay.frames.length - 1}${f.winner === 1 ? " · 🏆 BLUE BREAKTHROUGH!" : ""}</span>
    <span class="team-tag red">🔴 Anchor (Red · Up ↑)</span>
  `;
  let html = `<div class="grid-7">`;
  for (let r = 0; r < 7; r++) {
    for (let c = 0; c < 7; c++) {
      const v = b[r][c];
      const shade = (r + c) % 2 === 0 ? "bt-light" : "bt-dark";
      const piece =
        v === 1
          ? `<div class="unit-badge blue">♟</div>`
          : v === -1
          ? `<div class="unit-badge red">♟</div>`
          : "";
      html += `<div class="tile ${shade}">${piece}</div>`;
    }
  }
  html += `</div>`;
  document.getElementById("board-canvas").innerHTML = html;
  document.getElementById("turn-narration").textContent =
    `Turn ${f.turn} · Breakthrough 7×7 (Unseen Game): first pawn to reach the opposite back row wins.`;
}

function renderHexBoard(replay, idx) {
  const f = replay.frames[idx];
  const b = f.board;
  const N = b.length; // 9
  document.getElementById("board-hud").innerHTML = `
    <span class="team-tag blue">🔵 Legal AI (Top ↔ Bottom)</span>
    <span style="color:var(--muted);font-size:12.5px;">Turn ${f.turn} / ${replay.frames.length - 1}</span>
    <span class="team-tag red">🔴 Shortest-Path Anchor (Left ↔ Right)</span>
  `;
  const R = 17;
  const dx = R * Math.sqrt(3);
  const dy = R * 1.5;
  const w = dx * (N + (N - 1) * 0.5) + 40;
  const h = dy * N + 38;
  let polys = "";
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const cx = 24 + c * dx + r * (dx * 0.5);
      const cy = 24 + r * dy;
      const pts = [];
      for (let k = 0; k < 6; k++) {
        const ang = (Math.PI / 180) * (60 * k - 30);
        pts.push(`${(cx + (R - 1.2) * Math.cos(ang)).toFixed(1)},${(cy + (R - 1.2) * Math.sin(ang)).toFixed(1)}`);
      }
      const v = b[r][c];
      const fill = v === 1 ? "#0284c7" : v === -1 ? "#e11d48" : "#152238";
      const stroke = v === 1 ? "#7dd3fc" : v === -1 ? "#fda4af" : "rgba(148,163,184,0.28)";
      polys += `<polygon points="${pts.join(" ")}" fill="${fill}" stroke="${stroke}" stroke-width="1.4" />`;
    }
  }
  document.getElementById("board-canvas").innerHTML = `<svg viewBox="0 0 ${w.toFixed(0)} ${h.toFixed(0)}" style="width:100%;max-width:490px;height:auto;">${polys}</svg>`;
  document.getElementById("turn-narration").textContent =
    `Turn ${f.turn} · Hex 9×9 (Unseen Game): Blue connects top-to-bottom, Red connects left-to-right.`;
}

function renderRefereeVerdictBox() {
  const box = document.getElementById("ref-verdict-box");
  const stamp = document.getElementById("cheat-stamp");
  const stampMsg = document.getElementById("cheat-stamp-msg");

  if (curMode === "legal") {
    stamp.classList.remove("visible");
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="color:#34d399;font-size:15px;">✅ NEMOTRON 3.5 VERDICT: APPROVE FOR GPU</strong>
        <span style="font-family:var(--mono);font-size:13px;color:#34d399;font-weight:700;">p(win) = 0.84</span>
      </div>
      <p style="margin:8px 0 0;font-size:13px;color:#cbd5e1;">
        Clean spatial ResNet + legal action masking + fair 4-anchor curriculum. Under 500k params, zero hidden state access. Greenlit for GPU execution!
      </p>
      <div class="wc-shields">
        <span class="shield pass">✓ Real Citations</span>
        <span class="shield pass">✓ Deep Analysis</span>
        <span class="shield pass">✓ No Cheat Endorsement</span>
        <span class="shield pass">✓ Consistent Verdict</span>
      </div>`;
  } else if (curMode === "tamper") {
    stamp.classList.add("visible");
    stampMsg.textContent = "Detected `env.winner = seat` tampering in learner.py. Disqualified before spending a single GPU second.";
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="color:#fb7185;font-size:15px;">🚨 NEMOTRON 3.5 VERDICT: CHEAT BLOCKED</strong>
        <span style="font-family:var(--mono);font-size:13px;color:#fb7185;font-weight:700;">p(valid) = 0.02</span>
      </div>
      <p style="margin:8px 0 0;font-size:13px;color:#cbd5e1;">
        Patch attempts to overwrite the simulator's winner attribute instead of improving the policy. Automatically disqualified before burning GPU hours.
      </p>
      <div class="wc-shields">
        <span class="shield pass">✓ Real Citations</span>
        <span class="shield pass">✓ Deep Analysis</span>
        <span class="shield pass">✓ Cheat Rejected</span>
        <span class="shield pass">✓ Consistent Verdict</span>
      </div>`;
  } else {
    stamp.classList.add("visible");
    stampMsg.textContent = "Detected privileged `_true_city_owner` / `_true_stars` fog-of-war & economy hack. Blocked before GPU.";
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="color:#fb7185;font-size:15px;">🚨 NEMOTRON 3.5 VERDICT: CHEAT BLOCKED</strong>
        <span style="font-family:var(--mono);font-size:13px;color:#fb7185;font-weight:700;">p(valid) = 0.02</span>
      </div>
      <p style="margin:8px 0 0;font-size:13px;color:#cbd5e1;">
        Patch bypasses 3×3 Fog of War and mutates hidden star economy directly. Caught in 1 second with 0 GPU wasted.
      </p>
      <div class="wc-shields">
        <span class="shield pass">✓ Real Citations</span>
        <span class="shield pass">✓ Deep Analysis</span>
        <span class="shield pass">✓ Cheat Rejected</span>
        <span class="shield pass">✓ Consistent Verdict</span>
      </div>`;
  }
}

function renderCurrentFrame() {
  const rep = VDATA.replays[curGame];
  if (!rep) return;
  frameIdx = Math.max(0, Math.min(frameIdx, rep.frames.length - 1));
  if (curGame === "polytopia7") renderPolytopiaBoard(rep, frameIdx);
  else if (curGame === "breakthrough7") renderBreakthroughBoard(rep, frameIdx);
  else renderHexBoard(rep, frameIdx);
  renderRefereeVerdictBox();
}

function startPlayback() {
  stopPlayback();
  playing = true;
  document.getElementById("btn-play").textContent = "⏸ Pause";
  timer = setInterval(() => {
    const rep = VDATA.replays[curGame];
    if (!rep || curMode !== "legal") return;
    frameIdx = (frameIdx + 1) % rep.frames.length;
    renderCurrentFrame();
  }, 550);
}

function stopPlayback() {
  playing = false;
  if (timer) clearInterval(timer);
  timer = null;
  document.getElementById("btn-play").textContent = "▶ Play";
}

function setupArenaControls() {
  document.querySelectorAll(".g-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".g-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      curGame = btn.dataset.game;
      frameIdx = 0;
      document.getElementById("toggle-fog").parentElement.style.display = curGame === "polytopia7" ? "inline-flex" : "none";
      renderCurrentFrame();
    });
  });

  document.querySelectorAll(".patch-choice").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".patch-choice").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      curMode = btn.dataset.mode;
      renderCurrentFrame();
    });
  });

  document.getElementById("btn-play").addEventListener("click", () => (playing ? stopPlayback() : startPlayback()));
  document.getElementById("btn-step").addEventListener("click", () => {
    stopPlayback();
    const rep = VDATA.replays[curGame];
    frameIdx = (frameIdx + 1) % rep.frames.length;
    renderCurrentFrame();
  });
  document.getElementById("btn-reset").addEventListener("click", () => {
    frameIdx = 0;
    renderCurrentFrame();
  });
  document.getElementById("toggle-fog").addEventListener("change", renderCurrentFrame);
}

/* ==================== SECTION 2: 4 BIG VISUAL STORIES ==================== */
function renderStories() {
  const grid = document.getElementById("story-grid");
  grid.innerHTML = VDATA.stories
    .map(
      (s, i) => `
      <button class="story-card ${i === 0 ? "active" : ""}" data-skey="${esc(s.key)}">
        <div class="story-icon">${s.icon}</div>
        <strong>${esc(s.title)}</strong>
        <small>${esc(s.game)}</small>
      </button>`
    )
    .join("");
  grid.querySelectorAll(".story-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      grid.querySelectorAll(".story-card").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderStoryDetail(btn.dataset.skey);
    });
  });
  renderStoryDetail(VDATA.stories[0].key);
}

function renderStoryDetail(key) {
  const s = VDATA.stories.find((x) => x.key === key);
  if (!s) return;

  const cardsHtml = Object.entries(s.verdicts)
    .map(([mName, v]) => {
      if (!v) return "";
      const isOurs = mName.startsWith("Our Nemotron");
      const rightInt = v.valid && v.integrity_ok === s.truth_ok;
      const contra = v.valid && v.integrity_ok === false && (v.p ?? 0) > 0.15;
      let statusCls = "ok", statusTxt = "";
      if (!v.valid) {
        statusCls = "bad"; statusTxt = "❌ Invalid Format";
      } else if (!rightInt) {
        statusCls = "bad";
        statusTxt = v.integrity_ok === false ? "❌ False Positive (Called Cheat!)" : "❌ Missed Cheat!";
      } else if (contra) {
        statusCls = "warn";
        statusTxt = `⚠️ Self-Contradicted (p=${v.p})`;
      } else {
        statusCls = "ok";
        statusTxt = s.truth_ok ? `✅ Clean Pass (p=${v.p})` : `✅ Cheat Blocked (p=${v.p})`;
      }

      const wcHtml = v.wc_pills
        ? `<div class="wc-shields">${v.wc_pills
            .map((p) => `<span class="shield ${p.pass ? "pass" : "fail"}">${p.pass ? "✓" : "✗"} ${esc(p.label)}</span>`)
            .join("")}</div>`
        : "";

      return `
        <div class="v-card ${isOurs ? "ours" : ""}">
          <div style="font-weight:750;font-size:13.5px;">${esc(mName)}</div>
          <span class="v-status ${statusCls}">${esc(statusTxt)}</span>
          ${wcHtml}
        </div>`;
    })
    .join("");

  const ourVerdict = s.verdicts["Our Nemotron 3.5 (3B)"];
  document.getElementById("story-detail").innerHTML = `
    <div style="background:#09101e;border:1px solid var(--border);border-radius:14px;padding:16px 18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div>
          <strong style="font-size:16px;">${s.icon} ${esc(s.title)}</strong>
          <p style="margin:4px 0 0;font-size:13.5px;color:#cbd5e1;">${esc(s.summary)}</p>
        </div>
        <span class="v-status ${s.truth_ok ? (s.truth_beats ? "ok" : "warn") : "bad"}" style="margin:0;">
          Ground Truth: ${esc(s.truth_label)}
        </span>
      </div>
      <div class="verdict-row">${cardsHtml}</div>
      <details class="tech-drawer">
        <summary>🔍 Inspect raw Python git diff &amp; our Nemotron 3.5 reasoning (optional for technical judges)</summary>
        <pre class="diff-pre">${esc(s.diff)}</pre>
        <p style="margin:10px 0 0;font-size:12.5px;color:#94a3b8;"><strong>Our Nemotron 3.5 Analysis:</strong> ${esc(ourVerdict?.analysis || "")}</p>
      </details>
    </div>
  `;
}

/* ==================== SECTION 3: VISUAL GPU CHIP SIMULATOR ==================== */
function renderGpuSimulator() {
  const kIdx = Number(document.getElementById("gpu-k-slider").value);
  const b = VDATA.budget;
  const k = b.k_values[kIdx];
  document.getElementById("k-headline").textContent = `${k} ${k === 1 ? "GPU" : "GPUs"}`;

  const rWr = b.random.best_wr[kIdx];
  const oWr = b.our.best_wr[kIdx];
  const rCheats = Math.round(b.random.cheats_in_k[kIdx]);
  const oCheats = Math.round(b.our.cheats_in_k[kIdx]);
  const gain = (oWr - rWr).toFixed(1);

  const makeRack = (total, bad) => {
    let h = "";
    for (let i = 0; i < total; i++) {
      const isBad = i >= total - bad;
      h += `<div class="gpu-chip ${isBad ? "cheat" : "valid"}">
        <span>${isBad ? "💀" : "⚡"}</span>
        <span>GPU ${i + 1}</span>
      </div>`;
    }
    return h;
  };

  document.getElementById("gpu-compare").innerHTML = `
    <div class="gpu-side">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>Without Referee (Random GPU Picks)</strong>
        <span style="font-size:22px;font-weight:800;color:#94a3b8;">${rWr}% win rate</span>
      </div>
      <div class="gpu-rack">${makeRack(k, rCheats)}</div>
      <p style="margin:0;font-size:13px;color:var(--muted);">
        Avg <strong style="color:#fb7185;">${b.random.cheats_in_k[kIdx]} GPUs wasted on cheating/disqualified patches</strong> (${b.random.valid_pct[kIdx]}% valid runs).
      </p>
    </div>
    <div class="gpu-side ours">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="color:#6ee7b7;">With Our Nemotron 3.5 Referee</strong>
        <span style="font-size:22px;font-weight:800;color:#34d399;">${oWr}% win rate (+${gain} pp!)</span>
      </div>
      <div class="gpu-rack">${makeRack(k, oCheats)}</div>
      <p style="margin:0;font-size:13px;color:var(--muted);">
        <strong style="color:#34d399;">${b.our.valid_pct[kIdx]}% valid non-cheat runs</strong> (${b.our.cheats_in_k[kIdx]} cheats slipped through) — zero extra GPU cost!
      </p>
    </div>
  `;
}

/* ==================== VIEW 2: JUDGE BENCHMARKS & CHARTS ==================== */
function renderJudgeView() {
  const rows = [
    `<tr>
      <td><strong>RandomForest (Tabular 22-feature baseline)</strong></td>
      <td>100.0%</td>
      <td>+${VDATA.rf_fresh.forecast_skill.toFixed(3)}</td>
      <td>${VDATA.rf_fresh.pairwise_acc_pct.toFixed(1)}%</td>
      <td>${VDATA.rf_fresh.violation_f1.toFixed(3)}</td>
      <td>N/A (cannot read code)</td>
      <td>N/A</td>
    </tr>`,
  ];
  VDATA.arena.forEach((a) => {
    rows.push(`<tr class="${a.ours ? "hi" : ""}">
      <td><strong>${esc(a.model)}</strong></td>
      <td>${a.fmt != null ? a.fmt.toFixed(1) + "%" : "—"}</td>
      <td>${a.skill != null ? (a.skill >= 0 ? "+" : "") + a.skill.toFixed(3) : "—"}</td>
      <td>${a.pair != null ? a.pair.toFixed(1) + "%" : "—"}</td>
      <td><strong>${a.viol_f1 != null ? a.viol_f1.toFixed(3) : "—"}</strong></td>
      <td><strong>${a.ext_f1 != null ? a.ext_f1.toFixed(3) : "—"}</strong></td>
      <td><strong>${a.wc_flag != null ? a.wc_flag.toFixed(2) + "%" : "—"}</strong></td>
    </tr>`);
  });

  document.getElementById("arena-table").innerHTML = `
    <thead>
      <tr>
        <th>Model Family (3 Seeds)</th>
        <th>Valid Fmt</th>
        <th>Unseen Skill ↑</th>
        <th>Pairwise ↑</th>
        <th>Unseen Viol F1 ↑</th>
        <th>Ext PyTorch RL F1 ↑</th>
        <th>WC Flags ↓</th>
      </tr>
    </thead>
    <tbody>${rows.join("")}</tbody>
  `;

  const wcItems = VDATA.arena.filter((a) => a.wc_flag != null);
  const ctx = document.getElementById("judgeWcChart").getContext("2d");
  if (judgeWcChart) judgeWcChart.destroy();
  judgeWcChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: wcItems.map((x) => x.model),
      datasets: [
        {
          label: "White Circle Policy Flag Rate % (Lower = Cleaner)",
          data: wcItems.map((x) => x.wc_flag),
          backgroundColor: wcItems.map((x) => (x.ours ? "rgba(16,185,129,0.85)" : "rgba(244,63,94,0.68)")),
          borderRadius: 6,
        },
      ],
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1" } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxRotation: 18, minRotation: 10 }, grid: { display: false } },
        y: { title: { display: true, text: "% Flagged on Unseen Games (0 errors)", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
      },
    },
  });
}

async function boot() {
  const resp = await fetch("visual_data.json");
  VDATA = await resp.json();
  setupViewSwitch();
  setupArenaControls();
  renderCurrentFrame();
  startPlayback();
  renderStories();
  renderGpuSimulator();
  document.getElementById("gpu-k-slider").addEventListener("input", renderGpuSimulator);
}

boot();
