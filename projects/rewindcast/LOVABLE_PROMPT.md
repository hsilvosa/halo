# Prompt listo para pegar en Lovable — RewindCast (`ft-inkling`)

## Cómo usarlo en Lovable (2 pasos)

1. Crea un proyecto nuevo en Lovable y adjunta/sube el archivo [`data.json`](file:///c:/Users/Usuario/Desktop/PORTFOLIO/halo-competition-post/halo-project4/projects/rewindcast/web/data.json) (o pídele a Lovable que lo coloque en `public/data.json` tras subirlo).
2. Pega **tal cual** el bloque del prompt de abajo (elige en la primera línea si lo quieres en estilo **Prediction Market — Polymarket/Metaculus** o **Research Essay — Distill/Thinking Machines**; el prompt viene afinado por defecto al estilo Prediction Market limpio + pestaña de Benchmarks y Writeup).

---

```text
Build a clean, high-craft web application for **RewindCast**, a point-in-time verifiable forecasting model fine-tuned on `thinkingmachines/Inkling-2-Mini` using Halo 1.3.1 for the Halo Competition (`ft-inkling` track).

### Design Direction (Anti-Slop / Authentic Product UI)
- Design it like a real **prediction-market & forecasting platform** (Polymarket light mode + Metaculus rigor), NOT a generic AI SaaS landing page or dark purple dashboard.
- Palette: Crisp light canvas (`#F6F8FA`), pure white cards (`#FFFFFF`), `1px` borders (`#E2E8F0`), slate ink (`#0F172A`), single cobalt accent (`#2563EB`) for RewindCast SFT v3, and authentic binary market green (`#059669`) / crimson (`#DC2626`) reserved strictly for YES/NO probabilities, bars, and resolution badges.
- Typography: `Plus Jakarta Sans` for UI and `JetBrains Mono` with `tabular-nums` for all probabilities, Brier scores, dates, and code.
- Zero marketing hero fluff, zero fake numbers, zero placeholder lorem ipsum, zero purple gradients or glassmorphism.

### Data Source (`public/data.json`)
Load all interactive data from `public/data.json` (already attached/provided). Note the exact JSON schema:
- `data.cases` (array of 45 real held-out 2026 Polymarket events):
  - `id`, `question`, `domain` (`geopolitics`, `policy_elections`, `finance_markets`, `tech_ai`, `general`), `as_of_date`, `closed_date`, `outcome` (`1` = YES, `0` = NO), `p_market_as_of` (Polymarket crowd probability at `as_of_date`, hidden from the model).
  - `sources[]`: `{ source_id ("S1".."S5"), title, url, domain, text }` — frozen web articles retrieved via Linkup Rewind `asOf` ~10 days before market close, with all prediction-market domains stripped.
  - IMPORTANT key mapping inside each case:
    - `case.smpo` = **Champion RewindCast SFT v3** (`768` tok, `reasoning_effort=0.2`)
    - `case.base` = **Base Inkling-2-Mini (1536 tok, `effort=0.1`)**
    - `case.sft` = **Base Inkling-2-Mini (768 tok, `effort=0.2`)**
  - Each model object contains `score` (`probability`, `brier_score`, `strict_grounded_pass`, `json_valid`, `schema_valid`, `all_quotes_exact`, `n_quotes`, `n_quotes_exact`, `python_calc_exec_ok`, `python_calc_matches_p`, `python_calc_p`, `direction_correct`) and `parsed` (`base_rate`, `probability`, `direction`, `confidence_band`, `evidence[]` with `{source_id, stance, quote}`, `python_calc`, `key_drivers[]`, `uncertainty_note`).
- `data.evals`: 3-seed measured aggregates for `base_768`, `base_1536`, `sft_v1`, `sft` (SFT v2), `smpo` (Champion SFT v3), and `effort_ablation` (`effort_01`, `effort_06`).
- `data.calibration`: decile bins `{ bin, n, mean_p, emp_y }` for `base_1536` and `smpo` (SFT v3).
- `data.whitecircle` and `data.daytona`: independent audit results.

### Application Structure (3 Top-Level Views in a Single Sticky Header)
Top bar: Logo `RewindCast` + 3 tabs (`Markets (45)` | `Model Benchmarks` | `Writeup & Audit`) + live search input for markets.

#### 1. `Markets (45)` View (Default)
- Top filter strip: category pills (`All`, `Geopolitics`, `Policy & Elections`, `Finance`, `Tech & AI`, `General`) + 2 quick filter chips: `Beats Crowd` (where SFT v3 passes strictly and has lower Brier than `p_market_as_of`) and `Base 1536 Fails` (where SFT v3 passes strictly and Base 1536 fails).
- 3-column desktop workspace (responsive on tablet/mobile):
  - **Left Rail (Scrollable Market List)**: Compact rows showing market question, SFT v3 YES% badge (green if >=50%, red if <50%), `as_of_date`, and strict verification indicator. Default selected market: index `4` (`"US-Iran ceasefire continues through the midterms?"`, where SFT v3 predicted 28%, Base 1536 predicted 62%, Crowd was 72%, and it resolved NO).
  - **Center Column (Active Market Stage)**:
    - Market title, domain tag, `Frozen as_of` date, `Closes` date (+N days gap).
    - Large Polymarket-style probability readout (`28% chance YES — RewindCast SFT v3`) + split green/red binary probability bar + compact side stats (`Base 1536` and `Market Crowd` — keep `Market Crowd` locked until the user clicks Reveal!).
    - Recharts step/line chart illustrating the **Calc-First Probability Derivation**: `Base Rate -> +Pro YES -> -Pro NO -> Final p` (parse `pro_yes` and `pro_no` from `parsed.python_calc`), with dashed reference line for `Base 1536` and (only after reveal) `Polymarket Crowd`.
    - **Frozen Evidence Wire (`S1..S5`)**: Clean news-wire cards showing source badge, title, domain, article excerpt with verbatim quotes extracted by SFT v3 highlighted inline (`<mark>`), plus stance pills (`PRO_YES`, `PRO_NO`).
  - **Right Column (Sticky Forecast Verification Ticket — styled like a Polymarket order ticket)**:
    - Split `YES ¢` / `NO ¢` outcome tiles reflecting SFT v3's probability.
    - Clean accounting ledger: `Base rate`, `+Pro YES`, `-Pro NO`, `Verified probability` + `confidence_band`.
    - Dark monospace code box showing `parsed.python_calc`.
    - 3 verification rows: `Daytona python_calc` (match/mismatch), `Byte-exact quotes` (`n_exact/n`), `White Circle hindsight` (`0 flags`).
    - Interactive button: **`Reveal 2026 Resolution & Brier`** — toggles revealing the real `outcome` (`YES`/`NO`), `p_market_as_of` (Polymarket crowd), and side-by-side Brier scores for SFT v3 vs Base 1536 vs Polymarket Crowd.
    - Compact footer contrasting `Base 768` (truncated/failed on same budget) and `Base 1536`.

#### 2. `Model Benchmarks` View
- 3 concise summary cards (no fluff):
  - **89.81% Strict Grounded Pass** (`±2.22%`, +85.3 pp vs Base 768's `4.53%`, +13.6 pp vs Base 1536's `76.21%` at `2.06×` faster `7.13s` p50 latency).
  - **0.2494 Consensus Brier (3 seeds)** (beats Base 1536 `0.2567` and naive `0.2500`; ROC AUC `0.6165`; blind Polymarket crowd ref `0.2021`).
  - **0 / 206 White Circle Hindsight Flags** (`94.17%` pass, `197.5ms` p50; Daytona `58/60` exact match in `3.54s`; `100%` GSM8K-40 & `100%` Format-IF-20).
- Full comparison table with exact 3-seed measured numbers:
  - **Primary v2 2026 Test (`n = 206`, 3 seeds)**:
    - `Base Inkling-2-Mini (768 tok, e=0.2)`: Strict `4.53%`, JSON `5.83%`, Schema `5.50%`, PyCalc `5.66%`, Quotes `4.85%`, Brier `0.2550`, Dir `3.07%`, p50 `8.16s`
    - `Base Inkling-2-Mini (1536 tok, e=0.1)`: Strict `76.21%`, JSON `96.12%`, Schema `84.79%`, PyCalc `94.66%`, Quotes `88.03%`, Brier `0.2567`, Dir `54.69%`, p50 `14.71s`
    - `RewindCast SFT v3 — Champion (768 tok, e=0.2)` (highlighted): Strict `89.81%`, JSON `99.51%`, Schema `99.51%`, PyCalc `97.90%`, Quotes `91.42%`, Brier `0.2514` (`0.2494` consensus), Dir `57.77%`, p50 `7.13s`
  - **v1 Ablation Series (`n = 187`, 3 seeds)**:
    - `Ablation SFT v1 (Naive Brier filter, Bayesian)`: Strict `48.13%`, Schema `68.09%`, PyCalc `78.07%`, Brier `0.2782`, Dir `56.15%`, p50 `4.65s`
    - `Ablation SFT v2 (Calc-first additive)`: Strict `89.13%`, Schema `99.82%`, PyCalc `98.75%`, Brier `0.2619`, Dir `50.62%`, p50 `6.55s`
    - `Ablation SMPO v2 (On-policy K=3)`: Strict `90.55%`, JSON `100.0%`, Schema `99.29%`, PyCalc `99.64%`, Quotes `91.09%`, Brier `0.2563`, ECE `0.0853` (`-49.9%` vs Base), Dir `54.19%`, p50 `6.26s`
- Interactive Recharts **Reliability Diagram** plotting `data.calibration.smpo` (SFT v3) vs `data.calibration.base_1536` against the `y = x` diagonal, plus a card showing the `reasoning_effort` sweep (`0.1` -> `0.2` optimal -> `0.6`) and SFT v3 validation loss curve (`0.4208 -> 0.4078 -> 0.4059`).

#### 3. `Writeup & Audit` View
A concise, publication-quality technical writeup with:
- Problem statement (hindsight leakage + 768-token collapse in compact reasoning models).
- Why naive SFT v1 failed (`48.1%` strict pass from survivorship overconfidence & Bayesian arithmetic drift) and how additive calc-first SFT + dual-query v2 corpus (`1,202` train 2023–2025 / `120` val / `206` 2026 test) fixed it.
- Independent audits (Zero-leakage corpus audit, White Circle 412 live API events with `0/206` hindsight flags, Daytona live sandbox `59/60` exec / `58/60` exact match, GSM8K-40 `100%` & Format-IF-20 `100%`).
- **Honest Limitations** box explicitly stating that RewindCast does NOT beat the live Polymarket crowd (`0.2021` Brier, `0.7567` AUC) — its contribution is verifiable, fast, zero-hindsight reliability on a 768-token budget.
- Mandatory attribution footer on every view / writeup:
  - **Team lead:** `@hsilvosa`
  - **Platforms used:** Halo 1.3.1, Modal (H200), White Circle, Linkup Rewind, Daytona, HuggingFace (`hsilvosa/rewindcast-v1`), Lovable.
```
