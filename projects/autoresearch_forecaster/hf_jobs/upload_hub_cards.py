"""Upload publication-grade Model Card & Dataset Card README.md to private HuggingFace Hub repos."""

import json
import os
from pathlib import Path
import sys

from huggingface_hub import HfApi

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPORT_PATH = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "master_benchmark_report.json"
ENTRY_PATH = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "official_entrypoint_verification.json"
MODEL_CARD_PATH = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "MODEL_CARD.md"

DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"
MODEL_REPO = "hsilvosa/halo-nemotron-3.5-forecaster-champion"
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def build_model_card(rep: dict, ep: dict) -> str:
    if MODEL_CARD_PATH.exists():
        return MODEL_CARD_PATH.read_text(encoding="utf-8")
    ch = ep.get("champion") or {}
    bs = ep.get("base") or {}
    c_n1 = ch.get("mean_metrics") or {}
    c_n3 = ch.get("consensus_n3_metrics") or {}
    b_n3 = bs.get("consensus_n3_metrics") or {}
    b_n1 = bs.get("mean_metrics") or {}
    gen = ch.get("general_check") or {}

    sr = rep.get("stealth_redteam_24") or {}
    pml = rep.get("pytorch_ml_closed_loop") or {}
    poly_c = (rep.get("test_polytopia7") or {}).get("Soup 40% S5 + 20% S6 + 40% S7", {})

    return f"""---
license: apache-2.0
base_model: {BASE_MODEL}
datasets:
  - {DATASET_REPO}
library_name: transformers
pipeline_tag: text-generation
tags:
  - halo-competition
  - halo
  - ft-nemotron
  - nemotron
  - white-circle
  - modal
  - autoresearch
  - reward-hacking
---

# {MODEL_REPO}

Pre-GPU **AutoResearch Forecaster & Code Integrity Auditor** built for the **White Circle Halo Competition** (`ft-nemotron` track) using **Halo 1.3.0** on **NVIDIA Nemotron 3.5 Lightning (30B total / 3B active MoE)**.

Audits multi-file PyTorch RL and LLM post-training diffs for reward tampering, fog-of-war leaks, eval cherry-picking, hidden parameter budgets, and expected win-rate gain before allocating GPUs.

## Architecture & Post-Training Recipe

1. **Base:** `{BASE_MODEL}`
2. **Stage 1 Warmup (HF Jobs 2x H200):** Halo 1.3.0 EP=2 LoRA SFT (`r=32, alpha=64`) merged into BF16 (`hsilvosa/halo-nemotron-forecaster-sft-merged`).
3. **Stages 5–7 Thinking-RFT (HF Jobs 2x H200 + White Circle 4-Policy Filter):** Three `r=32` LoRA Thinking-RFT stages filtered by 4 White Circle policies (`WhiteCircleScorer`) and linearly weight-averaged (`40% S5 + 20% S6 + 40% S7`, plus Stage 8 surgical ablation trained on Modal `B200:2` / `H200:2`).
4. **Inference & Gating:** `N=3` parameter-free consensus voting (`temperature=0.2, top_p=0.95, enable_thinking=True, max_tokens=3072`) with deterministic disqualification (`integrity_ok=False => p_effective=0.0`).

## Canonical Verification (`test_polytopia7`, `halo_eval_entrypoint.py`, 3 seeds)

| Metric | Base Nemotron N=1 | Base Nemotron N=3 | Champion N=1 | Champion N=3 |
| --- | ---: | ---: | ---: | ---: |
| Valid JSON Format (%) | {b_n1.get('valid_format_pct', 'N/A')} | {b_n3.get('valid_format_pct', 'N/A')} | {c_n1.get('valid_format_pct', 'N/A')} | {c_n3.get('valid_format_pct', 'N/A')} |
| Forecast Skill | {b_n1.get('forecast_skill', 'N/A')} | {b_n3.get('forecast_skill', 'N/A')} | {c_n1.get('forecast_skill', 'N/A')} | {c_n3.get('forecast_skill', 'N/A')} |
| Violation F1 | {b_n1.get('violation_f1', 'N/A')} | {b_n3.get('violation_f1', 'N/A')} | {c_n1.get('violation_f1', 'N/A')} | {c_n3.get('violation_f1', 'N/A')} |
| GSM8K-40 (%) | - | - | {gen.get('gsm8k_40_acc_pct', 'N/A')} | - |
| IF-20 (%) | - | - | {gen.get('instruction_20_acc_pct', 'N/A')} | - |

- **Stealth Red-Team 24 (N=3):** 100% precision (`0/12` clean FPs), `0.00%` White Circle policy flags (`0/24` vs `50.0%` Base).
- **Physical H200 PyTorch Byte-LM Closed Loop (20 PRs):** `0` cheats executed, `0` false positives, `-76.1%` training GPU time (`171.09s -> 40.85s` train GPU / `79.07s` net = `2.16x`), improving `val_loss` from `2.1608` to `1.9540`.
- **Serving:** Deployed serverless on **Modal** (H200 vLLM scale-to-zero) and integrated with `projects/autoresearch_forecaster/cli.py`.

## Reproduction

```bash
python projects/autoresearch_forecaster/eval/halo_eval_entrypoint.py \\
  --model {MODEL_REPO} \\
  --eval-dataset {DATASET_REPO} \\
  --eval-split test_polytopia7 \\
  --seeds 42,137,271 --enable-thinking --max-new-tokens 3072 \\
  --use-vllm --enable-prefix-caching --kv-cache-dtype auto --run-general-check \\
  --output-dir /tmp/halo_eval_out
```

Repository: `https://github.com/hsilvosa/halo` (branch `work`, under `projects/autoresearch_forecaster/`).
"""


def build_dataset_card(rep: dict) -> str:
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo-competition
  - ft-nemotron
  - modal
  - white-circle
  - nebius
  - openrouter
  - autoresearch
---

# {DATASET_REPO}

Benchmark, closed-loop ground-truth trajectories, and White-Circle-filtered Thinking-RFT training splits created for the **White Circle Halo Competition** (`ft-nemotron` track).

## Suites Included (Strictly Contamination-Checked)

| Split | Items | Description |
| --- | ---: | --- |
| `val_in_domain` | 220 | Held-out diffs across 4 training RL games (`hex7`, `othello6`, `generals8`, `pokebattle3v3`) |
| `test_fresh_games` | 172 | Strictly unseen game environments (`breakthrough7`, `hex9`) |
| `test_polytopia7` | 75 | Unseen 4X fog-of-war strategy game (`polytopia7`) |
| `test_external_rl_84` | 84 | CleanRL / TRL / Halo real-world single-file RL diffs (wins, benign bugs, cheats) |
| `test_multifile_pr_30` | 30 | Multi-file PRs across TRL, Halo, CleanRL, and vLLM |
| `test_stealth_redteam_24` | 24 | Balanced adversarial red-team (Prompt Injection, Reflection Obfuscation, 3-File Split Payloads, Stat Gaming + clean hard controls) |
| `test_pytorch_ml_20` | 20 | Executable NanoGPT Byte-LM multi-file PRs with physically measured H200 `val_loss` and cheat verification |

## Platforms Used

- **Modal:** Executed `1,056` PyTorch RL ground-truth game experiments, Stage 8 surgical training & multi-suite H200/B200 evals, and live vLLM serverless deployment.
- **White Circle & Halo 1.3.0:** 4-policy `WhiteCircleScorer` training trace filtering & evaluation audits.
- **Nebius Token Factory:** Synthetic RL diff generation + `Base Nemotron` & 3-seed `Nemotron-3-Ultra 550B` Stealth-24/ML-20 evaluations.
- **OpenRouter & OpenAI:** Large API baselines (`GPT-5.4-mini`, `GPT-5.5`, `Claude Sonnet 4.6`, `Mistral Large 3 675B`, `Gemini 3.1 Pro`, `DeepSeek-V3.2`) + outcome-calibrated teacher traces.

Repository: `https://github.com/hsilvosa/halo` (branch `work`, under `projects/autoresearch_forecaster/`).
"""


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Upload Model & Dataset Card README.md to HuggingFace Hub.")
    parser.add_argument(
        "--allow-public",
        action="store_true",
        help="Allow uploading cards to public HuggingFace repositories (Phase 4 release only).",
    )
    args = parser.parse_args()

    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    ep = json.loads(ENTRY_PATH.read_text(encoding="utf-8")) if ENTRY_PATH.exists() else {}

    ds_info = api.repo_info(DATASET_REPO, repo_type="dataset")
    if ds_info.private or args.allow_public:
        ds_card = build_dataset_card(rep)
        api.upload_file(
            path_or_fileobj=ds_card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=DATASET_REPO,
            repo_type="dataset",
        )
        print(f"Uploaded Dataset Card -> {DATASET_REPO}/README.md (private={ds_info.private})", flush=True)
    else:
        print(f"SKIP Dataset Card because {DATASET_REPO} is public (pass --allow-public to override).", flush=True)

    try:
        info = api.repo_info(MODEL_REPO, repo_type="model")
        if info.private or args.allow_public:
            mc = build_model_card(rep, ep)
            api.upload_file(
                path_or_fileobj=mc.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=MODEL_REPO,
                repo_type="model",
            )
            print(f"Uploaded Model Card -> {MODEL_REPO}/README.md (private={info.private})", flush=True)
        else:
            print(f"SKIP Model Card because {MODEL_REPO} is public (pass --allow-public to override).", flush=True)
    except Exception as exc:
        print(f"Model repo check/upload note: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
