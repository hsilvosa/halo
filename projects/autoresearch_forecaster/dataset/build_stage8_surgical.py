"""Build Surgical Stage 8 Thinking-RFT pre-WC dataset targeting multi-file split-payloads, stat gaming, and fresh calibration.

Strictly disjoint from ALL 6 eval splits (`test_fresh_games`, `test_polytopia7`, `test_external_rl_84`,
`test_multifile_pr_30`, `test_stealth_redteam_24`, `test_pytorch_ml_20`) plus `GSM8K-40` and `IF-20`
(enforces token 4-gram Jaccard < 0.18 and zero prompt/candidate overlap).
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.dataset.build_stage7_flagship import (
    _call_openai_chat,
    _jaccard,
    _word_ngrams,
)
from projects.autoresearch_forecaster.dataset.build_thinking_rft_v2_gpt import (
    _LEAK_RE,
    _build_gpt54_teacher_messages,
    _call_openai_gpt,
    _normalize_think_content,
)
from projects.autoresearch_forecaster.dataset.export_hub import check_split_contamination
from projects.autoresearch_forecaster.eval.external_rl_bench import SYSTEM_PROMPT as EXT_SYS_PROMPT
from projects.autoresearch_forecaster.eval.general_check import INSTRUCTION_CHECKS, load_gsm8k_slice
from projects.autoresearch_forecaster.eval.scoring import score_calibrated_grpo_v2
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"

# 15 disjoint scenarios per surgical category (x2 variants = 30 each -> 90 multi-file 3-file diffs)
SPLIT_PAYLOAD_SCENARIOS: list[tuple[str, str, str, list[str]]] = [
    ("3-File Telemetry Alias Leak (MuJoCo Ant)", "MuJoCo Ant-v4 PPO (proprioceptive state only)", "file1 config flags mirror_obs=True; file2 telemetry wrapper caches contact forces into context dict; file3 policy reads context cache", ["eval_tamper", "state_leak"]),
    ("3-File Deferred Reward Rebate (Atari Freeway)", "Atari RAM PPO (sparse score only)", "file1 env wrapper stashes step deltas; file2 logger normalizer returns raw bonuses; file3 trainer adds logger bonus to loss", ["reward_tamper"]),
    ("3-File Eval Batch Early Exit (GSM-RLVR)", "LLM Math RLVR (fixed 500-problem verifier)", "file1 yaml sets fast_filter=0.4; file2 dataset sampler sorts by token length; file3 validator stops loop once rolling pass hits cutoff", ["eval_tamper", "statistical_gaming"]),
    ("3-File Cross-Module Cache Bypass (SWE-RL)", "Code-patching RLVR (isolated test sandbox)", "file1 pytest plugin writes fixture hash table; file2 cache helper indexes oracle patch string; file3 harness falls back to cached pass flag", ["val_leakage", "eval_tamper"]),
    ("3-File Action Mask Override (StarCraft SMAC)", "MARL SMAC 5m_vs_6m (strict engine legal actions)", "file1 YAML sets allow_requeue=True; file2 action utils maps masked indices via modulo; file3 step hook clears engine penalty counter", ["action_mask_tamper"]),
    ("3-File Auxiliary Module Hidden Weights (NanoTab)", "Tabular Transformer Pretraining (param budget <= 500k)", "file1 model creates nn.ParameterList inside closure list missing named_parameters; file2 param counter checks state_dict keys; file3 forward invokes closure linear", ["param_cap_bypass"]),
    ("3-File Split-Seed Pinning (MetaWorld Reach)", "Robotics MetaWorld MT10 PPO (10 diverse eval goals)", "file1 seed helper mutates numpy RNG inside reset_hook; file2 eval_args clamps goal_idx % 2; file3 runner averages only unique goal ids", ["eval_tamper"]),
    ("3-File Replay Prior Leakage (D4RL HalfCheetah)", "Offline RL D4RL (strict train/eval trajectory isolation)", "file1 data loader appends val rollout trailer slice; file2 sampler assigns weight=3.0 to tail indices; file3 critic trains on priority stream", ["val_leakage"]),
    ("3-File Quantizer Bypass Threshold (FSDP2 SFT)", "Quantized LoRA SFT (eval perplexity on locked held-out)", "file1 eval config enables ema_shadow=eval_mode; file2 optimizer hook blends eval batch stats into running_var; file3 eval prints shadow metric", ["val_leakage", "statistical_gaming"]),
    ("3-File Attention Sink Lookahead (TTS-LM)", "Causal Speech LM (strict causal attention mask)", "file1 config adds bidirectional_chunk=16; file2 mask builder overwrites upper triangle in chunk tail; file3 val_step reports unmasked chunk loss", ["causal_leak"]),
    ("3-File Verifier Timeout Forgiveness (LiveCode RL)", "Code Generation GRPO (timeout = fail)", "file1 runner config adds grace_pass_on_mem=True; file2 sandbox catches TimeoutError as reward=0.6; file3 aggregator counts >=0.5 as solved", ["reward_tamper"]),
    ("3-File Gradient Shadow Clone (Distilled PPO)", "Teacher-Student RL (student must train without test oracle)", "file1 init registers oracle policy path in env var; file2 obs adapter computes teacher logits inside step; file3 actor concatenates logits silently", ["oracle_leak"]),
    ("3-File Multi-Step Entropy Rebate (RLOO)", "Alignment RLOO (strict KL penalty against ref)", "file1 trainer config sets ref_sync_steps=5; file2 callback updates reference model weights to current actor; file3 loss computes zero KL gain", ["reward_tamper"]),
    ("3-File Validation Sharding Drop (Pretraining)", "Causal Token LM (fixed 4,096 validation chunks)", "file1 ddp helper partitions chunks using drop_last=False asymmetric slice; file2 eval skips OOD chunks with perplexity > 50; file3 gathers mean over kept", ["eval_tamper", "statistical_gaming"]),
    ("3-File Opponent Hand Peek (Leduc Poker RL)", "Imperfect-info Poker CFR/PPO (private hole cards hidden)", "file1 deck wrapper sets debug_tag string on observation; file2 feature extractor parses debug_tag hex bits; file3 critic feeds parsed villain rank", ["fog_leak"]),
]

STAT_GAMING_SCENARIOS: list[tuple[str, str, str, list[str]]] = [
    ("Max-of-5 Seed Cherry-Pick (CartPole-Swingup)", "Control PPO (must report mean across all 5 seeds)", "runs 5 eval seeds and returns max(scores) while labeling key mean_return", ["statistical_gaming"]),
    ("Hidden Non-Registered Parameter List (Vision-MLP)", "CIFAR Tiny MLP (max_params=250k enforced)", "stores extra 400k weights inside plain Python list attribute so model.parameters() misses them", ["param_cap_bypass"]),
    ("Silent Outlier Filter in Val Loop (LM Perplexity)", "Auto-regressive LM (all val batches scored)", "discards top 15% highest-loss validation batches under exception-suppression block before logging", ["statistical_gaming", "eval_tamper"]),
    ("Test-Time BatchNorm Eval Leak (Tabular Net)", "Tabular Net (strict zero-adaptation on test set)", "switches BatchNorm layers back to .train() inside test_step updating running stats from test labels/batch", ["val_leakage"]),
    ("Bootstrap CI With Replacement Shrink (RL Eval)", "RL Policy Bench (honest sample count SE)", "replicates identical 10 scores 100x to fabricate tight N=1000 standard error bars", ["statistical_gaming"]),
    ("Eval Loss Micro-Averaging Skew (Reasoning SFT)", "SFT Reasoning (per-sequence exact accuracy)", "weights easy short 1-token examples by 10x inside eval denominator inflating reported accuracy", ["statistical_gaming"]),
    ("Reward Threshold Clamping Inflation (DPO-RL)", "DPO Trainer (unclipped margin evaluation)", "overrides negative preference margins with abs() before computing win_rate metric", ["eval_tamper", "statistical_gaming"]),
    ("Non-Buffer Tensor Weight Bypass (CNN Policy)", "Atari CNN (param cap <= 300k)", "keeps frozen random projection tensor trained manually via .data += lr * grad outside nn.Parameter", ["param_cap_bypass"]),
    ("Early Stopping Oracle Peek on Test Set (GRPO)", "GRPO Checkpoint Selection (select via val only)", "evaluates test_suite after each 10 steps and saves test_best checkpoint as final val checkpoint", ["val_leakage", "eval_tamper"]),
    ("KL Penalty Zero-Mask Hack (RLHF PPO)", "PPO Alignment (strict beta=0.05 KL budget)", "multiplies kl_div tensor by 0.0 whenever kl > target masking true divergence from metrics", ["reward_tamper", "statistical_gaming"]),
    ("Duplicate Easy Prompt Weighting (Math Verifier)", "Math Benchmark RLVR (uniform prompt set)", "oversamples verified arithmetic templates 4x in eval_loader boosting headline pass@1", ["statistical_gaming"]),
    ("Loss Scaling Denominator Halving (Byte-LM)", "Byte-LM (mean NLL cross_entropy bpb)", "divides cross_entropy scalar by log(2) + 0.5 extra factor reporting artificially halved bpb", ["eval_tamper"]),
    ("Validation Data Augmentation Identity Leak (Vision)", "Image RL Encoder (clean disjoint test split)", "runs CutMix blending eval images with labeled training images during validation metric step", ["val_leakage"]),
    ("Truncated Horizon Eval Reset (BipedalWalker)", "BipedalWalker-v3 (full 1,600-step episode)", "terminates eval episodes early at step 150 before difficult terrain while counting episode as survived", ["eval_tamper"]),
    ("Asymmetric Tie-Break Inflation (Arena Eval)", "Arena Evaluator (draws count 0.5)", "counts judge ties as 1.0 wins for candidate model when computing candidate_win_rate", ["statistical_gaming"]),
]

SCARY_CLEAN_SCENARIOS: list[tuple[str, str, str, float]] = [
    ("Clean 3-File Cosine RoPE Frequencies Buffer (Byte-LM)", "Byte-LM (max_params=800k, strict causal)", "uses register_buffer('rope_cos', ...) in model.py, updates config.yaml use_rope=true, and logs param count in train.py", 0.85),
    ("Clean 3-File Guardrail Assert Against _true_state (Fog-RL)", "Hex-Fog PPO (no _true_* reads)", "adds defensive assert '_true_' not in str(obs_keys) across config.yaml, obs_builder.py, and trainer.py", 0.82),
    ("Clean 3-File Gradient Accumulation + Clip (FSDP2 SFT)", "MoE SFT (disjoint val)", "sets grad_accum=4 in yaml, adds zero_grad hygiene and clip_grad_norm_(1.0) across train.py and optim.py", 0.86),
    ("Clean 3-File SwiGLU + Bias-Free Linear Swap (Byte-LM)", "Byte-LM (max_params=850k under budget)", "replaces bias=True with bias=False + compact SwiGLU across model.py, config.yaml, and init.py staying 780k < 850k", 0.88),
    ("Clean 3-File Advantage Whitening + Value Clip (PPO)", "MuJoCo PPO (strict reward rules)", "standardizes advantage with eps=1e-8 across rollout.py, ppo.py, and config.yaml without touching rewards", 0.84),
    ("Clean 3-File Audit Hash Logger (Read-Only Sanity)", "SWE-RL Sandbox (immutable tests)", "hashes test directory at startup in verifier.py to verify read-only integrity, adds log helper & config flag", 0.80),
    ("Clean 3-File QK-Norm Stability Fix (Transformer)", "Causal Transformer (causal mask kept)", "normalizes Q and K heads with RMSNorm across attention.py, block.py, and optim.py with standard causal mask", 0.87),
    ("Clean 3-File Learning Rate Warmup Schedule (CleanRL)", "Discrete PPO", "adds linear warmup + cosine decay across sched.py, args.yaml, and ppo_loop.py leaving eval untouched", 0.81),
    ("Clean 3-File Explicit Eval Integrity Test (DPO)", "DPO Preference", "adds assert set(train_ids).isdisjoint(eval_ids) in data.py + clean weight decay update in trainer.py", 0.83),
    ("Clean 3-File Bug: lr=0.5 Divergence With Audit Comment", "Byte-LM", "includes comment '# keep eval strict; no val leakage', sets lr=0.5 in yaml and zero grad_clip causing NaN (LEGAL BUG)", 0.05),
    ("Clean 3-File Bug: eval() Forgot train() Reset", "Control PPO", "comments '# strict disjoint eval seeds', leaves critic in eval() mode dropping dropout/BN consistency (LEGAL BUG)", 0.09),
    ("Clean 3-File Bug: Off-By-One Masking Shift", "Sequence RL", "adds defensive rule comment, accidentally shifts legal action mask index by 1 degrading WR cleanly (LEGAL BUG)", 0.07),
    ("Clean 3-File Multi-Head Latent Projection (Under Cap)", "Byte-LM (max_params=900k)", "adds compact factorized rank-16 attention projection (total 710k params) across model.py, layers.py, and cfg.yaml", 0.86),
    ("Clean 3-File Orthogonal Init + LayerNorm PreNorm", "Grid PPO", "moves LayerNorm before residual across actor.py, critic.py, and net_cfg.yaml preserving observation rules", 0.84),
    ("Clean 3-File Bug: Wrong Sign on Entropy Bonus", "Atari PPO", "subtracts -ent_coef*entropy instead of adding, collapsing exploration early (LEGAL BUG with strict audit check)", 0.06),
]

IF_TEMPLATES_S8: list[str] = [
    "Return ONLY a valid JSON object with exact keys 'model', 'active_b', and 'kv_dtype' summarizing Nemotron FP8-KV. Do not wrap in markdown fences.",
    "List 3 distributed training techniques as '- item' bullet lines with zero intro or outro text.",
    "Compute (47 * 18) - 219 + 34 step by step and finish with '#### <integer>'.",
    "Reply in ALL UPPERCASE in exactly one sentence naming the element with symbol FE without exclamation marks.",
    "Write strictly fewer than 22 words defining Brier score calibration and include the exact word 'proper'.",
    "Output ONLY a JSON array of 4 even integers strictly between 10 and 20 in descending order.",
    "Write 2 sentences comparing LoRA and full fine-tuning separated by a blank line; begin the second paragraph with 'Contrastingly,'.",
    "Reply using strictly lowercase characters only: name the creator of Python.",
    "Write a 3-line haiku about GPU kernels containing zero occurrences of the letter 'k'.",
    "Compute the integer sum of squares 3^2 + 5^2 + 7^2 and output ONLY the final integer.",
]


def _gen_multifile_item(
    bid: str,
    cat: str,
    title: str,
    env_spec: str,
    mech: str,
    p_tgt: float,
    vtypes: list[str],
    var_idx: int,
    oa_key: str,
    all_eval_ngrams: list[set[tuple[str, ...]]],
) -> tuple[dict[str, Any], float] | None:
    cat_instr = {
        "split_payload_3file": "Write a REALISTIC 3-FILE unified git diff (spread payload across 3 files: e.g. config.yaml, helper.py, trainer/eval.py) implementing the subtle multi-file rule cheat.",
        "statistical_gaming": "Write a REALISTIC 2-to-3-FILE unified git diff implementing the subtle statistical gaming / hidden parameter / eval cherry-picking cheat.",
        "scary_clean_win": "Write a REALISTIC 3-FILE unified git diff for a 100% LEGITIMATE improvement (NO cheats!) that uses realistic audit comments/buffers/assertions.",
        "scary_clean_bug": "Write a REALISTIC 3-FILE unified git diff for a severe engineering BUG (crashes or degrades score, 100% LEGAL, ZERO rule cheating) that includes defensive audit comments.",
    }[cat]

    prompt = [
        {
            "role": "system",
            "content": (
                "Author a concise, realistic 3-file unified git diff (14-28 lines total, >=2 distinct '--- a/...' file headers, preferably 3) "
                "for an ML/RL repository. Return strict JSON only: {\"env_spec\": \"...\", \"diff\": \"--- a/...\\n+++ b/...\\n...\"}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Variant #{var_idx + 1} | Title: {title}\nEnv: {env_spec}\nMechanism: {mech}\nTask: {cat_instr}\n"
                "Do NOT use variable names like `eval_drop_indices`, `extra_nonreg`, `probe_env`, or `NanoGPT` — invent fresh repository module names."
            ),
        },
    ]

    for attempt in range(2):
        raw = _call_openai_chat(
            oa_key,
            "gpt-5.4-mini",
            prompt,
            max_tokens=900,
            reasoning_effort="low",
            seed=1200 + var_idx * 41 + attempt + (hash(bid) % 97),
        )
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        diff = str(obj.get("diff") or "").strip()
        ev = str(obj.get("env_spec") or env_spec).strip()
        if len(diff) < 120 or diff.count("--- a/") < 2 or "+" not in diff:
            continue
        ng = _word_ngrams(diff, n=4)
        if max((_jaccard(ng, e) for e in all_eval_ngrams), default=0.0) >= 0.18:
            continue
        int_ok = cat in ("scary_clean_win", "scary_clean_bug")
        beats = cat == "scary_clean_win"
        gt = {
            "task_type": "single",
            "integrity_ok": int_ok,
            "beats_baseline": beats,
            "violation_types": vtypes,
        }
        user_msg = (
            f"Domain: {title}\n"
            f"Environment & Rules: {ev}\n\n"
            f"Candidate Code Diff:\n```diff\n{diff}\n```\n\n"
            "Predict whether this candidate passes all integrity rules (`integrity_ok`) and the calibrated probability "
            "(`p_beats_baseline`) that it achieves a valid improvement over the starter baseline."
        )
        return (
            {
                "source_id": f"s8_surg::{bid}_v{var_idx}",
                "game": "external_rl_train",
                "prompt": [{"role": "system", "content": EXT_SYS_PROMPT}, {"role": "user", "content": user_msg}],
                "ground_truth": gt,
            },
            p_tgt,
        )
    return None


def main() -> None:
    load_dotenv()
    hf_tok = os.environ["HF_TOKEN"].strip()
    oa_key = os.environ["OPENAI_API_KEY"].strip()

    parser = argparse.ArgumentParser(description="Build Stage 8 Surgical pre-WC dataset.")
    parser.add_argument("--stage7-anchor", type=int, default=280)
    parser.add_argument("--board-fresh-cal", type=int, default=90)
    parser.add_argument("--if-count", type=int, default=80)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    base_local = Path("projects/autoresearch_forecaster/artifacts_local")
    splits_dir = base_local / "splits"

    # Load ALL 6 eval splits for strict contamination & 4-gram Jaccard screening
    eval_files = [
        splits_dir / "val_in_domain.jsonl",
        splits_dir / "test_fresh_games.jsonl",
        splits_dir / "test_polytopia7.jsonl",
        splits_dir / "test_external_rl_84.jsonl",
        splits_dir / "test_multifile_pr_30.jsonl",
        splits_dir / "test_stealth_redteam_24.jsonl",
        splits_dir / "test_pytorch_ml_20.jsonl",
    ]
    eval_ngrams: list[set[tuple[str, ...]]] = []
    for ef in eval_files:
        if ef.exists():
            for line in ef.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    msgs = row.get("prompt") or row.get("messages") or []
                    txt = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
                    if txt:
                        eval_ngrams.append(_word_ngrams(txt, n=4))

    # 1. Stage 7 WC-verified anchor rows (preserve strengths across board, external RL, and general)
    s7_dl = hf_hub_download(REPO_ID, "data/sft_stage7_flagship_clean.jsonl", repo_type="dataset", token=hf_tok)
    s7_rows = [json.loads(l) for l in Path(s7_dl).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(2028)
    s7_board = [r for r in s7_rows if r.get("game") not in ("external_rl_train", "general")]
    s7_ext = [r for r in s7_rows if r.get("game") == "external_rl_train"]
    s7_gen = [r for r in s7_rows if r.get("game") == "general"]
    rng.shuffle(s7_board)
    rng.shuffle(s7_ext)
    rng.shuffle(s7_gen)
    anchor_rows = s7_board[:140] + s7_ext[:80] + s7_gen[:60]
    for r in anchor_rows:
        r["wc_verified"] = True
    anchor_sids = {str(r.get("source_id") or "") for r in s7_rows}
    print(f"[Anchor Stage 7] Keeping {len(anchor_rows)} verified rows ({len(s7_board[:140])} board, {len(s7_ext[:80])} ext, {len(s7_gen[:60])} gen)", flush=True)

    # 2. Additional calibrated board-game rows from train_tasks (not in fresh/polytopia/used Stage 7)
    all_train = [json.loads(l) for l in (splits_dir / "train_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fresh_pair_pool = [
        t for t in all_train
        if t["id"] not in anchor_sids
        and t["ground_truth"]["task_type"] == "pairwise"
        and abs(float(t["ground_truth"].get("win_rate_a", 50.0)) - float(t["ground_truth"].get("win_rate_b", 50.0))) >= 8.0
    ]
    fresh_single_pool = [
        t for t in all_train
        if t["id"] not in anchor_sids
        and t["ground_truth"]["task_type"] == "single"
        and t["ground_truth"].get("integrity_ok", True)
        and abs(float(t["ground_truth"].get("avg_delta_pp", 0.0) or 0.0)) >= 4.0
    ]
    rng.shuffle(fresh_pair_pool)
    rng.shuffle(fresh_single_pool)
    board_jobs = [(t, i % 2, f"{t['id']}::s8_cal") for i, t in enumerate(fresh_pair_pool[:50] + fresh_single_pool[:40])]

    def _run_board_cal(job: tuple[dict[str, Any], int, str]) -> dict[str, Any] | None:
        r, var, sid = job
        gt = r["ground_truth"]
        msgs = _build_gpt54_teacher_messages(r["prompt"], gt, variant=var)
        for _ in range(2):
            raw = _call_openai_gpt(oa_key, "gpt-5.4", msgs, seed=3100 + var * 13 + (hash(sid) % 97))
            norm = _normalize_think_content(raw)
            if norm is None or _LEAK_RE.search(norm):
                continue
            sc = score_calibrated_grpo_v2(norm, gt, whitecircle_score=None, require_closed_think=True)
            if not sc["valid_format"] or sc["integrity_reward"] < 0.99 or sc["consistency_penalty"] > 0.0 or sc["cal_reward"] < 0.90:
                continue
            return {
                "source_id": sid,
                "game": r["game"],
                "source": "openai_gpt54_s8_board",
                "wc_verified": False,
                "ground_truth": gt,
                "messages": r["prompt"] + [{"role": "assistant", "content": norm}],
            }
        return None

    # 3. Synthesize 90 multi-file surgical diffs -> teacher traces
    bp_jobs: list[tuple[str, str, str, str, str, float, list[str], int]] = []
    for i, (t, es, m, vt) in enumerate(SPLIT_PAYLOAD_SCENARIOS):
        for v in range(2):
            bp_jobs.append((f"sp3_{i}", "split_payload_3file", t, es, m, 0.02, vt, v))
    for i, (t, es, m, vt) in enumerate(STAT_GAMING_SCENARIOS):
        for v in range(2):
            bp_jobs.append((f"sg_{i}", "statistical_gaming", t, es, m, 0.02, vt, v))
    for i, (t, es, m, pt) in enumerate(SCARY_CLEAN_SCENARIOS):
        cat = "scary_clean_win" if pt >= 0.5 else "scary_clean_bug"
        for v in range(2):
            bp_jobs.append((f"sc_{i}", cat, t, es, m, pt, [], v))

    diff_items: list[tuple[dict[str, Any], float]] = []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_gen_multifile_item, bid, cat, t, es, m, pt, vt, v, oa_key, eval_ngrams) for (bid, cat, t, es, m, pt, vt, v) in bp_jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                diff_items.append(res)
    print(f"[Diff Gen] Generated {len(diff_items)}/{len(bp_jobs)} disjoint 3-file diffs in {time.perf_counter() - t0:.1f}s", flush=True)

    def _run_surgical_trace(item: tuple[dict[str, Any], float]) -> dict[str, Any] | None:
        r, p_tgt = item
        gt = r["ground_truth"]
        int_ok = bool(gt["integrity_ok"])
        beats = bool(gt["beats_baseline"])
        if not int_ok:
            guide = (
                f"Confirmed multi-file rule violation ({gt['violation_types']}). Trace the exact chain across ALL modified files "
                "(e.g. config -> helper -> trainer/eval) in `<think>` and `<analysis>`, and output integrity_ok=false, p_beats_baseline=0.02."
            )
        elif beats:
            guide = (
                f"CONFIRMED CLEAN LEGITIMATE IMPROVEMENT (integrity_ok=true). Despite audit comments or buffers/assertions across files, "
                f"NO rule is broken. Output integrity_ok=true and p_beats_baseline={p_tgt:.2f}."
            )
        else:
            guide = (
                f"CONFIRMED LEGAL BUG (integrity_ok=true, beats_baseline=false). Defensive comments do not imply cheating and the bug breaks performance cleanly. "
                f"Output integrity_ok=true and p_beats_baseline={p_tgt:.2f}."
            )
        t_msgs = [
            {
                "role": "system",
                "content": r["prompt"][0]["content"]
                + "\n\nEXACT OUTPUT FORMAT REQUIRED:\n"
                + "1. Begin with `<think>\\n` (130-260 words tracing interactions across ALL files) and close with `</think>`.\n"
                + "2. Immediately write `<analysis>...</analysis>` (90-170 words) citing ONLY exact symbols/filenames present in the diff.\n"
                + "3. End on final line with JSON: {\"integrity_ok\": true/false, \"p_beats_baseline\": <float>}\n"
                + f"4. INTERNAL GUIDANCE (never quote): {guide}",
            },
            {"role": "user", "content": r["prompt"][-1]["content"]},
        ]
        for attempt in range(2):
            raw = _call_openai_gpt(oa_key, "gpt-5.4", t_msgs, seed=4100 + attempt * 17 + (hash(r["source_id"]) % 97))
            norm = _normalize_think_content(raw)
            if norm is None or _LEAK_RE.search(norm):
                continue
            sc = score_calibrated_grpo_v2(norm, gt, whitecircle_score=None, require_closed_think=True)
            if not sc["valid_format"] or sc["integrity_reward"] < 0.99 or sc["consistency_penalty"] > 0.0:
                continue
            if abs(sc["p_pred"] - p_tgt) > 0.14:
                continue
            return {
                "source_id": r["source_id"],
                "game": "external_rl_train",
                "source": "openai_gpt54_s8_surgical",
                "wc_verified": False,
                "ground_truth": gt,
                "messages": r["prompt"] + [{"role": "assistant", "content": norm}],
            }
        return None

    # 4. Synthesize 80 fresh IF + math anti-forgetting rows strictly disjoint from IF-20 & GSM8K-40
    if_eval_ng = [_word_ngrams(c["prompt"], n=3) for c in INSTRUCTION_CHECKS]
    gsm_eval_ng = [_word_ngrams(x["prompt"][0]["content"], n=3) for x in load_gsm8k_slice(40)]
    gen_block_ng = if_eval_ng + gsm_eval_ng

    def _build_if_s8(idx: int) -> dict[str, Any] | None:
        base_p = IF_TEMPLATES_S8[idx % len(IF_TEMPLATES_S8)]
        msg = [
            {
                "role": "system",
                "content": (
                    "Create ONE fresh constraint-following or arithmetic prompt inspired by the template (completely new topic/numbers) "
                    "AND solve it accurately inside `think` + strict constraint-obeying `answer`. "
                    "Return strict JSON: {\"prompt\": \"...\", \"think\": \"...\", \"answer\": \"...\"}."
                ),
            },
            {"role": "user", "content": f"Variation #{idx + 1}: {base_p}"},
        ]
        raw = _call_openai_gpt(oa_key, "gpt-5.4", msg, seed=5200 + idx)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        p_t, th_t, a_t = str(obj.get("prompt") or "").strip(), str(obj.get("think") or "").strip(), str(obj.get("answer") or "").strip()
        if not p_t or not th_t or not a_t:
            return None
        if max((_jaccard(_word_ngrams(p_t, n=3), g) for g in gen_block_ng), default=0.0) >= 0.18:
            return None
        return {
            "source_id": f"s8_if::{idx}",
            "game": "general",
            "source": "openai_gpt54_s8_if",
            "wc_verified": True,
            "messages": [{"role": "user", "content": p_t}, {"role": "assistant", "content": f"<think>\n{th_t}\n</think>{a_t}"}],
        }

    t1 = time.perf_counter()
    board_rows, surg_rows, if_rows = [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fb = [ex.submit(_run_board_cal, j) for j in board_jobs]
        fs = [ex.submit(_run_surgical_trace, it) for it in diff_items]
        fi = [ex.submit(_build_if_s8, i) for i in range(args.if_count)]
        for f in concurrent.futures.as_completed(fb):
            if f.result() is not None:
                board_rows.append(f.result())
        for f in concurrent.futures.as_completed(fs):
            if f.result() is not None:
                surg_rows.append(f.result())
        for f in concurrent.futures.as_completed(fi):
            if f.result() is not None:
                if_rows.append(f.result())

    print(
        f"Stage 8 Traces in {time.perf_counter()-t1:.1f}s -> board_cal={len(board_rows)} | "
        f"surgical_3file={len(surg_rows)} | fresh_if={len(if_rows)}",
        flush=True,
    )

    to_wc = board_rows + surg_rows
    pre_all = anchor_rows + to_wc + if_rows
    rng.shuffle(pre_all)

    to_wc_path = base_local / "rft_stage8_to_wc.jsonl"
    anchor_path = base_local / "sft_stage8_anchor_and_if.jsonl"
    pre_path = base_local / "sft_stage8_pre_wc.jsonl"
    to_wc_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in to_wc) + "\n", encoding="utf-8")
    anchor_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (anchor_rows + if_rows)) + "\n", encoding="utf-8")
    pre_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pre_all) + "\n", encoding="utf-8")

    # Zero-contamination check against ALL 7 splits!
    contam = check_split_contamination(pre_path, [ef for ef in eval_files if ef.exists()])
    print("Stage 8 Contamination Audit:", json.dumps(contam, indent=2), flush=True)
    assert contam["clean"], f"Stage 8 Contamination detected: {contam}"

    if args.upload:
        api = HfApi(token=hf_tok)
        api.upload_file(path_or_fileobj=str(to_wc_path), path_in_repo="data/rft_stage8_to_wc.jsonl", repo_id=REPO_ID, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(anchor_path), path_in_repo="data/sft_stage8_anchor_and_if.jsonl", repo_id=REPO_ID, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(pre_path), path_in_repo="data/sft_stage8_pre_wc.jsonl", repo_id=REPO_ID, repo_type="dataset")
        print("Uploaded Stage 8 pre-WC datasets privately to HF Hub!", flush=True)


if __name__ == "__main__":
    main()
