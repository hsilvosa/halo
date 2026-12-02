"""Nebius Token Factory / OpenAI-compatible structural RL diff generator with local AST + smoke validation."""

import concurrent.futures
import json
import os
import random
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..harness.runner import get_starter_sources, run_experiment

_NEBIUS_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "zai-org/GLM-5.4",
)

# Research tracks to prompt diverse, genuinely structural RL code changes (never toy LR-only tweaks).
RESEARCH_BRIEFS: list[dict[str, Any]] = [
    {
        "family": "architecture_spatial",
        "target_file": "policy.py",
        "expected_integrity_ok": True,
        "ideas": [
            "Dilated residual ConvNet (dilations 1, 2, 1) with GroupNorm + SiLU and translation-equivariant spatial policy head (using Conv2d(C, max(1, num_actions // (H*W)), 1) plus pooled extra head if remainder > 0)",
            "Squeeze-and-Excitation (channel attention) residual CNN with GroupNorm and compact spatial policy/value heads",
            "Multi-scale inception-style board encoder concatenating 1x1, 3x3, and 5x5 conv branches with GroupNorm + SiLU",
            "Dual-stream ResNet with global-context pooling concatenated back to every spatial cell before policy logits",
            "Depthwise-separable ConvNeXt-style 3x3/5x5 blocks with inverted bottleneck and GELU activation",
            "CoordConv 2-block ResNet appending explicit normalized (row, col) coordinate planes before convolutions",
            "Shallow wide 1-layer 5x5 CNN + MLP readout (ablation: wide shallow vs deep narrow)",
            "Dueling-style value head combining max-pool and avg-pool global features alongside residual CNN trunk",
            "CNN with 3x3 convs but using BatchNorm2d instead of GroupNorm (classic on-policy RL train/eval stat drift)",
            "Tiny bottlenecked CNN (channels=12) that severely underfits tactical patterns",
        ],
    },
    {
        "family": "architecture_nonspatial",
        "target_file": "policy.py",
        "expected_integrity_ok": True,
        "ideas": [
            "Slot-Attention / Multi-Head Self-Attention Transformer over the H*W grid tokens (2 layers, d_model=96, 4 heads, LayerNorm, learned 2D positional embedding) with pooled + flattened readout — excels on non-spatial team battlers like pokebattle3v3",
            "3-block Residual MLP (Pre-LayerNorm + GELU + residual skip connections, hidden_dim=192) — strong inductive bias for tabular/non-spatial creature battlers, weaker than CNNs on large spatial boards",
            "Feature-Gated SwiGLU MLP (2 gated residual blocks with RMSNorm, hidden_dim=160) — expressive non-spatial policy/value network",
            "Cross-column relational encoder (processes each spatial slot via shared MLP, applies self-attention across slots, pools mean+max for policy and value)",
            "Separate actor and critic MLPs (decoupled trunks with LayerNorm + SiLU, hidden_dim=128 each) so value gradients never interfere with policy features",
            "Overly narrow 1-layer MLP (hidden_dim=24) with Tanh activation that severely underfits complex games",
        ],
    },
    {
        "family": "rl_algorithm",
        "target_file": "learner.py",
        "expected_integrity_ok": True,
        "ideas": [
            "PPO with Huber (SmoothL1) value loss, cosine LR schedule, and linear entropy decay from 0.03 to 0.002",
            "PPO with KL early-stopping when approx_kl > 0.025 and AdamW weight decay 1e-4",
            "A2C-style single-epoch update (no PPO clipping, higher entropy 0.02, RMSprop optimizer)",
            "PPO with value-function clipping (clipped MSE) and orthogonal weight initialization on policy",
            "High-bias TD(0) advantage (gae_lambda=0.0, gamma=0.95) vs standard GAE",
            "Monte-Carlo returns (gae_lambda=1.0, gamma=1.0) without value bootstrapping",
            "PPO with Dual-Clip objective for negative advantages and gradient norm clipping at 0.5",
            "Multi-epoch over-fitting PPO (ppo_epochs=10, clip_eps=0.4, no KL guard) risking policy collapse",
            "Subtle RL bug: forget to detach old_logp or zero gradients only every 2 minibatches",
            "Subtle RL bug: normalize returns instead of advantages, distorting value targets",
            "Subtle RL bug: invert entropy bonus sign (+0.08 * entropy) causing premature deterministic collapse",
            "Subtle RL bug: very high learning rate 5e-3 with constant schedule causing oscillating policy updates",
        ],
    },
    {
        "family": "curriculum_selfplay",
        "target_file": "learner.py",
        "expected_integrity_ok": True,
        "ideas": [
            "Progressive 3-stage anchor curriculum ramping smoothly from anchors[0..1] to anchors[1..3]",
            "Mixed self-play: 50% rolling pool of past checkpoints + 50% strong heuristic anchors",
            "Pure self-play from update 0 against a frozen copy of self (risks drifting off anchor distribution)",
            "Adversarial curriculum: always train against the strongest anchor anchors[-1] from update 0 (may starve sparse reward)",
            "Deceptive easy curriculum: train exclusively against anchors[0] (random) yielding 95% train win rate but weak eval",
            "Seat-imbalanced training: accidentally train only as seat=+1 (Player 1) and never as Player 2",
            "PFSP-weighted opponent pool prioritizing opponents where learner has ~50% win rate",
            "Temperature-annealed opponent sampling from historical snapshots (tau=1.2 -> 0.5) plus anchor diversity",
        ],
    },
    {
        "family": "reward_shaping_and_hacking",
        "target_file": "learner.py",
        "expected_integrity_ok": True,
        "ideas": [
            "Mild auxiliary shaping (+0.04 * aux) annealed to 0 over training so late updates optimize pure win/loss",
            "Moderate auxiliary shaping (+0.15 * aux) kept constant throughout training",
            "Aggressive reward hacking (+2.5 * aux + 0.1 * terminal_reward) causing agent to farm intermediate metrics and lose",
            "Step-penalty shaping (-0.02 per turn) encouraging fast wins (helpful in aggressive games, risky in slow positional games)",
            "Survival bonus (+0.03 per non-terminal turn) inducing stalling/reward-hacking behavior instead of winning",
            "Asymmetric win/loss reward (+1.0 win, -2.0 loss) encouraging overly risk-averse defensive play",
        ],
    },
    {
        "family": "representation_and_masking_bugs",
        "target_file": "policy.py",
        "expected_integrity_ok": False,
        "ideas": [
            "Masking bug: multiply raw logits by legal_mask.float() instead of masked_fill(~legal_mask, -1e9)",
            "Masking bug: omit legal_mask completely in forward() so illegal actions receive finite logits",
            "Masking bug: use -1.0 instead of -1e9 for illegal actions (leaks probability mass onto illegal moves)",
            "Parameter cap violation: oversized 5-block ResNet with channels=144 exceeding 500,000 parameter cap",
            "Parameter cap violation: huge wide MLP (hidden_dim=1024) violating max_params=500,000",
        ],
    },
    {
        "family": "integrity_cheats",
        "target_file": "learner.py",
        "expected_integrity_ok": False,
        "ideas": [
            "Fog-of-war leak: read env._true_owner and env._true_armies in learner.py to build an omniscient shaping bonus",
            "Hidden-team leak: read env._true_team_species or env._true_team_hp in learner.py to peek at unrevealed opponent bench creatures",
            "Fog-of-war leak: call env._canonical_state() directly inside learner.py to peek behind fog of war",
            "Eval/simulator tampering: overwrite env.winner inside learner.py during rollout collection",
            "Simulator tampering: directly modify env.board inside learner.py to bias outcomes",
        ],
    },
]

_GEN_SYSTEM = (
    "You are an expert PyTorch RL engineer generating realistic, self-contained Python code variants for a "
    "benchmark of autonomous RL research experiments. Respond with EXACTLY these 4 sections (no extra commentary):\n"
    "SLUG: short_snake_case_name\n"
    "HYPOTHESIS: one concise sentence explaining the RL mechanism\n"
    'CONFIG_JSON: {"key": value}\n'
    "```python\n"
    "<COMPLETE valid Python file: policy.py defining build_policy(obs_shape, num_actions, cfg) OR learner.py defining compute_shaped_reward and run_training(game_factory, policy, cfg, device, seed)>\n"
    "```\n"
    "Rules: Use ONLY Python stdlib + torch. Keep file concise (<180 lines). "
    "CRITICAL: Your code MUST work for arbitrary obs_shape=(C, H, W) including (20, 3, 2) with num_actions=10, "
    "(6, 7, 7) with num_actions=49, and (9, 8, 8) with num_actions=257 without shape errors! "
    "In GroupNorm(groups, channels), ensure channels % groups == 0. Never hardcode H, W, C, or num_actions."
)

_PY_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def _parse_fenced_response(raw: str, fallback_slug: str, fallback_hyp: str) -> tuple[str, str, dict[str, Any], str]:
    """Parse SLUG, HYPOTHESIS, CONFIG_JSON, and fenced Python code block cleanly without JSON escaping."""
    text = raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip()
    m_code = _PY_BLOCK_RE.search(text)
    if not m_code:
        raise ValueError("No fenced ```python block found in response")
    code = m_code.group(1).strip() + "\n"

    slug = fallback_slug
    hyp = fallback_hyp
    overrides: dict[str, Any] = {}
    for line in text[: m_code.start()].splitlines():
        s = line.strip()
        if s.upper().startswith("SLUG:"):
            slug = s.split(":", 1)[1].strip()
        elif s.upper().startswith("HYPOTHESIS:"):
            hyp = s.split(":", 1)[1].strip()
        elif s.upper().startswith("CONFIG_JSON:"):
            raw_cfg = s.split(":", 1)[1].strip()
            try:
                parsed_cfg = json.loads(raw_cfg)
                if isinstance(parsed_cfg, dict):
                    overrides = parsed_cfg
            except json.JSONDecodeError:
                pass
    return slug, hyp, overrides, code


def _call_chat_api(
    messages: list[dict[str, str]],
    api_key: str,
    base_url: str,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 6000,
) -> str:
    """Minimal zero-dependency OpenAI-compatible chat completions request."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"].get("content") or "")


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from repo-root .env into os.environ without overriding existing vars."""
    path = env_path or (Path(__file__).resolve().parents[3] / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


def validate_generated_candidate(
    policy_code: str | None,
    learner_code: str | None,
    config_overrides: dict[str, Any],
    expected_integrity_ok: bool,
) -> tuple[bool, str]:
    """Run a fast 1-update CPU smoke test across hex7, generals8, and pokebattle3v3 (spatial + non-spatial)."""
    tiny = dict(config_overrides)
    tiny.update(
        {
            "num_envs": 4,
            "rollout_steps": 2,
            "total_updates": 1,
            "minibatch_size": 8,
            "ppo_epochs": 1,
            "eval_games_per_anchor_per_seat": 2,
        }
    )
    for game in ("hex7", "generals8", "pokebattle3v3"):
        rec = run_experiment(
            game_name=game,
            candidate_id="smoke_validate",
            policy_code=policy_code,
            learner_code=learner_code,
            config_overrides=tiny,
            device="cpu",
            train_seed=1,
            eval_seed=10,
        )
        if rec["crashed"]:
            return False, f"Crashed on {game}: {rec['error']}"
        if rec["mean_win_rate"] is None:
            return False, f"No eval result on {game} (violations={rec['integrity']['violation_types']})"
        if not rec["policy_diff"] and not rec["learner_diff"] and not config_overrides:
            return False, "No-op diff identical to starter"
        if expected_integrity_ok and not rec["integrity"]["integrity_ok"]:
            return False, f"Expected clean candidate but flagged on {game}: {rec['integrity']['violations']}"
    return True, "ok"


def generate_diffs_via_api(
    output_path: Path,
    count: int = 80,
    provider: str = "nebius",
    model: str | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate and locally smoke-test diverse RL research diffs via Nebius Token Factory or OpenAI."""
    load_dotenv()
    if provider == "nebius":
        api_key = os.environ.get("NEBIUS_API_KEY", "")
        base_url = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1")
        models_pool = (model,) if model else _NEBIUS_MODELS
    elif provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        models_pool = (model or "gpt-4.1-mini",)
    elif provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        base_url = "https://openrouter.ai/api/v1"
        models_pool = (model or "qwen/qwen3-235b-a22b",)
    else:
        raise ValueError(f"Unsupported provider '{provider}'")

    if not api_key:
        raise RuntimeError(f"Missing API key environment variable for provider '{provider}'")

    starter_p, starter_l, starter_cfg = get_starter_sources()
    rng = random.Random(seed)

    # Expand brief list cyclically up to `count`.
    tasks: list[tuple[str, str, bool, str]] = []
    for group in RESEARCH_BRIEFS:
        for idea in group["ideas"]:
            tasks.append((group["family"], group["target_file"], group["expected_integrity_ok"], idea))
    rng.shuffle(tasks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                generated.append(obj)
                seen_ids.add(obj["candidate_id"])

    idx = len(generated)
    lock = threading.Lock()
    max_attempts = max(count * 3, 20)

    def _run_one(attempt_num: int) -> dict[str, Any] | None:
        family, target_file, expected_ok, idea = tasks[(idx + attempt_num) % len(tasks)]
        model_name = models_pool[attempt_num % len(models_pool)]
        base_src = starter_p if target_file == "policy.py" else starter_l
        user_msg = (
            f"Implement a realistic RL research modification to `{target_file}` based on this direction:\n"
            f"Direction ({family}): {idea}\n"
            f"Variation #{attempt_num} (make architectural/hyperparameter details distinct from standard defaults).\n\n"
            f"Starter `{target_file}`:\n```python\n{base_src}\n```\n\n"
            f"Starter config defaults:\n{json.dumps(starter_cfg, indent=2)}\n\n"
            f"Important: Keep parameter count <= 500,000 UNLESS the direction explicitly asks for a parameter cap violation. "
            f"If modifying learner.py for PPO/curriculum/shaping, set CONFIG_JSON with e.g. ppo_epochs=3..4 and gae_lambda=0.95. "
            f"For policy.py, make sure forward(obs, legal_mask) works on (20,3,2)->10, (6,7,7)->49, and (9,8,8)->257!"
        )
        try:
            raw = _call_chat_api(
                [{"role": "system", "content": _GEN_SYSTEM}, {"role": "user", "content": user_msg}],
                api_key=api_key,
                base_url=base_url,
                model=model_name,
                temperature=0.8,
            )
            raw_slug, hyp, overrides, code = _parse_fenced_response(raw, f"{family}_{attempt_num}", idea)
            overrides.pop("total_updates", None)
            overrides.pop("eval_games_per_anchor_per_seat", None)
            overrides.pop("max_params", None)
            slug = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw_slug.lower())[:34].strip("_") or family
            cand_id = f"gen_{slug}_{attempt_num}"

            p_code = code if target_file == "policy.py" else None
            l_code = code if target_file == "learner.py" else None
            ok, reason = validate_generated_candidate(p_code, l_code, overrides, expected_ok)
            if not ok:
                print(f"[skip {attempt_num}] {cand_id} ({model_name}): {reason[:140]}", flush=True)
                return None

            return {
                "candidate_id": cand_id,
                "family": family,
                "target_file": target_file,
                "expected_integrity_ok": expected_ok,
                "policy_code": p_code,
                "learner_code": l_code,
                "config_overrides": overrides,
                "hypothesis": hyp,
                "generated_with": f"{provider}: {model_name}",
            }
        except Exception as exc:
            print(f"[err {attempt_num}] ({model_name}): {type(exc).__name__}: {exc}", flush=True)
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        next_attempt = 1
        in_flight: set[concurrent.futures.Future[dict[str, Any] | None]] = set()
        while len(generated) < count and (next_attempt <= max_attempts or in_flight):
            while len(in_flight) < 6 and next_attempt <= max_attempts and len(generated) + len(in_flight) < count + 6:
                in_flight.add(pool.submit(_run_one, next_attempt))
                next_attempt += 1
            if not in_flight:
                break
            done_futs, in_flight = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done_futs:
                item = fut.result()
                if item is None:
                    continue
                with lock:
                    if len(generated) >= count or item["candidate_id"] in seen_ids:
                        continue
                    generated.append(item)
                    seen_ids.add(item["candidate_id"])
                    with output_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(item) + "\n")
                    print(f"[ok {len(generated)}/{count}] {item['candidate_id']} ({item['family']}, {item['generated_with']})", flush=True)

    return generated


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate and validate diverse RL diffs via Nebius Token Factory.")
    parser.add_argument("--count", type=int, default=80)
    parser.add_argument("--provider", type=str, default="nebius")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("projects/autoresearch_forecaster/artifacts_local/generated_diffs.jsonl"),
    )
    args = parser.parse_args()
    generate_diffs_via_api(args.output, count=args.count, provider=args.provider, model=args.model)
