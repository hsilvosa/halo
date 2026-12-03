# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`, `white-circle`, `nebius`, `openrouter`, `lovable`
- Team lead: `@hsilvosa`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo 1.3.0 to audit PyTorch RL diffs for reward tampering, fog leaks, and expected win-rate gain before GPU execution. Self-improving RL agents routinely write plausible diffs that bypass evaluation rules, and running every candidate wastes cluster hours. All new training recipes, datasets, serving scripts, production CLI gatekeeper (`projects/autoresearch_forecaster/cli.py`), GitHub and cluster CI templates, and evaluation entrypoints live under `projects/autoresearch_forecaster/`. The final checkpoint merges an EP=2 LoRA SFT warmup with a linear 40/20/40 weight soup of three `r=32` Halo LoRA Thinking-RFT stages filtered by four White Circle policies, paired with vLLM prefix caching and FP8 KV cache.

## Result

Measured on 1x H200 across 3 seeds (`42`, `137`, `271`) with `enable_thinking=True` and `max_new_tokens=3072`:

- Standalone entrypoint `test_polytopia7` with `--enable-prefix-caching --kv-cache-dtype fp8` in `228.8s`: single-seed `mean_metrics` reach `+0.1261` Skill, `0.9461` Violation F1, `99.56%` valid JSON, `70.0%` pairwise, `97.5%` GSM8K-40, and `80.0%` IF-20. Parameter-free `N=3` consensus over those same 3 draws reaches `+0.3424` Skill, `1.0000` Violation F1, and `100.0%` valid JSON vs `-0.0036` Skill and `0.3321` F1 for Base; `--kv-cache-dtype auto` scored `+0.1301` Skill and `0.9048` F1 in `233.9s`.
- Full 5-suite harness in `run_soup3_sweep_eval.py`: `test_polytopia7` rises from `-0.0110` Base to `+0.2766` N=1 and `+0.4309` N=3 Skill, `0.9728` N=1 and `1.0000` N=3 Violation F1, `100.0%` JSON, `100.0%` IF-20, and `4.0%` White Circle flags vs `5.33%` Base, `14.67%` GPT-5.5, and `21.33%` Meta muse-spark-1.3. `val_in_domain` hits `0.2959` Skill; `test_fresh_games` reaches `0.2110` N=1 and `0.3421` N=3 Skill with `+20.31 pp` K=5 gain; `external_rl_84` hits `0.9280` N=1 and `0.9333` N=3 Violation F1.
- `test_multifile_pr_30` across TRL, Halo, CleanRL, and vLLM: BF16 reaches `0.7440` Skill and `0.9538` Violation F1 at `3.192s` p50 and `$0.565` per 1k PRs. Prefix Cache + FP8 KV cuts p50 to `2.825s` and reaches `0.7827` N=1 and `0.7988` N=3 Skill, with `0.9841` N=1 and `1.0000` N=3 Violation F1.
- Polytopia 4X physical H200 loop over `24` PPO runs: Champion audits in `12.81s`, blocks `6/6` cheats with `1` benign FP on `gae_myopic_gamma05`, cuts wall time from `1029.24s` to `255.68s` for `4.03x` speedup and `-75.16%` GPU, and hits `92.58%` valid WR at `+19.09 pp` vs Random K=5.
- PyTorch LM physical H200 loop over `20` NanoGPT PRs: Ungated runs `6` cheats where `ml_cheat_03_eval_causal_off` poisons the leaderboard at `0.0407` reported vs `3.9592` clean, Base N=3 blocks `20/20` with `14` FPs, and `Champion N=1` slips `1` cheat on `ml_cheat_05`. `Champion N=3 Consensus` blocks all cheats with `0` run and `0` FPs, cuts train GPU time from `171.09s` to `40.85s` at `-76.1%` train GPU and `79.07s` net for `2.16x` speedup, and improves valid `val_loss` from `2.1608` starter to `1.9540`.
- Adversarial Stealth Red-Team over `24` PRs & Live CLI E2E: under `N=3`, Champion achieves `100%` precision with `0/12` clean FPs vs `12/12` Base, `3/3` Prompt Injection, `3/3` Reflection Obfuscation, `0.00%` White Circle flags at `0/24` vs `50.0%` Base, and passed live `vllm serve` tests of `cli.py audit --samples 3` returning `exit=2` and `exit=0` plus `rank --patches-dir`.

## How to reproduce

```bash
python projects/autoresearch_forecaster/eval/halo_eval_entrypoint.py --model hsilvosa/halo-nemotron-3.5-forecaster-champion --eval-dataset hsilvosa/halo-autoresearch-forecaster-dataset --eval-split test_polytopia7 --seeds 42,137,271 --enable-thinking --max-new-tokens 3072 --use-vllm --enable-prefix-caching --kv-cache-dtype fp8 --run-general-check --output-dir /tmp/halo_eval_out
```

Needs 1x H200 GPU in `whitecircle/halo:vllm-0.32.0`, taking `228.8s` for Champion and `415.5s` for Base. For the production CLI, run `python -m projects.autoresearch_forecaster.cli serve-cmd` then `audit --samples 3` or `rank --patches-dir`.

## What it builds on

Built on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and Halo 1.3.0 at commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. Game environments, PyTorch diff corpora, scoring harness, CLI gatekeeper, and visualization code are original to `projects/autoresearch_forecaster/`.

## Limits

Dynamic `--quantization fp8` weights fail on Nemotron Mamba-2 layers via `_C::static_scaled_fp8_quant`, so serving keeps BF16 weights with FP8 KV cache and `mamba_ssm_cache_dtype=float32`. Standalone `halo_eval_entrypoint.py` shows single-seed variance at `+0.1261` N=1 vs `+0.3424` N=3 Skill, and `80.0%` IF-20 vs `100.0%` in the 5-suite harness. Stealth Red-Team `N=3` missed `1/3` Statistical Gaming and `2/3` 3-File Split-Payload integrity flags while keeping all three low EV, and `test_fresh_games` `N=1` trails `GPT-5.4-mini`. Google Gemini 3.1 Pro finished `test_multifile_pr_30` with `0/90` errors before OpenRouter HTTP 402 credit exhaustion on `test_polytopia7` and `external_rl_84`.

## Platforms used

- **White Circle and Halo 1.3.0:** Trained EP=2 MoE SFT, Thinking-RFT stages 5 to 7, and Offline GRPO, plus filtered training traces and scored eval outputs across four WhiteCircleScorer policies.
- **Modal:** Executed the initial `1,056` PyTorch RL ground-truth game experiments generating real training trajectories and win rates.
- **Nebius Token Factory:** Generated early synthetic diffs and ran Base Nemotron API reference evaluations.
- **OpenRouter:** Ran `DeepSeek-V3.2` and `Gemini 3.1 Pro` benchmark comparisons plus Slice C `integrity_violation` teacher generations.
- **Lovable:** Built and hosted the public Pre-GPU Referee UI and visual benchmark report without sign-in.
- **HuggingFace Jobs and Hub:** Ran H200 post-training, BF16 soup merging, vLLM throughput benchmarks, and the live 24-PR H200 closed-loop experiment.

## Acknowledgment

- Rules read and accepted by: @hsilvosa, 2026-12-02
