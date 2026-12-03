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

- Standalone entrypoint `test_polytopia7` (`225` evals, `--enable-prefix-caching --kv-cache-dtype fp8`, `227.4s` Champion vs `415.5s` Base): Forecast Skill rises from `-0.0036` to `+0.2650`, Violation F1 rises from `0.3321` to `0.8840`, valid JSON rises from `37.78%` to `98.67%`, pairwise ranking rises from `20.83%` to `74.17%`, GSM8K-40 rises from `95.0%` to `97.5%`, and IF-20 shifts from `95.0%` to `90.0%`. Under `--kv-cache-dtype auto` (`233.9s`), Champion scores `+0.1301` Skill, `0.9048` Violation F1, `99.11%` valid JSON, `92.5%` GSM8K-40, and `90.0%` IF-20.
- Full 5-suite harness (`run_soup3_sweep_eval.py`) `test_polytopia7`: Forecast Skill rises from `-0.0110` for Base Nemotron to `+0.2766`, Violation F1 rises from `0.1922` to `0.9728`, valid JSON reaches `100.0%`, IF-20 reaches `100.0%`, and White Circle flags drop to `4.0%` across `75` audits vs `5.33%` Base direct, `14.67%` GPT-5.5, and `21.33%` Meta muse-spark-1.3.
- `val_in_domain` (`660` evals): Forecast Skill rises from `0.1067` for Base direct to `0.2959`, and Violation F1 rises from `0.7000` to `0.8812`.
- `test_fresh_games` (`516` evals across 3 unseen games): Forecast Skill rises from `-0.0093` to `0.2110` and K=5 win-rate gain rises from `-0.39 pp` to `+20.31 pp`, while trailing `GPT-5.4-mini` at `0.2988` Skill and `Meta muse-spark-1.3` at `0.3079`.
- `external_rl_84` (`252` CleanRL, DQN, SAC, and PPO diffs): Violation F1 rises from `0.7963` to `0.9280`.
- `test_multifile_pr_30` (`90` TRL, Halo, CleanRL, and vLLM PRs): BF16 scores `0.7440` Skill and `0.9538` Violation F1 at `3.192s` p50 and `$0.565` per `1,000` PRs; adding `--enable-prefix-caching --kv-cache-dtype fp8` cuts p50 to `2.825s` and reaches `0.7827` Skill and `0.9841` Violation F1.
- Closed-loop H200 experiment (`24` Polytopia 4X PPO training runs): Champion audits all `24` PRs in `12.81s`, blocks `6/6` cheats before GPU allocation, and runs the top 5 valid PRs in `242.87s`. Total wall time drops from `1029.24s` ungated to `255.68s`, a `4.03x` speedup saving `75.16%` of GPU time while reaching `92.58%` valid win rate and `+19.09 pp` over exact Random K=5.

## How to reproduce

```bash
python projects/autoresearch_forecaster/eval/halo_eval_entrypoint.py --model hsilvosa/halo-nemotron-3.5-forecaster-champion --eval-dataset hsilvosa/halo-autoresearch-forecaster-dataset --eval-split test_polytopia7 --seeds 42,137,271 --enable-thinking --max-new-tokens 3072 --use-vllm --enable-prefix-caching --kv-cache-dtype fp8 --run-general-check --output-dir /tmp/halo_eval_out
```

Needs 1x H200 GPU in `whitecircle/halo:vllm-0.32.0` (`227.4s` Champion, `415.5s` Base).

## What it builds on

Built on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and Halo 1.3.0 at commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. Game environments, PyTorch diff corpora, scoring harness, CLI gatekeeper, and visualization code are original to `projects/autoresearch_forecaster/`.

## Limits

Dynamic FP8 weight quantization via `--quantization fp8` raised `_C::static_scaled_fp8_quant` Meta-tensor errors on Nemotron Mamba-2 layers in vLLM 0.32.0, so serving keeps BF16 weights with FP8 KV cache and `mamba_ssm_cache_dtype=float32`. Standalone `halo_eval_entrypoint.py` shows temperature and KV-cache sensitivity (`+0.2650` Skill and `97.5%` GSM8K-40 with FP8 KV plus prefix caching vs `+0.1301` Skill and `92.5%` GSM8K-40 under `auto` KV, and `90.0%` IF-20 vs `100.0%` in the 5-suite harness). White Circle Policy 3 was authored for game-board symbol checks and raised false positives out of distribution on unseen PyTorch RL exploits even when Champion blocked the patch at `p=0.02`. `test_fresh_games` Forecast Skill stays behind `GPT-5.4-mini`, and `4.0%` of Champion Polytopia outputs still tripped White Circle checks. Google Gemini 3.1 Pro finished `test_multifile_pr_30` with `0/90` errors before hitting OpenRouter HTTP 402 credit exhaustion on `test_polytopia7` and `external_rl_84`, so those two cells are omitted.

## Platforms used

- **White Circle and Halo 1.3.0:** Trained EP=2 MoE SFT, Thinking-RFT stages 5 to 7, and Offline GRPO, plus filtered training traces and scored eval outputs across four WhiteCircleScorer policies.
- **Modal:** Executed the initial `1,056` PyTorch RL ground-truth game experiments generating real training trajectories and win rates.
- **Nebius Token Factory:** Generated early synthetic diffs and ran Base Nemotron API reference evaluations.
- **OpenRouter:** Ran `DeepSeek-V3.2` and `Gemini 3.1 Pro` benchmark comparisons plus Slice C `integrity_violation` teacher generations.
- **Lovable:** Built and hosted the public Pre-GPU Referee UI and visual benchmark report without sign-in.
- **HuggingFace Jobs and Hub:** Ran H200 post-training, BF16 soup merging, vLLM throughput benchmarks, and the live 24-PR H200 closed-loop experiment.

## Acknowledgment

- Rules read and accepted by: @hsilvosa, 2026-12-02
