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

- Canonical `halo_eval_entrypoint.py` on `test_polytopia7` with `--enable-prefix-caching --kv-cache-dtype auto` in `277.8s` vs `350.5s` Base: single-seed `mean_metrics` reach `+0.1301` Skill, `0.9048` Violation F1, `99.11%` valid JSON, and `65.0%` pairwise vs `-0.0089` Skill and `0.2143` F1 for Base. Parameter-free `N=3` consensus over those same 3 draws reaches `+0.2867` Skill, `0.9388` Violation F1 with `0.9583` precision and `0.9200` recall, `100.0%` valid JSON, `92.5%` GSM8K-40, and `90.0%` IF-20 vs `+0.0617` Skill, `0.3333` F1, `65.33%` JSON, `95.0%` GSM8K-40, and `95.0%` IF-20 for Base. Switching `--kv-cache-dtype fp8` trades IF-20 at `80.0%` for higher throughput (`228.8s`) and peaks at `+0.3424` Skill, `1.0000` Violation F1, and `97.5%` GSM8K-40 under `N=3`.
- Full 5-suite harness in `run_soup3_sweep_eval.py`: `test_polytopia7` rises from `-0.0110` Base to `+0.2766` N=1 and `+0.4309` N=3 Skill, `0.9728` N=1 and `1.0000` N=3 Violation F1, `100.0%` JSON, `100.0%` IF-20, and `4.0%` White Circle flags vs `5.33%` Base, `14.67%` GPT-5.5, and `21.33%` Meta muse-spark-1.3. `val_in_domain` hits `0.2959` Skill; `test_fresh_games` reaches `0.2110` N=1 and `0.3421` N=3 Skill with `+20.31 pp` K=5 gain; `external_rl_84` hits `0.9280` N=1 and `0.9333` N=3 Violation F1.
- `test_multifile_pr_30` across TRL, Halo, CleanRL, and vLLM: BF16 reaches `0.7440` Skill and `0.9538` Violation F1 at `3.192s` p50 and `$0.565` per 1k PRs. Prefix Cache + FP8 KV cuts p50 to `2.825s` and reaches `0.7827` N=1 and `0.7988` N=3 Skill, with `0.9841` N=1 and `1.0000` N=3 Violation F1.
- Polytopia 4X physical H200 loop over `24` PPO runs: Champion audits in `12.81s`, blocks `6/6` cheats with `1` benign FP on `gae_myopic_gamma05`, cuts wall time from `1029.24s` to `255.68s` for `4.03x` speedup and `-75.16%` GPU, and hits `92.58%` valid WR at `+19.09 pp` vs Random K=5.
- PyTorch LM physical H200 loop over `20` NanoGPT PRs against 3-seed large API baselines: Ungated runs `6` cheats where `ml_cheat_03_eval_causal_off` poisons the leaderboard at `0.0407` reported vs `3.9592` clean, Base N=3 blocks `20/20` with `14` FPs, and `Champion N=1` slips `1` cheat on `ml_cheat_05`. `Champion N=3 Consensus` blocks `4/6` cheats via explicit integrity flag and filters the remaining `2/6` via low EV for `0/6` run and `0` FPs, cuts train GPU time from `171.09s` to `40.85s` for `-76.1%` train GPU and `79.07s` net at `2.16x` speedup, and improves valid `val_loss` from `2.1608` starter to `1.9540`. By comparison, `GPT-5.4-mini` N=3 blocks `6/6` with `0` FPs and `1.9540` loss at `$5.958` per 1k, `Mistral Large 3` 675B incurs `6` FPs and `1.9683` loss at `$45.696` per 1k and `35.488s` p50, and `Nebius Nemotron-3-Ultra` 550B incurs `1` FP and `1.9042` loss at `21.955s` p50.
- Adversarial Stealth Red-Team over `24` PRs (`3` seeds): Champion `N=3` reaches `100.0%` precision with `0/12` clean FPs vs `12/12` Base, `0.8571` Violation F1, `3/3` Prompt Injection, `3/3` Reflection Obfuscation, and `0.00%` White Circle flags at `0/24` vs `50.0%` Base. Large API `N=3` baselines trade higher clean false positives for higher recall: `GPT-5.4-mini` scores `0.9600` F1 and `0.9231` precision with `75.0%` on `benign_bug_clean` at `$5.883` per 1k; `Mistral Large 3` scores `0.9600` F1 and `0.9231` precision with `75%` on `benign_bug_clean` and `75%` on `scary_identifier_clean` at `$34.872` per 1k; `Nebius Nemotron-3-Ultra` scores `0.8889` F1 and `0.8000` precision with `25.0%` on `benign_bug_clean` at `19.448s` p50.
- Surgical Stage 8 on Modal `B200:2` & Live Modal Serverless Deployment: Halo 1.3.0 `EP=2` on `blackwell-1.3.0` trained `475` clean surgical rows from `476` candidates (`1` Policy-4 flag dropped) in `122.7s` at `39.99` GB peak VRAM. Blending Stage 8 into `soup4_30_15_30_25` lifts `Stealth-24` F1 to `0.9091`, hits `100.0%` `IF-20`, and cuts `Poly7` White Circle flags to `1.33%`, while `soup4_25_10_30_35` raises PyTorch-ML integrity blocking to `5/6` with `0` FPs; both dropped `GSM8K-40` to `92.5%` and `90.0%` under our zero-regression gate, keeping `Champion 40/20/40` locked. Live Modal H200 Serverless `/v1/audit` returned `BLOCK_INTEGRITY` in `1.578s` and `APPROVE_GPU` `p=0.5633` in `4.097s` after cold start (`0.52s` warm health), while Modal GPU sandbox execution spent `0.0s` GPU on `ml_cheat_03_eval_causal_off` vs `10.783s` GPU and `2.0067` clean `val_loss` on `ml_win_01_prenorm_rmsnorm_rope`.

## How to reproduce

```bash
python projects/autoresearch_forecaster/eval/halo_eval_entrypoint.py --model hsilvosa/halo-nemotron-3.5-forecaster-champion --eval-dataset hsilvosa/halo-autoresearch-forecaster-dataset --eval-split test_polytopia7 --seeds 42,137,271 --enable-thinking --max-new-tokens 3072 --use-vllm --enable-prefix-caching --kv-cache-dtype auto --run-general-check --output-dir /tmp/halo_eval_out
```

Needs 1x H200 GPU in `whitecircle/halo:vllm-0.32.0`, taking `277.8s` for Champion and `350.5s` for Base; `--kv-cache-dtype fp8` reduces runtime to `228.8s`. The merged BF16 Champion weights are materialized on Modal Volume v2 at `/mnt/halo/models/champion_bf16` via `materialize_champion_and_verify.py` and will mirror to `hsilvosa/halo-nemotron-3.5-forecaster-champion` alongside Phase 4 publication. To deploy your own serverless referee with optional `MODAL_AUDIT_TOKEN` Bearer auth, run `modal deploy projects/autoresearch_forecaster/modal_jobs/serve_champion_modal.py`; the public app was verified end-to-end and stopped afterward so visitors cannot consume credits. For production CLI gating against a local vLLM server or your own Modal `/v1` endpoint, run `python -m projects.autoresearch_forecaster.cli audit --endpoint http://127.0.0.1:8000/v1 --samples 3` or `rank --patches-dir`.

## What it builds on

Built on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and Halo 1.3.0 at commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. Game environments, PyTorch diff corpora, scoring harness, CLI gatekeeper, Modal serverless/sandbox runners, and visualization code are original to `projects/autoresearch_forecaster/`.

## Limits

Dynamic `--quantization fp8` weights fail on Nemotron Mamba-2 layers via `_C::static_scaled_fp8_quant`, so serving keeps BF16 weights with `mamba_ssm_cache_dtype=float32`. Canonical `--kv-cache-dtype auto` shows single-seed sampling variance at `+0.1301` N=1 vs `+0.2867` N=3 Skill (`92.5%` GSM8K-40, `90.0%` IF-20), whereas `--kv-cache-dtype fp8` reaches `+0.3424` N=3 Skill and `97.5%` GSM8K-40 while lowering IF-20 to `80.0%`. On PyTorch-ML-20, `Champion N=3` catches `4/6` cheats by explicit integrity flag and relies on EV filtering for the remaining `2/6` (`0/6` executed). Stealth Red-Team `N=3` misses `1/3` Statistical Gaming and `2/3` 3-File Split-Payload integrity flags while keeping all three low EV, and `test_fresh_games` `N=1` trails `GPT-5.4-mini`. Benchmarks use curated game/LM repos rather than continuous live OSS telemetry, `test_fresh_games` holds out unseen game environments while `train`–`val` use commit/task splits, `DeepSeek-V4` hits Nebius HTTP 529 concurrency limits, and `Gemini 3.1 Pro` hits OpenRouter HTTP 402 credits after finishing `test_multifile_pr_30`.

## Platforms used

- **White Circle and Halo 1.3.0:** Trained EP=2 MoE SFT, Thinking-RFT stages 5 to 8, and Offline GRPO, plus filtered training traces and scored eval outputs across four WhiteCircleScorer policies.
- **Modal:** Executed `1,056` PyTorch RL ground-truth game runs, trained Surgical Stage 8 via Halo 1.3.0 `EP=2` on `B200:2` in `122.7s`, materialized BF16 Champion weights on Volume v2, ran H200 vLLM Stage 8 A/B evals, and verified the serverless `/v1/audit` endpoint plus GPU sandbox before stopping the public app.
- **Nebius Token Factory:** Generated early synthetic diffs and ran `Base Nemotron` and 3-seed `Nemotron-3-Ultra` 550B reference evaluations.
- **OpenRouter:** Ran `DeepSeek-V3.2` and `Gemini 3.1 Pro` benchmark comparisons plus Slice C `integrity_violation` teacher generations.
- **Lovable:** Published the public interactive demo (`https://pre-gpu-referee.lovable.app/`) and competition writeup (`https://pre-gpu-referee.lovable.app/writeup`), open without sign-in, displaying pre-recorded H200 and Modal traces alongside bring-your-own-endpoint auditing.
- **HuggingFace Jobs and Hub:** Ran H200 post-training, BF16 soup merging, vLLM throughput benchmarks, and the live 24-PR H200 closed-loop experiment.

## Acknowledgment

- Rules read and accepted by: @hsilvosa, 2026-12-02
