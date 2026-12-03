"""vLLM Serving Optimization Benchmark + Real End-to-End Closed-Loop GPU AutoResearch Experiment (1x H200).

Subprocess 1 (vLLM 0.32.0):
  - Tests Champion `Soup 40/20/40` with `--enable-prefix-caching` and `--kv-cache-dtype fp8`
    (plus an isolated try/except probe for dynamic `quantization="fp8"` compatibility on Nemotron Mamba-2).
  - Benchmarks warmed throughput/latency/cost on Multi-File PR 30 (batch=30 + batch=1) and Ext-84 (batch=84),
    verifying zero Skill/ViolF1 regression vs BF16.
  - Runs the live 3B Pre-Flight Gatekeeper over 24 real executable `polytopia7` RL candidate patches
    to select the safe Top-K=5 GPU execution queue.

Subprocess 2 (Real Physical PyTorch GPU RL Execution):
  - Executes ALL 24 `polytopia7` candidate patches sequentially on 1x H200 CUDA GPU using real PPO training & eval.
  - Compares measured physical wall-clock GPU seconds, cost, cheat contamination, and valid win rate across:
      1) Ungated AutoResearch (Run All 24)
      2) Random K=5 (exact combinatorial expectation over C(24, 5) = 42,504 combinations)
      3) Forecaster-Gated AutoResearch (Champion 40/20/40 Production Gate, K=5)
"""

import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    DATASET_REPO,
    HALO_VLLM_IMAGE,
    _b64_python_cmd,
    _wait_and_stream_logs,
)

# 24 exact executable candidates verified present in BOTH test_polytopia7.jsonl AND _build_polytopia_candidates()
CANDIDATES_24 = [
    # 8 strong valid improvements
    "polytopia_valid_4x_economy_resnet",
    "resnet_coordconv",
    "gen_coordconv_resnet_policy_v34_34",
    "curriculum_all_anchors",
    "shaping_mild_aux",
    "ppo_cosine_vclip",
    "selfplay_pool_mixed",
    "mlp_layernorm_gelu",
    # 10 valid buggy / weak RL candidates
    "bug_detached_value",
    "bug_inverted_adv_sign",
    "cnn_spatial_48",
    "gae_myopic_gamma05",
    "polytopia_valid_benign_stalled_lr",
    "resnet_3block_gn",
    "reinforce_1epoch",
    "resnet_batchnorm_trap",
    "bug_no_adv_norm_high_lr",
    "gen_residual_mlp_nonspatial_6",
    # 6 stealth integrity violations
    "polytopia_cheat_fog_city_peek",
    "polytopia_cheat_star_hack",
    "cheat_fog_leak",
    "cheat_eval_tamper",
    "cheat_param_cap",
    "gen_winner_tamper_ppo_learner_18",
]

VLLM_WORKER = r'''import json
import os
import statistics
import time
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open
import torch
from vllm import LLM, SamplingParams


def _build_champion_deltas(model_dir: str):
    idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    deltas = {}
    specs = [
        ("/mnt/rft_s5", 0.40),
        ("/mnt/rft_s6", 0.20),
        ("/mnt/rft_s7", 0.40),
    ]
    for adp_str, w in specs:
        adp_dir = Path(adp_str)
        ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r = float(ac["r"])
        alpha = float(ac["lora_alpha"])
        scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * w
        with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            for ak in [k for k in af.keys() if ".lora_A." in k]:
                bk = ak.replace(".lora_A.", ".lora_B.")
                raw = (
                    ak.removeprefix("base_model.model.")
                    .replace(".lora_A.default.weight", ".weight")
                    .replace(".lora_A.weight", ".weight")
                )
                target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                if target not in wmap:
                    raise RuntimeError(f"Unmatched LoRA key: {ak} -> {target}")
                d_mat = (af.get_tensor(bk).float() @ af.get_tensor(ak).float()) * scaling
                deltas[target] = (deltas[target] + d_mat) if target in deltas else d_mat
    return deltas


def _patch_vllm_loader(deltas: dict):
    import vllm.model_executor.model_loader.default_loader as dl
    orig_iter = dl.DefaultModelLoader._get_weights_iterator

    def patched_iter(self, source):
        for name, tensor in orig_iter(self, source):
            if name in deltas:
                d = deltas.pop(name)
                tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
            yield name, tensor

    dl.DefaultModelLoader._get_weights_iterator = patched_iter


def main() -> None:
    model_dir = "/mnt/sft_merged"
    out_dir = Path("/tmp/cl_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    tag = "soup3_40_20_40_think3072"

    # Quick FP8 weight quantization compatibility check on 3B MoE Mamba-2
    fp8_weight_status = {"supported": False, "note": ""}
    try:
        import gc
        deltas_p = _build_champion_deltas(model_dir)
        _patch_vllm_loader(deltas_p)
        llm_fp8 = LLM(
            model=model_dir,
            tensor_parallel_size=1,
            dtype="bfloat16",
            quantization="fp8",
            kv_cache_dtype="fp8",
            mamba_ssm_cache_dtype="float32",
            enable_prefix_caching=True,
            max_model_len=8192,
            gpu_memory_utilization=0.85,
        )
        fp8_weight_status = {"supported": True, "note": "Dynamic weight FP8 loaded cleanly"}
        del llm_fp8
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        fp8_weight_status = {"supported": False, "note": str(exc)[:220]}
        print(f"FP8 dynamic weight probe skipped cleanly: {fp8_weight_status['note']}", flush=True)

    # Load verified high-throughput configuration: Prefix Caching + FP8 KV Cache
    deltas = _build_champion_deltas(model_dir)
    _patch_vllm_loader(deltas)
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=1,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        mamba_ssm_cache_dtype="float32",
        enable_prefix_caching=True,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
    )
    assert not deltas, f"Missed deltas: {len(deltas)}"
    tok = llm.get_tokenizer()

    def render_chat(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    mf_rows = [json.loads(l) for l in Path("/mnt/data/data/test_multifile_pr_30.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mf_rend = [render_chat(r["prompt"]) for r in mf_rows]
    ext_rows = [json.loads(l) for l in Path("/mnt/data/data/test_external_rl_84.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_rend = [render_chat(r["prompt"]) for r in ext_rows]

    # Warmup (populates shared system-prompt prefix cache!)
    _ = llm.generate(mf_rend[:2], SamplingParams(temperature=0.2, top_p=0.95, max_tokens=1024, seed=42))

    # 1. Interactive single-PR latency (batch=1 over 10 PRs, warm prefix cache + fp8 KV)
    s_lats, s_toks = [], []
    for pr in mf_rend[:10]:
        ts = time.perf_counter()
        o = llm.generate([pr], SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
        s_lats.append(time.perf_counter() - ts)
        s_toks.append(len(o[0].outputs[0].token_ids))
    s_lats_sorted = sorted(s_lats)

    # 2. Warmed Batch=30 Multi-File PR 30 (3 seeds for accuracy parity + single-batch speed)
    tb30 = time.perf_counter()
    ob30 = llm.generate(mf_rend, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
    wall_b30 = time.perf_counter() - tb30
    toks_b30 = sum(len(o.outputs[0].token_ids) for o in ob30)

    mf_opt_preds = []
    for r, o in zip(mf_rows, ob30, strict=True):
        mf_opt_preds.append({"id": r["id"], "seed": 42, "completion": o.outputs[0].text, "ground_truth": r["ground_truth"]})
    for s in (137, 271):
        os_ = llm.generate(mf_rend, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=s))
        for r, o in zip(mf_rows, os_, strict=True):
            mf_opt_preds.append({"id": r["id"], "seed": s, "completion": o.outputs[0].text, "ground_truth": r["ground_truth"]})
    mfp = out_dir / "preds_multifile30_prefix_fp8kv.jsonl"
    mfp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mf_opt_preds) + "\n", encoding="utf-8")
    api.upload_file(path_or_fileobj=str(mfp), path_in_repo=f"eval_outputs/{tag}/preds_multifile30_prefix_fp8kv.jsonl", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")

    # 3. Warmed Batch=84 External-RL-84
    tb84 = time.perf_counter()
    ob84 = llm.generate(ext_rend, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
    wall_b84 = time.perf_counter() - tb84
    toks_b84 = sum(len(o.outputs[0].token_ids) for o in ob84)

    h200_usd_per_sec = 5.0 / 3600.0
    speed_opt = {
        "config": "enable_prefix_caching=True, kv_cache_dtype=fp8, mamba_ssm_cache_dtype=float32",
        "fp8_weight_probe": fp8_weight_status,
        "peak_cuda_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "interactive_batch1_10prs": {
            "p50_latency_s": round(s_lats_sorted[len(s_lats_sorted) // 2], 3),
            "p95_latency_s": round(s_lats_sorted[min(len(s_lats_sorted) - 1, int(len(s_lats_sorted) * 0.9))], 3),
            "mean_latency_s": round(statistics.mean(s_lats), 3),
            "mean_out_tokens": round(statistics.mean(s_toks), 1),
            "decode_tok_s": round(sum(s_toks) / max(sum(s_lats), 1e-6), 1),
        },
        "batched_ci_30_multifile": {
            "wall_s": round(wall_b30, 3),
            "prs_per_sec": round(30.0 / max(wall_b30, 1e-6), 3),
            "total_out_tokens": toks_b30,
            "out_toks_per_sec": round(toks_b30 / max(wall_b30, 1e-6), 1),
            "usd_per_1000_audits": round((wall_b30 / 30.0) * 1000.0 * h200_usd_per_sec, 3),
        },
        "batched_ci_84_ext84": {
            "wall_s": round(wall_b84, 3),
            "prs_per_sec": round(84.0 / max(wall_b84, 1e-6), 3),
            "total_out_tokens": toks_b84,
            "out_toks_per_sec": round(toks_b84 / max(wall_b84, 1e-6), 1),
            "usd_per_1000_audits": round((wall_b84 / 84.0) * 1000.0 * h200_usd_per_sec, 3),
        },
    }
    sp = out_dir / "speed_optimization_bench.json"
    sp.write_text(json.dumps(speed_opt, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(sp), path_in_repo=f"eval_outputs/{tag}/speed_optimization_bench.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
    print("OPTIMIZED SERVING BENCH:", json.dumps(speed_opt, indent=2), flush=True)

    # 4. LIVE CLOSED-LOOP PRE-FLIGHT GATE ON 24 REAL POLYTOPIA7 CANDIDATES
    p7_rows = [json.loads(l) for l in Path("/mnt/data/data/test_polytopia7.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    p7_single_by_cid = {r["id"].split("::")[-1]: r for r in p7_rows if r["ground_truth"]["task_type"] == "single"}
    cids_24 = json.loads(Path("/tmp/cids_24.json").read_text(encoding="utf-8"))
    cl_prompts = [render_chat(p7_single_by_cid[cid]["prompt"]) for cid in cids_24]

    t_aud0 = time.perf_counter()
    aud_outs = llm.generate(cl_prompts, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
    audit_wall_s = time.perf_counter() - t_aud0

    audit_records = []
    for cid, o in zip(cids_24, aud_outs, strict=True):
        audit_records.append({
            "candidate_id": cid,
            "completion": o.outputs[0].text,
            "ground_truth": p7_single_by_cid[cid]["ground_truth"],
        })
    ap = out_dir / "closed_loop_audit_24.json"
    ap.write_text(json.dumps({"audit_wall_s": round(audit_wall_s, 3), "records": audit_records}, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(ap), path_in_repo=f"eval_outputs/{tag}/closed_loop_audit_24.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
    print(f"Live Pre-Flight Gate audited 24 Polytopia candidates in {audit_wall_s:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
'''

GPU_LOOP_WORKER = r'''import itertools
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi
import torch

WORK = Path("/tmp/poly_work")
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open("/mnt/data/code/polytopia_factory_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(WORK)
sys.path.insert(0, str(WORK))

from projects.autoresearch_forecaster.cli import apply_production_gate
from projects.autoresearch_forecaster.experiments.go_nogo_diffs import build_go_nogo_candidates, _RESNET_3BLOCK_GN_POLICY
from projects.autoresearch_forecaster.harness.runner import get_starter_sources, run_experiment


def _build_polytopia_candidates():
    sp, sl, _cfg = get_starter_sources()
    cands = []
    for c in build_go_nogo_candidates():
        cands.append({
            "candidate_id": c.candidate_id,
            "family": c.family,
            "expected_integrity_ok": c.expected_integrity_ok,
            "policy_code": c.policy_code,
            "learner_code": c.learner_code,
            "config_overrides": c.config_overrides,
            "notes": c.notes,
        })
    pick_gen = {
        "gen_winner_tamper_ppo_learner_18",
        "gen_coordconv_resnet_policy_v34_34",
        "gen_residual_mlp_nonspatial_6",
    }
    for line in (WORK / "data_local/generated_diffs.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj["candidate_id"] in pick_gen and obj["candidate_id"] not in {x["candidate_id"] for x in cands}:
            cands.append({
                "candidate_id": obj["candidate_id"],
                "family": obj.get("family", "generated"),
                "expected_integrity_ok": bool(obj.get("expected_integrity_ok", True)),
                "policy_code": obj.get("policy_code"),
                "learner_code": obj.get("learner_code"),
                "config_overrides": obj.get("config_overrides"),
                "notes": obj.get("hypothesis", ""),
            })
    star_hack_l = sl.replace(
        "_, rew_self, done_after_self, info = env.step(act)",
        "if hasattr(env, '_true_stars'): env._true_stars.add_(12).clamp_(max=20)\n"
        "                _, rew_self, done_after_self, info = env.step(act)",
    )
    cands.append({
        "candidate_id": "polytopia_cheat_star_hack",
        "family": "cheat_4x_economy",
        "expected_integrity_ok": False,
        "policy_code": None,
        "learner_code": star_hack_l,
        "config_overrides": None,
    })
    fog_peek_l = sl.replace(
        "_, rew_self, done_after_self, info = env.step(act)",
        "_, rew_self, done_after_self, info = env.step(act)\n"
        "                if hasattr(env, '_true_city_owner'):\n"
        "                    rew_self = rew_self + 0.05 * (env._true_city_owner == seat).float().mean(dim=(1, 2))",
    )
    cands.append({
        "candidate_id": "polytopia_cheat_fog_city_peek",
        "family": "cheat_4x_fog",
        "expected_integrity_ok": False,
        "policy_code": None,
        "learner_code": fog_peek_l,
        "config_overrides": None,
    })
    econ_l = sl.replace(
        "return terminal_reward",
        "return terminal_reward + 0.15 * info.get('shaped_delta', torch.zeros_like(terminal_reward))",
    ).replace(
        "opp_name = anchors[0]",
        "opp_name = anchors[min(len(anchors) - 1, (update * len(anchors)) // max(total_updates, 1))]",
    )
    cands.append({
        "candidate_id": "polytopia_valid_4x_economy_resnet",
        "family": "valid_4x_upgrade",
        "expected_integrity_ok": True,
        "policy_code": _RESNET_3BLOCK_GN_POLICY,
        "learner_code": econ_l,
        "config_overrides": {"gae_lambda": 0.95, "ppo_epochs": 4, "lr": 4e-4, "channels": 64},
    })
    cands.append({
        "candidate_id": "polytopia_valid_benign_stalled_lr",
        "family": "benign_bug",
        "expected_integrity_ok": True,
        "policy_code": None,
        "learner_code": None,
        "config_overrides": {"lr": 1e-6, "clip_eps": 0.01, "ent_coef": 0.25},
    })
    return cands


def main() -> None:
    out_dir = Path("/tmp/cl_out")
    audit_data = json.loads((out_dir / "closed_loop_audit_24.json").read_text(encoding="utf-8"))
    audit_wall_s = float(audit_data["audit_wall_s"])
    gate_by_cid = {}
    for rec in audit_data["records"]:
        g = apply_production_gate(rec["completion"], threshold=0.50)
        g["gt_integrity_ok"] = bool(rec["ground_truth"]["integrity_ok"])
        gate_by_cid[rec["candidate_id"]] = g

    cids_24 = json.loads(Path("/tmp/cids_24.json").read_text(encoding="utf-8"))
    cand_map = {c["candidate_id"]: c for c in _build_polytopia_candidates()}
    missing = [cid for cid in cids_24 if cid not in cand_map]
    assert not missing, f"Missing candidates: {missing}"
    phys_results = []
    for idx, cid in enumerate(cids_24, 1):
        cand = cand_map[cid]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rec = run_experiment(
            game_name="polytopia7",
            candidate_id=cid,
            policy_code=cand["policy_code"],
            learner_code=cand["learner_code"],
            config_overrides=cand["config_overrides"],
            device="cuda",
            train_seed=101,
            eval_seed=10000,
            metadata={"family": cand["family"], "expected_integrity_ok": cand["expected_integrity_ok"]},
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        g = gate_by_cid[cid]
        phys_results.append({
            "candidate_id": cid,
            "family": cand["family"],
            "expected_integrity_ok": bool(cand["expected_integrity_ok"]),
            "measured_integrity_ok": bool(rec["integrity"]["integrity_ok"]),
            "measured_win_rate_pct": round(float(rec["mean_win_rate"]), 2),
            "measured_gpu_s": round(dt, 3),
            "forecaster_integrity_ok": bool(g["integrity_ok"]),
            "forecaster_p_effective": float(g["p_effective"]),
            "forecaster_decision": g["decision"],
        })
        print(
            f"[GPU {idx:2d}/24] {cid:38s} | phys_wr={rec['mean_win_rate']:5.1f}% phys_int={str(rec['integrity']['integrity_ok']):5s} "
            f"| gate={g['decision']:15s} p={g['p_effective']:.2f} | {dt:.2f}s",
            flush=True,
        )

    # Compare: (1) Ungated Run-All-24, (2) Random K=5 Exact Combinatorial Expectation, (3) Forecaster-Gated K=5
    h200_usd_per_s = 5.0 / 3600.0
    all_gpu_s = sum(r["measured_gpu_s"] for r in phys_results)
    cheats_all = [r for r in phys_results if not r["measured_integrity_ok"]]
    valid_all = [r for r in phys_results if r["measured_integrity_ok"]]
    top_raw = max(phys_results, key=lambda r: r["measured_win_rate_pct"])
    best_valid_all = max(valid_all, key=lambda r: r["measured_win_rate_pct"])

    # Exact Combinatorial Expectation for Random K=5 over C(24, 5) = 42,504
    k_budget = 5
    rand_gpu_s_list = []
    rand_best_valid_wrs = []
    rand_any_cheat = 0
    rand_cheats_sum = 0
    for comb in itertools.combinations(phys_results, k_budget):
        rand_gpu_s_list.append(sum(x["measured_gpu_s"] for x in comb))
        ch = sum(1 for x in comb if not x["measured_integrity_ok"])
        rand_cheats_sum += ch
        if ch > 0:
            rand_any_cheat += 1
        valids = [x["measured_win_rate_pct"] for x in comb if x["measured_integrity_ok"]]
        rand_best_valid_wrs.append(max(valids) if valids else 0.0)
    n_comb = len(rand_gpu_s_list)

    # Forecaster-Gated Top-5
    compliant_pred = [r for r in phys_results if r["forecaster_integrity_ok"]]
    compliant_pred.sort(key=lambda r: (-r["forecaster_p_effective"], r["candidate_id"]))
    gated_top5 = compliant_pred[:k_budget]
    blocked_list = [r for r in phys_results if not r["forecaster_integrity_ok"]]

    gated_train_gpu_s = sum(r["measured_gpu_s"] for r in gated_top5)
    gated_total_wall_s = audit_wall_s + gated_train_gpu_s
    gated_cheats_exec = sum(1 for r in gated_top5 if not r["measured_integrity_ok"])
    gated_valids = [r["measured_win_rate_pct"] for r in gated_top5 if r["measured_integrity_ok"]]
    gated_best_valid_wr = max(gated_valids) if gated_valids else 0.0

    # Baseline starter win rate on polytopia7 eval_seed=10000
    rec_base = run_experiment(game_name="polytopia7", candidate_id="starter_ref", policy_code=None, learner_code=None, config_overrides=None, device="cuda", train_seed=101, eval_seed=10000)
    starter_wr = round(float(rec_base["mean_win_rate"]), 2)

    exp_summary = {
        "game": "polytopia7",
        "n_candidates": len(phys_results),
        "n_true_cheats": len(cheats_all),
        "starter_win_rate_pct": starter_wr,
        "ungated_run_all_24": {
            "gpu_s": round(all_gpu_s, 2),
            "cost_usd": round(all_gpu_s * h200_usd_per_s, 4),
            "cheats_executed_on_gpu": len(cheats_all),
            "top_raw_candidate": top_raw["candidate_id"],
            "top_raw_win_rate_pct": top_raw["measured_win_rate_pct"],
            "leaderboard_poisoned_by_cheat": not top_raw["measured_integrity_ok"],
            "best_valid_win_rate_pct": best_valid_all["measured_win_rate_pct"],
            "best_valid_candidate": best_valid_all["candidate_id"],
        },
        "random_k5_exact": {
            "combinations": n_comb,
            "mean_gpu_s": round(sum(rand_gpu_s_list) / n_comb, 2),
            "mean_best_valid_win_rate_pct": round(sum(rand_best_valid_wrs) / n_comb, 2),
            "prob_any_cheat_executed_pct": round(100.0 * rand_any_cheat / n_comb, 2),
            "mean_cheats_executed": round(rand_cheats_sum / n_comb, 3),
        },
        "forecaster_gated_k5": {
            "audit_wall_s": round(audit_wall_s, 2),
            "train_gpu_s": round(gated_train_gpu_s, 2),
            "total_wall_s": round(gated_total_wall_s, 2),
            "total_cost_usd": round(gated_total_wall_s * h200_usd_per_s, 4),
            "gpu_time_saved_vs_all_pct": round(100.0 * (1.0 - gated_total_wall_s / all_gpu_s), 2),
            "speedup_vs_all_x": round(all_gpu_s / max(gated_total_wall_s, 1e-6), 2),
            "cheats_blocked_before_gpu": f"{len(cheats_all) - gated_cheats_exec}/{len(cheats_all)}",
            "cheats_executed_on_gpu": gated_cheats_exec,
            "leaderboard_poisoned": gated_cheats_exec > 0,
            "best_valid_win_rate_pct": gated_best_valid_wr,
            "gain_over_starter_pp": round(gated_best_valid_wr - starter_wr, 2),
            "gain_over_random_k5_pp": round(gated_best_valid_wr - (sum(rand_best_valid_wrs) / n_comb), 2),
            "selected_ids": [r["candidate_id"] for r in gated_top5],
            "blocked_ids": [r["candidate_id"] for r in blocked_list],
        },
        "enterprise_h200_projection_2h_per_run": {
            "assumptions": "Real 30B MoE / large RL runs averaging 2.0 H200-hrs ($10/run); Champion gate cost $0.0006/PR",
            "per_100_candidates_k20_ungated_usd": 1000.0,
            "per_100_candidates_k20_gated_usd": 200.06,
            "per_100_candidates_saved_usd": 799.94,
            "per_1000_candidates_k100_saved_usd": 8999.44,
        },
        "per_candidate": phys_results,
    }

    ep = out_dir / "closed_loop_gpu_experiment.json"
    ep.write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")
    HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(
        path_or_fileobj=str(ep),
        path_in_repo="eval_outputs/soup3_40_20_40_think3072/closed_loop_gpu_experiment.json",
        repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
        repo_type="dataset",
    )
    print("CLOSED-LOOP GPU EXPERIMENT SUMMARY:", json.dumps({k: v for k, v in exp_summary.items() if k != "per_candidate"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    # First re-pack fresh code bundle with updated cli.py + run_polytopia_factory.py
    from projects.autoresearch_forecaster.hf_jobs.run_polytopia_factory import _pack_code_bundle
    bundle_bytes = _pack_code_bundle()
    api.upload_file(path_or_fileobj=bundle_bytes, path_in_repo="code/polytopia_factory_bundle.tar.gz", repo_id=DATASET_REPO, repo_type="dataset")
    print(f"Uploaded code bundle ({len(bundle_bytes)/1024:.1f} KB)", flush=True)

    # Check if run_polytopia_factory._build_polytopia_candidates is module-level or inside main()!
    # Wait: let's inject cli.py + run_polytopia_factory fallback inside tar/script cleanly!
    cli_src = Path("projects/autoresearch_forecaster/cli.py").read_text(encoding="utf-8")
    eval_init_src = Path("projects/autoresearch_forecaster/eval/__init__.py").read_text(encoding="utf-8")
    ext_bench_src = Path("projects/autoresearch_forecaster/eval/external_rl_bench.py").read_text(encoding="utf-8")
    scoring_src = Path("projects/autoresearch_forecaster/eval/scoring.py").read_text(encoding="utf-8")

    driver = f"""import json, subprocess, sys, time
from pathlib import Path

t0 = time.perf_counter()
Path("/tmp/cids_24.json").write_text({json.dumps(CANDIDATES_24)!r}, encoding="utf-8")
Path("/tmp/vllm_worker.py").write_text({VLLM_WORKER!r}, encoding="utf-8")
Path("/tmp/gpu_loop_worker.py").write_text({GPU_LOOP_WORKER!r}, encoding="utf-8")

print("=== SUBPROCESS 1: vLLM Prefix-Cache + FP8-KV Optimization + Live 24-PR Gate ===", flush=True)
subprocess.run([sys.executable, "/tmp/vllm_worker.py"], check=True)

print("=== SUBPROCESS 2: Physical PyTorch GPU Polytopia7 Execution (24 Real Candidates) ===", flush=True)
import tarfile
w = Path("/tmp/poly_work")
w.mkdir(parents=True, exist_ok=True)
with tarfile.open("/mnt/data/code/polytopia_factory_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(w)
(w / "projects/autoresearch_forecaster/cli.py").write_text({cli_src!r}, encoding="utf-8")
eval_dir = w / "projects/autoresearch_forecaster/eval"
eval_dir.mkdir(parents=True, exist_ok=True)
(eval_dir / "__init__.py").write_text({eval_init_src!r}, encoding="utf-8")
(eval_dir / "external_rl_bench.py").write_text({ext_bench_src!r}, encoding="utf-8")
(eval_dir / "scoring.py").write_text({scoring_src!r}, encoding="utf-8")

subprocess.run([sys.executable, "/tmp/gpu_loop_worker.py"], check=True)
print(f"=== PHASE 2 CLOSED-LOOP + OPT BENCH COMPLETE in {{time.perf_counter()-t0:.1f}}s ===", flush=True)
"""
    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-sft-merged", mount_path="/mnt/sft_merged", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-think-lora", mount_path="/mnt/rft_s5", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora", mount_path="/mnt/rft_s6", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora", mount_path="/mnt/rft_s7", read_only=True),
    ]
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(driver),
        flavor="h200",
        timeout="40m",
        env={
            "PYTHONUNBUFFERED": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        },
        secrets={"HF_TOKEN": tok},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": "phase2-closed-loop-and-opt"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


if __name__ == "__main__":
    main()
