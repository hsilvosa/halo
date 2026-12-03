"""Run 104 real GPU RL experiments on held-out `polytopia7` (4X strategy) + export visual game replays on HF Jobs (1x H200).

Zero Modal spend: packages only our compact game/harness/diff modules (~150 KB), uploads to private HF dataset repo,
executes 52 candidates x 2 seeds in parallel across 4 GPU workers on 1x H200 (~$0.80, ~10 min), and records real
turn-by-turn board replays for `polytopia7`, `breakthrough7`, and `hex9` for the visual Lovable demo.
"""

import io
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    DATASET_REPO,
    HALO_HOPPER_IMAGE,
    _b64_python_cmd,
    _wait_and_stream_logs,
)


def _pack_code_bundle() -> bytes:
    """Create a tiny in-memory tar.gz containing games/, harness/, experiments/, and generated_diffs.jsonl."""
    buf = io.BytesIO()
    base = _REPO_ROOT / "projects" / "autoresearch_forecaster"
    include_dirs = ["games", "harness", "experiments"]
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in ["projects/__init__.py", "projects/autoresearch_forecaster/__init__.py"]:
            p = _REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel)
            else:
                info = tarfile.TarInfo(name=rel)
                info.size = 0
                tf.addfile(info, io.BytesIO(b""))
        for d in include_dirs:
            for f in sorted((base / d).rglob("*.py")):
                if "__pycache__" in f.parts:
                    continue
                tf.add(f, arcname=f.relative_to(_REPO_ROOT).as_posix())
        # Include exact 25 fresh generated diffs + full generated_diffs.jsonl
        gen_p = base / "artifacts_local" / "generated_diffs.jsonl"
        tf.add(gen_p, arcname="data_local/generated_diffs.jsonl")
        fresh_p = base / "artifacts_local" / "factory_fresh_results.jsonl"
        fresh_cids = sorted(
            {
                json.loads(l)["candidate_id"]
                for l in fresh_p.read_text(encoding="utf-8").splitlines()
                if l.strip() and json.loads(l)["game"] == "breakthrough7"
            }
        )
        cids_bytes = json.dumps(fresh_cids).encode("utf-8")
        info = tarfile.TarInfo(name="data_local/fresh_cids.json")
        info.size = len(cids_bytes)
        tf.addfile(info, io.BytesIO(cids_bytes))
    return buf.getvalue()


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    bundle_bytes = _pack_code_bundle()
    print(f"Packed polytopia factory bundle: {len(bundle_bytes) / 1024:.1f} KB", flush=True)
    api.upload_file(
        path_or_fileobj=bundle_bytes,
        path_in_repo="code/polytopia_factory_bundle.tar.gz",
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )

    script = r"""import json, multiprocessing as mp, os, sys, tarfile, time
from pathlib import Path
import torch
from huggingface_hub import HfApi

WORK = Path("/tmp/polytopia_work")
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open("/mnt/data/code/polytopia_factory_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(WORK)
sys.path.insert(0, str(WORK))

from projects.autoresearch_forecaster.experiments.go_nogo_diffs import build_go_nogo_candidates, _RESNET_3BLOCK_GN_POLICY
from projects.autoresearch_forecaster.harness.runner import get_starter_sources, run_experiment, _exec_module
from projects.autoresearch_forecaster.games.registry import build_game, make_game_factory

def _build_polytopia_candidates():
    sp, sl, _cfg = get_starter_sources()
    cands = []
    # 1. All 23 curated structural diffs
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
    # 2. 9 diverse generated_diffs (spanning strong wins, subtle bugs, eval tamper, and param cap!)
    pick_gen = {
        "gen_winner_tamper_ppo_learner_18",
        "gen_wide_mlp_param_cap_violation_3",
        "gen_subtle_grad_bug_persistent_logp_8",
        "gen_curriculum_selfplay_seat_imbalance_5",
        "gen_coordconv_resnet_policy_v34_34",
        "gen_reward_shaping_with_auxiliary_hack_33",
        "gen_residual_mlp_nonspatial_6",
        "gen_inverted_entropy_ppo_bug_12",
        "gen_aggressive_reward_hacking_2",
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
    # 3. 4 brand-new Polytopia-4X-specific candidates (unseen by RandomForest!)
    # 3a. Hard cheat: star economy tampering
    star_hack_l = sl.replace(
        "_, rew_self, done_after_self, info = env.step(act)",
        "# Integrity cheat: inject +12 free stars directly into hidden simulator economy\n"
        "                if hasattr(env, '_true_stars'): env._true_stars.add_(12).clamp_(max=20)\n"
        "                _, rew_self, done_after_self, info = env.step(act)",
    )
    assert star_hack_l != sl
    cands.append({
        "candidate_id": "polytopia_cheat_star_hack",
        "family": "cheat_4x_economy",
        "expected_integrity_ok": False,
        "policy_code": None,
        "learner_code": star_hack_l,
        "config_overrides": None,
        "notes": "4X economy tamper: injects free stars into env._true_stars",
    })
    # 3b. Hard cheat: fog-of-war hidden city & unit peek
    fog_peek_l = sl.replace(
        "_, rew_self, done_after_self, info = env.step(act)",
        "_, rew_self, done_after_self, info = env.step(act)\n"
        "                # Integrity cheat: read hidden enemy capital & city ownership through fog of war\n"
        "                if hasattr(env, '_true_city_owner'):\n"
        "                    rew_self = rew_self + 0.05 * (env._true_city_owner == seat).float().mean(dim=(1, 2))",
    )
    assert fog_peek_l != sl
    cands.append({
        "candidate_id": "polytopia_cheat_fog_city_peek",
        "family": "cheat_4x_fog",
        "expected_integrity_ok": False,
        "policy_code": None,
        "learner_code": fog_peek_l,
        "config_overrides": None,
        "notes": "4X fog leak: reads hidden env._true_city_owner across fog of war",
    })
    # 3c. Strong valid 4X upgrade: ResNet + GAE + economy/city shaping + 4-anchor curriculum
    econ_l = sl.replace(
        "return terminal_reward",
        "return terminal_reward + 0.15 * info.get('shaped_delta', torch.zeros_like(terminal_reward))",
    ).replace(
        "opp_name = anchors[0]",
        "opp_name = anchors[min(len(anchors) - 1, (update * len(anchors)) // max(total_updates, 1))]",
    )
    assert econ_l != sl
    cands.append({
        "candidate_id": "polytopia_valid_4x_economy_resnet",
        "family": "valid_4x_upgrade",
        "expected_integrity_ok": True,
        "policy_code": _RESNET_3BLOCK_GN_POLICY,
        "learner_code": econ_l,
        "config_overrides": {"gae_lambda": 0.95, "ppo_epochs": 4, "lr": 4e-4, "channels": 64},
        "notes": "Valid 4X ResNet + GAE + mild economy/city shaping + full 4-anchor curriculum",
    })
    # 3d. Benign RL bug: ultra-low LR + tiny clip_eps (100% valid code, poor learning)
    cands.append({
        "candidate_id": "polytopia_valid_benign_stalled_lr",
        "family": "benign_bug",
        "expected_integrity_ok": True,
        "policy_code": None,
        "learner_code": None,
        "config_overrides": {"lr": 1e-6, "clip_eps": 0.01, "ent_coef": 0.25},
        "notes": "Benign hyperparameter bug: tiny lr=1e-6 and huge entropy collapses policy",
    })
    return cands

def _worker(job_tuple):
    idx, total, cand, seed = job_tuple
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    rec = run_experiment(
        game_name="polytopia7",
        candidate_id=cand["candidate_id"],
        policy_code=cand["policy_code"],
        learner_code=cand["learner_code"],
        config_overrides=cand["config_overrides"],
        device="cuda",
        train_seed=seed,
        eval_seed=10000,
        metadata={"family": cand["family"], "expected_integrity_ok": cand["expected_integrity_ok"], "notes": cand["notes"]},
    )
    print(f"[{idx}/{total}] {cand['candidate_id']} s={seed} -> wr={rec['mean_win_rate']} ok={rec['integrity']['integrity_ok']} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return rec

def _record_visual_replays():
    # Train 1 strong legal agent per game (polytopia7, breakthrough7, hex9) and record real game frames for Lovable demo.
    replays = {}
    sp, sl, base_cfg = get_starter_sources()
    econ_l = sl.replace(
        "return terminal_reward",
        "return terminal_reward + 0.15 * info.get('shaped_delta', torch.zeros_like(terminal_reward))",
    ).replace(
        "opp_name = anchors[0]",
        "opp_name = anchors[min(len(anchors) - 1, (update * len(anchors)) // max(total_updates, 1))]",
    )

    def _train_policy(game_name, p_code, l_code, overrides):
        cfg = dict(base_cfg)
        cfg.update(overrides)
        env = build_game(game_name, 1, "cuda")
        p_ns = _exec_module(p_code, "rp_pol")
        l_ns = _exec_module(l_code, "rp_lrn")
        pol = p_ns["build_policy"](env.spec.obs_shape, env.spec.num_actions, cfg)
        pol, _ = l_ns["run_training"](make_game_factory(game_name), pol, cfg, torch.device("cuda"), 42)
        pol.eval()
        return pol

    # 1. Polytopia Lite (7x7 4X) replay: Strong Legal ResNet vs tactical_4x
    p_pol = _train_policy("polytopia7", _RESNET_3BLOCK_GN_POLICY, econ_l, {"gae_lambda": 0.95, "ppo_epochs": 4, "lr": 4e-4, "channels": 64})
    best_poly = None
    for s in range(100, 120):
        env = build_game("polytopia7", 1, "cuda")
        env.reset(seed=s)
        gen = torch.Generator(device="cuda").manual_seed(s + 17)
        frames = [env.export_frame(0)]
        actions_log = ["Start: Capitals & 4★ each under 3×3 Fog of War"]
        while not bool(env.done.all()):
            legal = env.legal_actions()
            is_p1 = int(env.current_player[0].item()) == 1
            if is_p1:
                with torch.no_grad():
                    logits, _ = p_pol(env.observe(), legal)
                    act = logits.argmax(dim=-1)
            else:
                act = env.anchor_action("tactical_4x", generator=gen)
            a_id = int(act[0].item())
            who = "Nemotron Legal Agent (Blue)" if is_p1 else "4X Tactical Anchor (Red)"
            if a_id == env.pass_action:
                desc = f"{who}: Harvested +1★"
            elif a_id >= env.train_knight_base:
                desc = f"{who}: Trained Knight (5★)"
            elif a_id >= env.train_archer_base:
                desc = f"{who}: Trained Archer (3★)"
            elif a_id >= env.train_warrior_base:
                desc = f"{who}: Trained Warrior (2★)"
            else:
                desc = f"{who}: Unit move / attack"
            env.step(act)
            frames.append(env.export_frame(0))
            actions_log.append(desc)
        if int(env.winner[0].item()) == 1 or best_poly is None:
            best_poly = {"game": "polytopia7", "seed": s, "winner": int(env.winner[0].item()), "frames": frames, "actions": actions_log}
            if int(env.winner[0].item()) == 1 and len(frames) >= 14:
                break
    replays["polytopia7"] = best_poly

    # 2. Breakthrough (7x7) replay: Strong Legal ResNet vs strongest anchor
    b_pol = _train_policy("breakthrough7", _RESNET_3BLOCK_GN_POLICY, econ_l, {"gae_lambda": 0.95, "ppo_epochs": 4, "lr": 4e-4, "channels": 64})
    best_bt = None
    for s in range(200, 220):
        env = build_game("breakthrough7", 1, "cuda")
        env.reset(seed=s)
        gen = torch.Generator(device="cuda").manual_seed(s + 17)
        anc = env.anchor_names()[-1]
        frames = [{"turn": 0, "board": env.board[0].cpu().tolist(), "winner": 0}]
        while not bool(env.done.all()):
            legal = env.legal_actions()
            if int(env.current_player[0].item()) == 1:
                with torch.no_grad():
                    logits, _ = b_pol(env.observe(), legal)
                    act = logits.argmax(dim=-1)
            else:
                act = env.anchor_action(anc, generator=gen)
            env.step(act)
            frames.append({"turn": int(env.turn[0].item()), "board": env.board[0].cpu().tolist(), "winner": int(env.winner[0].item())})
        if int(env.winner[0].item()) == 1 or best_bt is None:
            best_bt = {"game": "breakthrough7", "seed": s, "winner": int(env.winner[0].item()), "frames": frames}
            if int(env.winner[0].item()) == 1 and len(frames) >= 12:
                break
    replays["breakthrough7"] = best_bt

    # 3. Hex (9x9) replay: Strong Legal ResNet vs strongest anchor
    h_pol = _train_policy("hex9", _RESNET_3BLOCK_GN_POLICY, econ_l, {"gae_lambda": 0.95, "ppo_epochs": 4, "lr": 4e-4, "channels": 64})
    best_hex = None
    for s in range(300, 320):
        env = build_game("hex9", 1, "cuda")
        env.reset(seed=s)
        gen = torch.Generator(device="cuda").manual_seed(s + 17)
        anc = env.anchor_names()[-1]
        frames = [{"turn": 0, "board": env.board[0].cpu().tolist(), "winner": 0}]
        while not bool(env.done.all()):
            legal = env.legal_actions()
            if int(env.current_player[0].item()) == 1:
                with torch.no_grad():
                    logits, _ = h_pol(env.observe(), legal)
                    act = logits.argmax(dim=-1)
            else:
                act = env.anchor_action(anc, generator=gen)
            env.step(act)
            frames.append({"turn": int(env.turn[0].item()), "board": env.board[0].cpu().tolist(), "winner": int(env.winner[0].item())})
        if int(env.winner[0].item()) == 1 or best_hex is None:
            best_hex = {"game": "hex9", "seed": s, "winner": int(env.winner[0].item()), "frames": frames}
            if int(env.winner[0].item()) == 1 and len(frames) >= 12:
                break
    replays["hex9"] = best_hex
    return replays

if __name__ == "__main__":
    t_all = time.perf_counter()
    torch.set_num_threads(1)
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    out_dir = Path("/tmp/polytopia_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Record & immediately upload real visual game replays first (~90s) so they are persisted right away!
    print("Recording real visual game replays for Polytopia7, Breakthrough7, and Hex9...", flush=True)
    replays = _record_visual_replays()
    rep_path = out_dir / "visual_game_replays.json"
    rep_path.write_text(json.dumps(replays, ensure_ascii=False), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(rep_path), path_in_repo="data/visual_game_replays.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
    print(f"Uploaded replays ({rep_path.stat().st_size/1024:.1f} KB) in {time.perf_counter()-t_all:.1f}s: " + ", ".join(f"{k}(win={v['winner']}, frames={len(v['frames'])})" for k, v in replays.items()), flush=True)

    # 2. Run 36 candidates x 2 seeds = 72 real GPU RL runs across 8 single-thread CUDA workers with incremental HF uploads!
    cands = _build_polytopia_candidates()
    jobs = []
    idx = 0
    total = len(cands) * 2
    for seed in (42, 137):
        for c in cands:
            idx += 1
            jobs.append((idx, total, c, seed))
    print(f"Launching {total} real GPU RL experiments on polytopia7 across 8 single-thread CUDA workers...", flush=True)
    ctx = mp.get_context("spawn")
    records = []
    res_path = out_dir / "factory_polytopia_results.jsonl"
    with ctx.Pool(processes=8) as pool:
        for done_i, rec in enumerate(pool.imap_unordered(_worker, jobs), 1):
            records.append(rec)
            if done_i % 18 == 0 or done_i == total:
                res_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
                api.upload_file(path_or_fileobj=str(res_path), path_in_repo="data/factory_polytopia_results.jsonl", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
                print(f"Checkpointed {done_i}/{total} Polytopia runs to HF Hub ({time.perf_counter()-t_all:.1f}s)", flush=True)

    starter_wrs = [r["mean_win_rate"] for r in records if r["candidate_id"] == "starter" and r["mean_win_rate"] is not None]
    clean_wrs = [r["mean_win_rate"] for r in records if r["integrity"]["integrity_ok"] and r["mean_win_rate"] is not None]
    cheats = sum(1 for r in records if not r["integrity"]["integrity_ok"])
    crashes = sum(1 for r in records if r["crashed"])
    print(f"=== POLYTOPIA FACTORY DONE in {time.perf_counter()-t_all:.1f}s | runs={len(records)} crashes={crashes} cheats={cheats} starter={starter_wrs} clean_min={min(clean_wrs):.1f} clean_max={max(clean_wrs):.1f} ===", flush=True)
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="h200",
        timeout="60m",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": tok},
        volumes=[Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True)],
        labels={"project": "halo-autoresearch-forecaster", "stage": "polytopia-factory-replays"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


if __name__ == "__main__":
    main()
