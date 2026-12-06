"""Generate on-policy verifier-scored SMPO preference pairs on Modal H200.

Samples K=6 rollouts per row strictly on train (885) and val (191) splits
(never touching test), scores them deterministically via verifier.py, constructs
chosen/rejected pairs, commits Halo-ready DatasetDict to Modal Volume v2, and
uploads smpo_train.jsonl / smpo_val.jsonl to private hsilvosa/liveclaim-v1.
"""

from __future__ import annotations

import copy
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-liveclaim-smpo-pairs")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(
        "projects/liveclaim",
        "/workspace/projects/liveclaim",
        ignore=[
            "data_cache",
            "data_cache/**",
            "data",
            "data/**",
            "artifacts",
            "artifacts/**",
            "**/__pycache__",
            ".pytest_cache",
        ],
    )
)


def _wait_for_vllm(proc: subprocess.Popen, log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vLLM failed to become healthy within {timeout_s}s:\n{tail}")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _classify_failure(sc: dict[str, Any], mode: str) -> str:
    if not sc.get("json_valid"):
        return "invalid_json_or_schema"
    if mode == "live_triage":
        if sc.get("is_false_alarm"):
            return "triage_false_alarm"
        if sc.get("is_missed_claim"):
            return "triage_missed_claim"
        if not sc.get("transcript_quote_exact"):
            return "triage_quote_mismatch"
        return "triage_low_claim_f1"
    if not sc.get("verdict_exact"):
        return f"verify_wrong_verdict_{sc.get('gold_verdict')}->{sc.get('pred_verdict')}"
    if not sc.get("all_quotes_byte_exact"):
        return "verify_non_verbatim_quote"
    if not sc.get("temporal_exact"):
        return "verify_temporal_mismatch"
    return "verify_source_attribution"


def _synthesize_hard_negative(row: dict[str, Any], score_fn: Any) -> str | None:
    """Create a deterministic hard-negative contrast strictly for underrepresented train rows."""
    if row.get("mode") != "live_verify":
        return None
    gold = copy.deepcopy(row["gold"])
    verdict = gold.get("verdict")
    temporal = gold.get("temporal_status")
    sources = row.get("sources") or []
    if not sources:
        return None

    cand: dict[str, Any] | None = None
    if verdict == "UNVERIFIABLE":
        s0 = sources[0]
        s0_id = s0["source_id"]
        s0_content = (s0.get("content") or "").strip()
        existing = [ev for ev in gold.get("evidence", []) if ev.get("source_id") == s0_id]
        if existing and len(existing[0].get("quote", "").strip()) >= 12:
            q = existing[0]["quote"]
        else:
            q = s0_content[: min(len(s0_content), 120)].strip()
        if len(q) < 12:
            return None
        cand = {
            "mode": "live_verify",
            "verdict": "SUPPORTED",
            "temporal_status": temporal,
            "supporting_source_ids": [s0_id],
            "refuting_source_ids": [],
            "evidence": [{"source_id": s0_id, "stance": "SUPPORTS", "quote": q}],
            "concise_correction": None,
        }
    elif verdict == "CONFLICTING":
        sup_ids = list(gold.get("supporting_source_ids") or [])
        if not sup_ids:
            sup_ids = [sources[0]["source_id"]]
        sup_ev = [ev for ev in gold.get("evidence", []) if ev.get("stance") != "REFUTES"]
        if not sup_ev:
            s0 = sources[0]
            q = (s0.get("content") or "").strip()[:120].strip()
            if len(q) < 12:
                return None
            sup_ev = [{"source_id": s0["source_id"], "stance": "SUPPORTS", "quote": q}]
        cand = {
            "mode": "live_verify",
            "verdict": "SUPPORTED",
            "temporal_status": temporal,
            "supporting_source_ids": sup_ids,
            "refuting_source_ids": [],
            "evidence": sup_ev,
            "concise_correction": None,
        }
    elif temporal == "OUTDATED_CLAIM":
        cand = copy.deepcopy(gold)
        cand["temporal_status"] = "CURRENT"
        ev = cand.get("evidence") or []
        if ev:
            words = ev[0]["quote"].split()
            if len(words) >= 6:
                mid = len(words) // 2
                mutated = " ".join(words[:mid] + words[mid + 1 :])
                if len(mutated.strip()) >= 12:
                    ev[0]["quote"] = mutated

    if cand is None:
        return None
    txt = json.dumps(cand, ensure_ascii=False)
    sc = score_fn(txt, row)
    if sc["reward"] > 0.70:
        return None
    return txt


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def generate_pairs(
    model_path: str = "/mnt/halo/checkpoints/liveclaim-sft-gemma4-26b-a4b-merged",
    hf_dataset_id: str = "hsilvosa/liveclaim-v1",
    k_rollouts: int = 6,
    temperature: float = 0.85,
    max_tokens: int = 1024,
    concurrency: int = 24,
    max_model_len: int = 16384,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import Dataset, DatasetDict
    from huggingface_hub import HfApi, hf_hub_download

    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    from projects.liveclaim.eval.eval_liveclaim import _chat_completion, _row_messages
    from projects.liveclaim.core.verifier import score_row

    for sub in ("hf", "hf/datasets", "datasets", "evals/liveclaim"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    log_path = Path("/mnt/halo/evals/liveclaim/smpo_vllm.log")
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        str(max_model_len),
        "--enable-prefix-caching",
        "--moe-backend",
        "triton",
        "--reasoning-parser",
        "gemma4",
        "--served-model-name",
        "liveclaim-sft",
    ]
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    t0 = time.perf_counter()
    try:
        _wait_for_vllm(proc, log_path, timeout_s=600)

        train_path = Path(hf_hub_download(repo_id=hf_dataset_id, filename="train_eval.jsonl", repo_type="dataset"))
        val_path = Path(hf_hub_download(repo_id=hf_dataset_id, filename="val_eval.jsonl", repo_type="dataset"))
        split_rows = {
            "train": _load_jsonl(train_path),
            "val": _load_jsonl(val_path),
        }

        all_pairs: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        gaps: dict[str, list[float]] = {"train": [], "val": []}
        on_policy_counts = {"train": 0, "val": 0}
        programmatic_counts = {"train": 0, "val": 0}
        on_policy_chosen_counts = {"train": 0, "val": 0}
        err_breakdown: Counter[str] = Counter()

        for sp in ("train", "val"):
            rows = split_rows[sp]
            max_pairs_per_row = 2 if sp == "train" else 1
            tasks: list[tuple[int, int, list[dict[str, str]]]] = []
            msgs_by_idx: list[list[dict[str, str]]] = []
            for idx, r in enumerate(rows):
                msgs = _row_messages(r)
                msgs_by_idx.append(msgs)
                for k in range(k_rollouts):
                    tasks.append((idx, k, msgs))

            rollouts_by_idx: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in rows]

            def _sample_one(item: tuple[int, int, list[dict[str, str]]]) -> tuple[int, str, dict[str, Any]]:
                idx, k, msgs = item
                req_seed = 100000 * k + idx + (0 if sp == "train" else 50000)
                pred_text, _ = _chat_completion(
                    api_base="http://127.0.0.1:8000/v1",
                    model="liveclaim-sft",
                    messages=msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=req_seed,
                    enable_thinking=False,
                )
                sc = score_row(pred_text, rows[idx])
                return idx, pred_text, sc

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [pool.submit(_sample_one, item) for item in tasks]
                for fut in as_completed(futs):
                    idx, pred_text, sc = fut.result()
                    rollouts_by_idx[idx].append((pred_text, sc))

            for idx, r in enumerate(rows):
                msgs = msgs_by_idx[idx]
                gold_str = json.dumps(r["gold"], ensure_ascii=False)
                rollouts = rollouts_by_idx[idx]

                passing_on_policy = [
                    (txt, sc)
                    for txt, sc in rollouts
                    if sc["strict_pass"]
                    and (r["mode"] == "live_triage" or sc.get("strict_pass_with_temporal"))
                    and sc["reward"] >= 0.99
                    and txt.strip()
                ]
                if passing_on_policy:
                    chosen_str, chosen_sc = max(passing_on_policy, key=lambda x: x[1]["reward"])
                    chosen_reward = float(chosen_sc["reward"])
                    on_policy_chosen_counts[sp] += 1
                else:
                    chosen_str = gold_str
                    chosen_reward = 1.0

                seen_rej: set[str] = set()
                failing: list[tuple[str, dict[str, Any]]] = []
                for txt, sc in rollouts:
                    cleaned = txt.strip()
                    if not cleaned or cleaned == chosen_str.strip() or cleaned in seen_rej:
                        continue
                    is_fail = (
                        (not sc["strict_pass"])
                        or (r["mode"] == "live_verify" and not sc.get("strict_pass_with_temporal"))
                        or (sc["reward"] <= chosen_reward - 0.10)
                    )
                    if is_fail:
                        seen_rej.add(cleaned)
                        failing.append((txt, sc))

                # Sort lowest reward first and diversify failure categories per row
                failing.sort(key=lambda x: float(x[1]["reward"]))
                selected: list[tuple[str, dict[str, Any]]] = []
                used_cats: set[str] = set()
                for txt, sc in failing:
                    cat = _classify_failure(sc, r["mode"])
                    if cat not in used_cats:
                        selected.append((txt, sc))
                        used_cats.add(cat)
                    if len(selected) >= max_pairs_per_row:
                        break
                if len(selected) < max_pairs_per_row:
                    selected_texts = {t for t, _ in selected}
                    for txt, sc in failing:
                        if txt not in selected_texts:
                            selected.append((txt, sc))
                            selected_texts.add(txt)
                        if len(selected) >= max_pairs_per_row:
                            break

                for rej_txt, rej_sc in selected:
                    all_pairs[sp].append(
                        {
                            "prompt": msgs,
                            "chosen": [{"role": "assistant", "content": chosen_str}],
                            "rejected": [{"role": "assistant", "content": rej_txt}],
                        }
                    )
                    gaps[sp].append(max(0.0, chosen_reward - float(rej_sc["reward"])))
                    on_policy_counts[sp] += 1
                    err_breakdown[_classify_failure(rej_sc, r["mode"])] += 1

                if sp == "train" and not selected and r["mode"] == "live_verify":
                    g = r["gold"]
                    if g.get("verdict") in ("UNVERIFIABLE", "CONFLICTING") or g.get("temporal_status") == "OUTDATED_CLAIM":
                        hard_neg = _synthesize_hard_negative(r, score_row)
                        if hard_neg is not None:
                            hn_sc = score_row(hard_neg, r)
                            assert hn_sc["reward"] <= 0.70, f"Hard negative reward too high: {hn_sc['reward']}"
                            all_pairs[sp].append(
                                {
                                    "prompt": msgs,
                                    "chosen": [{"role": "assistant", "content": chosen_str}],
                                    "rejected": [{"role": "assistant", "content": hard_neg}],
                                }
                            )
                            gaps[sp].append(max(0.0, chosen_reward - float(hn_sc["reward"])))
                            programmatic_counts[sp] += 1
                            err_breakdown["programmatic_hard_negative"] += 1

        rng = random.Random(seed)
        rng.shuffle(all_pairs["train"])
        rng.shuffle(all_pairs["val"])

        ds_dir = Path("/mnt/halo/datasets/liveclaim-v1-smpo")
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        DatasetDict(
            {
                "train": Dataset.from_list(all_pairs["train"]),
                "validation": Dataset.from_list(all_pairs["val"]),
            }
        ).save_to_disk(str(ds_dir))

        jsonl_dir = Path("/mnt/halo/datasets/liveclaim-v1-smpo-jsonl")
        jsonl_dir.mkdir(parents=True, exist_ok=True)
        train_jsonl = jsonl_dir / "smpo_train.jsonl"
        val_jsonl = jsonl_dir / "smpo_val.jsonl"
        _write_jsonl(train_jsonl, all_pairs["train"])
        _write_jsonl(val_jsonl, all_pairs["val"])

        api = HfApi()
        for local_f, repo_f in [(train_jsonl, "smpo_train.jsonl"), (val_jsonl, "smpo_val.jsonl")]:
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=repo_f,
                repo_id=hf_dataset_id,
                repo_type="dataset",
            )
        ds_info = api.dataset_info(hf_dataset_id)
        assert ds_info.private is True, f"Dataset {hf_dataset_id} must remain private!"

        gen_seconds = round(time.perf_counter() - t0, 2)
        stats: dict[str, Any] = {
            "model_path": model_path,
            "hf_dataset_id": hf_dataset_id,
            "k_rollouts": k_rollouts,
            "temperature": temperature,
            "train_source_rows": len(split_rows["train"]),
            "val_source_rows": len(split_rows["val"]),
            "train_pairs": len(all_pairs["train"]),
            "val_pairs": len(all_pairs["val"]),
            "on_policy_train_pairs": on_policy_counts["train"],
            "programmatic_train_pairs": programmatic_counts["train"],
            "on_policy_val_pairs": on_policy_counts["val"],
            "on_policy_chosen_rows_train": on_policy_chosen_counts["train"],
            "on_policy_chosen_rows_val": on_policy_chosen_counts["val"],
            "mean_reward_gap_train": round(sum(gaps["train"]) / len(gaps["train"]), 6) if gaps["train"] else 0.0,
            "mean_reward_gap_val": round(sum(gaps["val"]) / len(gaps["val"]), 6) if gaps["val"] else 0.0,
            "rejected_error_breakdown": dict(err_breakdown.most_common()),
            "generation_seconds": gen_seconds,
            "hf_private": bool(ds_info.private),
        }
        (jsonl_dir / "smpo_pair_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        volume.commit()
        return stats
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    res = generate_pairs.remote()
    out_path = Path("projects/liveclaim/artifacts/smpo_pair_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
