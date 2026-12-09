"""Generate on-policy K=4 rollouts in parallel on Modal H200 and build SMPO preference pairs."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-rewindcast-smpo-pairs")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

rollout_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        "projects/rewindcast",
        "/workspace/projects/rewindcast",
        ignore=["data_cache", "data_cache/**", "artifacts", "artifacts/**", "**/__pycache__", ".pytest_cache"],
    )
)


def _split_inkling_parts(raw: str) -> tuple[str, str]:
    t = raw or ""
    thinking = ""
    if "<|content_thinking|>" in t:
        after = t.split("<|content_thinking|>", 1)[1]
        thinking = after.split("<|end_message|>", 1)[0].strip()
    ans = t
    if "<|content_text|>" in ans:
        ans = ans.rsplit("<|content_text|>", 1)[-1]
    for m in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
        if m in ans:
            ans = ans.split(m, 1)[0]
    return thinking, ans.strip()


@app.function(
    image=rollout_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_one_rollout(
    rollout_idx: int,
    shard_idx: int,
    num_shards: int,
    sft_merged_dir: str,
    batch_size: int = 24,
    max_new_tokens: int = 768,
    reasoning_effort: float = 0.2,
    data_version: str = "v1",
    max_train: int = 0,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    from halo.models.families.inkling2 import apply_inkling2_patches
    from projects.rewindcast.core.schema import build_forecast_messages
    from projects.rewindcast.core.verifier import score_row
    from projects.rewindcast.eval.eval_rewindcast import _generate_batch_hf, _render_inkling_prompt

    apply_inkling2_patches()

    tokenizer = AutoTokenizer.from_pretrained(sft_merged_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForImageTextToText.from_pretrained(sft_merged_dir, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    out_by_split: dict[str, list[dict[str, Any]]] = {}
    seed = 1000 + rollout_idx * 97 + shard_idx * 17
    for split_name in ("train", "val"):
        all_rows = [
            json.loads(l)
            for l in Path(f"/workspace/projects/rewindcast/data/{data_version}/{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        if split_name == "train" and max_train > 0 and len(all_rows) > max_train:
            step = len(all_rows) / max_train
            all_rows = [all_rows[int(i * step)] for i in range(max_train)]
        rows = [r for i, r in enumerate(all_rows) if i % num_shards == shard_idx]
        prompts = [_render_inkling_prompt(tokenizer, build_forecast_messages(r), reasoning_effort) for r in rows]
        outs, _ = _generate_batch_hf(
            model,
            tokenizer,
            prompts,
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=0.80,
            batch_size=batch_size,
        )
        scored = []
        for r, out in zip(rows, outs):
            th, ans = _split_inkling_parts(out)
            sc = score_row(out, r)
            scored.append(
                {
                    "id": r["id"],
                    "reward": sc["composite_reward"],
                    "thinking": th,
                    "answer": ans,
                    "strict": sc["strict_grounded_pass"],
                    "brier": sc["brier_score"],
                    "prob": sc["probability"],
                    "all_quotes": sc["all_quotes_exact"],
                }
            )
        out_by_split[split_name] = scored
    return {"rollout_idx": rollout_idx, "shard_idx": shard_idx, "splits": out_by_split}


@app.function(
    image=rollout_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=600,
)
def save_smpo_dataset(split_pairs: dict[str, list[dict[str, Any]]], dataset_name: str = "rewindcast-v1-smpo") -> dict[str, int]:
    from datasets import Dataset, DatasetDict

    volume.reload()
    ds_dir = Path(f"/mnt/halo/datasets/{dataset_name}")
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict(
        {
            "train": Dataset.from_list(split_pairs["train"]),
            "validation": Dataset.from_list(split_pairs["val"]),
        }
    ).save_to_disk(str(ds_dir))

    out_jsonl_dir = Path(f"/mnt/halo/datasets/{dataset_name}-jsonl")
    out_jsonl_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        with (out_jsonl_dir / f"smpo_{sp}.jsonl").open("w", encoding="utf-8") as fh:
            for item in split_pairs[sp]:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    volume.commit()
    return {"train": len(split_pairs["train"]), "val": len(split_pairs["val"])}


@app.local_entrypoint()
def main(
    sft_merged_dir: str = "/mnt/halo/checkpoints/rewindcast-sft-inkling2-mini-merged",
    k_rollouts: int = 3,
    num_shards: int = 3,
    batch_size: int = 24,
    min_gap: float = 0.05,
    version: str = "v1",
    data_version: str = "v1",
    max_train: int = 0,
) -> None:
    from projects.rewindcast.core.schema import build_forecast_messages
    from projects.rewindcast.core.verifier import score_row

    t0 = time.perf_counter()
    handles = [
        run_one_rollout.spawn(
            rollout_idx=k,
            shard_idx=sh,
            num_shards=num_shards,
            sft_merged_dir=sft_merged_dir,
            batch_size=batch_size,
            data_version=data_version,
            max_train=max_train,
        )
        for k in range(k_rollouts)
        for sh in range(num_shards)
    ]
    shard_outs = [h.get() for h in handles]

    # Merge shards by (split, row_id)
    draws_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {"train": {}, "val": {}}
    for so in shard_outs:
        for sp in ("train", "val"):
            for item in so["splits"][sp]:
                draws_by_split[sp].setdefault(item["id"], []).append(item)

    # Save ALL raw draws locally so pair curation never needs another GPU rollout!
    raw_draws_path = Path(f"projects/rewindcast/data_cache/onpolicy_draws_{version}.json")
    raw_draws_path.parent.mkdir(parents=True, exist_ok=True)
    raw_draws_path.write_text(json.dumps(draws_by_split, ensure_ascii=False), encoding="utf-8")

    sft_suffix = f"_sft_{version}" if version in ("v2", "v3") else "_sft"
    smpo_prefix = f"smpo_{version}_" if version in ("v2", "v3") else "smpo_"
    ds_name = f"rewindcast-{version}-smpo"

    split_pairs: dict[str, list[dict[str, Any]]] = {}
    stats: dict[str, Any] = {"version": version, "data_version": data_version, "k_rollouts": k_rollouts, "num_shards": num_shards, "min_gap": min_gap, "splits": {}}

    for split_name in ("train", "val"):
        rows = [
            json.loads(l)
            for l in Path(f"projects/rewindcast/data/{data_version}/{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        sft_path = Path(f"projects/rewindcast/data/{data_version}/{split_name}{sft_suffix}.jsonl")
        sft_map = {}
        if sft_path.exists():
            for l in sft_path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    sft_map[obj["id"]] = obj["messages"][-1]

        pairs: list[dict[str, Any]] = []
        gaps: list[float] = []
        natural = 0
        for r in rows:
            draws = list(draws_by_split[split_name].get(r["id"], []))
            if not draws:
                continue
            draws.sort(key=lambda d: d["reward"], reverse=True)
            best, worst = draws[0], draws[-1]
            msgs_prompt = build_forecast_messages(r)

            # Pure on-policy pair: strict, calibrated, non-catastrophic Brier, clear reward advantage over worst rollout
            if (
                best["strict"]
                and best["brier"] <= 0.34
                and abs(best.get("prob", 0.5) - 0.5) <= 0.28
                and (best["reward"] - worst["reward"]) >= min_gap
                and best["answer"] != worst["answer"]
            ):
                pairs.append(
                    {
                        "prompt": msgs_prompt,
                        "chosen": [{"role": "assistant", "reasoning_content": best["thinking"], "content": best["answer"]}],
                        "rejected": [{"role": "assistant", "reasoning_content": worst["thinking"], "content": worst["answer"]}],
                    }
                )
                gaps.append(best["reward"] - worst["reward"])
                natural += 1
            elif r["id"] in sft_map:
                t_msg = sft_map[r["id"]]
                t_sc = score_row(t_msg["content"], r)
                if (
                    t_sc["strict_grounded_pass"]
                    and t_sc["brier_score"] <= 0.32
                    and abs(t_sc["probability"] - 0.5) <= 0.26
                    and (t_sc["composite_reward"] - worst["reward"]) >= min_gap
                    and t_msg["content"] != worst["answer"]
                ):
                    pairs.append(
                        {
                            "prompt": msgs_prompt,
                            "chosen": [t_msg],
                            "rejected": [{"role": "assistant", "reasoning_content": worst["thinking"], "content": worst["answer"]}],
                        }
                    )
                    gaps.append(t_sc["composite_reward"] - worst["reward"])

        split_pairs[split_name] = pairs
        stats["splits"][split_name] = {
            "source_rows": len(rows),
            "pairs": len(pairs),
            "natural_on_policy": natural,
            "mean_reward_gap": round(sum(gaps) / max(1, len(gaps)), 4),
        }
        out_p = Path(f"projects/rewindcast/data/{data_version}/{smpo_prefix}{split_name}.jsonl")
        with out_p.open("w", encoding="utf-8") as fh:
            for item in pairs:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    save_smpo_dataset.remote(split_pairs, dataset_name=ds_name)
    stats["rollout_seconds"] = round(time.perf_counter() - t0, 2)
    out = Path(f"projects/rewindcast/artifacts/smpo_{version}_pair_stats.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
