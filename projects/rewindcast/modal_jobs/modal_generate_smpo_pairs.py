"""Generate on-policy K=4 rollouts on train/val from Stage-1 SFT and build SMPO preference pairs."""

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
    timeout=4 * 3600,
)
def generate_pairs(
    sft_merged_dir: str = "/mnt/halo/checkpoints/rewindcast-sft-inkling2-mini-merged",
    k_rollouts: int = 4,
    batch_size: int = 16,
    reasoning_effort: float = 0.2,
    min_gap: float = 0.08,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset, DatasetDict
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

    t0 = time.perf_counter()
    split_pairs: dict[str, list[dict[str, Any]]] = {}
    stats: dict[str, Any] = {"k_rollouts": k_rollouts, "min_gap": min_gap, "splits": {}}

    for split_name in ("train", "val"):
        rows = [
            json.loads(l)
            for l in Path(f"/workspace/projects/rewindcast/data/v1/{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        # Load teacher SFT trace as fallback high-quality chosen if all K on-policy draws fail strict pass
        sft_path = Path(f"/workspace/projects/rewindcast/data/v1/{split_name}_sft.jsonl")
        sft_map = {}
        if sft_path.exists():
            for l in sft_path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    sft_map[obj["id"]] = obj["messages"][-1]

        prompts = [_render_inkling_prompt(tokenizer, build_forecast_messages(r), reasoning_effort) for r in rows]
        per_row_draws: list[list[tuple[float, str, str, dict[str, Any]]]] = [[] for _ in rows]

        for k in range(k_rollouts):
            outs, _ = _generate_batch_hf(
                model,
                tokenizer,
                prompts,
                seed=1000 + k * 97,
                max_new_tokens=1024,
                temperature=0.80,
                batch_size=batch_size,
            )
            for idx, (r, out) in enumerate(zip(rows, outs)):
                thinking, ans = _split_inkling_parts(out)
                sc = score_row(out, r)
                per_row_draws[idx].append((sc["composite_reward"], thinking, ans, sc))

        pairs: list[dict[str, Any]] = []
        gaps: list[float] = []
        natural = 0
        for r, draws in zip(rows, per_row_draws):
            draws.sort(key=lambda x: x[0], reverse=True)
            best_r, best_th, best_ans, best_sc = draws[0]
            worst_r, worst_th, worst_ans, worst_sc = draws[-1]

            msgs_prompt = build_forecast_messages(r)
            if best_sc["strict_grounded_pass"] and (best_r - worst_r) >= min_gap and best_ans != worst_ans:
                chosen_msg = {"role": "assistant", "reasoning_content": best_th, "content": best_ans}
                rejected_msg = {"role": "assistant", "reasoning_content": worst_th, "content": worst_ans}
                pairs.append({"prompt": msgs_prompt, "chosen": [chosen_msg], "rejected": [rejected_msg]})
                gaps.append(best_r - worst_r)
                natural += 1
            elif split_name == "train" and r["id"] in sft_map:
                t_msg = sft_map[r["id"]]
                t_sc = score_row(t_msg["content"], r)
                if t_sc["composite_reward"] - worst_r >= min_gap and t_msg["content"] != worst_ans:
                    rejected_msg = {"role": "assistant", "reasoning_content": worst_th, "content": worst_ans}
                    pairs.append({"prompt": msgs_prompt, "chosen": [t_msg], "rejected": [rejected_msg]})
                    gaps.append(t_sc["composite_reward"] - worst_r)

        split_pairs[split_name] = pairs
        stats["splits"][split_name] = {
            "source_rows": len(rows),
            "pairs": len(pairs),
            "natural_on_policy": natural,
            "mean_reward_gap": round(sum(gaps) / max(1, len(gaps)), 4),
        }

    ds_dir = Path("/mnt/halo/datasets/rewindcast-v1-smpo")
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict(
        {
            "train": Dataset.from_list(split_pairs["train"]),
            "validation": Dataset.from_list(split_pairs["val"]),
        }
    ).save_to_disk(str(ds_dir))

    # Also save JSONL copies on volume for HF dataset archival
    out_jsonl_dir = Path("/mnt/halo/datasets/rewindcast-v1-smpo-jsonl")
    out_jsonl_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        with (out_jsonl_dir / f"smpo_{sp}.jsonl").open("w", encoding="utf-8") as fh:
            for item in split_pairs[sp]:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats["rollout_seconds"] = round(time.perf_counter() - t0, 2)
    volume.commit()
    return stats


@app.local_entrypoint()
def main(k_rollouts: int = 4, batch_size: int = 16) -> None:
    res = generate_pairs.remote(k_rollouts=k_rollouts, batch_size=batch_size)
    out = Path("projects/rewindcast/artifacts/smpo_pair_stats.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
