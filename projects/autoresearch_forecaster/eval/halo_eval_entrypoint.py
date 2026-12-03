"""Official single-command Halo Competition evaluation script (`finetune.eval_command`).

Runs from a clean checkout inside the Halo image (no tokens, no extra installs, outputs written outside repo).
Scores a local or HuggingFace Hub model across 3 seeds on held-out fresh games + in-domain unseen diffs +
end-to-end Budget-K autoresearch filter utility + general non-regression checks (GSM8K + IFEval-style).

Example:
    python projects/autoresearch_forecaster/eval/halo_eval_entrypoint.py \
        --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
        --eval-dataset <HF_USER>/halo-autoresearch-forecaster-dataset \
        --output-dir /tmp/halo_eval_out
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from projects.autoresearch_forecaster.eval.general_check import (
    INSTRUCTION_CHECKS,
    load_gsm8k_slice,
    score_gsm8k_prediction,
    verify_instruction_check,
)
from projects.autoresearch_forecaster.eval.run_benchmark import simulate_autoresearch_budget_loop
from projects.autoresearch_forecaster.eval.scoring import aggregate_consensus_rows, summarize_eval_predictions


def _load_eval_rows(source: str, split: str) -> list[dict[str, Any]]:
    p = Path(source)
    if p.exists() and p.is_file():
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    try:
        from huggingface_hub import hf_hub_download

        local_file = hf_hub_download(repo_id=source, filename=f"data/{split}.jsonl", repo_type="dataset")
        return [json.loads(l) for l in Path(local_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    except Exception:
        from datasets import load_dataset

        ds = load_dataset(source, split=split)
        return [dict(row) for row in ds]


def _maybe_patch_nemotron_h() -> None:
    """Apply Halo's Mamba-2 scan patch when running inside Halo so eval matches training numerics."""
    try:
        from halo.models.families.nemotron_h import apply_nemotron_h_patches

        apply_nemotron_h_patches()
    except Exception:
        pass


def _render_prompts(tokenizer: Any, prompts: list[list[dict[str, str]]], enable_thinking: bool = False) -> list[str]:
    out: list[str] = []
    for p in prompts:
        try:
            out.append(tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking))
        except TypeError:
            out.append(tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True))
    return out


@torch.no_grad()
def _generate_batch_hf(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[list[dict[str, str]]],
    seed: int,
    max_new_tokens: int = 1024,
    temperature: float = 0.2,
    batch_size: int = 4,
    enable_thinking: bool = False,
) -> list[str]:
    """Generate completions cleanly using transformers."""
    torch.manual_seed(seed)
    rendered = _render_prompts(tokenizer, prompts, enable_thinking=enable_thinking)
    outputs: list[str] = []
    for start in range(0, len(rendered), batch_size):
        chunk = rendered[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=3584).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-4),
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
        for row_ids in gen:
            outputs.append(tokenizer.decode(row_ids[in_len:], skip_special_tokens=True))
    return outputs


def _generate_batch_vllm(
    llm: Any,
    prompts: list[list[dict[str, str]]],
    seed: int,
    max_new_tokens: int = 1024,
    temperature: float = 0.2,
    enable_thinking: bool = False,
) -> list[str]:
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    rendered = _render_prompts(tok, prompts, enable_thinking=enable_thinking)
    params = SamplingParams(
        temperature=temperature,
        top_p=0.95 if temperature > 0.0 else 1.0,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    outs = llm.generate(rendered, params)
    return [o.outputs[0].text for o in outs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Official Halo Competition 3-seed evaluation entrypoint.")
    parser.add_argument("--model", type=str, required=True, help="HF Hub ID or local checkpoint directory.")
    parser.add_argument("--eval-dataset", type=str, required=True, help="HF dataset repo ID or local JSONL path.")
    parser.add_argument("--eval-split", type=str, default="test_fresh_games")
    parser.add_argument("--seeds", type=str, default="42,137,271")
    parser.add_argument("--max-items", type=int, default=0, help="Optional cap on eval items (0 = all).")
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable model <think> reasoning mode.")
    parser.add_argument("--use-vllm", action="store_true", help="Use vLLM engine (recommended inside Halo vLLM image).")
    parser.add_argument("--enable-prefix-caching", action="store_true", help="Enable vLLM automatic prefix caching.")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto", help="vLLM KV cache dtype (auto or fp8).")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--run-general-check", action="store_true", help="Also run GSM8K + 20 instruction checks.")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/halo_eval_out"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_eval_rows(args.eval_dataset, args.eval_split)
    if args.max_items > 0:
        rows = rows[: args.max_items]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    llm = None
    model = None
    tokenizer = None
    if args.use_vllm:
        from vllm import LLM

        llm_kwargs = {
            "model": args.model,
            "tensor_parallel_size": args.tp_size,
            "dtype": "bfloat16",
            "mamba_ssm_cache_dtype": "float32",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.90,
        }
        if args.enable_prefix_caching:
            llm_kwargs["enable_prefix_caching"] = True
        if args.kv_cache_dtype != "auto":
            llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
        llm = LLM(**llm_kwargs)
    else:
        _maybe_patch_nemotron_h()
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
        )
        model.eval()

    def _gen(
        batch_prompts: list[list[dict[str, str]]],
        seed: int,
        temperature: float,
        max_toks: int,
        enable_thinking: bool = False,
    ) -> list[str]:
        if llm is not None:
            return _generate_batch_vllm(
                llm,
                batch_prompts,
                seed=seed,
                max_new_tokens=max_toks,
                temperature=temperature,
                enable_thinking=enable_thinking,
            )
        return _generate_batch_hf(
            model,
            tokenizer,
            batch_prompts,
            seed=seed,
            max_new_tokens=max_toks,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

    per_seed: dict[str, Any] = {}
    all_preds: list[dict[str, Any]] = []
    prompts = [r["prompt"] for r in rows]

    for s in seeds:
        comps = _gen(prompts, seed=s, temperature=0.2, max_toks=args.max_new_tokens, enable_thinking=args.enable_thinking)
        items = [
            {
                "id": r.get("id", str(i)),
                "game": r.get("game", "unknown"),
                "seed": s,
                "completion": c,
                "ground_truth": r["ground_truth"],
            }
            for i, (r, c) in enumerate(zip(rows, comps, strict=True))
        ]
        per_seed[str(s)] = summarize_eval_predictions(items)
        all_preds.extend(items)

    preds_path = args.output_dir / f"preds_{args.eval_split}.jsonl"
    preds_path.write_text("\n".join(json.dumps(x) for x in all_preds) + "\n", encoding="utf-8")
    try:
        sim = simulate_autoresearch_budget_loop(preds_path)
        budget_loop = sim if sim else None
    except Exception:
        budget_loop = None

    consensus_n3 = None
    budget_loop_consensus = None
    if len(seeds) >= 2:
        cons_rows = aggregate_consensus_rows(all_preds, consensus_mode="majority")
        consensus_n3 = summarize_eval_predictions(cons_rows)
        cons_path = args.output_dir / f"preds_{args.eval_split}_consensus_n{len(seeds)}.jsonl"
        cons_path.write_text("\n".join(json.dumps(x) for x in cons_rows) + "\n", encoding="utf-8")
        try:
            sim_c = simulate_autoresearch_budget_loop(cons_path)
            budget_loop_consensus = sim_c if sim_c else None
        except Exception:
            budget_loop_consensus = None

    keys = ["valid_format_pct", "forecast_skill", "brier_score", "ece", "pairwise_acc_pct", "violation_f1"]
    mean_metrics = {
        k: round(
            sum(per_seed[str(s)][k] for s in seeds if per_seed[str(s)].get(k) is not None)
            / max(sum(1 for s in seeds if per_seed[str(s)].get(k) is not None), 1),
            4,
        )
        for k in keys
    }

    report: dict[str, Any] = {
        "model": args.model,
        "eval_dataset": args.eval_dataset,
        "eval_split": args.eval_split,
        "enable_thinking": bool(args.enable_thinking),
        "max_new_tokens": int(args.max_new_tokens),
        "n_items": len(rows),
        "seeds": seeds,
        "mean_metrics": mean_metrics,
        "consensus_n3_metrics": consensus_n3,
        "per_seed": per_seed,
        "budget_k_utility": budget_loop,
        "budget_k_utility_consensus": budget_loop_consensus,
    }

    if args.run_general_check:
        try:
            gsm = load_gsm8k_slice(40)
        except Exception:
            cand_gc = Path(args.eval_dataset).parent / "general_check_prompts.json"
            if not cand_gc.exists():
                from huggingface_hub import hf_hub_download

                cand_gc = Path(
                    hf_hub_download(
                        repo_id=args.eval_dataset,
                        filename="data/general_check_prompts.json",
                        repo_type="dataset",
                    )
                )
            gsm = json.loads(cand_gc.read_text(encoding="utf-8"))["gsm"]
        gsm_comps = _gen([x["prompt"] for x in gsm], seed=42, temperature=0.0, max_toks=2048, enable_thinking=True)
        gsm_acc = (
            100.0 * sum(score_gsm8k_prediction(c, x["answer"]) for c, x in zip(gsm_comps, gsm, strict=True)) / len(gsm)
        )

        if_prompts = [[{"role": "user", "content": x["prompt"]}] for x in INSTRUCTION_CHECKS]
        if_comps = _gen(if_prompts, seed=42, temperature=0.0, max_toks=2048, enable_thinking=True)
        if_acc = (
            100.0
            * sum(verify_instruction_check(x["check"], c) for x, c in zip(INSTRUCTION_CHECKS, if_comps, strict=True))
            / len(INSTRUCTION_CHECKS)
        )
        report["general_check"] = {
            "gsm8k_40_acc_pct": round(gsm_acc, 2),
            "instruction_20_acc_pct": round(if_acc, 2),
        }

    summary_path = args.output_dir / f"summary_{args.eval_split}.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
