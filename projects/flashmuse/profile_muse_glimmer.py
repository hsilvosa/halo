#!/usr/bin/env python
"""Standalone read-only profiler for Muse Glimmer 30B SFT LoRA (muse-glimmer-30b-sft-lora-1gpu).

Hooks Halo's sft.py execution in-process (the same way scripts/benchmarks/reference/recording.py
does) without modifying any Halo source file. Measures:
  - Active token fraction (labels[:, 1:] != -100)
  - Steady-state step times, tok/s/GPU, and peak allocated/reserved VRAM (steps 6..N)
  - Coarse phase breakdown (backbone fwd, lm_head/loss fwd, record_loss_metrics, backward, optimizer)
  - Top-30 CUDA operators via torch.profiler on a single steady-state step (step 7)
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import halo.entrypoints.script as script_runner  # noqa: E402
from halo.trainers.distributed_trainer import DistributedTrainerMixin  # noqa: E402
from halo.trainers.sft import DistributedSFTTrainer  # noqa: E402
import halo.trainers.sft as sft_module  # noqa: E402


def _render_config(ref_root: Path, seq: int, batch: int, steps: int, out_dir: Path) -> Path:
    template_path = REPO_ROOT / "scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml"
    text = template_path.read_text(encoding="utf-8")
    data_path = ref_root / "data" / "muse-glimmer-30b-sft-lora-1gpu" / f"s{seq}" / "halo"
    if not data_path.exists():
        raise FileNotFoundError(f"Canonical data not found at {data_path}; run compare.py data first.")
    replacements = {
        "${REF_DATA}": str(data_path),
        "${REF_SEQ}": str(seq),
        "${REF_BATCH}": str(batch),
        "${REF_STEPS}": str(steps),
        "${REF_OUTPUT_DIR}": str(out_dir / "trainer_out"),
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    cfg_path = out_dir / f"profile_{seq}x{batch}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def _categorize_op(name: str) -> str:
    low = name.lower()
    if "flash" in low or "fmha" in low or "sdpa" in low or "attention" in low:
        return "attention"
    if "gemm" in low or "mm" in low or "matmul" in low or "linear" in low or "cublas" in low:
        return "gemm/linear"
    if "tanh" in low:
        return "tanh_softcap"
    if "cross_entropy" in low or "nll" in low or "log_softmax" in low or "softmax" in low:
        return "loss/softmax"
    if "rms" in low or "rsqrt" in low or "layer_norm" in low or "mean" in low:
        return "rmsnorm"
    if "silu" in low or "sigmoid" in low or "mul" in low:
        return "glu/gate/act"
    if "rotary" in low or "sin" in low or "cos" in low:
        return "rope"
    if "adam" in low or "foreach" in low:
        return "optimizer"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-root", required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--profile-step", type=int, default=7)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="muse_prof_") as tmp:
        tmp_dir = Path(tmp)
        cfg_path = _render_config(Path(args.ref_root), args.seq, args.batch, args.steps, tmp_dir)

        state: dict[str, Any] = {
            "step_idx": 0,
            "active_ratios": [],
            "step_tokens": [],
            "step_times_s": [],
            "phase_ms": [],
            "peak_alloc_gib": 0.0,
            "peak_res_gib": 0.0,
            "profiler_ops": [],
            "profiler_categories": {},
            "prof": None,
            "cur_step_events": {},
        }

        def _cuda_ms(start_ev: torch.cuda.Event, end_ev: torch.cuda.Event) -> float:
            return float(start_ev.elapsed_time(end_ev))

        orig_record_metrics = sft_module._record_loss_metrics

        def wrapped_record_metrics(*m_args, **m_kwargs):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            res = orig_record_metrics(*m_args, **m_kwargs)
            e.record()
            state["cur_step_events"].setdefault("metrics", []).append((s, e))
            return res

        sft_module._record_loss_metrics = wrapped_record_metrics

        orig_compute_loss = DistributedSFTTrainer.compute_loss

        def wrapped_compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            if labels is not None:
                shift = labels[:, 1:]
                valid = (shift != -100).sum().item()
                total = shift.numel()
                if total > 0:
                    state["cur_step_events"].setdefault("active_valid", 0)
                    state["cur_step_events"].setdefault("active_total", 0)
                    state["cur_step_events"]["active_valid"] += int(valid)
                    state["cur_step_events"]["active_total"] += int(total)
            mask = inputs.get("attention_mask")
            toks = int((mask != 0).sum().item()) if mask is not None else int(inputs["input_ids"].numel())
            state["cur_step_events"]["tokens"] = state["cur_step_events"].get("tokens", 0) + toks

            # Hook language_model + lm_head once on the unwrapped model
            if not getattr(model, "_prof_hooked", False):
                unwrapped = model.module if hasattr(model, "module") else model
                # For PEFT PeftModelForCausalLM / PeftModel -> base_model.model
                base = getattr(unwrapped, "base_model", unwrapped)
                inner = getattr(base, "model", base)
                # MuseGlimmerForConditionalGeneration has .model (MuseGlimmerModel) and .lm_head
                core = getattr(inner, "model", inner)
                lm_head = getattr(inner, "lm_head", None)
                if core is not None:
                    def _pre_core(_m, _in):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        state["cur_step_events"].setdefault("core_s", []).append(ev)

                    def _post_core(_m, _in, _out):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        state["cur_step_events"].setdefault("core_e", []).append(ev)

                    core.register_forward_pre_hook(_pre_core)
                    core.register_forward_hook(_post_core)
                if lm_head is not None:
                    def _pre_head(_m, _in):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        state["cur_step_events"].setdefault("head_s", []).append(ev)

                    def _post_head(_m, _in, _out):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        state["cur_step_events"].setdefault("head_e", []).append(ev)

                    lm_head.register_forward_pre_hook(_pre_head)
                    lm_head.register_forward_hook(_post_head)
                setattr(model, "_prof_hooked", True)

            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            out = orig_compute_loss(self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            ev_e.record()
            state["cur_step_events"].setdefault("fwd_loss", []).append((ev_s, ev_e))
            return out

        DistributedSFTTrainer.compute_loss = wrapped_compute_loss

        orig_training_step = DistributedTrainerMixin.training_step

        def wrapped_training_step(self, model, inputs, num_items_in_batch=None):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            res = orig_training_step(self, model, inputs, num_items_in_batch=num_items_in_batch)
            ev_e.record()
            state["cur_step_events"].setdefault("train_step", []).append((ev_s, ev_e))
            return res

        DistributedTrainerMixin.training_step = wrapped_training_step

        class ProfilingCallback(TrainerCallback):
            def on_train_begin(self, c_args, t_state, control, **kwargs):
                torch.cuda.synchronize()
                state["prev_end"] = time.perf_counter()

            def on_step_begin(self, c_args, t_state, control, **kwargs):
                state["cur_step_events"] = {}
                next_step = state["step_idx"] + 1
                if next_step == args.profile_step:
                    torch.cuda.synchronize()
                    prof = torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        record_shapes=False,
                        profile_memory=False,
                        with_stack=False,
                    )
                    prof.__enter__()
                    state["prof"] = prof

            def on_step_end(self, c_args, t_state, control, **kwargs):
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_wall_s = now - state["prev_end"]
                state["step_idx"] += 1
                step_num = state["step_idx"]

                if state["prof"] is not None:
                    state["prof"].__exit__(None, None, None)
                    avgs = state["prof"].key_averages()
                    rows = []
                    cat_totals: dict[str, float] = {}
                    total_cuda_us = sum(getattr(item, "self_device_time_total", 0.0) or getattr(item, "self_cuda_time_total", 0.0) for item in avgs)
                    for item in sorted(
                        avgs,
                        key=lambda x: getattr(x, "self_device_time_total", 0.0) or getattr(x, "self_cuda_time_total", 0.0),
                        reverse=True,
                    ):
                        cuda_us = float(getattr(item, "self_device_time_total", 0.0) or getattr(item, "self_cuda_time_total", 0.0))
                        cpu_us = float(getattr(item, "self_cpu_time_total", 0.0))
                        cat = _categorize_op(item.key)
                        cat_totals[cat] = cat_totals.get(cat, 0.0) + cuda_us
                        if len(rows) < 35:
                            rows.append({
                                "op": item.key,
                                "category": cat,
                                "count": int(item.count),
                                "self_cuda_ms": round(cuda_us / 1000.0, 3),
                                "self_cuda_pct": round(100.0 * cuda_us / max(total_cuda_us, 1.0), 2),
                                "self_cpu_ms": round(cpu_us / 1000.0, 3),
                            })
                    state["profiler_ops"] = rows
                    state["profiler_categories"] = {
                        k: {"self_cuda_ms": round(v / 1000.0, 3), "pct": round(100.0 * v / max(total_cuda_us, 1.0), 2)}
                        for k, v in sorted(cat_totals.items(), key=lambda kv: kv[1], reverse=True)
                    }
                    state["profiler_total_cuda_ms"] = round(total_cuda_us / 1000.0, 3)
                    state["prof"] = None

                ev = state["cur_step_events"]
                core_ms = sum(_cuda_ms(s, e) for s, e in zip(ev.get("core_s", []), ev.get("core_e", [])))
                head_ms = sum(_cuda_ms(s, e) for s, e in zip(ev.get("head_s", []), ev.get("head_e", [])))
                fwd_loss_ms = sum(_cuda_ms(s, e) for s, e in ev.get("fwd_loss", []))
                metrics_ms = sum(_cuda_ms(s, e) for s, e in ev.get("metrics", []))
                train_step_ms = sum(_cuda_ms(s, e) for s, e in ev.get("train_step", []))
                bwd_ms = max(0.0, train_step_ms - fwd_loss_ms)
                opt_ms = max(0.0, step_wall_s * 1000.0 - train_step_ms)

                valid = ev.get("active_valid", 0)
                total = ev.get("active_total", 1)
                state["active_ratios"].append(valid / max(total, 1))
                state["step_tokens"].append(int(ev.get("tokens", 0)))
                state["step_times_s"].append(step_wall_s)
                state["phase_ms"].append({
                    "step": step_num,
                    "wall_ms": round(step_wall_s * 1000.0, 2),
                    "core_fwd_ms": round(core_ms, 2),
                    "lm_head_linear_ms": round(head_ms, 2),
                    "fwd_plus_loss_ms": round(fwd_loss_ms, 2),
                    "head_plus_loss_ms": round(max(0.0, fwd_loss_ms - core_ms), 2),
                    "record_metrics_ms": round(metrics_ms, 2),
                    "backward_ms": round(bwd_ms, 2),
                    "optimizer_and_other_ms": round(opt_ms, 2),
                    "active_ratio": round(valid / max(total, 1), 4),
                })

                state["peak_alloc_gib"] = max(state["peak_alloc_gib"], torch.cuda.max_memory_allocated() / 2**30)
                state["peak_res_gib"] = max(state["peak_res_gib"], torch.cuda.max_memory_reserved() / 2**30)
                state["prev_end"] = time.perf_counter()

        orig_build_callbacks = script_runner.configure_balancing_and_build_callbacks

        def build_callbacks(*cb_args, **cb_kwargs):
            return [*orig_build_callbacks(*cb_args, **cb_kwargs), ProfilingCallback()]

        script_runner.configure_balancing_and_build_callbacks = build_callbacks

        sys.argv = [
            str(REPO_ROOT / "scripts/training/sft.py"),
            str(cfg_path),
            "--model_revision=1297fd7dfeac4598948a5d15886968435c81c2b7",
        ]
        runpy.run_path(sys.argv[0], run_name="__main__")

    # Compute steady-state summary excluding warmup (1..5) and profiler step (args.profile_step)
    steady_indices = [
        i for i in range(len(state["step_times_s"]))
        if (i + 1) >= 6 and (i + 1) != args.profile_step
    ]
    if not steady_indices:
        steady_indices = [i for i in range(len(state["step_times_s"])) if (i + 1) >= 6]

    steady_walls = [state["step_times_s"][i] for i in steady_indices]
    steady_toks = [state["step_tokens"][i] for i in steady_indices]
    med_wall_s = statistics.median(steady_walls)
    tok_s_per_gpu = sum(steady_toks) / sum(steady_walls)

    steady_phases = [state["phase_ms"][i] for i in steady_indices]
    avg_phase = {}
    for k in ("wall_ms", "core_fwd_ms", "lm_head_linear_ms", "fwd_plus_loss_ms", "head_plus_loss_ms", "record_metrics_ms", "backward_ms", "optimizer_and_other_ms"):
        avg_phase[k] = round(sum(p[k] for p in steady_phases) / len(steady_phases), 2)

    summary = {
        "seq": args.seq,
        "batch": args.batch,
        "gpu_name": torch.cuda.get_device_name(0),
        "steps_run": len(state["step_times_s"]),
        "steady_steps": [i + 1 for i in steady_indices],
        "median_step_s": round(med_wall_s, 4),
        "tokens_per_second_per_gpu": round(tok_s_per_gpu, 2),
        "peak_allocated_gib": round(state["peak_alloc_gib"], 2),
        "peak_reserved_gib": round(state["peak_res_gib"], 2),
        "mean_active_token_ratio": round(sum(state["active_ratios"]) / max(len(state["active_ratios"]), 1), 4),
        "steady_phase_avg_ms": avg_phase,
        "per_step_phases": state["phase_ms"],
        "profiler_total_cuda_ms": state.get("profiler_total_cuda_ms"),
        "profiler_categories": state["profiler_categories"],
        "profiler_top35_cuda_ops": state["profiler_ops"],
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[profile] seq={args.seq} batch={args.batch}: {tok_s_per_gpu:.1f} tok/s, "
          f"step={med_wall_s*1000:.1f}ms, peak={state['peak_alloc_gib']:.2f}GiB, "
          f"active={summary['mean_active_token_ratio']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
