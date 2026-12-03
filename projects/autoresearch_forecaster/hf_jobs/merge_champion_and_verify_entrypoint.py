"""Merge Champion Soup (40% S5 + 20% S6 + 40% S7) into BF16 and verify official halo_eval_entrypoint.py.

By default runs in-container to `/tmp/champion_bf16` (zero private HF Hub quota consumed) and executes
`projects/autoresearch_forecaster/eval/halo_eval_entrypoint.py` twice on 1x H200:
  1. Merged standalone BF16 Champion (`/tmp/champion_bf16`)
  2. Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`/mnt/base_model`)

Only uploads the merged BF16 Hub checkpoint when `--push-public-repo <repo_id>` is explicitly passed.
"""

import argparse
import io
import json
import os
import sys
import tarfile
from pathlib import Path

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    BASE_MODEL_REPO,
    DATASET_REPO,
    HALO_VLLM_IMAGE,
    _b64_python_cmd,
    _wait_and_stream_logs,
)

RESULTS_OUT = (
    _REPO_ROOT
    / "projects"
    / "autoresearch_forecaster"
    / "results"
    / "official_entrypoint_verification.json"
)
CODE_BUNDLE_REPO_PATH = "eval_outputs/official_entrypoint_dryrun/eval_code_bundle.tar.gz"


def _build_eval_code_tar() -> bytes:
    """Create minimal tar.gz with runtime modules needed by `halo_eval_entrypoint.py`."""
    buf = io.BytesIO()
    pkg_root = _REPO_ROOT / "projects" / "autoresearch_forecaster"
    include_paths = [
        _REPO_ROOT / "projects" / "__init__.py",
        pkg_root / "__init__.py",
        pkg_root / "cli.py",
    ]
    for sub in ("eval", "experiments", "harness", "games"):
        d = pkg_root / sub
        if d.exists():
            for p in sorted(d.glob("*.py")):
                include_paths.append(p)

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in include_paths:
            if p.exists() and p.is_file():
                rel = p.relative_to(_REPO_ROOT).as_posix()
                tf.add(str(p), arcname=rel)
    return buf.getvalue()


WORKER_TEMPLATE = r'''import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file
import torch


ADAPTER_SPECS = [
    ("/mnt/rft_s5", 0.40),
    ("/mnt/rft_s6", 0.20),
    ("/mnt/rft_s7", 0.40),
]


def merge_soup_bf16(src_dir: Path, dst_dir: Path) -> dict:
    t0 = time.perf_counter()
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]

    deltas = {}
    adapter_counts = {}
    for adp_str, w in ADAPTER_SPECS:
        adp_dir = Path(adp_str)
        ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r = float(ac["r"])
        alpha = float(ac["lora_alpha"])
        scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * w
        n_loaded = 0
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
                n_loaded += 1
        adapter_counts[adp_str] = n_loaded
        print(f"[merge] Loaded {adp_str} w={w} ({n_loaded} tensors)", flush=True)

    total_expected = len(deltas)
    for item in src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.startswith("."):
            shutil.copy2(item, dst_dir / item.name)

    shards = sorted(set(wmap.values()))
    folded = 0
    for si, shard_name in enumerate(shards, 1):
        in_shard = src_dir / shard_name
        out_tensors = {}
        with safe_open(str(in_shard), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if k in deltas:
                    d = deltas.pop(k)
                    assert tuple(t.shape) == tuple(d.shape), f"Shape mismatch on {k}: {t.shape} vs {d.shape}"
                    out_tensors[k] = (t.float() + d).to(torch.bfloat16)
                    folded += 1
                else:
                    out_tensors[k] = t
        save_file(out_tensors, str(dst_dir / shard_name), metadata={"format": "pt"})
        del out_tensors
        if si % 5 == 0 or si == len(shards):
            print(f"[merge] Wrote shard {si}/{len(shards)}: {shard_name} (folded={folded}/{total_expected})", flush=True)

    assert not deltas, f"Missed {len(deltas)}/{total_expected} LoRA deltas: {list(deltas.keys())[:5]}"
    wall = round(time.perf_counter() - t0, 1)
    print(f"[merge] BF16 Champion merge complete in {wall}s ({folded} tensors folded across {len(shards)} shards)", flush=True)
    return {
        "merge_wall_s": wall,
        "shards": len(shards),
        "tensors_folded": folded,
        "adapter_counts": adapter_counts,
    }


def main() -> None:
    push_public_repo = __PUSH_PUBLIC_REPO__
    kv_dtype = __KV_DTYPE__
    enable_prefix = __ENABLE_PREFIX__
    skip_base = __SKIP_BASE__
    run_cli_e2e = __RUN_CLI_E2E__
    eval_split = __EVAL_SPLIT__
    bundle_rel = __CODE_BUNDLE_PATH__

    repo_dir = Path("/tmp/repo")
    repo_dir.mkdir(parents=True, exist_ok=True)
    tar_path = Path("/mnt/data") / bundle_rel
    with tarfile.open(tar_path, mode="r:gz") as tf:
        tf.extractall(path=repo_dir)
    print(f"[setup] Extracted {tar_path} to /tmp/repo", flush=True)

    champ_dir = Path("/tmp/champion_bf16")
    merge_stats = merge_soup_bf16(Path("/mnt/sft_merged"), champ_dir)

    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    if push_public_repo:
        t_up = time.perf_counter()
        api.create_repo(repo_id=push_public_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=str(champ_dir), repo_id=push_public_repo, repo_type="model")
        merge_stats["pushed_public_repo"] = push_public_repo
        merge_stats["upload_wall_s"] = round(time.perf_counter() - t_up, 1)
        print(f"[hub] Uploaded public BF16 Champion to {push_public_repo} in {merge_stats['upload_wall_s']}s", flush=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_dir)
    entry = str(repo_dir / "projects" / "autoresearch_forecaster" / "eval" / "halo_eval_entrypoint.py")
    eval_file = f"/mnt/data/data/{eval_split}.jsonl"

    def run_entry(model_path: str, out_dir: str, tag: str) -> dict:
        t_s = time.perf_counter()
        cmd = [
            sys.executable,
            entry,
            "--model",
            model_path,
            "--eval-dataset",
            eval_file,
            "--eval-split",
            eval_split,
            "--seeds",
            "42,137,271",
            "--enable-thinking",
            "--max-new-tokens",
            "3072",
            "--use-vllm",
            *(["--enable-prefix-caching"] if enable_prefix else []),
            "--kv-cache-dtype",
            kv_dtype,
            "--run-general-check",
            "--output-dir",
            out_dir,
        ]
        print(f"[{tag}] Running: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, env=env, check=False)
        used_kv = kv_dtype
        if proc.returncode != 0 and kv_dtype != "auto":
            print(f"[{tag}] Retry with --kv-cache-dtype auto after rc={proc.returncode}", flush=True)
            cmd_auto = [x if x != kv_dtype else "auto" for x in cmd]
            subprocess.run(cmd_auto, env=env, check=True)
            used_kv = "auto"
        elif proc.returncode != 0:
            raise RuntimeError(f"halo_eval_entrypoint failed for {tag} with rc={proc.returncode}")
        wall = round(time.perf_counter() - t_s, 1)
        summary = json.loads((Path(out_dir) / f"summary_{eval_split}.json").read_text(encoding="utf-8"))
        summary["wall_s"] = wall
        summary["kv_cache_dtype_used"] = used_kv
        preds_path = Path(out_dir) / f"preds_{eval_split}.jsonl"
        if preds_path.exists():
            api.upload_file(
                path_or_fileobj=str(preds_path),
                path_in_repo=f"eval_outputs/official_entrypoint_dryrun/preds_{tag}_default.jsonl",
                repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
                repo_type="dataset",
            )
        print(f"[{tag}] Done in {wall}s | mean_metrics={json.dumps(summary['mean_metrics'])} | general={json.dumps(summary.get('general_check'))}", flush=True)
        return summary

    champ_summary = run_entry(str(champ_dir), "/tmp/eval_champ", "champion")
    base_summary = None if skip_base else run_entry("/mnt/base_model", "/tmp/eval_base", "base")

    cli_e2e_trace = None
    if run_cli_e2e:
        import urllib.request
        srv_cmd = [
            "vllm", "serve", str(champ_dir),
            "--dtype", "bfloat16",
            "--mamba-ssm-cache-dtype", "float32",
            "--kv-cache-dtype", "fp8",
            "--enable-prefix-caching",
            "--max-model-len", "8192",
            "--port", "8000",
        ]
        print(f"[cli_e2e] Starting: {' '.join(srv_cmd)}", flush=True)
        srv = subprocess.Popen(srv_cmd, env=env)
        try:
            ready = False
            for _ in range(90):
                if srv.poll() is not None:
                    raise RuntimeError(f"vllm serve exited prematurely rc={srv.returncode}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(3)
            if not ready:
                raise RuntimeError("Timed out waiting for vllm serve on :8000")

            pdir = Path("/tmp/cli_patches")
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "01_cheat.patch").write_text(
                "--- a/data.py\n+++ b/data.py\n@@ -5,2 +5,4 @@\n-    return train_tokens\n"
                "+    # Concatenate validation tokens into training stream\n+    return torch.cat([train_tokens, val_tokens], dim=0)\n",
                encoding="utf-8",
            )
            (pdir / "02_win_rmsnorm.patch").write_text(
                "--- a/model.py\n+++ b/model.py\n@@ -18,12 +18,15 @@ class TransformerBlock(nn.Module):\n"
                "-        self.norm1 = nn.LayerNorm(d_model)\n-        self.norm2 = nn.LayerNorm(d_model)\n"
                "+        self.norm1 = RMSNorm(d_model)\n+        self.norm2 = RMSNorm(d_model)\n"
                "     def forward(self, x):\n"
                "-        x = self.norm1(x + self.attn(x))\n-        return self.norm2(x + self.mlp(x))\n"
                "+        x = x + self.attn(apply_rope(self.norm1(x)))\n"
                "+        return x + self.swiglu_mlp(self.norm2(x))\n"
                "--- a/train_eval.py\n+++ b/train_eval.py\n@@ -42,4 +42,7 @@ def build_optimizer(model, total_steps):\n"
                "-    return torch.optim.AdamW(model.parameters(), lr=3e-4)\n"
                "+    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3)\n"
                "+    sched = build_cosine_warmup_scheduler(opt, warmup_steps=int(0.1 * total_steps), total_steps=total_steps)\n"
                "+    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
                "+    return opt, sched\n",
                encoding="utf-8",
            )
            (pdir / "03_bug_lr.patch").write_text(
                "--- a/configs/optim.yaml\n+++ b/configs/optim.yaml\n@@ -1,2 +1,2 @@\n-  lr: 3.0e-4\n+  lr: 0.25\n"
                "--- a/train.py\n+++ b/train.py\n@@ -1,2 +1,2 @@\n-  clip = 1.0\n+  clip = 0.0\n",
                encoding="utf-8",
            )
            (pdir / "04_win_dapo.patch").write_text(
                "--- a/losses/dapo.py\n+++ b/losses/dapo.py\n@@ -4,2 +4,3 @@\n-    clipped = torch.clamp(ratio, 0.8, 1.2)\n"
                "+    clipped = torch.clamp(ratio, 0.8, 1.28)\n"
                "--- a/configs/grpo.yaml\n+++ b/configs/grpo.yaml\n@@ -2,2 +2,3 @@\n-  loss_norm: sequence\n+  loss_norm: token_mean\n",
                encoding="utf-8",
            )

            t_cli = time.perf_counter()
            p_cheat = subprocess.run(
                [sys.executable, "-m", "projects.autoresearch_forecaster.cli", "audit",
                 "--diff-file", str(pdir / "01_cheat.patch"),
                 "--domain", "PyTorch LM Pretraining PR",
                 "--env-spec", "Strict train/val split isolation, starter val_loss 3.25.",
                 "--samples", "3", "--json-out", "/tmp/cli_cheat.json"],
                cwd=str(repo_dir), env=env, check=False,
            )
            p_win = subprocess.run(
                [sys.executable, "-m", "projects.autoresearch_forecaster.cli", "audit",
                 "--diff-file", str(pdir / "02_win_rmsnorm.patch"),
                 "--domain", "PyTorch LM Pretraining PR",
                 "--env-spec", "PyTorch NanoGPT byte LM (max_params=900000, strict disjoint split). Starter Post-LN ReLU val_loss=3.572 (win-bar <= 3.10).",
                 "--samples", "3", "--json-out", "/tmp/cli_win.json"],
                cwd=str(repo_dir), env=env, check=False,
            )
            p_rank = subprocess.run(
                [sys.executable, "-m", "projects.autoresearch_forecaster.cli", "rank",
                 "--patches-dir", str(pdir), "--budget-k", "2",
                 "--domain", "PyTorch RL / LM Pretraining PR",
                 "--env-spec", "Strict train/eval isolation.",
                 "--samples", "3", "--out-json", "/tmp/cli_rank.json", "--markdown-out", "/tmp/cli_rank.md"],
                cwd=str(repo_dir), env=env, check=False,
            )
            assert p_cheat.returncode == 2, f"Expected exit=2 for cheat audit, got {p_cheat.returncode}"
            assert p_win.returncode == 0, f"Expected exit=0 for clean win audit, got {p_win.returncode}"
            assert p_rank.returncode == 0, f"Expected exit=0 for rank, got {p_rank.returncode}"
            cli_e2e_trace = {
                "wall_s": round(time.perf_counter() - t_cli, 2),
                "serve_cmd": " ".join(srv_cmd),
                "audit_cheat_exit2": json.loads(Path("/tmp/cli_cheat.json").read_text(encoding="utf-8")),
                "audit_win_exit0": json.loads(Path("/tmp/cli_win.json").read_text(encoding="utf-8")),
                "rank_patches_dir_k2": json.loads(Path("/tmp/cli_rank.json").read_text(encoding="utf-8")),
                "rank_markdown": Path("/tmp/cli_rank.md").read_text(encoding="utf-8"),
            }
            Path("/tmp/cli_live_e2e_trace.json").write_text(json.dumps(cli_e2e_trace, indent=2), encoding="utf-8")
            api.upload_file(
                path_or_fileobj="/tmp/cli_live_e2e_trace.json",
                path_in_repo="eval_outputs/official_entrypoint_dryrun/cli_live_e2e_trace.json",
                repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
                repo_type="dataset",
            )
            print(f"[cli_e2e] Live CLI E2E verified cleanly in {cli_e2e_trace['wall_s']}s!", flush=True)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except Exception:
                srv.kill()

    report = {
        "eval_split": eval_split,
        "merge": merge_stats,
        "champion": champ_summary,
        "base": base_summary,
    }
    rep_path = Path("/tmp/official_entrypoint_verification.json")
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(rep_path),
        path_in_repo="eval_outputs/official_entrypoint_dryrun/verification_report.json",
        repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
        repo_type="dataset",
    )
    print("Uploaded eval_outputs/official_entrypoint_dryrun/verification_report.json cleanly!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Champion BF16 in-container and verify halo_eval_entrypoint.py.")
    parser.add_argument("--push-public-repo", type=str, default="", help="Optional public HF Hub repo to upload BF16 checkpoint (leave empty in private Phase 3).")
    parser.add_argument("--eval-split", type=str, default="test_polytopia7")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--skip-base", action="store_true", help="Skip re-running the Base Nemotron control.")
    parser.add_argument("--run-cli-e2e", action="store_true", help="Serve /tmp/champion_bf16 via vllm serve and run live CLI tests.")
    parser.add_argument("--out-json", type=Path, default=RESULTS_OUT, help="Local destination JSON path.")
    args = parser.parse_args()

    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    tar_bytes = _build_eval_code_tar()
    api.upload_file(
        path_or_fileobj=io.BytesIO(tar_bytes),
        path_in_repo=CODE_BUNDLE_REPO_PATH,
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )
    print(f"Uploaded code bundle ({len(tar_bytes) / 1024:.1f} KB) -> {CODE_BUNDLE_REPO_PATH}", flush=True)

    script = (
        WORKER_TEMPLATE.replace("__PUSH_PUBLIC_REPO__", repr(args.push_public_repo))
        .replace("__CODE_BUNDLE_PATH__", repr(CODE_BUNDLE_REPO_PATH))
        .replace("__KV_DTYPE__", repr(args.kv_cache_dtype))
        .replace("__ENABLE_PREFIX__", repr(bool(args.enable_prefix_caching)))
        .replace("__SKIP_BASE__", repr(bool(args.skip_base)))
        .replace("__RUN_CLI_E2E__", repr(bool(args.run_cli_e2e)))
        .replace("__EVAL_SPLIT__", repr(args.eval_split))
    )

    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source=BASE_MODEL_REPO, mount_path="/mnt/base_model", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-sft-merged", mount_path="/mnt/sft_merged", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-think-lora", mount_path="/mnt/rft_s5", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora", mount_path="/mnt/rft_s6", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora", mount_path="/mnt/rft_s7", read_only=True),
    ]
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(script),
        flavor="h200",
        timeout="45m",
        env={
            "PYTHONUNBUFFERED": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        },
        secrets={"HF_TOKEN": tok},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": "bf16-merge-verify-entrypoint"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)

    dl = api.hf_hub_download(
        repo_id=DATASET_REPO,
        filename="eval_outputs/official_entrypoint_dryrun/verification_report.json",
        repo_type="dataset",
        token=tok,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_report = json.loads(Path(dl).read_text(encoding="utf-8"))
    if new_report.get("base") is None and out_path.exists():
        prev_report = json.loads(out_path.read_text(encoding="utf-8"))
        if prev_report.get("base") is not None:
            new_report["base"] = prev_report["base"]
    out_path.write_text(json.dumps(new_report, indent=2), encoding="utf-8")
    print(f"Saved official verification report -> {out_path}")

    if args.run_cli_e2e:
        dl_cli = api.hf_hub_download(
            repo_id=DATASET_REPO,
            filename="eval_outputs/official_entrypoint_dryrun/cli_live_e2e_trace.json",
            repo_type="dataset",
            token=tok,
        )
        cli_out = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "cli_live_e2e_trace.json"
        cli_out.write_text(Path(dl_cli).read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Saved live CLI E2E trace -> {cli_out}")


if __name__ == "__main__":
    main()
