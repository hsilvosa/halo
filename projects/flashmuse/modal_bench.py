#!/usr/bin/env python
"""Modal runner for FlashMuse (opt-meta: Muse Glimmer 30B SFT LoRA 1-GPU).

Subcommands via `modal run projects/flashmuse/modal_bench.py --action <action>`:
  - prepare : CPU-only container. Clones base Halo repo, downloads Muse-Glimmer-30B,
              builds canonical compare.py data for all 6 sweep lengths, dumps
              modeling_muse_glimmer.py and package versions.
  - profile : 1x B200. Profiles baseline (1k, 4k, 16k, 32k at batch=1) and runs
              official compare.py measure at 4096x1 (and 16384x1).
  - cmd     : 1x B200. Generic runner applying local repo overlay over base commit.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

BASE_COMMIT = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"

VOL_BASE_REPO = Path("/mnt/halo/opt-meta/base-halo")
VOL_REF_ROOT = Path("/mnt/halo/opt-meta/ref-muse-glimmer")
VOL_ARTIFACTS = Path("/mnt/halo/opt-meta/artifacts")

app = modal.App("halo-flashmuse-opt")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && "
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
    )
    .env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp/halo_tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)


def _secret_list() -> list[modal.Secret]:
    return [modal.Secret.from_name("huggingface-secret")]


def _setup_local_repo(
    overlay_tar: bytes | None = None,
    git_bundle: bytes | None = None,
    head_sha: str | None = None,
) -> Path:
    repo = Path("/tmp/repo")
    if repo.exists():
        shutil.rmtree(repo)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", str(VOL_BASE_REPO), str(repo)], check=True)
    subprocess.run(["git", "checkout", "-f", BASE_COMMIT], cwd=repo, check=True)
    if git_bundle and head_sha:
        bundle_file = Path("/tmp/head.bundle")
        bundle_file.write_bytes(git_bundle)
        try:
            subprocess.run(["git", "fetch", str(bundle_file), "HEAD"], cwd=repo, check=True)
            subprocess.run(["git", "checkout", "-f", "FETCH_HEAD"], cwd=repo, check=True)
        finally:
            bundle_file.unlink(missing_ok=True)
        actual_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        if actual_sha != head_sha:
            raise RuntimeError(f"HEAD mismatch after bundle checkout: expected {head_sha}, got {actual_sha}")
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
        if dirty:
            raise RuntimeError(f"Dirty repo after bundle checkout: {dirty}")
    elif overlay_tar:
        with tarfile.open(fileobj=io.BytesIO(overlay_tar), mode="r:gz") as tf:
            tf.extractall(repo)
    return repo


def _run_env(repo: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = "/tmp/halo_tmp"
    if extra:
        env.update(extra)
    return env


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=_secret_list(),
    timeout=3600,
)
def prepare_env_and_data() -> dict[str, Any]:
    import inspect
    import importlib
    import torch
    import transformers
    import triton
    from huggingface_hub import snapshot_download

    for d in ("/mnt/halo/hf", "/mnt/halo/hf/datasets", str(VOL_REF_ROOT), str(VOL_ARTIFACTS), "/tmp/halo_tmp"):
        Path(d).mkdir(parents=True, exist_ok=True)

    # 1. Cache clean base Halo git repo on Volume
    if not (VOL_BASE_REPO / ".git").exists():
        if VOL_BASE_REPO.exists():
            shutil.rmtree(VOL_BASE_REPO)
        VOL_BASE_REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-b", "competition", "https://github.com/whitecircle/halo.git", str(VOL_BASE_REPO)],
            check=True,
        )
    else:
        subprocess.run(["git", "fetch", "origin", "competition"], cwd=VOL_BASE_REPO, check=True)

    subprocess.run(["git", "checkout", "-f", BASE_COMMIT], cwd=VOL_BASE_REPO, check=True)
    subprocess.run(
        ["git", "cat-file", "-e", f"{BASE_COMMIT}:scripts/benchmarks/reference/compare.py"],
        cwd=VOL_BASE_REPO,
        check=True,
    )

    repo = _setup_local_repo()
    os.chdir(repo)

    # 2. Download Muse-Glimmer-30B weights once on CPU
    t0 = time.monotonic()
    model_local_path = snapshot_download(MODEL_ID, revision=MODEL_REV)
    dl_s = round(time.monotonic() - t0, 1)
    print(f"[prepare] snapshot_download finished in {dl_s}s -> {model_local_path}", flush=True)

    # 3. Build canonical datasets for all 6 sweep lengths on CPU
    t1 = time.monotonic()
    env = _run_env(repo)
    subprocess.run(
        [
            "python3",
            "scripts/benchmarks/reference/compare.py",
            "data",
            ROW_ID,
            "--root",
            str(VOL_REF_ROOT),
        ],
        cwd=repo,
        env=env,
        check=True,
    )
    data_s = round(time.monotonic() - t1, 1)
    print(f"[prepare] compare.py data finished in {data_s}s", flush=True)

    # 4. Dump modeling_muse_glimmer.py and package versions
    mod = importlib.import_module("transformers.models.muse_glimmer.modeling_muse_glimmer")
    modeling_src = inspect.getsource(mod)
    (VOL_ARTIFACTS / "modeling_muse_glimmer.py").write_text(modeling_src, encoding="utf-8")

    versions: dict[str, str] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton.__version__,
    }
    for pkg in ("liger_kernel", "peft", "trl", "flash_attn"):
        try:
            m = importlib.import_module(pkg)
            versions[pkg] = getattr(m, "__version__", "unknown")
        except Exception as exc:
            versions[pkg] = f"unavailable ({exc})"

    # Also read config.json from model snapshot for exact hyperparams
    cfg_json = json.loads((Path(model_local_path) / "config.json").read_text(encoding="utf-8"))
    env_info = {
        "base_commit": BASE_COMMIT,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "download_s": dl_s,
        "data_build_s": data_s,
        "versions": versions,
        "muse_glimmer_text_config": cfg_json.get("text_config", cfg_json),
    }
    (VOL_ARTIFACTS / "env_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    volume.commit()
    return {
        "modeling_muse_glimmer_py": modeling_src,
        "env_info": env_info,
    }


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=_secret_list(),
    timeout=2400,
)
def profile_baseline(overlay_tar: bytes, seqs: list[int] | None = None) -> dict[str, Any]:
    repo = _setup_local_repo(overlay_tar)
    os.chdir(repo)
    env = _run_env(repo)

    seqs = seqs or [1024, 4096, 16384, 32768]
    t_start = time.monotonic()
    profile_results: dict[str, Any] = {}

    for seq in seqs:
        out_json = Path(f"/tmp/profile_{seq}x1.json")
        cmd = [
            "python3",
            "projects/flashmuse/profile_muse_glimmer.py",
            "--ref-root",
            str(VOL_REF_ROOT),
            "--seq",
            str(seq),
            "--batch",
            "1",
            "--steps",
            "8",
            "--profile-step",
            "7",
            "--out",
            str(out_json),
        ]
        print(f"[profile_baseline] Running seq={seq}...", flush=True)
        proc = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=False)
        if proc.returncode == 0 and out_json.exists():
            profile_results[f"{seq}x1"] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            profile_results[f"{seq}x1"] = {"error_returncode": proc.returncode}

    # Official compare.py measure on 4096x1 (and 16384x1 if < 22 min elapsed)
    measures: dict[str, Any] = {}
    measure_points = ["4096x1"]
    if time.monotonic() - t_start < 1300:
        measure_points.append("16384x1")

    for pt in measure_points:
        if time.monotonic() - t_start > 1700:
            break
        m_out = Path(f"/tmp/measure_{pt}")
        cmd = [
            "python3",
            "scripts/benchmarks/reference/compare.py",
            "measure",
            ROW_ID,
            "--point",
            pt,
            "--root",
            str(VOL_REF_ROOT),
            "--out",
            str(m_out),
        ]
        print(f"[profile_baseline] Running official compare.py measure {pt}...", flush=True)
        proc = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=False)
        m_json = m_out / "measure.json"
        if proc.returncode == 0 and m_json.exists():
            measures[pt] = json.loads(m_json.read_text(encoding="utf-8"))
        else:
            measures[pt] = {"error_returncode": proc.returncode}

    payload = {
        "base_commit": BASE_COMMIT,
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "profiles": profile_results,
        "official_measures": measures,
    }
    VOL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (VOL_ARTIFACTS / "baseline_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    return payload


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=_secret_list(),
    timeout=14400,
)
def run_modal_cmd(overlay_tar: bytes, cmd: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    repo = _setup_local_repo(overlay_tar)
    os.chdir(repo)
    env = _run_env(repo, extra_env)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=repo, env=env, text=True)
    volume.commit()
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=_secret_list(),
    timeout=21600,
)
def run_compare_points(
    overlay_tar: bytes | None,
    points: str,
    out_subdir: str,
    repeats: int = 3,
    profile_seqs: list[int] | None = None,
    git_bundle: bytes | None = None,
    head_sha: str | None = None,
) -> dict[str, Any]:
    repo = _setup_local_repo(overlay_tar=overlay_tar, git_bundle=git_bundle, head_sha=head_sha)
    os.chdir(repo)
    env = _run_env(repo)
    out_dir = VOL_REF_ROOT / "results" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    cmd = [
        "python3",
        "scripts/benchmarks/reference/compare.py",
        "run",
        ROW_ID,
        "--base",
        BASE_COMMIT,
        "--root",
        str(VOL_REF_ROOT),
        "--out",
        str(out_dir),
        "--repeats",
        str(repeats),
        "--points",
        points,
    ]
    print(f"[compare] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=repo, env=env, text=True)

    result_json = None
    result_file = out_dir / "result.json"
    if result_file.exists():
        result_json = json.loads(result_file.read_text(encoding="utf-8"))

    report_stdout = ""
    if result_file.exists():
        rep = subprocess.run(
            ["python3", "scripts/benchmarks/reference/compare.py", "report", str(out_dir)],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
        )
        report_stdout = rep.stdout + "\n" + rep.stderr

    patched_profiles: dict[str, Any] = {}
    if proc.returncode == 0 and profile_seqs:
        for seq in profile_seqs:
            p_out = Path(f"/tmp/patched_profile_{seq}x1.json")
            p_cmd = [
                "python3",
                "projects/flashmuse/profile_muse_glimmer.py",
                "--ref-root",
                str(VOL_REF_ROOT),
                "--seq",
                str(seq),
                "--batch",
                "1",
                "--steps",
                "8",
                "--profile-step",
                "7",
                "--out",
                str(p_out),
            ]
            p_proc = subprocess.run(p_cmd, cwd=repo, env=env, text=True)
            if p_proc.returncode == 0 and p_out.exists():
                patched_profiles[f"{seq}x1"] = json.loads(p_out.read_text(encoding="utf-8"))
            else:
                patched_profiles[f"{seq}x1"] = {"error_returncode": p_proc.returncode}

    volume.commit()
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "result_json": result_json,
        "report": report_stdout,
        "patched_profiles": patched_profiles,
    }


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=_secret_list(),
    timeout=3600,
)
def profile_patched_v2(overlay_tar: bytes, seqs: list[int] | None = None) -> dict[str, Any]:
    repo = _setup_local_repo(overlay_tar)
    os.chdir(repo)
    env = _run_env(repo)
    seqs = seqs or [1024, 4096, 32768]
    t0 = time.monotonic()
    patched_profiles: dict[str, Any] = {}
    for seq in seqs:
        p_out = Path(f"/tmp/patched_v2_profile_{seq}x1.json")
        p_cmd = [
            "python3",
            "projects/flashmuse/profile_muse_glimmer.py",
            "--ref-root",
            str(VOL_REF_ROOT),
            "--seq",
            str(seq),
            "--batch",
            "1",
            "--steps",
            "8",
            "--profile-step",
            "7",
            "--out",
            str(p_out),
        ]
        print(f"[profile_v2] Running seq={seq}...", flush=True)
        p_proc = subprocess.run(p_cmd, cwd=repo, env=env, text=True)
        if p_proc.returncode == 0 and p_out.exists():
            patched_profiles[f"{seq}x1"] = json.loads(p_out.read_text(encoding="utf-8"))
        else:
            patched_profiles[f"{seq}x1"] = {"error_returncode": p_proc.returncode}

    payload = {"elapsed_s": round(time.monotonic() - t0, 1), "profiles": patched_profiles}
    VOL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (VOL_ARTIFACTS / "patched_v2_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    return payload


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=_secret_list(),
    timeout=3600,
)
def profile_patched_v3(overlay_tar: bytes, points: list[tuple[int, int]] | None = None) -> dict[str, Any]:
    repo = _setup_local_repo(overlay_tar)
    os.chdir(repo)
    env = _run_env(repo)
    points = points or [(1024, 1), (4096, 1), (16384, 1), (32768, 1), (4096, 8)]
    t0 = time.monotonic()
    patched_profiles: dict[str, Any] = {}
    for seq, batch in points:
        key = f"{seq}x{batch}"
        p_out = Path(f"/tmp/patched_v3_profile_{key}.json")
        p_cmd = [
            "python3",
            "projects/flashmuse/profile_muse_glimmer.py",
            "--ref-root",
            str(VOL_REF_ROOT),
            "--seq",
            str(seq),
            "--batch",
            str(batch),
            "--steps",
            "8",
            "--profile-step",
            "7",
            "--out",
            str(p_out),
        ]
        print(f"[profile_v3] Running {key}...", flush=True)
        p_proc = subprocess.run(p_cmd, cwd=repo, env=env, text=True)
        if p_proc.returncode == 0 and p_out.exists():
            patched_profiles[key] = json.loads(p_out.read_text(encoding="utf-8"))
        else:
            patched_profiles[key] = {"error_returncode": p_proc.returncode}

    payload = {"elapsed_s": round(time.monotonic() - t0, 1), "profiles": patched_profiles}
    VOL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (VOL_ARTIFACTS / "patched_v3_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    return payload


def _build_overlay_tar(repo_root: Path, include_prefixes: tuple[str, ...] | None = None) -> bytes:
    """Pack modified/untracked files relative to BASE_COMMIT into an in-memory tar.gz."""
    buf = io.BytesIO()
    paths: set[str] = set()
    if include_prefixes is None:
        diff = subprocess.run(
            ["git", "diff", "--name-only", BASE_COMMIT],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        for p in (*diff, *untracked):
            p = p.strip()
            if p and not p.startswith("projects/flashmuse/artifacts/") and "__pycache__" not in p:
                paths.add(p)
    else:
        for pref in include_prefixes:
            base = repo_root / pref
            if base.is_file():
                paths.add(pref)
            elif base.is_dir():
                for f in base.rglob("*"):
                    if f.is_file() and "__pycache__" not in f.parts and "artifacts" not in f.parts:
                        paths.add(f.relative_to(repo_root).as_posix())

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in sorted(paths):
            full = repo_root / rel
            if full.is_file():
                tf.add(full, arcname=rel)
    return buf.getvalue()


def _build_git_bundle(repo_root: Path) -> tuple[bytes, str]:
    """Verify tracked working tree is clean and bundle BASE_COMMIT..HEAD."""
    subprocess.run(["git", "diff", "--quiet"], cwd=repo_root, check=True)
    subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root, check=True)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    fd, tmp_name = tempfile.mkstemp(suffix=".bundle")
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_path.unlink(missing_ok=True)
    try:
        subprocess.run(["git", "bundle", "create", str(tmp_path), f"{BASE_COMMIT}..HEAD"], cwd=repo_root, check=True)
        return tmp_path.read_bytes(), head_sha
    finally:
        tmp_path.unlink(missing_ok=True)


@app.local_entrypoint()
def main(
    action: str = "prepare",
    cmd: str = "",
    points: str = "1024x1,4096x1,16384x1,32768x1",
    out_subdir: str = "phase3-4pts",
    repeats: int = 3,
    use_bundle: bool = False,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    art_dir = repo_root / "projects" / "flashmuse" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    if action == "prepare":
        res = prepare_env_and_data.remote()
        (art_dir / "modeling_muse_glimmer.py").write_text(res["modeling_muse_glimmer_py"], encoding="utf-8")
        (art_dir / "env_info.json").write_text(json.dumps(res["env_info"], indent=2), encoding="utf-8")
        print(f"[local] Saved modeling_muse_glimmer.py and env_info.json to {art_dir}")
        print(json.dumps(res["env_info"], indent=2))
    elif action == "profile":
        overlay = _build_overlay_tar(repo_root, include_prefixes=("projects/flashmuse/profile_muse_glimmer.py",))
        res = profile_baseline.remote(overlay)
        (art_dir / "baseline_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        for pt, m in res.get("official_measures", {}).items():
            (art_dir / f"measure_{pt}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"[local] Saved baseline_profile.json (elapsed {res['elapsed_s']}s) to {art_dir}")
    elif action == "bench_points":
        profile_seqs = [] if points == "all" else [4096, 32768]
        if use_bundle:
            bundle_bytes, head_sha = _build_git_bundle(repo_root)
            res = run_compare_points.remote(
                None,
                points=points,
                out_subdir=out_subdir,
                repeats=repeats,
                profile_seqs=profile_seqs,
                git_bundle=bundle_bytes,
                head_sha=head_sha,
            )
        else:
            overlay = _build_overlay_tar(repo_root)
            res = run_compare_points.remote(
                overlay,
                points=points,
                out_subdir=out_subdir,
                repeats=repeats,
                profile_seqs=profile_seqs,
            )
        if res.get("result_json") is not None:
            (art_dir / f"{out_subdir}_result.json").write_text(json.dumps(res["result_json"], indent=2), encoding="utf-8")
        if res.get("report"):
            (art_dir / f"{out_subdir}_report.txt").write_text(res["report"], encoding="utf-8")
        if res.get("patched_profiles"):
            (art_dir / "patched_profile_4k_32k.json").write_text(json.dumps(res["patched_profiles"], indent=2), encoding="utf-8")
        print(res.get("report", ""))
        print(f"[local] bench_points finished: rc={res['returncode']} elapsed={res['elapsed_s']}s")
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif action == "cmd":
        if not cmd:
            raise SystemExit("--cmd is required for action=cmd")
        import shlex
        overlay = _build_overlay_tar(repo_root)
        res = run_modal_cmd.remote(overlay, shlex.split(cmd))
        print(f"[local] Remote command finished: {res}")
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif action == "profile_v2":
        overlay = _build_overlay_tar(repo_root)
        res = profile_patched_v2.remote(overlay)
        (art_dir / "patched_v2_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[local] Saved patched_v2_profile.json (elapsed {res['elapsed_s']}s) to {art_dir}")
    elif action == "profile_v3":
        overlay = _build_overlay_tar(repo_root)
        res = profile_patched_v3.remote(overlay)
        (art_dir / "patched_v3_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[local] Saved patched_v3_profile.json (elapsed {res['elapsed_s']}s) to {art_dir}")
    else:
        raise SystemExit(f"Unknown action: {action}")
