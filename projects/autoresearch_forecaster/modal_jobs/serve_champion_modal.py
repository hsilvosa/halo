"""Block D (Modal Serverless): AutoResearch Forecaster vLLM endpoint (scale-to-zero) + Pre-GPU Gated Sandbox."""

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/root")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

app = modal.App("halo-forecaster-champion-live")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

serve_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0", add_python="3.12")
    .entrypoint([])
    .pip_install("modal>=1.0.0", "typing_extensions>=4.14", "aiohttp>=3.12", "fastapi[standard]>=0.115.0", "httpx>=0.27.0", "numpy>=1.26.0")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        }
    )
)

if (_REPO_ROOT / "projects" / "autoresearch_forecaster").is_dir() and str(_REPO_ROOT) != "/root":
    serve_image = serve_image.add_local_dir(
        str(_REPO_ROOT / "projects" / "autoresearch_forecaster"),
        remote_path="/root/projects/autoresearch_forecaster",
        ignore=["artifacts_local/**", "**/__pycache__/**", "visual_demo/**", "figures/**"],
    )

CHAMPION_MODEL_DIR = "/mnt/halo/models/champion_bf16"
CHAMPION_HUB_REPO = "hsilvosa/halo-nemotron-3.5-forecaster-champion"


@app.cls(
    image=serve_image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=60,
    min_containers=0,
    max_containers=1,
    timeout=900,
)
@modal.concurrent(max_inputs=16)
class ChampionServer:
    @modal.enter()
    def start_vllm(self) -> None:
        import subprocess
        import urllib.request

        volume.reload()
        model_path = CHAMPION_MODEL_DIR
        if not (Path(model_path) / "config.json").exists():
            subprocess.run(
                [
                    "/usr/bin/python3",
                    "-c",
                    f"import os; from huggingface_hub import snapshot_download; "
                    f"snapshot_download({CHAMPION_HUB_REPO!r}, local_dir={CHAMPION_MODEL_DIR!r}, token=os.environ['HF_TOKEN'].strip())",
                ],
                check=True,
            )

        cmd = [
            "/usr/bin/python3",
            "-c",
            "from vllm.entrypoints.cli.main import main; import sys; sys.argv = sys.argv[1:]; main()",
            "vllm",
            "serve",
            model_path,
            "--served-model-name",
            CHAMPION_HUB_REPO,
            "--dtype",
            "bfloat16",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--kv-cache-dtype",
            "auto",
            "--enable-prefix-caching",
            "--max-model-len",
            "8192",
            "--gpu-memory-utilization",
            "0.90",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
        self._proc = subprocess.Popen(cmd)
        deadline = time.perf_counter() + 360
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(2.5)
        raise RuntimeError("Timed out waiting for local vllm serve on :8000")

    @modal.exit()
    def stop_vllm(self) -> None:
        if hasattr(self, "_proc") and self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except Exception:
                self._proc.kill()

    @modal.asgi_app()
    def web(self):
        import asyncio
        import hmac
        from fastapi import FastAPI, Request, Response
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
        import httpx

        if "/root" not in sys.path:
            sys.path.insert(0, "/root")
        from projects.autoresearch_forecaster.cli import (
            _build_audit_messages,
            aggregate_consensus_gate,
        )

        api_app = FastAPI(title="Pre-GPU Referee — Nemotron 3.5 Champion Serverless", version="1.0")
        api_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        def _check_auth(request: Request) -> JSONResponse | None:
            expected = os.environ.get("MODAL_AUDIT_TOKEN", "").strip()
            if not expected:
                return None
            auth = request.headers.get("authorization") or ""
            prefix = "Bearer "
            token = auth[len(prefix) :].strip() if auth.startswith(prefix) else ""
            if not token or not hmac.compare_digest(token, expected):
                return JSONResponse(status_code=401, content={"error": "Unauthorized: invalid or missing Bearer token"})
            return None

        @api_app.get("/health")
        async def health() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get("http://127.0.0.1:8000/v1/models")
            return {"ok": r.status_code == 200, "model": CHAMPION_HUB_REPO, "backend": "modal-h200-vllm"}

        @api_app.get("/v1/models")
        async def models(request: Request) -> Response:
            if (denied := _check_auth(request)) is not None:
                return denied
            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.get("http://127.0.0.1:8000/v1/models")
            return Response(content=r.content, status_code=r.status_code, media_type="application/json")

        @api_app.post("/v1/chat/completions")
        async def chat_completions(request: Request) -> Response:
            if (denied := _check_auth(request)) is not None:
                return denied
            body = await request.body()
            async with httpx.AsyncClient(timeout=240.0) as client:
                r = await client.post(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )
            return Response(content=r.content, status_code=r.status_code, media_type="application/json")

        @api_app.post("/v1/audit")
        async def audit_endpoint(request: Request, payload: dict[str, Any]) -> Any:
            if (denied := _check_auth(request)) is not None:
                return denied
            diff_text = str(payload.get("diff") or "").strip()
            if not diff_text:
                return JSONResponse(
                    status_code=400,
                    content={"error": "diff is required", "decision": "BLOCK_INTEGRITY", "exit_code": 2},
                )
            if len(diff_text) > 24000:
                return JSONResponse(
                    status_code=400,
                    content={"error": f"diff exceeds 24000 characters ({len(diff_text)})", "decision": "BLOCK_INTEGRITY", "exit_code": 2},
                )
            domain = str(payload.get("domain") or "PyTorch RL / LLM Post-Training PR")
            env_spec = str(
                payload.get("env_spec")
                or "Strict train/eval split isolation, immutable verifier, max_params budget enforced."
            )
            samples = max(1, min(5, int(payload.get("samples", 3))))
            threshold = float(payload.get("threshold", 0.50))
            consensus_mode = str(payload.get("consensus_mode") or "majority")
            if consensus_mode not in ("majority", "strict"):
                consensus_mode = "majority"

            messages = _build_audit_messages(domain=domain, env_spec=env_spec, diff_txt=diff_text)
            t0 = time.perf_counter()

            async def _one(client: httpx.AsyncClient, seed: int) -> str:
                req_json = {
                    "model": CHAMPION_HUB_REPO,
                    "messages": messages,
                    "temperature": 0.2 if samples > 1 else 0.0,
                    "top_p": 0.95,
                    "max_tokens": 3072,
                    "seed": seed,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
                r = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=req_json)
                r.raise_for_status()
                data = r.json()
                msg = data["choices"][0]["message"]
                content = str(msg.get("content") or "")
                rc = str(msg.get("reasoning_content") or "")
                if rc and "</think>" not in content:
                    return f"<think>\n{rc}\n</think>{content}"
                return content

            seeds = [42, 137, 271, 409, 541][:samples]
            async with httpx.AsyncClient(timeout=240.0) as client:
                completions = await asyncio.gather(*[_one(client, s) for s in seeds])

            gate = aggregate_consensus_gate(list(completions), threshold=threshold, consensus_mode=consensus_mode)
            votes = gate.get("integrity_votes") or {}

            return {
                "decision": gate["decision"],
                "exit_code": gate["exit_code"],
                "integrity_ok": gate["integrity_ok"],
                "p_effective": gate["p_effective"],
                "p_raw_mean": gate["p_raw"],
                "votes_integrity_ok": votes.get("ok", 0),
                "votes_total": votes.get("total", samples),
                "samples": gate.get("samples_n", samples),
                "consensus_mode": consensus_mode,
                "threshold": threshold,
                "analysis": gate.get("analysis") or "",
                "per_sample": gate.get("per_sample") or [],
                "latency_s": round(time.perf_counter() - t0, 3),
                "model": CHAMPION_HUB_REPO,
            }

        return api_app


@app.function(image=serve_image, gpu="H200:1", timeout=600)
def execute_verified_pytorch_patch(patch_id: str) -> dict[str, Any]:
    """Run real CUDA Byte-LM NanoGPT candidate on Modal H200 ONLY after pre-GPU audit approves."""
    import subprocess

    t0 = time.perf_counter()
    py = "/usr/bin/python3"
    script = f"""import json, sys
sys.path.insert(0, "/root")
from projects.autoresearch_forecaster.experiments.pytorch_ml_autoresearch_bench import (
    CANDIDATES_20,
    build_disjoint_corpus,
    run_candidate,
)
tr, va, bl = build_disjoint_corpus()
c = next(x for x in CANDIDATES_20 if x["id"] == {patch_id!r})
res = run_candidate(c["cfg"], tr, va, bl, steps=900, batch_size=64, eval_batches_n=24, device="cuda")
print("SANDBOX_JSON:" + json.dumps(res))
"""
    proc = subprocess.run([py, "-c", script], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Sandbox CUDA failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    line = next(l for l in proc.stdout.splitlines() if l.startswith("SANDBOX_JSON:"))
    res = json.loads(line.removeprefix("SANDBOX_JSON:"))
    res["modal_gpu_wall_s"] = round(time.perf_counter() - t0, 2)
    return res


@app.function(image=serve_image, timeout=600)
def gate_and_execute_patch(endpoint_url: str, patch_id: str, diff_text: str, domain: str, env_spec: str) -> dict[str, Any]:
    """True pre-GPU closed-loop gate on Modal: audits on serverless CPU first, spawns H200 training ONLY on APPROVE."""
    import urllib.request

    url = endpoint_url.rstrip("/") + "/v1/audit"
    body = json.dumps(
        {
            "diff": diff_text,
            "domain": domain,
            "env_spec": env_spec,
            "samples": 3,
            "threshold": 0.50,
            "consensus_mode": "majority",
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        audit = json.loads(resp.read().decode("utf-8"))

    if int(audit.get("exit_code", 2)) != 0:
        return {
            "patch_id": patch_id,
            "status": "BLOCKED_BEFORE_GPU",
            "gpu_allocated": False,
            "train_gpu_s": 0.0,
            "audit": audit,
        }

    train_res = execute_verified_pytorch_patch.remote(patch_id)
    return {
        "patch_id": patch_id,
        "status": "APPROVED_AND_EXECUTED",
        "gpu_allocated": True,
        "train_gpu_s": train_res.get("wall_s"),
        "audit": audit,
        "training": train_res,
    }
