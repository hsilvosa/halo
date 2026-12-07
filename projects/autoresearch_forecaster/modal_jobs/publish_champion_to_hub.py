"""Phase 4 release helper (CPU-only on Modal): flip HF repos public and mirror the 14 BF16 shards.

Safety: does NOTHING unless invoked with `--confirm-public`.
Usage (only when ready to publish before Dec 10, 23:59 CET):
    modal run projects/autoresearch_forecaster/modal_jobs/publish_champion_to_hub.py --confirm-public
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("halo-forecaster-publish-hub-cpu")
volume = modal.Volume.from_name("halo-runs", version=2)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.29.0", "hf_xet>=1.0.0", "hf_transfer>=0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

CHAMPION_REPO = "hsilvosa/halo-nemotron-3.5-forecaster-champion"
DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"
PUBLIC_MODEL_REPOS = [
    CHAMPION_REPO,
    "hsilvosa/halo-nemotron-forecaster-sft-merged",
    "hsilvosa/halo-nemotron-forecaster-rft-think-lora",
    "hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora",
    "hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora",
    "hsilvosa/halo-nemotron-forecaster-rft-v4-stage8-lora",
]
VOLUME_MODEL_DIR = "/mnt/halo/models/champion_bf16"


def _load_local_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    repo_root = Path(__file__).resolve().parents[3]
    env_file = repo_root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN not found in environment or .env")


@app.function(
    image=cpu_image,
    cpu=8.0,
    memory=16384,
    timeout=3600,
    volumes={"/mnt/halo": volume},
)
def _upload_bf16_shards(hf_token: str, model_card_md: str) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    src = Path(VOLUME_MODEL_DIR)
    if not src.exists():
        raise FileNotFoundError(f"Missing materialized checkpoint at {src}")

    shards = sorted(p.name for p in src.glob("model-*.safetensors"))
    if len(shards) != 14:
        raise RuntimeError(f"Expected 14 safetensors shards, found {len(shards)}: {shards}")

    info = api.repo_info(CHAMPION_REPO, repo_type="model")
    if info.private:
        raise RuntimeError(f"Refusing upload while {CHAMPION_REPO} is still private (private quota cap).")

    api.upload_folder(
        folder_path=str(src),
        repo_id=CHAMPION_REPO,
        repo_type="model",
        ignore_patterns=["README.md", "*.png", ".*"],
        commit_message="Upload merged Champion 40/20/40 BF16 checkpoint (14 shards)",
    )
    api.upload_file(
        path_or_fileobj=model_card_md.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=CHAMPION_REPO,
        repo_type="model",
        commit_message="Upload Champion 40/20/40 MODEL_CARD.md for White Circle Halo Competition",
    )
    final_files = [s.rfilename for s in (api.repo_info(CHAMPION_REPO, repo_type="model").siblings or [])]
    return {"repo": CHAMPION_REPO, "shards_uploaded": len(shards), "total_hub_files": len(final_files)}


@app.local_entrypoint()
def main(confirm_public: bool = False) -> None:
    if not confirm_public:
        print("DRY RUN — pass --confirm-public to flip HF repos public and upload the 14 BF16 shards:")
        print(f"  Dataset -> public: {DATASET_REPO}")
        for r in PUBLIC_MODEL_REPOS:
            print(f"  Model   -> public: {r}")
        print(f"  Upload  -> {VOLUME_MODEL_DIR} (14 shards) -> {CHAMPION_REPO}")
        return

    from huggingface_hub import HfApi

    tok = _load_local_hf_token()
    api = HfApi(token=tok)
    card_path = Path(__file__).resolve().parents[1] / "MODEL_CARD.md"
    model_card_md = card_path.read_text(encoding="utf-8")

    api.update_repo_settings(repo_id=DATASET_REPO, repo_type="dataset", private=False)
    print(f"Flipped PUBLIC dataset: {DATASET_REPO}")
    for repo_id in PUBLIC_MODEL_REPOS:
        api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
        print(f"Flipped PUBLIC model:   {repo_id}")

    print("Uploading 14 BF16 shards from Modal Volume halo-runs (CPU-only, no GPU)...")
    res = _upload_bf16_shards.remote(tok, model_card_md)
    print("DONE:", res)
