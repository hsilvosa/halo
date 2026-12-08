"""Ready-to-run Modal helper to upload the merged Stage-2 SMPO checkpoint to HuggingFace Hub.

Do NOT run with --public until final competition release.
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("halo-liveclaim-hf-push")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)

push_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.29.0")
    .add_local_file("projects/liveclaim/MODEL_CARD.md", "/workspace/MODEL_CARD.md")
)


@app.function(
    image=push_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def push_checkpoint(
    repo_id: str = "hsilvosa/liveclaim-gemma4-26b-a4b",
    checkpoint_dir: str = "/mnt/halo/checkpoints/liveclaim-smpo-gemma4-26b-a4b-merged",
    private: bool = True,
) -> dict[str, object]:
    from huggingface_hub import HfApi

    volume.reload()
    ckpt = Path(checkpoint_dir)
    assert (ckpt / "config.json").exists(), f"Missing merged checkpoint at {ckpt}"

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    # create_repo(exist_ok=True) does not change visibility of an existing repo; flip explicitly before upload.
    api.update_repo_settings(repo_id=repo_id, repo_type="model", private=private)
    api.upload_folder(
        folder_path=str(ckpt),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload LiveClaim Stage-2 SFT+SMPO Gemma-4 26B-A4B checkpoint",
    )
    card_path = Path("/workspace/MODEL_CARD.md")
    if card_path.exists():
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload LiveClaim MODEL_CARD.md",
        )
    info = api.model_info(repo_id)
    return {"repo_id": repo_id, "private": bool(info.private), "sha": info.sha}


@app.local_entrypoint()
def main(
    repo_id: str = "hsilvosa/liveclaim-gemma4-26b-a4b",
    public: bool = False,
) -> None:
    import json

    res = push_checkpoint.remote(repo_id=repo_id, private=not public)
    print(json.dumps(res, indent=2))
