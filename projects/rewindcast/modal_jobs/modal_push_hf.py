"""Modal CPU helper to upload the merged RewindCast Inkling-2-Mini checkpoint to HuggingFace Hub."""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("halo-rewindcast-hf-push")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)

push_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.29.0", "hf_xet>=1.0.0", "hf_transfer>=0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file("projects/rewindcast/MODEL_CARD.md", "/workspace/MODEL_CARD.md")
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
    repo_id: str = "hsilvosa/rewindcast-inkling2-mini",
    checkpoint_dir: str = "/mnt/halo/checkpoints/rewindcast-smpo-v2-inkling2-mini-merged",
    private: bool = True,
) -> dict[str, object]:
    from huggingface_hub import HfApi

    volume.reload()
    ckpt = Path(checkpoint_dir)
    assert (ckpt / "config.json").exists(), f"Missing merged checkpoint at {ckpt}"

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.update_repo_settings(repo_id=repo_id, repo_type="model", private=private)
    api.upload_folder(
        folder_path=str(ckpt),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload RewindCast Inkling-2-Mini checkpoint for White Circle Halo Competition",
    )
    card = Path("/workspace/MODEL_CARD.md")
    if card.exists():
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload RewindCast MODEL_CARD.md",
        )
    info = api.model_info(repo_id)
    return {"repo_id": repo_id, "private": bool(info.private), "sha": info.sha}


@app.local_entrypoint()
def main(
    repo_id: str = "hsilvosa/rewindcast-inkling2-mini",
    checkpoint_dir: str = "/mnt/halo/checkpoints/rewindcast-smpo-v2-inkling2-mini-merged",
    public: bool = False,
) -> None:
    import json

    res = push_checkpoint.remote(repo_id=repo_id, checkpoint_dir=checkpoint_dir, private=not public)
    print(json.dumps(res, indent=2))
