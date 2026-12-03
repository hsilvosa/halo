"""Single-load 1x H200 full 5-suite vLLM 0.32.0 evaluation of Stage 7 Flagship Nemotron 3.5."""

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    DATASET_REPO,
    HALO_VLLM_IMAGE,
    _b64_python_cmd,
    _wait_and_stream_logs,
)


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    script = r'''import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open
from vllm import LLM, SamplingParams

t0 = time.perf_counter()
model_dir = "/mnt/sft_merged"
adp_dir = Path("/mnt/rft_s7")

idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
wmap = idx["weight_map"]
ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
r = float(ac["r"])
alpha = float(ac["lora_alpha"])
scaling = (alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)
deltas = {}
with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
    for ak in [k for k in af.keys() if ".lora_A." in k]:
        bk = ak.replace(".lora_A.", ".lora_B.")
        raw = ak.removeprefix("base_model.model.").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
        target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
        if target not in wmap:
            raise RuntimeError(f"Unmatched LoRA key: {ak} -> {target}")
        deltas[target] = (af.get_tensor(bk).float() @ af.get_tensor(ak).float()) * scaling
expected_deltas = len(deltas)
print(f"Prepared {expected_deltas} Stage 7 deltas in {time.perf_counter()-t0:.1f}s", flush=True)

import vllm.model_executor.model_loader.default_loader as dl
orig_iter = dl.DefaultModelLoader._get_weights_iterator
def patched_iter(self, source):
    for name, tensor in orig_iter(self, source):
        if name in deltas:
            d = deltas.pop(name)
            assert tuple(tensor.shape) == tuple(d.shape), f"Shape mismatch on {name}"
            tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
        yield name, tensor
dl.DefaultModelLoader._get_weights_iterator = patched_iter

llm = LLM(
    model=model_dir,
    tensor_parallel_size=1,
    dtype="bfloat16",
    mamba_ssm_cache_dtype="float32",
    max_model_len=8192,
    gpu_memory_utilization=0.90,
)
assert not deltas, f"Missed {len(deltas)}/{expected_deltas} deltas!"
print(f"Verified all {expected_deltas}/{expected_deltas} Stage 7 LoRA tensors folded cleanly!", flush=True)

tok = llm.get_tokenizer()
api = HfApi(token=os.environ["HF_TOKEN"].strip())
tag = "rft_v3_stage7_think3072"
out_dir = Path("/tmp/s7_eval")
out_dir.mkdir(parents=True, exist_ok=True)

def render_chat(msgs, thinking: bool = True):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def run_split(data_path: Path, out_name: str):
    rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rendered = [render_chat(r["prompt"], thinking=True) for r in rows]
    preds = []
    for s in (42, 137, 271):
        outs = llm.generate(rendered, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=s))
        for r, o in zip(rows, outs, strict=True):
            preds.append({
                "id": r["id"],
                "game": r["game"],
                "subdomain": r.get("subdomain"),
                "is_hard_adversarial": r.get("is_hard_adversarial"),
                "seed": s,
                "completion": o.outputs[0].text,
                "ground_truth": r["ground_truth"],
            })
    lp = out_dir / out_name
    lp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
    api.upload_file(path_or_fileobj=str(lp), path_in_repo=f"eval_outputs/{tag}/{out_name}", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
    print(f"Uploaded {len(preds)} rows -> eval_outputs/{tag}/{out_name} ({time.perf_counter()-t0:.1f}s)", flush=True)

run_split(Path("/mnt/data/data/val_in_domain.jsonl"), "preds_val.jsonl")
run_split(Path("/mnt/data/data/test_fresh_games.jsonl"), "preds_fresh.jsonl")
run_split(Path("/mnt/data/data/test_polytopia7.jsonl"), "preds_polytopia7.jsonl")
run_split(Path("/mnt/data/data/test_external_rl_84.jsonl"), "preds_external84.jsonl")

gen_cfg = json.loads(Path("/mnt/data/data/general_check_prompts.json").read_text(encoding="utf-8"))
gsm_outs = llm.generate([render_chat(x["prompt"], thinking=True) for x in gen_cfg["gsm"]], SamplingParams(temperature=0.0, max_tokens=2048, seed=42))
if_outs = llm.generate([render_chat([{"role": "user", "content": x["prompt"]}], thinking=True) for x in gen_cfg["if"]], SamplingParams(temperature=0.0, max_tokens=2048, seed=42))
gen_res = {
    "gsm": [{"id": x["id"], "answer": x["answer"], "completion": o.outputs[0].text} for x, o in zip(gen_cfg["gsm"], gsm_outs, strict=True)],
    "if": [{"id": x["id"], "check": x["check"], "completion": o.outputs[0].text} for x, o in zip(gen_cfg["if"], if_outs, strict=True)],
}
gp = out_dir / "general_outputs.json"
gp.write_text(json.dumps(gen_res, ensure_ascii=False, indent=2), encoding="utf-8")
api.upload_file(path_or_fileobj=str(gp), path_in_repo=f"eval_outputs/{tag}/general_outputs.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
print(f"=== ALL STAGE 7 5-SUITE EVALS COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)
'''

    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-sft-merged", mount_path="/mnt/sft_merged", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora", mount_path="/mnt/rft_s7", read_only=True),
    ]
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(script),
        flavor="h200",
        timeout="40m",
        env={"PYTHONUNBUFFERED": "1", "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        secrets={"HF_TOKEN": tok},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": "vllm-stage7-5suites"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


if __name__ == "__main__":
    main()
