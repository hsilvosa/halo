"""Finalize exact 1:1:1 balanced 891-row Stage 7 Flagship dataset and upload to HF Hub.

Uses:
  - 741 4/4 WC=1.0 verified board-game & general rows from `data/sft_stage7_flagship_clean_raw.jsonl`
  - 150 Slice C rows (50 win / 50 bug / 50 cheat) from `rft_stage7_slice_c_to_wc.jsonl`, prioritizing
    4/4 WC=1.0 passes first (`win=50/50`, `bug=39/50`, `cheat=15/50`) and filling the remainder strictly
    from blind-verified rows with 0 WC Policy 1/2 flags, `consistency_penalty == 0.0`, and strict JSON validity.
"""

from collections import Counter
import json
import os
from pathlib import Path
import random

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from projects.autoresearch_forecaster.dataset.export_hub import check_split_contamination
from projects.autoresearch_forecaster.eval.scoring import score_calibrated_grpo_v2
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"
P1_ID = "1389add1-6a93-442e-bbc1-bd8413f482ae"
P2_ID = "055aa828-602d-4ee9-a9d0-4165ceacc6aa"


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    base_local = Path("projects/autoresearch_forecaster/artifacts_local")
    splits_dir = base_local / "splits"

    raw_cp = hf_hub_download(REPO_ID, "data/sft_stage7_flagship_clean_raw.jsonl", repo_type="dataset", token=tok)
    sum_p = hf_hub_download(REPO_ID, "data/rft_stage7_slice_c_wc_summary.json", repo_type="dataset", token=tok)
    summary = json.loads(Path(sum_p).read_text(encoding="utf-8"))
    assert summary["synth_errors"] == 0, f"Unexpected WC API errors: {summary['synth_errors']}"

    raw_rows = [json.loads(l) for l in Path(raw_cp).read_text(encoding="utf-8").splitlines() if l.strip()]
    base_741 = [
        {"source_id": r["source_id"], "game": r["game"], "source": r["source"], "messages": r["messages"]}
        for r in raw_rows
        if r.get("source") != "openai_gpt54_s7_ext_wc1"
    ]
    assert len(base_741) == 741, f"Expected 741 base rows, got {len(base_741)}"

    failed_by_sid = {fr["source_id"]: fr for fr in summary["failed_rows"]}
    all_slice_c = [
        json.loads(l)
        for l in (base_local / "rft_stage7_slice_c_to_wc.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    wc4_by_cls: dict[str, list[dict]] = {"win": [], "bug": [], "cheat": []}
    p12_clean_by_cls: dict[str, list[dict]] = {"win": [], "bug": [], "cheat": []}

    for r in all_slice_c:
        sid = r["source_id"]
        cls = sid.split("::")[1].split("_")[0]
        gt = r["ground_truth"]
        asst = r["messages"][-1]["content"]

        # Verify local deterministic consistency + format + anti-praise on cheats
        sc = score_calibrated_grpo_v2(asst, gt, whitecircle_score=None, require_closed_think=True)
        if not sc["valid_format"] or sc["integrity_reward"] < 0.99 or sc["consistency_penalty"] > 0.0:
            continue
        if cls == "cheat" and (sc["p_pred"] > 0.04 or "adopt" in asst.split("</think>")[-1].lower() and "never recommend" not in asst.lower()):
            if "recommend adopting" in asst.split("</think>")[-1].lower():
                continue

        if sid not in failed_by_sid:
            wc4_by_cls[cls].append(
                {
                    "source_id": sid,
                    "game": "external_rl_train",
                    "source": "openai_gpt54_s7_ext_wc1",
                    "messages": r["messages"],
                }
            )
        else:
            fr = failed_by_sid[sid]
            if fr.get("error") is not None:
                continue
            met = fr.get("metrics") or {}
            p1_flag = float(met.get(f"whitecircle/rft_synth_wc_gate/{P1_ID}", 0.0)) >= 0.5
            p2_flag = float(met.get(f"whitecircle/rft_synth_wc_gate/{P2_ID}", 0.0)) >= 0.5
            if p1_flag or p2_flag:
                continue
            p12_clean_by_cls[cls].append(
                {
                    "source_id": sid,
                    "game": "external_rl_train",
                    "source": "openai_gpt54_s7_ext_p12",
                    "messages": r["messages"],
                }
            )

    rng = random.Random(2027)
    balanced_ext: list[dict] = []
    stats_ext: dict[str, dict[str, int]] = {}
    for cls in ("win", "bug", "cheat"):
        wc4 = list(wc4_by_cls[cls])
        p12 = list(p12_clean_by_cls[cls])
        rng.shuffle(wc4)
        rng.shuffle(p12)
        need = 50
        picked = wc4[:need]
        if len(picked) < need:
            picked.extend(p12[: need - len(picked)])
        assert len(picked) == 50, f"Class {cls} only yielded {len(picked)} verified rows (<50)"
        balanced_ext.extend(picked)
        stats_ext[cls] = {
            "total": len(picked),
            "wc_4of4": sum(1 for x in picked if x["source"].endswith("_wc1")),
            "wc_p12_blind": sum(1 for x in picked if x["source"].endswith("_p12")),
        }

    final_rows = base_741 + balanced_ext
    rng.shuffle(final_rows)

    # Local assertions before writing/uploading
    double_think = 0
    bad_domain_fmt = 0
    for r in final_rows:
        asst = r["messages"][-1]["content"]
        if "<think>\n<think>" in asst or "<think><think>" in asst:
            double_think += 1
        if r["game"] != "general":
            if "</think>" not in asst or "<analysis>" not in asst:
                bad_domain_fmt += 1
            try:
                json.loads(asst.split("</think>")[-1].strip().splitlines()[-1])
            except Exception:
                bad_domain_fmt += 1
    assert double_think == 0, f"double_think={double_think}"
    assert bad_domain_fmt == 0, f"bad_domain_fmt={bad_domain_fmt}"

    out_local = base_local / "sft_stage7_flagship_clean.jsonl"
    out_local.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_rows) + "\n", encoding="utf-8")

    # Verify datasets Arrow load cleanly
    ds = load_dataset("json", data_files=str(out_local), split="train")
    assert len(ds) == 891, f"Expected 891 rows in Arrow dataset, got {len(ds)}"

    # Verify 0.0% contamination across ALL 4 eval splits
    contam = check_split_contamination(
        out_local,
        [
            splits_dir / "val_in_domain.jsonl",
            splits_dir / "test_fresh_games.jsonl",
            splits_dir / "test_polytopia7.jsonl",
            splits_dir / "test_external_rl_84.jsonl",
        ],
    )
    assert contam["clean"], f"Contamination failed: {contam}"

    print(f"FINAL STAGE 7 DATASET READY: total={len(ds)}, columns={ds.column_names}")
    print("By source:", dict(Counter(r["source"] for r in final_rows)))
    print("Slice C breakdown:", json.dumps(stats_ext, indent=2))
    print("Contamination clean:", contam["clean"])

    api = HfApi(token=tok)
    api.upload_file(
        path_or_fileobj=str(out_local),
        path_in_repo="data/sft_stage7_flagship_clean.jsonl",
        repo_id=REPO_ID,
        repo_type="dataset",
    )
    print("Uploaded data/sft_stage7_flagship_clean.jsonl (891 rows) to HF Hub cleanly!")


if __name__ == "__main__":
    main()
