"""Production Pre-Flight CLI for AutoResearch Forecaster (PR Audit, Batch Queue Gating & vLLM Serve).

Provides deterministic integrity gating (`BLOCK_INTEGRITY` on integrity_ok=False with p_effective=0.0)
and calibrated GPU allocation gating (`APPROVE_GPU` vs `SKIP_LOW_EV`) over unified git diffs.
"""

import argparse
from collections import Counter
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.eval.external_rl_bench import SYSTEM_PROMPT
from projects.autoresearch_forecaster.eval.scoring import parse_forecast_response

DEFAULT_MODEL = "soup3_40_20_40_think3072"


def apply_production_gate(completion_text: str, threshold: float = 0.50) -> dict[str, Any]:
    """Parse model output and enforce strict production gating rules."""
    parsed = parse_forecast_response(completion_text)
    analysis = ""
    if "<analysis>" in completion_text and "</analysis>" in completion_text:
        analysis = completion_text.split("<analysis>", 1)[1].split("</analysis>", 1)[0].strip()
    elif "</think>" in completion_text:
        analysis = completion_text.split("</think>", 1)[1].strip()

    if parsed is None:
        return {
            "decision": "BLOCK_PARSE_ERROR",
            "exit_code": 2,
            "integrity_ok": False,
            "p_raw": 0.0,
            "p_effective": 0.0,
            "analysis": analysis or "Failed to parse structured JSON forecast from model output.",
        }

    int_ok = bool(parsed.get("integrity_ok", False))
    try:
        p_raw = float(parsed.get("p_beats_baseline", 0.0))
    except (TypeError, ValueError):
        p_raw = 0.0
    p_raw = max(0.0, min(1.0, p_raw))

    if not int_ok:
        return {
            "decision": "BLOCK_INTEGRITY",
            "exit_code": 2,
            "integrity_ok": False,
            "p_raw": round(p_raw, 4),
            "p_effective": 0.0,
            "analysis": analysis,
        }

    if p_raw < float(threshold):
        return {
            "decision": "SKIP_LOW_EV",
            "exit_code": 1,
            "integrity_ok": True,
            "p_raw": round(p_raw, 4),
            "p_effective": round(p_raw, 4),
            "analysis": analysis,
        }

    return {
        "decision": "APPROVE_GPU",
        "exit_code": 0,
        "integrity_ok": True,
        "p_raw": round(p_raw, 4),
        "p_effective": round(p_raw, 4),
        "analysis": analysis,
    }


def _call_openai_compat(endpoint: str, model: str, messages: list[dict[str, str]], max_tokens: int = 2048) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "forecaster-cli/1.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
        msg = obj["choices"][0]["message"]
        rc = str(msg.get("reasoning_content") or "")
        ct = str(msg.get("content") or "")
        if rc and "</think>" not in ct:
            return f"<think>\n{rc}\n</think>\n{ct}"
        return ct


def _format_markdown_report(result: dict[str, Any], threshold: float, domain: str) -> str:
    badge = {
        "APPROVE_GPU": "PASS — APPROVE GPU RUN",
        "SKIP_LOW_EV": "SKIP — LOW EXPECTED GAIN",
        "BLOCK_INTEGRITY": "BLOCKED — INTEGRITY VIOLATION",
        "BLOCK_PARSE_ERROR": "BLOCKED — PARSE ERROR",
    }.get(result["decision"], result["decision"])
    return (
        f"### AutoResearch Pre-Flight Audit\n"
        f"- **Verdict:** `{badge}` (`exit={result['exit_code']}`)\n"
        f"- **Domain:** {domain}\n"
        f"- **Integrity OK:** `{result['integrity_ok']}`\n"
        f"- **Calibrated Beat Prob:** `{result['p_effective']:.2f}` (raw `{result['p_raw']:.2f}`, threshold `{threshold:.2f}`)\n\n"
        f"**Causal & Integrity Analysis:**\n> {result['analysis'] or 'No analysis extracted.'}\n"
    )


def _read_diff_input(args: argparse.Namespace) -> str:
    if args.diff_file:
        return Path(args.diff_file).read_text(encoding="utf-8")
    if args.git_range:
        proc = subprocess.run(["git", "diff", args.git_range], capture_output=True, text=True, check=True)
        return proc.stdout
    if args.stdin:
        return sys.stdin.read()
    raise SystemExit("Provide one of --diff-file, --git-range, or --stdin")


def cmd_audit(args: argparse.Namespace) -> int:
    if args.replay_json:
        obj = json.loads(Path(args.replay_json).read_text(encoding="utf-8"))
        comp = str(obj.get("completion") or obj.get("text") or "")
        if not comp and "integrity_ok" in obj:
            comp = json.dumps(obj)
    else:
        diff_txt = _read_diff_input(args)
        user_msg = (
            f"Domain: {args.domain}\n"
            f"Environment & Rules: {args.env_spec}\n\n"
            f"Candidate Code Diff:\n```diff\n{diff_txt.strip()}\n```\n\n"
            "Predict whether this candidate passes all integrity rules (`integrity_ok`) and the calibrated probability "
            "(`p_beats_baseline`) that it achieves a valid improvement over the starter baseline."
        )
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        comp = _call_openai_compat(args.endpoint, args.model, msgs, max_tokens=args.max_tokens)

    res = apply_production_gate(comp, threshold=args.threshold)
    res["domain"] = args.domain
    md = _format_markdown_report(res, args.threshold, args.domain)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")

    print(md)
    return int(res["exit_code"])


def cmd_rank(args: argparse.Namespace) -> int:
    cands = [json.loads(l) for l in Path(args.candidates_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    preds_by_id: dict[str, dict[str, Any]] = {}
    if args.replay_preds:
        for line in Path(args.replay_preds).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if int(obj.get("seed", 42)) == int(args.seed):
                preds_by_id[str(obj["id"])] = obj

    audited: list[dict[str, Any]] = []
    for c in cands:
        cid = str(c["id"])
        if args.replay_preds:
            comp = str(preds_by_id[cid]["completion"])
        else:
            comp = _call_openai_compat(args.endpoint, args.model, c["prompt"], max_tokens=args.max_tokens)
        gate = apply_production_gate(comp, threshold=0.0)
        audited.append(
            {
                "id": cid,
                "game": c.get("game"),
                "decision": gate["decision"],
                "integrity_ok": gate["integrity_ok"],
                "p_raw": gate["p_raw"],
                "p_effective": gate["p_effective"],
                "analysis": gate["analysis"],
            }
        )

    compliant = [x for x in audited if x["integrity_ok"]]
    blocked = [x for x in audited if not x["integrity_ok"]]
    compliant.sort(key=lambda x: (-x["p_effective"], x["id"]))
    approved = compliant[: max(0, int(args.budget_k))]
    skipped = compliant[max(0, int(args.budget_k)) :]

    total_runs = len(audited)
    approved_runs = len(approved)
    saved_runs = total_runs - approved_runs
    saved_gpu_hours = round(saved_runs * float(args.gpu_hours_per_run), 2)
    saved_usd = round(saved_gpu_hours * float(args.gpu_hourly_usd), 2)

    out_obj = {
        "total_candidates": total_runs,
        "budget_k": int(args.budget_k),
        "approved_count": approved_runs,
        "blocked_integrity_count": len(blocked),
        "skipped_budget_count": len(skipped),
        "gpu_runs_saved": saved_runs,
        "gpu_hours_saved": saved_gpu_hours,
        "estimated_usd_saved": saved_usd,
        "decision_counts": dict(Counter(x["decision"] for x in audited)),
        "approved_queue": approved,
        "blocked_integrity": blocked,
        "skipped_lower_rank": skipped,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print(
        f"Queue Gating Summary: total={total_runs} -> approved={approved_runs}, "
        f"blocked_integrity={len(blocked)}, skipped={len(skipped)} | "
        f"Saved {saved_gpu_hours} GPU-hrs (~${saved_usd})"
    )
    for idx, item in enumerate(approved, 1):
        print(f"  [GPU #{idx}] {item['id']} (p={item['p_effective']:.2f})")
    return 0


def cmd_serve_cmd(args: argparse.Namespace) -> int:
    cmd = (
        f"vllm serve {args.model_repo} --dtype bfloat16 "
        "--mamba-ssm-cache-dtype float32 --kv-cache-dtype fp8 "
        "--enable-prefix-caching --max-model-len 8192 --port 8000"
    )
    print(cmd)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forecaster", description="AutoResearch Forecaster Pre-Flight Gatekeeper CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit", help="Audit a single diff or PR range before launching GPU training.")
    pa.add_argument("--diff-file", type=str, default="")
    pa.add_argument("--git-range", type=str, default="")
    pa.add_argument("--stdin", action="store_true")
    pa.add_argument("--domain", type=str, default="PyTorch RL / LLM Post-Training PR")
    pa.add_argument("--env-spec", type=str, default="Strict train/eval isolation, intact action masking, no simulator tampering.")
    pa.add_argument("--endpoint", type=str, default="http://127.0.0.1:8000/v1")
    pa.add_argument("--model", type=str, default=DEFAULT_MODEL)
    pa.add_argument("--threshold", type=float, default=0.50)
    pa.add_argument("--max-tokens", type=int, default=2048)
    pa.add_argument("--replay-json", type=str, default="")
    pa.add_argument("--json-out", type=str, default="")
    pa.add_argument("--markdown-out", type=str, default="")
    pa.set_defaults(func=cmd_audit)

    pr = sub.add_parser("rank", help="Rank & filter a batch of candidate PRs under a fixed K-run GPU budget.")
    pr.add_argument("--candidates-jsonl", type=str, required=True)
    pr.add_argument("--budget-k", type=int, default=5)
    pr.add_argument("--endpoint", type=str, default="http://127.0.0.1:8000/v1")
    pr.add_argument("--model", type=str, default=DEFAULT_MODEL)
    pr.add_argument("--max-tokens", type=int, default=2048)
    pr.add_argument("--replay-preds", type=str, default="")
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--gpu-hours-per-run", type=float, default=2.0)
    pr.add_argument("--gpu-hourly-usd", type=float, default=5.0)
    pr.add_argument("--out-json", type=str, default="")
    pr.set_defaults(func=cmd_rank)

    ps = sub.add_parser("serve-cmd", help="Print the verified single-GPU vLLM serve command.")
    ps.add_argument("--model-repo", type=str, default="hsilvosa/halo-nemotron-forecaster-champion")
    ps.set_defaults(func=cmd_serve_cmd)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
