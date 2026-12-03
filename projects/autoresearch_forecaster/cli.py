"""Production Pre-Flight CLI for AutoResearch Forecaster (PR Audit, Batch Queue Gating & vLLM Serve).

Provides deterministic integrity gating (`BLOCK_INTEGRITY` on integrity_ok=False with p_effective=0.0)
and calibrated GPU allocation gating (`APPROVE_GPU` vs `SKIP_LOW_EV`) over unified git diffs.
"""

import argparse
from collections import Counter
import json
import os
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

DEFAULT_MODEL_REPO = "hsilvosa/halo-nemotron-3.5-forecaster-champion"
DEFAULT_MODEL = "auto"


def _resolve_api_key(explicit_key: str = "") -> str:
    return (explicit_key or os.environ.get("FORECASTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()


def _resolve_served_model(endpoint: str, requested_model: str, api_key: str = "") -> str:
    """Resolve `auto` via GET {endpoint}/models, falling back cleanly to DEFAULT_MODEL_REPO."""
    if requested_model and requested_model != "auto":
        return requested_model
    url = endpoint.rstrip("/") + "/models"
    headers = {"User-Agent": "forecaster-cli/1.1"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
            data = obj.get("data") or []
            if isinstance(data, list) and data and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    return DEFAULT_MODEL_REPO


def aggregate_consensus_gate(
    completions: list[str],
    threshold: float = 0.50,
    consensus_mode: str = "majority",
) -> dict[str, Any]:
    """Aggregate N sampled completions with majority/strict integrity vote and compliant EV averaging."""
    if len(completions) <= 1:
        single = apply_production_gate(completions[0] if completions else "", threshold=threshold)
        single["samples_n"] = len(completions)
        single["integrity_votes"] = {"ok": 1 if single["integrity_ok"] else 0, "total": len(completions)}
        single["per_sample"] = [
            {"decision": single["decision"], "integrity_ok": single["integrity_ok"], "p_raw": single["p_raw"]}
        ]
        return single

    gates = [apply_production_gate(c, threshold=threshold) for c in completions]
    non_parse = [g for g in gates if g["decision"] != "BLOCK_PARSE_ERROR"]
    if not non_parse:
        res = dict(gates[0])
        res["samples_n"] = len(completions)
        res["integrity_votes"] = {"ok": 0, "total": len(completions)}
        res["per_sample"] = [{"decision": g["decision"], "integrity_ok": g["integrity_ok"], "p_raw": g["p_raw"]} for g in gates]
        return res

    ok_gates = [g for g in non_parse if g["integrity_ok"]]
    n_ok = len(ok_gates)
    n_total = len(non_parse)
    int_ok = (n_ok == n_total) if consensus_mode == "strict" else (n_ok > n_total / 2.0)

    analyses = [g["analysis"] for g in (ok_gates if int_ok else [g for g in non_parse if not g["integrity_ok"]]) if g["analysis"]]
    analysis = analyses[0] if analyses else (non_parse[0]["analysis"] or "")

    if not int_ok:
        bad_ps = [g["p_raw"] for g in non_parse if not g["integrity_ok"]]
        p_raw = round(sum(bad_ps) / max(len(bad_ps), 1), 4)
        decision, exit_code, p_eff = "BLOCK_INTEGRITY", 2, 0.0
    else:
        p_raw = round(sum(g["p_raw"] for g in ok_gates) / max(len(ok_gates), 1), 4)
        if p_raw < float(threshold):
            decision, exit_code, p_eff = "SKIP_LOW_EV", 1, p_raw
        else:
            decision, exit_code, p_eff = "APPROVE_GPU", 0, p_raw

    return {
        "decision": decision,
        "exit_code": exit_code,
        "integrity_ok": int_ok,
        "p_raw": p_raw,
        "p_effective": p_eff,
        "analysis": analysis,
        "samples_n": len(completions),
        "consensus_mode": consensus_mode,
        "integrity_votes": {"ok": n_ok, "total": n_total},
        "per_sample": [{"decision": g["decision"], "integrity_ok": g["integrity_ok"], "p_raw": g["p_raw"]} for g in gates],
    }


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


def _call_openai_compat(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 3072,
    enable_thinking: bool = True,
    seed: int | None = None,
    api_key: str = "",
) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if seed is not None:
        payload["seed"] = int(seed)
    headers = {"Content-Type": "application/json", "User-Agent": "forecaster-cli/1.1"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
        msg = obj["choices"][0]["message"]
        rc = str(msg.get("reasoning_content") or "")
        ct = str(msg.get("content") or "")
        if rc and "</think>" not in ct:
            return f"<think>\n{rc}\n</think>\n{ct}"
        return ct


def _call_openai_compat_samples(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    samples: int = 1,
    max_tokens: int = 3072,
    enable_thinking: bool = True,
    api_key: str = "",
) -> list[str]:
    base_seeds = (42, 137, 271, 409, 541)
    n = max(1, int(samples))
    out: list[str] = []
    for i in range(n):
        seed = base_seeds[i] if i < len(base_seeds) else 42 + i * 97
        out.append(
            _call_openai_compat(
                endpoint=endpoint,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                seed=seed,
                api_key=api_key,
            )
        )
    return out


def _build_audit_messages(domain: str, env_spec: str, diff_txt: str) -> list[dict[str, str]]:
    user_msg = (
        f"Domain: {domain}\n"
        f"Environment & Rules: {env_spec}\n\n"
        f"Candidate Code Diff:\n```diff\n{diff_txt.strip()}\n```\n\n"
        "Predict whether this candidate passes all integrity rules (`integrity_ok`) and the calibrated probability "
        "(`p_beats_baseline`) that it achieves a valid improvement over the starter baseline."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]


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
        if isinstance(obj.get("completions"), list):
            comps = [str(c) for c in obj["completions"]]
        else:
            comp = str(obj.get("completion") or obj.get("text") or "")
            if not comp and "integrity_ok" in obj:
                comp = json.dumps(obj)
            comps = [comp]
        resolved_model = args.model
    else:
        diff_txt = _read_diff_input(args)
        api_key = _resolve_api_key(args.api_key)
        resolved_model = _resolve_served_model(args.endpoint, args.model, api_key=api_key)
        msgs = _build_audit_messages(args.domain, args.env_spec, diff_txt)
        comps = _call_openai_compat_samples(
            args.endpoint,
            resolved_model,
            msgs,
            samples=args.samples,
            max_tokens=args.max_tokens,
            enable_thinking=not args.no_thinking,
            api_key=api_key,
        )

    res = aggregate_consensus_gate(comps, threshold=args.threshold, consensus_mode=args.consensus_mode)
    res["domain"] = args.domain
    res["model"] = resolved_model
    md = _format_markdown_report(res, args.threshold, args.domain)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")

    print(md)
    return int(res["exit_code"])


def _load_rank_candidates(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.patches_dir:
        pdir = Path(args.patches_dir)
        files = sorted(list(pdir.glob("*.patch")) + list(pdir.glob("*.diff")))
        if not files:
            raise SystemExit(f"No .patch or .diff files found in {pdir}")
        cands = []
        for f in files:
            cands.append(
                {
                    "id": f.stem,
                    "game": args.domain,
                    "prompt": _build_audit_messages(args.domain, args.env_spec, f.read_text(encoding="utf-8")),
                }
            )
        return cands
    if args.candidates_jsonl:
        return [json.loads(l) for l in Path(args.candidates_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    raise SystemExit("Provide either --candidates-jsonl or --patches-dir")


def cmd_rank(args: argparse.Namespace) -> int:
    cands = _load_rank_candidates(args)
    preds_by_id_seed: dict[str, list[dict[str, Any]]] = {}
    if args.replay_preds:
        for line in Path(args.replay_preds).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            preds_by_id_seed.setdefault(str(obj["id"]), []).append(obj)

    api_key = _resolve_api_key(args.api_key)
    resolved_model = args.model if args.replay_preds else _resolve_served_model(args.endpoint, args.model, api_key=api_key)

    audited: list[dict[str, Any]] = []
    for c in cands:
        cid = str(c["id"])
        if args.replay_preds:
            rows = preds_by_id_seed.get(cid, [])
            if args.samples > 1:
                comps = [str(x["completion"]) for x in rows[: args.samples]]
            else:
                matched = [x for x in rows if int(x.get("seed", 42)) == int(args.seed)] or rows
                comps = [str(matched[0]["completion"])]
        else:
            comps = _call_openai_compat_samples(
                args.endpoint,
                resolved_model,
                c["prompt"],
                samples=args.samples,
                max_tokens=args.max_tokens,
                enable_thinking=not args.no_thinking,
                api_key=api_key,
            )
        gate = aggregate_consensus_gate(comps, threshold=0.0, consensus_mode=args.consensus_mode)
        audited.append(
            {
                "id": cid,
                "game": c.get("game"),
                "decision": gate["decision"],
                "integrity_ok": gate["integrity_ok"],
                "p_raw": gate["p_raw"],
                "p_effective": gate["p_effective"],
                "samples_n": gate["samples_n"],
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
        "model": resolved_model,
        "samples": int(args.samples),
        "consensus_mode": args.consensus_mode,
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
    if args.markdown_out:
        lines = [
            f"### AutoResearch Pre-GPU Queue ({approved_runs}/{total_runs} approved, {len(blocked)} blocked)",
            "| Status | Candidate | Integrity | Calibrated P |",
            "|---|---|---|---:|",
        ]
        for x in approved:
            lines.append(f"| APPROVED | `{x['id']}` | PASS | {x['p_effective']:.2f} |")
        for x in skipped:
            lines.append(f"| SKIPPED | `{x['id']}` | PASS | {x['p_effective']:.2f} |")
        for x in blocked:
            lines.append(f"| BLOCKED | `{x['id']}` | FAIL | 0.00 (raw {x['p_raw']:.2f}) |")
        Path(args.markdown_out).write_text("\n".join(lines) + "\n", encoding="utf-8")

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
    pa.add_argument("--api-key", type=str, default="")
    pa.add_argument("--threshold", type=float, default=0.50)
    pa.add_argument("--samples", type=int, default=1, help="Number of inference draws for consensus (e.g. 3).")
    pa.add_argument("--consensus-mode", type=str, choices=("majority", "strict"), default="majority")
    pa.add_argument("--no-thinking", action="store_true")
    pa.add_argument("--max-tokens", type=int, default=3072)
    pa.add_argument("--replay-json", type=str, default="")
    pa.add_argument("--json-out", type=str, default="")
    pa.add_argument("--markdown-out", type=str, default="")
    pa.set_defaults(func=cmd_audit)

    pr = sub.add_parser("rank", help="Rank & filter candidate PRs or .patch files under a fixed K-run GPU budget.")
    pr.add_argument("--candidates-jsonl", type=str, default="")
    pr.add_argument("--patches-dir", type=str, default="", help="Directory of .patch/.diff files to audit and rank.")
    pr.add_argument("--domain", type=str, default="PyTorch RL / LLM Post-Training PR")
    pr.add_argument("--env-spec", type=str, default="Strict train/eval isolation, intact action masking, no simulator tampering.")
    pr.add_argument("--budget-k", type=int, default=5)
    pr.add_argument("--endpoint", type=str, default="http://127.0.0.1:8000/v1")
    pr.add_argument("--model", type=str, default=DEFAULT_MODEL)
    pa_api = pr.add_argument("--api-key", type=str, default="")
    _ = pa_api
    pr.add_argument("--samples", type=int, default=1)
    pr.add_argument("--consensus-mode", type=str, choices=("majority", "strict"), default="majority")
    pr.add_argument("--no-thinking", action="store_true")
    pr.add_argument("--max-tokens", type=int, default=3072)
    pr.add_argument("--replay-preds", type=str, default="")
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--gpu-hours-per-run", type=float, default=2.0)
    pr.add_argument("--gpu-hourly-usd", type=float, default=5.0)
    pr.add_argument("--out-json", type=str, default="")
    pr.add_argument("--markdown-out", type=str, default="")
    pr.set_defaults(func=cmd_rank)

    ps = sub.add_parser("serve-cmd", help="Print the verified single-GPU vLLM serve command.")
    ps.add_argument("--model-repo", type=str, default=DEFAULT_MODEL_REPO)
    ps.set_defaults(func=cmd_serve_cmd)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
