"""Verify Stage-2 SMPO test python_calc scripts inside a real isolated Daytona v0 sandbox."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from projects.rewindcast.core.schema import extract_answer_text


def _load_env() -> dict[str, str]:
    merged: dict[str, str] = {}
    for env_path in (Path(".env"), Path("../halo-private/.env")):
        if env_path.exists():
            for k, v in dotenv_values(env_path).items():
                if v is not None and k not in merged:
                    merged[k] = v
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="projects/rewindcast/data_cache/smpo-inkling2-mini_seed0_preds.jsonl")
    ap.add_argument("--out", default="projects/rewindcast/artifacts/daytona_test_verification.json")
    ap.add_argument("--sample", type=int, default=60)
    args = ap.parse_args()

    env = _load_env()
    api_key = env.get("DAYTONA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing DAYTONA_API_KEY")

    rows = [json.loads(l) for l in Path(args.preds).read_text(encoding="utf-8").splitlines() if l.strip()]
    cases: list[dict[str, Any]] = []
    for r in rows[: args.sample]:
        ans = extract_answer_text(r["prediction"])
        try:
            obj = json.loads(ans)
            cases.append({"id": r["id"], "probability": float(obj["probability"]), "python_calc": str(obj.get("python_calc", ""))})
        except Exception:
            cases.append({"id": r["id"], "probability": None, "python_calc": ""})

    import base64
    from daytona import Daytona, DaytonaConfig

    d = Daytona(DaytonaConfig(api_key=api_key))
    t0 = time.perf_counter()
    sandbox = d.v0.create()
    try:
        b64_cases = base64.b64encode(json.dumps(cases).encode("utf-8")).decode("ascii")
        runner = (
            "import base64, json, math\n"
            f"cases = json.loads(base64.b64decode('{b64_cases}').decode('utf-8'))\n"
            "safe = {'abs': abs, 'min': min, 'max': max, 'round': round, 'exp': math.exp, 'log': math.log, 'log10': math.log10, 'sqrt': math.sqrt, 'pow': pow, 'sum': sum, 'len': len, 'float': float, 'int': int}\n"
            "ok = 0; match = 0; errs = []\n"
            "for c in cases:\n"
            "    if not c['python_calc'] or c['probability'] is None:\n"
            "        errs.append((c['id'], 'missing')); continue\n"
            "    ns = dict(safe)\n"
            "    try:\n"
            "        exec(c['python_calc'], {'__builtins__': {}}, ns)\n"
            "        p = ns.get('p', ns.get('probability', ns.get('prob')))\n"
            "        if isinstance(p, (int, float)) and 0.0 <= float(p) <= 1.0:\n"
            "            ok += 1\n"
            "            if abs(float(p) - c['probability']) <= 0.025:\n"
            "                match += 1\n"
            "            else:\n"
            "                errs.append((c['id'], f'mismatch:{p:.4f}_vs_{c[\"probability\"]:.4f}'))\n"
            "        else:\n"
            "            errs.append((c['id'], 'bad_p'))\n"
            "    except Exception as e:\n"
            "        errs.append((c['id'], type(e).__name__))\n"
            "print(json.dumps({'tested': len(cases), 'exec_ok': ok, 'match_ok': match, 'exec_rate': round(ok/max(1,len(cases)),4), 'match_rate': round(match/max(1,len(cases)),4), 'sample_errors': errs[:5]}))\n"
        )
        res = sandbox.process.code_run(runner)
        elapsed = round(time.perf_counter() - t0, 2)
        payload = json.loads(res.result.strip().splitlines()[-1])
        payload["sandbox_id"] = str(getattr(sandbox, "id", ""))
        payload["exit_code"] = res.exit_code
        payload["elapsed_seconds"] = elapsed
        payload["preds_file"] = args.preds
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
    finally:
        try:
            d.v0.delete(sandbox)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
