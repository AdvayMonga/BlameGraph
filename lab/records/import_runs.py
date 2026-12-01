"""Manual measurements into the ledger as numbers only.

Each DIR holds regimes.json, equiv.json or ab.json (the `ab` worker job's result plus its `args`); `--commit` is the
base engine's.

    lab import-runs --run manual-<date> --commit SHA [--env K=V] [--label L] [--gpu G] DIR...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lab.records import ledger
from lab.evaltools import headline

SESSION = "manual"


def _env(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, _, v = p.partition("=")
        out[k] = v
    return out


def bench_record(run: str, commit: str, env: dict, label: str, regimes_json: dict, gpu: str | None) -> dict:
    results = regimes_json["results"]
    return {"kind": "bench", "run": run, "session": SESSION, "tool": "bench",
            "args": {"regimes": [r["regime"] for r in results], "label": label, "manual": True},
            "snapshot": commit, "snapshot_blob": None, "patch": None,
            "config": {"split": regimes_json.get("split", "seen"), "tier": regimes_json.get("tier", "min"),
                       "seed": regimes_json.get("seed", 0), "commit": commit, "env": env},
            "result": {"verdict": "ok", "metrics": headline(results), "regimes": results,
                       "tier": regimes_json.get("tier", "min"), "gpu": gpu, "source": "manual",
                       "measured_at": regimes_json.get("at"), "corpus_version": regimes_json.get("corpus_version"),
                       "model": regimes_json.get("model")},
            "cost": {"usd": None, "seconds": None}}


def equiv_record(run: str, commit: str, env: dict, label: str, equiv_json: dict) -> dict:
    res = equiv_json["result"]
    passed = {"pass": True, "fail": False}.get(res["verdict"])
    return {"kind": "equiv", "run": run, "session": SESSION, "tool": "equiv",
            "args": {"label": label, "manual": True}, "snapshot": commit, "snapshot_blob": None, "patch": None,
            "config": {"split": "seen", "commit": commit, "env": env},
            "result": {"verdict": res["verdict"], "passed": passed, "reasons": res.get("reasons"),
                       "gates": res.get("gates"), "metrics": res.get("metrics"), "thresholds": res.get("thresholds"),
                       "source": "manual"},
            "cost": {"usd": None, "seconds": None}}


def ab_record(run: str, commit: str, env: dict, label: str, ab_json: dict, gpu: str | None) -> dict:
    """The `ab` worker job's result plus its `args` (pairs, concurrency, requests, seed)."""
    a = ab_json["args"]
    runs = [{k: x.get(k) for k in ("pair", "arm", "output_tok_per_s", "n", "ok", "valid", "invalid_reasons",
                                   "elapsed_s", "ready_s")} for x in ab_json["runs"]]
    return {"kind": "ab", "run": run, "session": SESSION, "tool": "ab", "args": {"label": label, "manual": True},
            "snapshot": commit, "snapshot_blob": None, "patch": None,
            "config": {"split": "seen", **{k: a[k] for k in ("pairs", "concurrency", "requests", "seed")},
                       "commit": commit, "env": env},
            "result": {"verdict": "ok", "metrics": {"delta_pct": ab_json["delta_pct"]}, "ratios": ab_json["ratios"],
                       "geomean": ab_json["geomean"], "median": ab_json["median"], "ci95": ab_json["ci95"],
                       "runs": runs, "gpu": gpu, "source": "manual"},
            "cost": {"usd": None, "seconds": None}}


def import_dir(d: Path, run: str, commit: str, env: dict, label: str | None, gpu: str | None,
               root: Path = ledger.ROOT) -> list[dict]:
    """Store every regimes.json / equiv.json / ab.json under `d` (not recursive) as one record each; returns the records."""
    label = label or d.name
    stored = []
    rj = d / "regimes.json"
    if rj.exists():
        stored.append(ledger.append(bench_record(run, commit, env, label, json.loads(rj.read_text()), gpu), root))
    ej = d / "equiv.json"
    if ej.exists():
        stored.append(ledger.append(equiv_record(run, commit, env, label, json.loads(ej.read_text())), root))
    aj = d / "ab.json"
    if aj.exists():
        stored.append(ledger.append(ab_record(run, commit, env, label, json.loads(aj.read_text()), gpu), root))
    if not stored:
        raise FileNotFoundError(f"{d}: no regimes.json, equiv.json or ab.json")
    return stored


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--run", required=True, help="run id, e.g. manual-20261018")
    ap.add_argument("--commit", required=True, help="the engine commit (or branch state) that was served")
    ap.add_argument("--env", action="append", default=[], help="launch env K=V (repeatable)")
    ap.add_argument("--label", help="record label; default: the dir name")
    ap.add_argument("--gpu", help='e.g. "NVIDIA H200"')
    a = ap.parse_args(argv)
    for d in a.dirs:
        for rec in import_dir(d, a.run, a.commit, _env(a.env), a.label, a.gpu):
            print(rec["id"], rec["kind"], rec["args"]["label"],
                  json.dumps(rec["result"]["metrics"] if rec["kind"] in ("bench", "ab")
                             else rec["result"]["verdict"])[:160])


if __name__ == "__main__":
    main()
