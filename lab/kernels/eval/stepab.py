"""Step A/B: a region candidate against the engine's own decode plan inside one served engine under a regime's load.
The engine (inference_server/step_ab.py) captures its decode graphs twice, its own plan ("a") and the plan with the
candidate's override ("b"), alternates decode steps between them in blocks of `BLOCK` steps in the order a b b a, and
logs each graph replay's GPU time. The score is the speedup in total decode GPU time, a's over b's, over whole a b b a
groups after the warm-up steps. With `replay_every`, every that many steps both plans are also replayed back to back on
that step's inputs; `replayed` scores those."""
from __future__ import annotations

import json
import random
import shutil
import statistics
from pathlib import Path

BLOCK, ORDER = 4, "abba"          # the engine's (inference_server/step_ab.py)
GROUP = BLOCK * len(ORDER)        # steps in one a b b a group: as many on a as on b
WARM_STEPS = 256                  # the first logged steps, left out
SECONDS = 120.0                   # the load's length
BOOTSTRAP = 2000
DIR = "lab-step-ab"               # inside the served tree: the candidate and the log


def score(rows: list[dict], warm: int = WARM_STEPS, seed: int = 0) -> dict:
    """{speedup, ci95, groups, steps, buckets}: a's total ms over b's over whole groups after `warm` steps, a bootstrap
    95% interval over groups, and per bucket each plan's median ms and its steps."""
    by: dict[int, dict] = {}
    for r in rows:
        if r["step"] >= warm and not r.get("replay"):
            by.setdefault(r["step"] // GROUP, []).append(r)
    groups = [g for g in by.values() if len(g) == GROUP]
    if not groups:
        return {"speedup": None, "ci95": None, "groups": 0, "steps": 0, "buckets": {}}
    sums = [(sum(r["ms"] for r in g if r["v"] == "a"), sum(r["ms"] for r in g if r["v"] == "b")) for g in groups]
    rng = random.Random(seed)
    boot = sorted(sum(a for a, _ in s) / sum(b for _, b in s)
                  for s in (rng.choices(sums, k=len(sums)) for _ in range(BOOTSTRAP)))
    buckets: dict = {}
    for g in groups:
        for r in g:
            buckets.setdefault(r["bucket"], {"a": [], "b": []})[r["v"]].append(r["ms"])
    return {"speedup": sum(a for a, _ in sums) / sum(b for _, b in sums),
            "ci95": [boot[int(0.025 * BOOTSTRAP)], boot[int(0.975 * BOOTSTRAP) - 1]],
            "groups": len(groups), "steps": len(groups) * GROUP,
            "buckets": {str(k): {"a_ms": statistics.median(v["a"]) if v["a"] else None,
                                 "b_ms": statistics.median(v["b"]) if v["b"] else None,
                                 "steps": len(v["a"]) + len(v["b"])} for k, v in sorted(buckets.items())}}


def replayed(rows: list[dict], warm: int = WARM_STEPS, seed: int = 0) -> dict:
    """{speedup, ci95, steps}: over the replayed steps after `warm`, a's total ms over b's, with a bootstrap 95%
    interval over steps."""
    by: dict[int, list] = {}
    for r in rows:
        if r.get("replay") and r["step"] >= warm:
            by.setdefault(r["step"], []).append(r)
    sums = [(sum(r["ms"] for r in g if r["v"] == "a"), sum(r["ms"] for r in g if r["v"] == "b")) for g in by.values()]
    if not sums:
        return {"speedup": None, "ci95": None, "steps": 0}
    rng = random.Random(seed)
    boot = sorted(sum(a for a, _ in s) / sum(b for _, b in s)
                  for s in (rng.choices(sums, k=len(sums)) for _ in range(BOOTSTRAP)))
    return {"speedup": sum(a for a, _ in sums) / sum(b for _, b in sums),
            "ci95": [boot[int(0.025 * BOOTSTRAP)], boot[int(0.975 * BOOTSTRAP) - 1]], "steps": len(sums)}


def read(log: Path) -> list[dict]:
    return [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []


def prepare(tree: Path, candidate: str, dest: Path, replay_every: int = 0) -> tuple[Path, dict]:
    """A copy of `tree` at `dest` with the candidate module in it: (the copy, the engine env that turns step A/B on)."""
    dest = Path(dest).resolve()
    shutil.copytree(tree, dest, symlinks=True)
    d = dest / DIR
    d.mkdir()
    (d / "candidate.py").write_text(candidate)
    return dest, {"STEP_AB_OVERRIDE": str(d / "candidate.py"), "STEP_AB_LOG": str(d / "steps.jsonl"),
                  **({"STEP_AB_REPLAY": str(replay_every)} if replay_every else {})}
