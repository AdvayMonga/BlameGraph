"""Fixed-load throughput and the paired comparison of two engines.

`fixed_load` sends the same seen-split requests closed loop at one concurrency and reports output tokens/s over the
time the whole set took. `order` is the A B B A sequence the two engines are launched in, one engine per run;
`compare` pairs each A run with its B run and summarizes the B/A ratios."""
from __future__ import annotations

import itertools
import math
import random
import statistics

from . import workload as W
from .runner import summarize

BOOTSTRAP = 2000          # resamples for the ratio's 95% interval


def requests(pool: list[dict], n: int, seed: int) -> list:
    """`n` requests from `pool` in one seeded order, each salted; the same for every run with the same seed."""
    order = random.Random(seed).sample(pool, len(pool))
    return list(itertools.islice(W.Cycle(order, "ab"), n))


def fixed_load(ctx, concurrency: int, n: int) -> dict:
    """Warm the engine, then `n` requests closed loop at `concurrency`: `summarize`'s fields (output_tok_per_s over
    the time the set took)."""
    from .suite import _warmup
    pool = ctx.pool(None)
    _warmup(ctx, pool)
    rows, elapsed = ctx.run_closed(requests(pool, n, ctx.seed), concurrency, None)
    return summarize(rows, ctx.conversational, elapsed)


def order(pairs: int) -> list[str]:
    """The arms in launch order: A B, then B A, alternating, one pair each."""
    return [a for i in range(pairs) for a in (("A", "B") if i % 2 == 0 else ("B", "A"))]


def compare(runs: list[dict], metric: str = "output_tok_per_s", seed: int = 0) -> dict:
    """Per pair B/A of `metric`; the ratios' median and geometric mean, a bootstrap 95% interval of the geometric
    mean, and delta_pct (geometric mean - 1, in %). Runs carry `pair`, `arm` and `metric`; an invalid run's pair is
    left out."""
    by = {}
    for r in runs:
        by.setdefault(r["pair"], {})[r["arm"]] = r
    ratios = [p["B"][metric] / p["A"][metric] for _, p in sorted(by.items())
              if {"A", "B"} <= p.keys() and p["A"].get("valid") and p["B"].get("valid") and p["A"][metric]]
    if not ratios:
        return {"ratios": [], "geomean": None, "median": None, "ci95": None, "delta_pct": None}
    logs = [math.log(x) for x in ratios]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(logs, k=len(logs))) for _ in range(BOOTSTRAP))
    gm = math.exp(statistics.fmean(logs))
    return {"ratios": ratios, "geomean": gm, "median": statistics.median(ratios),
            "ci95": [math.exp(means[int(0.025 * BOOTSTRAP)]), math.exp(means[int(0.975 * BOOTSTRAP) - 1])],
            "delta_pct": (gm - 1) * 100}
