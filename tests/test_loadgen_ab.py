"""evals.loadgen.ab: the fixed load's requests, the A B B A order and the paired comparison, on synthetic runs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evals.loadgen import ab, suite  # noqa: E402

POOL = [{"id": f"r{i}", "class": "c", "messages": [{"role": "user", "content": f"q{i}"}], "max_tokens": 8}
        for i in range(5)]


def test_the_arms_alternate_a_b_then_b_a():
    assert ab.order(3) == ["A", "B", "B", "A", "A", "B"]


def test_every_run_gets_the_same_requests_for_one_seed():
    one, two = ab.requests(POOL, 12, 7), ab.requests(POOL, 12, 7)
    assert len(one) == 12 and [r.id for r in one] == [r.id for r in two]
    assert [r.id for r in ab.requests(POOL, 12, 8)] != [r.id for r in one]


def test_pairs_compare_b_over_a_and_an_invalid_pair_is_left_out():
    runs = [{"pair": p, "arm": a, "valid": True, "output_tok_per_s": v}
            for p, (x, y) in enumerate([(100, 102), (100, 101), (100, 103)]) for a, v in (("A", x), ("B", y))]
    runs.append({"pair": 3, "arm": "A", "valid": True, "output_tok_per_s": 100})
    runs.append({"pair": 3, "arm": "B", "valid": False, "output_tok_per_s": 500})
    got = ab.compare(runs)
    assert got["ratios"] == [1.02, 1.01, 1.03] and abs(got["delta_pct"] - 2.0) < 0.01
    assert got["ci95"][0] <= got["geomean"] <= got["ci95"][1] and 1.0 < got["ci95"][0]
    assert ab.compare([])["delta_pct"] is None


def test_the_fixed_load_warms_then_sends_the_set_at_one_concurrency():
    seen = {}
    real = suite._warmup
    suite._warmup = lambda ctx, pool: seen.setdefault("warm", len(pool))

    class Ctx:
        seed, conversational = 0, suite.CONVERSATIONAL

        def pool(self, cls):
            return POOL

        def run_closed(self, reqs, c, duration):
            seen.update(n=len(reqs), c=c, d=duration)
            return [], 2.0
    try:
        out = ab.fixed_load(Ctx(), 4, 10)
    finally:
        suite._warmup = real
    assert seen == {"warm": 5, "n": 10, "c": 4, "d": None} and "output_tok_per_s" in out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
