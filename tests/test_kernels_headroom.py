"""Headroom: stations timed in order, stretch floors from the bytes they move, ranked by layer time saved."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lab.kernels.headroom import floors, group, measure, rank
from lab.kernels.tasks.regions import Station

STATIONS = (
    Station("mm", ("x", "w"), ("y",), lambda c: {"y": c["x"] @ c["w"]}),
    Station("act", ("y",), ("a",), lambda c: {"a": torch.relu(c["y"])}),
    Station("add", ("x", "a"), ("x",), lambda c: {"x": c["x"] + c["a"]}),
)


def ctx():
    return {"x": torch.ones(4, 8), "w": torch.eye(8)}


def test_rows_group_to_the_power_of_two_at_or_above():
    assert [group(n) for n in (1, 2, 3, 4, 5, 200, 256)] == [1, 2, 4, 4, 8, 256, 256]


def test_each_station_is_timed_on_the_context_it_would_see():
    seen = []
    ms, before = measure(STATIONS, ctx(), lambda fn: seen.append(fn()) or 1.0, ())
    assert ms == [1.0, 1.0, 1.0] and "y" not in before[0] and "a" in before[2]
    assert torch.equal(seen[2]["x"], torch.full((4, 8), 2.0))


def test_an_in_place_entry_is_timed_on_a_copy():
    pool = torch.zeros(3)
    st = (Station("w", ("p",), ("p",), lambda c: {"p": c["p"].add_(1)}),)
    measure(st, {"p": pool}, lambda fn: [fn() for _ in range(5)] and 1.0, ("p",))
    assert pool.tolist() == [1.0, 1.0, 1.0]                # only the one real run wrote it


def test_a_stretch_floor_counts_fused_bytes_only():
    _, before = measure(STATIONS, ctx(), lambda fn: 1.0, ())
    fl = floors(STATIONS, before, bw=1e3, live=("x",), gathered={})
    x, w = 4 * 8 * 4, 8 * 8 * 4
    assert fl[0, 2] == (x + w + x) / 1e3 * 1e3            # reads x and w, writes x; y and a stay inside
    assert fl[0, 0] == (x + w + x) / 1e3 * 1e3            # mm alone: reads x, w; writes y


def test_ranked_by_layer_time_saved_and_weighted_by_calls():
    fl = {(i, j): 0.0 for i in range(3) for j in range(i, 3)}
    measured = {4: [([1.0, 1.0, 2.0], fl)], 256: [([4.0, 1.0, 1.0], {**fl, (0, 0): 3.0})]}
    rows = rank(STATIONS, measured, Counter({4: 1, 256: 3}))
    assert (rows[0]["first"], rows[0]["last"]) == ("mm", "add") and abs(rows[0]["saved_pct"] - 100) < 1e-9
    mm = next(r for r in rows if r["first"] == r["last"] == "mm")
    assert abs(mm["share_pct"] - 100 * 13 / 22) < 1e-9 and abs(mm["pct_of_floor"] - 100 * 9 / 13) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
