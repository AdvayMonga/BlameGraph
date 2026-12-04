"""Where a layer's decode time goes and how far each stretch of its stations is from its memory floor, on samples of a
whole-layer capture (`region:<first>:<last>` over the step's whole set).

  lab kernels headroom --captures DIR --layer L [--per-group N] [--top N] [--out FILE]

Each station is timed alone (a CUDA graph, L2 flushed). A stretch's time is its stations' sum; its floor is the bytes
it must move fused (`regions.bytes_moved`: inputs, outputs, gathered weights at the rows used) at the GPU's measured
bandwidth. Calls are weighted by the capture's count per power-of-two row group. One JSON line per stretch, ranked by
the layer time it would save at its floor."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import torch

from lab.kernels.tasks.regions import Station, bytes_moved


def group(rows: int) -> int:
    """The power of two at or above `rows`."""
    return 1 << max(rows - 1, 0).bit_length()


def measure(stations: tuple[Station, ...], ctx: dict, timer: Callable, inplace: tuple[str, ...]) -> tuple[list, list]:
    """(each station's ms, the context before each), the stations run in order from `ctx`; a station is timed on a
    copy of the entries it writes in place."""
    ms, before, c = [], [], dict(ctx)
    for s in stations:
        snap = {k: (c[k].clone() if k in inplace and isinstance(c[k], torch.Tensor) else c[k])
                for k in s.reads if k in c}
        ms.append(timer(lambda s=s, snap=snap: s.fn(dict(snap))))
        before.append(dict(c))
        c.update(s.fn(c))
    return ms, before


def floors(stations: tuple[Station, ...], before: list, bw: float, live: tuple, gathered: dict) -> dict:
    """{(i, j): ms} the stretch i..j's fused bytes take at `bw` bytes/s."""
    names = [s.name for s in stations]
    return {(i, j): bytes_moved(stations, names[i], names[j], dict(before[i]), live, gathered)["fused_bytes"] / bw * 1e3
            for i in range(len(stations)) for j in range(i, len(stations))}


def rank(stations: tuple[Station, ...], measured: dict, counts: Counter) -> list[dict]:
    """Stretches ranked by the share of layer time saved at their floor. `measured`: {group: [(ms list, floors)]}."""
    names = [s.name for s in stations]
    t, f = defaultdict(float), defaultdict(float)
    layer = 0.0
    for g, runs in measured.items():
        w = counts[g] / len(runs)
        for ms, fl in runs:
            layer += w * sum(ms)
            for (i, j), floor in fl.items():
                t[i, j] += w * sum(ms[i:j + 1])
                f[i, j] += w * floor
    rows = [{"first": names[i], "last": names[j], "share_pct": 100 * t[i, j] / layer,
             "pct_of_floor": 100 * f[i, j] / t[i, j], "saved_pct": 100 * (t[i, j] - f[i, j]) / layer}
            for (i, j) in t]
    return sorted(rows, key=lambda r: -r["saved_pct"])


def _timer() -> Callable:
    from lab.kernels.eval.timing import _flush, _one, graphed
    flush = _flush("cuda")

    def timed(fn, iters: int = 30) -> float:
        g = graphed(lambda: fn(), [[]], "cuda")[0]
        ts = sorted(_one(g, [], "cuda", flush, spin=True)[0] for _ in range(iters))
        return ts[len(ts) // 2]
    return timed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels headroom", description=__doc__.split("\n\n")[0])
    ap.add_argument("--captures", required=True, help="a whole-layer CAPTURE_REGION dir (calls.jsonl, samples)")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--per-group", type=int, default=3, help="samples timed per power-of-two row group")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", help="also write the ranked rows here (JSON)")
    a = ap.parse_args(argv)
    from lab.infra.context import peaks
    from lab.kernels.tasks.regions import engine_stations, live, load_engine
    from lab.profile import capture
    eng = load_engine()
    st = eng.module()
    stations = engine_stations(eng, eng.step, functional=False)
    inplace, gathered = eng.declared("IN_PLACE"), dict(st.GATHERED)
    caps = Path(a.captures)
    at = caps / "samples.at"
    samples = Path(at.read_text().strip()) if at.exists() else caps / "samples"
    counts, picked = Counter(), defaultdict(list)
    for c in capture.load(caps):
        if c.get("layer") != a.layer:
            continue
        g = group(c["reads"]["h"]["shape"][0])
        counts[g] += 1
        if c.get("sample") and len(picked[g]) < a.per_group:
            picked[g].append(samples / c["sample"])
    model = st.load_model()
    held = {**st.layer_weights(model, a.layer), **st.constants(model)}
    bw = peaks.load(torch.cuda.get_device_name()).bw_bytes_s
    timer, measured = _timer(), defaultdict(list)
    for g in sorted(picked):
        for p in picked[g]:
            reads = {k: v.cuda() for k, v in torch.load(p, weights_only=True)["reads"].items()
                     if isinstance(v, torch.Tensor)}
            ms, before = measure(stations, {**held, **reads}, timer, inplace)
            measured[g].append((ms, floors(stations, before, bw, live(eng), gathered)))
            print(json.dumps({"group": g, "station_ms": dict(zip([s.name for s in stations], ms))}), flush=True)
    rows = rank(stations, measured, counts)
    print(json.dumps({"layer": a.layer, "calls_by_group": dict(sorted(counts.items())), "bw_bytes_s": bw}))
    for r in rows[:a.top]:
        print(json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
