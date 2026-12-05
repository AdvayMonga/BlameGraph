"""Regions bound to the engine's stations (regions.from_engine) on a fake stations module: inputs from a CAPTURE_REGION
dir, weights from a shared holder, the start program judged on the CPU, and `region:` names through the loader."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

FAKE = """
import torch
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Station:
    name: str
    reads: tuple
    writes: tuple
    fn: object

@dataclass(frozen=True)
class LayerConfig:
    eps: float

LIVE = ("h", "kv")
IN_PLACE = ("kv",)
STEP = ()
DISCRETE = ()
OPAQUE = ("paged_ctx",)
GATHERED = {}

def _norm(c):
    x = c["h"].float()
    return {"n": (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + c["cfg"].eps)).to(c["h"].dtype)}

def _mm(c):
    w = c["w.mm"] if c["w.mm_scale"] is None else c["w.mm"] * c["w.mm_scale"]      # bf16 experts carry no scale
    return {"y": c["n"] @ w}

def _add(c):
    c["h"].add_(c["a"])                       # in place, as the engine's residual add is
    return {"h": c["h"]}

def _kv(c):
    c["kv"][0] = c["h"].sum()
    return {"kv": c["kv"]}

DECODE = (
    Station("norm", ("h", "cfg"), ("n",), _norm),
    Station("mm", ("n", "w.mm", "w.mm_scale"), ("y",), _mm),
    Station("act", ("y",), ("a",), lambda c: {"a": torch.nn.functional.silu(c["y"])}),
    Station("add", ("h", "a"), ("h",), _add),
    Station("kv", ("h", "kv"), ("kv",), _kv),
)

def _p_scale(c):                               # a prefill station: every token, or only the real ones of a padded wave
    out = c["n"] * 2
    if c["tokens"] is not None:
        out = c["n"].clone().index_copy_(1, c["tokens"], (c["n"] * 2).index_select(1, c["tokens"]))
    return {"h": out}

PREFILL = (
    Station("p_norm", ("h", "cfg"), ("n",), _norm),
    Station("p_scale", ("n", "tokens"), ("h",), _p_scale),
)

def functional(stations=DECODE):
    def pure(fn):
        return lambda c: fn({**c, "h": c["h"].clone()})
    return tuple(replace(s, fn=pure(s.fn)) if s.name == "add" else s for s in stations)

def reference(stations=DECODE):
    return functional(stations)
"""


def declared(monkeypatch, stations="fake_stations_mod", overrides="fake_stations_mod_regions", **kw):
    """The target's [regions] for the fake engine, as `regions.load_engine` returns it from here on."""
    from lab.kernels.tasks import regions
    eng = regions.Engine(stations, overrides, "w.", **{"layers": (0, 16, 32, 47), "heldout_layer": 32, "step": "DECODE", "sets": {
        "DECODE": regions.StationSet(graphs=True, capture_env={"MEGAKERNEL": "0"}, tables={"attn_block_tables": 1}),
        "PREFILL": regions.StationSet(prefix="p_", rows=1, instead={"fi_kv_indices": 0})}, **kw})
    monkeypatch.setattr(regions, "load_engine", lambda d=None: eng)
    return eng


def engine(tmp, monkeypatch):
    from lab.kernels.tasks import regions
    (tmp / "fake_stations_mod.py").write_text(FAKE)
    monkeypatch.syspath_prepend(str(tmp))
    declared(monkeypatch)
    return regions


def test_the_lab_names_nothing_of_the_engine_and_the_target_declares_it():
    import re
    from lab.kernels.tasks import regions
    from evals.targets import target
    root = Path(__file__).resolve().parents[1]
    for f in ("lab/kernels/tasks/regions.py", "lab/kernels/tasks/hold.py", "lab/kernels/eval/ship.py"):
        found = re.findall(r"inference_server|k_cache|fi_kv|attn_block_tables|sorted_ids|MEGAKERNEL|paged_ctx|DECODE|PREFILL",
                           (root / f).read_text())
        assert not found, (f, found)
    eng = regions.load_engine(target.parse(root / "evals/targets/inference-server.toml").raw["regions"])
    assert eng.which("p_attention") == "PREFILL" and eng.which("attention") == "DECODE" and eng.step == "DECODE"
    assert eng.sets["DECODE"].graphs and not eng.sets["PREFILL"].graphs and eng.layers == (0, 16, 32, 47)
    assert regions.load_engine(eng.as_dict()) == eng                         # as an eval config carries it
    with pytest.raises(ValueError, match="in none of the declared sets"):
        regions.Engine("m", "o", "w.", sets={"A": regions.StationSet(prefix="a_")}).which("b")
    from lab.kernels.tasks import load
    import json
    light = load("region:p_attention:p_attention", engine=json.loads(json.dumps(eng.as_dict())))   # no target, no engine import
    assert light.entry == "inference_server.models.stations:PREFILL" and dict(light.capture_env) == {"CAPTURE_REGION_LAYERS": "0,16,32,47"}


def test_a_region_loads_from_the_engine_its_eval_config_carries_where_no_target_is_set(tmp_path, monkeypatch):
    from lab.kernels.tasks import regions
    from evals.targets import target
    real = regions.load_engine
    engine(tmp_path, monkeypatch)
    carried = json.loads(json.dumps(regions.load_engine().as_dict()))
    h, caps = held(tmp_path, regions), captures(tmp_path, [(4, 64, 0, True)])
    monkeypatch.setattr(regions, "load_engine", real)                       # the real loader, and no target
    monkeypatch.delenv("LAB_TARGET", raising=False)
    with pytest.raises(target.NoTarget):
        regions.from_engine("norm", "add", str(caps), str(h.path), dtypes=(torch.float32,))
    t = regions.from_engine("norm", "add", str(caps), str(h.path), dtypes=(torch.float32,), engine=carried)
    assert t.entry == "fake_stations_mod:DECODE" and t.graphs and set(t.seen_default) == {(4, 64)}
    monkeypatch.delattr(regions.load_engine(carried).module(), "DISCRETE")
    with pytest.raises(ValueError, match="declares no DISCRETE"):
        regions.from_engine("norm", "add", str(caps), str(h.path), dtypes=(torch.float32,), engine=carried)


def test_a_regions_code_is_its_stations_and_what_they_reach_in_the_engines_package(tmp_path, monkeypatch):
    from lab.kernels.evolve.run import setting
    from lab.kernels.tasks import regions
    pkg = tmp_path / "code_eng"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "helper.py").write_text(
        "import functools\n\nK = 3\nUNUSED = 9\n\n\ndef _inner(x):\n    return x * K\n\n\n"
        "@functools.cache\ndef scale(x):\n    return _inner(x)\n\n\ndef never(x):\n    return UNUSED\n\n\n"
        "def shift(x):\n    return x + 1\n")
    (pkg / "kernels.py").write_text("def _k(x):\n    return x\n\n\ndef _other(x):\n    return x\n")
    (pkg / "stations.py").write_text(
        "from dataclasses import dataclass\nfrom code_eng import helper as hp\nfrom code_eng.helper import shift\n\n\n"
        "@dataclass(frozen=True)\nclass Station:\n"
        "    name: str\n    reads: tuple\n    writes: tuple\n    fn: object\n\n\nEPS = 1e-6\nLIVE = ('h',)\n\n\n"
        "class _Lazy:\n    def __getattr__(self, name):\n        from code_eng import kernels\n"
        "        return getattr(kernels, name)\n\n\nKERNELS = _Lazy()\n\n\n"
        "def _a(c):\n    \"\"\"Runs before never and _c.\"\"\"\n    return {'x': shift(hp.scale(KERNELS._k(c['h']))) + EPS}\n\n\n"
        "def _c(c):\n    return {'h': c['y']}\n\n\n"
        "DECODE = (Station('a', ('h',), ('x',), _a), Station('b', ('x',), ('y',), lambda c: {'y': c['x']}),\n"
        "          Station('c', ('y',), ('h',), _c))\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    eng = declared(monkeypatch, "code_eng.stations")
    text = regions.code(eng, "a", "b")
    assert text == regions.code(eng, "a", "b")                                      # the same text every time
    assert text.startswith("# The engine's code for stations a to b\n") and "- a: reads h; writes x\n- b: reads x; writes y" in text
    assert "## code_eng.stations\n```python\n" in text and "def _a(c):" in text and "EPS = 1e-6" in text
    assert "lambda c: {'y': c['x']}" in text and "def _c(c):" not in text            # b's own line; c only in a docstring
    helper = text.split("## code_eng.helper\n")[1].split("## ")[0]                   # `import as` and `from import`
    assert "@functools.cache\ndef scale(x):" in helper and "def _inner(x):" in helper and "K = 3" in helper
    assert "def shift(x):" in helper and "never" not in helper and "UNUSED" not in helper   # only what is reached
    lazy = text.split("## code_eng.kernels\n")[1]                                    # through the module-level object
    assert "def _k(x):" in lazy and "_other" not in lazy
    sets = {"seen": [(4, 64)], "code": text, "example_calls": {"[4, 64]": {"reads": {"h": {"shape": [4, 64], "dtype": "bfloat16"}}}}}
    shown = setting(regions.light("region:a:b"), sets, "cpu", {})
    assert shown.endswith(text) and 'A captured call at shape [4, 64] (each tensor by shape and dtype): {"reads": {"h"' in shown


def captures(tmp, calls):
    """A CAPTURE_REGION dir of region:norm:add calls, (rows, hidden, layer, sampled) each."""
    d = tmp / "caps"
    (d / "samples").mkdir(parents=True)
    with open(d / "calls.jsonl", "w") as f:
        for i, (t, h, layer, sampled) in enumerate(calls):
            call = {"fn": "region:norm:add", "layer": layer,
                    "reads": {"h": {"shape": [t, h], "dtype": "float32"}, "cfg": {"value": {"eps": 1e-6}},
                              "w.mm": {"shape": [h, h]}}}
            if sampled:
                torch.save({"reads": {"h": torch.randn(t, h), "cfg": {"eps": 1e-6}}, "writes": {}},
                           d / "samples" / f"{i}.pt")
                call["sample"] = f"{i}.pt"
            else:
                call["sample_skipped_bytes"] = 2**30
            f.write(json.dumps(call) + "\n")
    return d


def held(tmp, regions, layer=0):
    from lab.kernels.tasks.shared_weights import Holder
    return Holder({"w.mm": torch.randn(64, 64) / 8, "w.mm_scale": None}, tmp / "w.pkl",
                  {"cfg": regions.load_engine().module().LayerConfig(1e-6), "layer": layer})


def test_a_region_of_the_engines_stations_is_judged_end_to_end(tmp_path, monkeypatch):
    from lab.kernels.eval import core
    regions = engine(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    caps = captures(tmp_path, [(4, 64, 0, True), (16, 64, 0, True)])
    t = regions.from_engine("norm", "add", str(caps), str(h.path), dtypes=(torch.float32,))
    assert t.name == "region:norm:add" and set(t.seen_default) == {(4, 64), (16, 64)}
    assert t.graphs                                    # decode is replayed as a graph: timed as one
    xs = t.make_inputs((4, 64), torch.float32, "cpu", torch.Generator().manual_seed(0))
    assert len(xs) == 2 and xs[1].shape == (64, 64)                  # h, then the weight; its None scale bound
    start = tmp_path / "start.py"
    start.write_text(regions.start_program(regions.load_engine(), "norm", "add", shared_weights=str(h.path)))
    assert "_INPUTS = ['h', 'w.mm']" in start.read_text() and "_CONST['w.mm_scale'] = None" in start.read_text()
    r = core.judge(t, start, [(4, 64), (16, 64)], [], None, "cpu", None, 2, iters=3)
    assert r["metrics"]["correct"] == 1.0, r["artifacts"]
    assert r["metrics"]["combined_score"] > 0, r["artifacts"]          # timed: the roofline's bytes read `cfg` too
    assert t.cost((4, 64), torch.float32)[1] > 0
    assert h.changed() == []


def test_region_names_go_through_the_task_loader(tmp_path, monkeypatch):
    from lab.kernels.tasks import from_config
    regions = engine(tmp_path, monkeypatch)
    caps = captures(tmp_path, [(4, 64, 0, True)])
    t = from_config({"task": "region:norm:act", "samples": str(caps), "shared_weights": str(held(tmp_path, regions).path)})
    assert t.name == "region:norm:act" and t.error_budget == 2.0 and "fake_stations_mod" in t.watch


def test_a_config_read_with_no_holder_is_refused_clearly(tmp_path, monkeypatch):
    regions = engine(tmp_path, monkeypatch)
    caps = captures(tmp_path, [(4, 64, 0, True)])
    import pytest
    with pytest.raises(ValueError, match=r"\['cfg', 'w.mm', 'w.mm_scale'\].*shared_weights"):
        regions.from_engine("norm", "add", str(caps))


def test_a_region_writing_in_place_runs_on_a_copy_and_a_program_must_write_in_place(tmp_path, monkeypatch):
    """A region with the K/V writer runs each call on a copy of the pool; a program returning a new pool is refused."""
    import pytest
    from lab.kernels.eval import core
    regions = engine(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    d = tmp_path / "kvcaps"
    (d / "samples").mkdir(parents=True)
    with open(d / "calls.jsonl", "w") as f:
        for i, t in enumerate((4, 16)):
            f.write(json.dumps({"fn": "region:kv:kv", "layer": 0, "sample": f"{i}.pt",
                                "reads": {"h": {"shape": [t, 64], "dtype": "float32"},
                                          "kv": {"shape": [2], "dtype": "float32"}}}) + "\n")
            torch.save({"reads": {"h": torch.randn(t, 64), "kv": torch.zeros(2)}, "writes": {}}, d / "samples" / f"{i}.pt")
    t = regions.from_engine("kv", "kv", str(d), str(h.path), dtypes=(torch.float32,))
    start = tmp_path / "start.py"
    start.write_text(t.start_program())
    assert "_PURE = _st.DECODE" in start.read_text()                  # as the engine runs it: writes in place
    r = core.judge(t, start, [(4, 64), (16, 64)], [], None, "cpu", None, 2, iters=3)
    assert r["metrics"]["correct"] == 1.0, r["artifacts"]
    g = json.loads(r["artifacts"]["gates"])
    assert g["inputs_unchanged"]["passed"]
    xs = t.make_inputs((4, 64), torch.float32, "cpu", torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match="in place"):
        t.bind(lambda hh, kv: (torch.full_like(kv, hh.sum().item()),))(*xs)        # a new pool: refused
    with pytest.raises(ValueError, match="cannot hand to a region"):
        monkeypatch.setattr(regions, "span", lambda st, a, b: (regions.Station("p", ("paged_ctx",), ("x",), None),))
        regions._region(regions.load_engine(), "kv", "kv")


def test_captured_shapes_split_with_a_heldout_region_from_the_holders_layer_only(tmp_path, monkeypatch):
    from lab.kernels.tasks import shapes
    regions = engine(tmp_path, monkeypatch)
    calls = [(4, 64, 0, True)] + [(4, 64, 0, False)] * 4 + [(16, 64, 0, True)] * 3 + [(32, 64, 0, True), (64, 64, 0, True)]
    calls += [(32, 64, 1, True), (8, 64, 0, False)]          # another layer's; a shape whose sample was over the cap
    caps = captures(tmp_path, calls)
    t = regions.from_engine("norm", "add", str(caps), str(held(tmp_path, regions).path), dtypes=(torch.float32,))
    assert t.heldout_axes == (0,) and set(t.seen_default) == {(4, 64), (16, 64), (32, 64), (64, 64)}
    counts = shapes.from_captures(t, [caps])                 # read by the task's capture fn, not its entry
    assert counts == {(4, 64): 5, (16, 64): 3, (32, 64): 1, (64, 64): 1} and shapes.ints_from_captures(t, [caps]) == {}
    sets = shapes.split(t, counts)
    assert sets["heldout"] == [(32, 64)] and sets["seen"] == [(4, 64), (16, 64), (64, 64)]       # the largest seen


def test_seed_zero_is_the_capture_and_later_seeds_perturb_it_differently(tmp_path, monkeypatch):
    from lab.kernels.eval.check import _gen
    regions = engine(tmp_path, monkeypatch)
    caps = captures(tmp_path, [(4, 64, 0, True)])
    t = regions.from_engine("norm", "add", str(caps), str(held(tmp_path, regions).path), dtypes=(torch.float32,))
    saved = torch.load(caps / "samples" / "0.pt", weights_only=True)["reads"]["h"]
    h0, h1, h2 = (t.make_inputs((4, 64), torch.float32, "cpu", _gen(s))[0] for s in (0, 1, 2))
    assert torch.equal(h0, saved) and not torch.equal(h1, saved) and not torch.equal(h2, saved)
    assert not torch.equal(h1, h2) and torch.equal(h1, t.make_inputs((4, 64), torch.float32, "cpu", _gen(1))[0])


def test_the_pools_block_count_is_not_part_of_a_calls_shape(tmp_path, monkeypatch):
    regions = engine(tmp_path, monkeypatch)                                 # the fake's IN_PLACE is ("kv",)
    small = {"h": {"shape": [4, 64]}, "kv": {"shape": [100, 2, 16, 8]}, "attn_block_tables": {"shape": [4, 7]},
             "w.mm": {"shape": [64, 64]}}
    large = {**small, "kv": {"shape": [4000, 2, 16, 8]}}
    eng = regions.load_engine()
    assert regions._signature(eng, small) == regions._signature(eng, large) == (4, 7, 4, 64)
    assert regions._heldout_axes(eng, "DECODE", small, ("h", "kv", "attn_block_tables")) == (2, 1)   # rows, table width
    wave = {"q": {"shape": [1, 32, 2048, 128]}, "fi_kv_indices": {"shape": [142]}, "fi_qo_indptr": {"shape": [2]}}
    assert regions._heldout_axes(eng, "PREFILL", wave, ("q", "fi_qo_indptr", "fi_kv_indices")) == (0,)   # in place of the tokens
    assert regions._heldout_axes(eng, "PREFILL", wave, ("q", "fi_qo_indptr")) == (3,)                # the tokens


def test_the_stations_callees_are_watched_when_they_import(tmp_path, monkeypatch):
    regions = engine(tmp_path, monkeypatch)
    (tmp_path / "fake_fused_mod.py").write_text("def f(x):\n    return x\n")
    declared(monkeypatch, watch=("fake_fused_mod", "no_such_pkg.models.fused"))
    t = regions.from_engine("norm", "add", shared_weights=str(held(tmp_path, regions).path))
    assert "fake_fused_mod" in t.watch and "fake_stations_mod" in t.watch and "no_such_pkg.models.fused" not in t.watch


def _engine_repo(tmp, monkeypatch):
    """A git repo of a fake engine package holding the fake stations at models/stations.py, with no regions package."""
    import subprocess
    from lab.kernels.tasks import regions
    repo = tmp / "engine"
    pkg = repo / "src" / "fake_engine" / "models"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "stations.py").write_text(FAKE)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "engine")
    monkeypatch.syspath_prepend(str(repo / "src"))
    declared(monkeypatch, "fake_engine.models.stations", "fake_engine.models.regions")
    for k in ("GIT_COMMITTER_NAME", "GIT_AUTHOR_NAME"):
        monkeypatch.setenv(k, "t")
    for k in ("GIT_COMMITTER_EMAIL", "GIT_AUTHOR_EMAIL"):
        monkeypatch.setenv(k, "t@t")
    return regions, repo, git


def test_a_region_ships_as_an_override_module(tmp_path, monkeypatch):
    import pytest
    from lab.kernels.eval import ship as ship_mod
    from lab.kernels.evolve.run import initial_program
    regions, repo, git = _engine_repo(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    t = regions.from_engine("norm", "add", shared_weights=str(h.path))
    program = initial_program(t)
    assert program == regions.start_program(regions.load_engine(), "norm", "add", shared_weights=str(h.path))
    with pytest.raises(ValueError, match="holder"):
        initial_program(regions.from_engine("norm", "add"))
    ok = {"metrics": {"correct": 1.0}, "artifacts": {"gates": json.dumps(
        {"correctness_heldout": {"passed": True, "cases": 6}, "physics": {"passed": True}})}}
    out = ship_mod.ship(t, program, ok, repo, branch="kernels/region")
    path = "src/fake_engine/models/regions/norm_add.py"
    assert out["path"] == path
    assert sorted(git("diff", "--name-only", out["base"], "kernels/region").split()) == \
        ["src/fake_engine/models/regions/__init__.py", path]                # stations.py untouched
    src = git("show", f"kernels/region:{path}")
    assert "OVERRIDES = {('norm', 'add'): _override}" in src and "EVOLVE" not in src
    ns: dict = {}
    exec(compile(src, path, "exec"), ns)
    hh = torch.randn(4, 64)
    st = regions.load_engine().module()
    c = {"h": hh.clone(), "cfg": st.LayerConfig(1e-6), "w.mm": h.tensors["w.mm"], "w.mm_scale": None, "kv": torch.zeros(2)}
    got = ns["OVERRIDES"][("norm", "add")](c)
    want = t.baseline()(hh.clone(), h.tensors["w.mm"])
    assert list(got) == ["h"] and torch.equal(got["h"], want[0]) and torch.equal(c["h"], hh)   # h not written in place
    import pytest
    for k, v in (("w.mm_scale", torch.ones(1)), ("cfg", st.LayerConfig(1e-5))):    # fp8 scales for bf16; another cfg
        with pytest.raises(ValueError, match=f"passes \\['{k}'\\] unlike"):
            ns["OVERRIDES"][("norm", "add")]({**c, k: v})


def test_a_region_overlapping_an_override_already_shipped_is_refused(tmp_path, monkeypatch):
    import pytest
    from lab.kernels.eval import ship as ship_mod
    from lab.kernels.evolve.run import initial_program
    regions, repo, git = _engine_repo(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    ok = {"metrics": {"correct": 1.0}, "artifacts": {"gates": json.dumps(
        {"correctness_heldout": {"passed": True, "cases": 6}, "physics": {"passed": True}})}}

    def ship(first, last, base, branch):
        t = regions.from_engine(first, last, shared_weights=str(h.path))
        return ship_mod.ship(t, initial_program(t), ok, repo, base=base, branch=branch)
    ship("mm", "mm", "HEAD", "a")
    ship("act", "add", "a", "b")                                            # beside it: shipped
    with pytest.raises(ValueError, match=r"norm\.\.act overlaps the override (act\.\.add|mm\.\.mm) already in"):
        ship("norm", "act", "b", "c")


def test_a_region_the_engine_ships_starts_from_and_is_timed_against_the_shipped_winner(tmp_path, monkeypatch):
    import importlib
    import pytest
    from lab.kernels.eval import ship as ship_mod
    from lab.kernels.evolve.run import initial_program
    for m in [m for m in sys.modules if m.startswith("fake_engine")]:      # another test's fake engine
        monkeypatch.delitem(sys.modules, m)
    regions, repo, git = _engine_repo(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    ok = {"metrics": {"correct": 1.0}, "artifacts": {"gates": json.dumps(
        {"correctness_heldout": {"passed": True, "cases": 6}, "physics": {"passed": True}})}}
    t0 = regions.from_engine("norm", "add", shared_weights=str(h.path))
    winner = initial_program(t0).replace("def kernel(*xs):", "WINNER = 1\n\n\ndef kernel(*xs):")
    ship_mod.ship(t0, winner, ok, repo, branch="a")
    git("checkout", "-q", "a")
    importlib.invalidate_caches()
    t = regions.from_engine("norm", "add", shared_weights=str(h.path))
    start = initial_program(t)
    assert "WINNER = 1" in start and "def _own" not in start
    assert t.baseline().__qualname__.startswith("_shipped_fn")
    hh, w = torch.randn(4, 64), h.tensors["w.mm"]
    assert torch.equal(t.baseline()(hh.clone(), w)[0], t0.baseline()(hh.clone(), w)[0])
    with pytest.raises(ValueError, match=r"norm\.\.act overlaps the shipped override norm\.\.add"):
        regions.from_engine("norm", "act", shared_weights=str(h.path))
    out = ship_mod.ship(t, start.replace("WINNER = 1", "WINNER = 2"), ok, repo, base="a", branch="b")
    assert git("diff", "--name-only", "a", "b").split() == [out["path"]]          # the winner's module, replaced
    assert "WINNER = 2" in git("show", f"b:{out['path']}")

def test_the_search_cli_takes_a_region_with_its_samples_and_holder(tmp_path, monkeypatch):
    import argparse
    import pytest
    from lab.kernels.evolve import run
    from lab.kernels.search import __main__ as cli
    regions = engine(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    caps = captures(tmp_path, [(4, 64, 0, True)] * 3 + [(16, 64, 0, True)] * 2 + [(32, 64, 0, True), (64, 64, 0, True)])
    for k in ("KERNEL_EVAL_CONFIG", "KERNELS_EVAL_LOG"):
        monkeypatch.setenv(k, "")
    monkeypatch.setattr(cli, "Claude", lambda *a, **k: None)
    monkeypatch.setattr(cli, "search", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))   # stop before it
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        cli.main(["--task", "region:norm:add", "--samples", str(caps), "--shared-weights", str(h.path),
                  "--out", str(out), "--device", "cpu"])
    cfg = json.loads((out / "eval_config.json").read_text())
    assert cfg["task"] == "region:norm:add" and cfg["samples"] == str(caps.resolve())
    assert cfg["shared_weights"] == str(h.path.resolve()) and cfg["seen"] == [[4, 64], [16, 64], [64, 64]]   # split
    assert "_CONST['w.mm_scale'] = None" in (out / "initial_program.py").read_text()
    gates = []
    monkeypatch.setattr(run, "judge_jailed", lambda cfg, *a, **k: gates.append(cfg) or {"metrics": {}})
    run.main(["gate", "--task", "region:norm:add", "--samples", str(caps), "--shared-weights", str(h.path),
              "--program", str(out / "initial_program.py"), "--device", "cpu"])
    assert gates[0]["heldout"] == [[32, 64]] and gates[0]["samples"] == cfg["samples"]
    assert gates[0]["shared_weights"] == cfg["shared_weights"]
    with pytest.raises(argparse.ArgumentTypeError):
        run.task_name("region:norm")


def test_a_region_judged_on_a_remote_worker_is_described_here_from_its_shapes_file(tmp_path, monkeypatch):
    import pytest
    from lab.kernels.search import __main__ as cli
    declared(monkeypatch, "no_engine_here.stations")                        # nothing of the engine loads here
    monkeypatch.setenv("KERNEL_EVAL_SSH", '["ssh", "gpu"]')
    for k in ("KERNEL_EVAL_CONFIG", "KERNELS_EVAL_LOG"):
        monkeypatch.setenv(k, "")
    shapes = tmp_path / "shapes.json"
    shapes.write_text(json.dumps({"seen": [[4, 64], [16, 64]], "heldout": [[64, 64]], "heldout_axes": [0],
                                  "calls": {"[4, 64]": 3, "[16, 64]": 2}}))
    start = tmp_path / "start.py"
    start.write_text("# EVOLVE-BLOCK-START\ndef kernel(*xs):\n    return xs\n# EVOLVE-BLOCK-END\n")
    monkeypatch.setattr(cli, "Claude", lambda *a, **k: None)
    monkeypatch.setattr(cli, "search", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    argv = ["--task", "region:norm:add", "--samples", "/gpu/s", "--shared-weights", "/gpu/w.pkl", "--out",
            str(tmp_path / "out"), "--device", "cuda"]
    with pytest.raises(SystemExit, match="--shapes and --initial"):
        cli.main(argv)
    with pytest.raises(KeyboardInterrupt):
        cli.main(argv + ["--shapes", str(shapes), "--initial", str(start)])
    cfg = json.loads((tmp_path / "out" / "eval_config.json").read_text())
    assert cfg["samples"] == "/gpu/s" and cfg["shared_weights"] == "/gpu/w.pkl"       # paths on the worker, as given
    assert cfg["task"] == "region:norm:add" and cfg["seen"] == [[4, 64], [16, 64]]


def test_a_prefill_region_binds_the_prefill_stations_and_a_none_read_becomes_a_constant(tmp_path, monkeypatch):
    """A "p_" region is the engine's PREFILL; a read passed as None is a constant None, the calls where it is a tensor
    left out; a shipped override runs the engine's own stations for those."""
    from lab.kernels.eval import core
    regions = engine(tmp_path, monkeypatch)
    h = held(tmp_path, regions)
    d = tmp_path / "pcaps"
    (d / "samples").mkdir(parents=True)
    with open(d / "calls.jsonl", "w") as f:
        for i, (t, padded) in enumerate([(8, False), (24, False), (16, True)]):
            tokens = {"shape": [t - 2], "dtype": "int64"} if padded else {"value": None}
            f.write(json.dumps({"fn": "region:p_norm:p_scale", "layer": 0, "sample": f"{i}.pt",
                                "reads": {"h": {"shape": [1, t, 64], "dtype": "float32"}, "cfg": {"value": {"eps": 1e-6}},
                                          "tokens": tokens}}) + "\n")
            torch.save({"reads": {"h": torch.randn(1, t, 64), "cfg": {"eps": 1e-6},
                                  **({"tokens": torch.arange(t - 2)} if padded else {})}, "writes": {}},
                       d / "samples" / f"{i}.pt")
    assert regions.load_engine().which("p_norm") == "PREFILL" and regions.light("region:p_norm:p_scale").entry.endswith(":PREFILL")
    assert dict(regions.light("region:norm:add").capture_env)["MEGAKERNEL"] == "0"       # the decode set's capture env
    assert dict(regions.light("region:p_norm:p_scale").capture_env) == {"CAPTURE_REGION_LAYERS": "0,16,32,47"}
    t = regions.from_engine("p_norm", "p_scale", str(d), str(h.path), dtypes=(torch.float32,))
    assert set(t.seen_default) == {(1, 8, 64), (1, 24, 64)} and t.heldout_axes == (1,)    # the tokens axis
    assert not t.graphs                                # prefill runs eagerly: its host time is real
    start = tmp_path / "start.py"
    start.write_text(t.start_program())
    assert "_CONST['tokens'] = None" in start.read_text() and "_st.PREFILL" in start.read_text()
    r = core.judge(t, start, [(1, 8, 64), (1, 24, 64)], [], None, "cpu", None, 2, iters=3)
    assert r["metrics"]["correct"] == 1.0, r["artifacts"]
    ns: dict = {}
    exec(compile(regions.override_module(regions.load_engine(), start.read_text(), "p_norm", "p_scale"), "o.py", "exec"), ns)
    c = {"h": torch.randn(1, 6, 64), "cfg": regions.load_engine().module().LayerConfig(1e-6), "tokens": torch.tensor([0, 2])}
    got = ns["OVERRIDES"][("p_norm", "p_scale")](c)["h"]                # a padded wave: the engine's own stations
    st = regions.load_engine().module()
    want = st.PREFILL[1].fn({**c, **st.PREFILL[0].fn(c)})["h"]
    assert torch.equal(got, want)


def test_a_region_held_for_several_layers_keys_shapes_by_layer_and_holds_one_layer_out(tmp_path, monkeypatch):
    """Each layer's calls are its own shapes, with that layer's weights; the held-out layer's calls are held out."""
    from lab.kernels.tasks import shapes
    from lab.kernels.tasks.shared_weights import Holder
    regions = engine(tmp_path, monkeypatch)
    w = {i: torch.randn(64, 64) / 8 for i in (0, 32)}
    h = Holder({"L0.w.mm": w[0], "L32.w.mm": w[32], "w.mm_scale": None}, tmp_path / "w.pkl",
               {"cfg": regions.load_engine().module().LayerConfig(1e-6), "layers": [0, 32]})
    caps = captures(tmp_path, [(4, 64, 0, True), (16, 64, 0, True), (4, 64, 32, True), (8, 64, 7, True)])
    t = regions.from_engine("norm", "add", str(caps), str(h.path), dtypes=(torch.float32,))
    assert set(t.seen_default) == {(0, 4, 64), (0, 16, 64), (32, 4, 64)}           # layer 7 is not held
    xs = t.make_inputs((32, 4, 64), torch.float32, "cpu", torch.Generator().manual_seed(0))
    assert torch.equal(xs[1], w[32]) and t.heldout_values == ((0, (32,)),) and t.heldout_axes == (1,)
    sets = shapes.split(t, shapes.from_captures(t, [caps]))
    assert (32, 4, 64) in sets["heldout"] and (0, 4, 64) in sets["seen"]
