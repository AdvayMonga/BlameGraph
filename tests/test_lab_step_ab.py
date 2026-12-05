"""Step A/B (lab/kernels/eval/stepab.py, pipeline.step_ab): the score over whole a b b a groups, the finalists read
from the search's record and trace, and the winner picked only above noise; the worker job is registered."""

from __future__ import annotations

import json
import types

import pytest

pytest.importorskip("torch")             # the kernel eval package imports it

from lab.kernels.eval import stepab  # noqa: E402
from lab.kernels.tasks import pipeline  # noqa: E402
from lab.records import ledger  # noqa: E402


def _rows(n_groups: int, a_ms: float, b_ms: float, start: int = 0, bucket: int = 256) -> list[dict]:
    out = []
    for step in range(start, start + n_groups * stepab.GROUP):
        v = stepab.ORDER[(step // stepab.BLOCK) % len(stepab.ORDER)]
        out.append({"step": step, "v": v, "bucket": bucket, "rows": bucket, "ms": a_ms if v == "a" else b_ms})
    return out


def test_the_score_is_a_over_b_in_total_time_after_the_warm_up():
    warm = _rows(stepab.WARM_STEPS // stepab.GROUP, 50.0, 1.0)          # left out
    rows = warm + _rows(20, 11.0, 10.0, start=stepab.WARM_STEPS)
    rows += _rows(1, 11.0, 10.0, start=stepab.WARM_STEPS + 20 * stepab.GROUP)[:5]     # a partial group: left out
    s = stepab.score(rows)
    assert abs(s["speedup"] - 1.1) < 1e-9 and s["groups"] == 20 and s["steps"] == 20 * stepab.GROUP
    assert s["ci95"][0] <= s["speedup"] <= s["ci95"][1]
    assert s["buckets"]["256"] == {"a_ms": 11.0, "b_ms": 10.0, "steps": 20 * stepab.GROUP}


def test_replayed_steps_are_scored_apart_from_the_live_steps():
    rows = _rows(20, 11.0, 10.0, start=stepab.WARM_STEPS)
    for step in (stepab.WARM_STEPS, stepab.WARM_STEPS + 32):
        rows += [{"step": step, "v": v, "bucket": 64, "rows": 64, "ms": 12.0 if v == "a" else 10.0, "replay": True}
                 for v in "abbaabba"]
    rows.append({"step": 0, "v": "a", "bucket": 64, "rows": 64, "ms": 1.0, "replay": True})     # in the warm-up
    assert abs(stepab.score(rows)["speedup"] - 1.1) < 1e-9
    r = stepab.replayed(rows)
    assert abs(r["speedup"] - 1.2) < 1e-9 and r["steps"] == 2 and r["ci95"][0] <= 1.2 <= r["ci95"][1]
    assert stepab.replayed(_rows(2, 11.0, 10.0)) == {"speedup": None, "ci95": None, "steps": 0}


def test_a_bucket_one_plan_never_ran_has_no_median():
    rows = _rows(2, 11.0, 10.0)
    rows[0]["bucket"] = 8                                 # an "a" step alone at bucket 8
    assert stepab.score(rows, warm=0)["buckets"]["8"] == {"a_ms": 11.0, "b_ms": None, "steps": 1}


def test_no_whole_group_scores_none():
    assert stepab.score(_rows(1, 1.0, 1.0)[:3], warm=0)["speedup"] is None


def test_prepare_copies_the_tree_with_the_candidate(tmp_path):
    (tmp_path / "eng").mkdir()
    (tmp_path / "eng" / "x.py").write_text("x = 1\n")
    tree, env = stepab.prepare(tmp_path / "eng", "OVERRIDES = {}\n", tmp_path / "copy")
    assert (tree / "x.py").read_text() == "x = 1\n"
    assert open(env["STEP_AB_OVERRIDE"]).read() == "OVERRIDES = {}\n"
    assert tree.is_absolute() and env["STEP_AB_LOG"].startswith(str(tree))


def _search(tmp_path, monkeypatch):
    root = tmp_path / "ledger"
    monkeypatch.setattr(ledger, "ROOT", root)
    rec = ledger.append({"kind": "kernels", "run": "kernels-1", "tool": "kernels.search", "args": {}, "result": {
        "retimed": [{"id": "p1", "median": 1.2}, {"id": "p2", "median": 1.3}, {"id": "p3", "excluded": "flagged"}]}},
        root)
    d = tmp_path / "search"
    d.mkdir()
    (d / "trace.jsonl").write_text("".join(json.dumps({"child_id": i, "child_code": f"# {i}\n"}) + "\n"
                                           for i in ("p1", "p2", "p3")))
    (d / "best_program.py").write_text("# p2\n")
    return d, rec["id"]


def test_finalists_are_the_kept_retimed_candidates_best_first(tmp_path, monkeypatch):
    d, rid = _search(tmp_path, monkeypatch)
    assert pipeline.finalists(d, rid) == [("p2", "# p2\n"), ("p1", "# p1\n")]


class _Worker:
    def __init__(self, scores):
        self.scores, self.calls = scores, []

    def call(self, job, inputs, args, out):
        self.calls.append((job, args))
        cid = out.name
        if self.scores[cid] is None:
            raise RuntimeError("engine exited")
        speed, lo = self.scores[cid]
        return {"speedup": speed, "ci95": [lo, speed + 0.01], "groups": 50, "steps": 800, "buckets": {}, "summary": {}}


def _engine(monkeypatch, which="layer"):
    from lab.kernels.tasks import regions
    eng = types.SimpleNamespace(step="layer", which=lambda first: which)
    monkeypatch.setattr(regions, "load_engine", lambda: eng)
    monkeypatch.setattr(regions, "override_module", lambda e, code, first, last: f"module of {code}")


def test_the_winner_is_the_fastest_finalist_above_noise(tmp_path, monkeypatch):
    d, rid = _search(tmp_path, monkeypatch)
    _engine(monkeypatch)
    w = _Worker({"p2": (1.001, 0.995), "p1": (1.04, 1.02)})
    got = pipeline.step_ab(types.SimpleNamespace(name="region:router:residual"), d, tmp_path, w, "saturated",
                           tmp_path / "ab", rid)
    assert got["winner"] == "p1" and (d / "best_program.py").read_text() == "# p1\n"
    assert [c[0] for c in w.calls] == ["step_ab", "step_ab"] and w.calls[0][1]["candidate"] == "module of # p2\n"
    assert w.calls[0][1]["corpus_class"] == "mixed_1" and w.calls[0][1]["jailed"] is True


def test_no_finalist_above_noise_or_serving_is_no_winner(tmp_path, monkeypatch):
    d, rid = _search(tmp_path, monkeypatch)
    _engine(monkeypatch)
    got = pipeline.step_ab(types.SimpleNamespace(name="region:router:residual"), d, tmp_path,
                           _Worker({"p2": (1.01, 0.99), "p1": None}), "saturated", tmp_path / "ab", rid)
    assert got["winner"] is None and "error" in got["finalists"][1]
    assert (d / "best_program.py").read_text() == "# p2\n"


def test_a_prefill_region_is_not_step_ab(tmp_path, monkeypatch):
    d, rid = _search(tmp_path, monkeypatch)
    _engine(monkeypatch, which="prefill")
    got = pipeline.step_ab(types.SimpleNamespace(name="region:p_router:p_residual"), d, tmp_path, _Worker({}),
                           "saturated", tmp_path / "ab", rid)
    assert got["winner"] is None and "not a decode station" in got["reason"]


def test_the_worker_runs_step_ab():
    from lab.infra.runner import worker
    assert worker.JOBS["step_ab"] is worker.job_step_ab
