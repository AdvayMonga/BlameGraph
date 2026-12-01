"""A hand-made run dir becomes bench / equiv / ab records the index reads like the lab's own."""

import json

from lab.records import import_runs, ledger


def test_import_dir_writes_bench_and_equiv_records(tmp_path):
    d = tmp_path / "s9"
    d.mkdir()
    results = [{"regime": "saturated", "objective": "goodput_req_per_s", "value": 4.0, "better": "higher",
                "summary": {"n": 10}, "valid": True, "invalid_reasons": [], "probes": []}]
    (d / "regimes.json").write_text(json.dumps({"model": "m", "target": "t", "tier": "short", "split": "seen",
                                                "seed": 0, "corpus_version": "c" * 8, "at": "2026-10-18T00:00:00",
                                                "results": results}))
    (d / "equiv.json").write_text(json.dumps({"result": {"verdict": "pass", "reasons": [], "gates": {"accuracy": {
        "passed": True}}, "metrics": {"accuracy": {"score_ratio": 1.0}}, "thresholds": {}}}))
    root = tmp_path / "ledger"
    root.mkdir()
    recs = import_runs.import_dir(d, "manual-20261018", "abc1234", {"PREFILL_MODE": "mixed"}, None, "H200", root=root)
    kinds = sorted(r["kind"] for r in recs)
    assert kinds == ["bench", "equiv"]
    bench = next(r for r in recs if r["kind"] == "bench")
    assert bench["run"] == "manual-20261018" and bench["snapshot"] == "abc1234" and bench["args"]["label"] == "s9"
    assert bench["result"]["metrics"] == {"saturated": {"objective": "goodput_req_per_s", "value": 4.0,
                                                        "better": "higher", "valid": True, "invalid_reasons": []}}
    assert bench["config"]["env"] == {"PREFILL_MODE": "mixed"} and bench["cost"] == {"usd": None, "seconds": None}
    equiv = next(r for r in recs if r["kind"] == "equiv")
    assert equiv["result"]["verdict"] == "pass" and equiv["result"]["passed"] is True
    assert len(list(ledger.records(root))) == 2


def test_import_dir_writes_an_ab_record(tmp_path):
    d = tmp_path / "aa"
    d.mkdir()
    runs = [{"pair": 0, "arm": a, "output_tok_per_s": v, "n": 4, "ok": 4, "valid": True, "invalid_reasons": [],
             "elapsed_s": 1.0, "ready_s": 2.0, "ttft_p50_s": 0.1} for a, v in (("A", 100.0), ("B", 99.0))]
    (d / "ab.json").write_text(json.dumps({"runs": runs, "ratios": [0.99], "geomean": 0.99, "median": 0.99,
                                           "ci95": [0.99, 0.99], "delta_pct": -1.0, "gpu": {}, "killed": [],
                                           "args": {"pairs": 1, "concurrency": 8, "requests": 4, "seed": 0}}))
    root = tmp_path / "ledger"
    root.mkdir()
    (rec,) = import_runs.import_dir(d, "manual-20261201", "abc1234", {}, None, "H200", root=root)
    assert rec["kind"] == "ab" and rec["result"]["metrics"] == {"delta_pct": -1.0}
    assert rec["config"]["concurrency"] == 8 and "ttft_p50_s" not in rec["result"]["runs"][0]
    assert len(list(ledger.records(root))) == 1
