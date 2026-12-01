"""lab.infra.runner.worker: tree hashes, and the Remote transport end to end through a local shell."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from evals.targets import target
from lab.targets import engine
from lab.infra.runner import serve, worker
from lab.infra.sandbox import grader
from tests.lab_fixtures import make_repo
from tests.test_lab_evaltools import _target

MEASURE = {"names": ["single_stream"], "split": "seen", "tier": "min", "seed": 0, "jailed": False, "passive": False}


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A Remote whose 'host' is this machine, with its own cache; returns (remote, a pristine tree, calls made)."""
    monkeypatch.setenv("LAB_NO_JAIL", "1")
    repo = make_repo(tmp_path)
    spec = _target(tmp_path, repo, tmp_path / "ref")
    monkeypatch.setenv("LAB_TARGET", str(spec))
    monkeypatch.setenv("LAB_ENGINE_REPO", str(repo))
    target._cache.clear()
    tree = tmp_path / "tree"
    grader.export(repo, "HEAD", tree)
    r = worker.Remote([], str(engine.ENV_ROOT), sys.executable, {"LAB_WORKER_CACHE": str(tmp_path / "cache")})
    calls = []
    run = r._run
    r._run = lambda command, stdin=b"": calls.append(command.split()[0]) or run(command, stdin)
    yield r, tree, calls
    target._cache.clear()


def test_tree_sha_covers_content_and_exec_bit_and_refuses_links(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f").write_text("x")
    first = worker.tree_sha(tmp_path / "a")
    (tmp_path / "a" / "f").chmod(0o755)
    second = worker.tree_sha(tmp_path / "a")
    (tmp_path / "a" / "f").write_text("y")
    assert len({first, second, worker.tree_sha(tmp_path / "a")}) == 3
    (tmp_path / "a" / "l").symlink_to("/etc/passwd")
    with pytest.raises(worker.WorkerError):
        worker.tree_sha(tmp_path / "a")


def test_remote_runs_the_job_on_the_shipped_tree_and_ships_it_once(remote, tmp_path):
    r, tree, calls = remote
    res = r.call("test", {"tree": tree}, {}, tmp_path / "out1")
    assert res["lint"]["passed"] and res["tests"]["passed"], res
    assert calls == ["has", "put", "run"]
    calls.clear()
    r.call("test", {"tree": tree}, {}, tmp_path / "out2")
    assert calls == ["has", "run"]                              # cached by hash: not shipped again


def test_remote_carries_gpu_busy_with_its_facts(remote, tmp_path, monkeypatch):
    r, tree, _ = remote
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\nimport sys\n"
                   "if any(a.startswith('--query-compute-apps') for a in sys.argv): print('4242, 9000, python')\n")
    smi.chmod(smi.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(serve.GpuBusy) as e:
        r.call("measure", {"tree": tree}, MEASURE, tmp_path / "out")
    assert e.value.apps == [{"pid": 4242, "used_mib": 9000, "name": "python"}]


def test_remote_carries_an_engine_that_did_not_start(remote, tmp_path, monkeypatch):
    r, tree, _ = remote
    spec = Path(os.environ["LAB_TARGET"])
    spec.write_text(spec.read_text().replace('launch = "python ', 'launch = "python -c \'import sys; sys.exit(3)\' #', 1))
    with pytest.raises(serve.NotReady):
        r.call("measure", {"tree": tree}, MEASURE, tmp_path / "out")
    assert (tmp_path / "out" / worker.ENGINE_LOG).exists()      # what was written still comes back


def test_a_tree_changed_after_it_was_put_is_refused(remote, tmp_path):
    r, tree, _ = remote
    r.call("test", {"tree": tree}, {}, tmp_path / "out1")
    cached = tmp_path / "cache" / worker.tree_sha(tree)
    (cached / "src" / "inference_server" / "engine.py").write_text("def speed():\n    return 100\n")
    with pytest.raises(worker.WorkerError, match="changed after it was put"):
        r.call("test", {"tree": tree}, {}, tmp_path / "out2")


def test_put_refuses_a_tree_that_does_not_hash_to_its_name(remote):
    r, tree, _ = remote
    with pytest.raises(worker.WorkerError, match="received tree hashes to"):
        r._run(f"put {'0' * 64}", worker._tar(tree))


def test_local_by_default_and_nothing_else_but_ssh(monkeypatch):
    monkeypatch.delenv("LAB_WORKER", raising=False)
    assert isinstance(worker.load(), worker.Local)
    monkeypatch.setenv("LAB_WORKER", "gpu-box")
    with pytest.raises(ValueError):
        worker.load()


def test_push_and_pull_mirror_the_workspace_and_keep_links_as_links(remote, tmp_path):
    r, _, _ = remote
    local = tmp_path / "local"
    (local / "src").mkdir(parents=True)
    (local / "src" / "a.py").write_text("x = 1\n")
    far = str(tmp_path / "far" / "ws")
    r.push(local, far)
    assert (Path(far) / "src" / "a.py").read_text() == "x = 1\n"
    (Path(far) / "src" / "a.py").write_text("x = 2\n")
    (Path(far) / "src" / "b.py").write_text("y = 1\n")
    (Path(far) / "leak").symlink_to("/etc/passwd")
    r.pull(far, local)
    assert (local / "src" / "a.py").read_text() == "x = 2\n" and (local / "src" / "b.py").exists()
    assert (local / "leak").is_symlink()                      # never followed; the audit refuses it
    (Path(far) / "src" / "b.py").unlink()
    r.pull(far, local)
    assert not (local / "src" / "b.py").exists()


def test_the_worker_builds_its_own_workbench_with_the_tunnelled_proxy(remote, tmp_path, monkeypatch):
    r, _, _ = remote
    cli = tmp_path / "cache" / "cli-9.9.9" / "claude_agent_sdk" / "_bundled" / "claude"
    cli.parent.mkdir(parents=True)
    cli.write_text("")                                         # already installed: nothing is downloaded
    (tmp_path / "ws").mkdir()
    w = r.workbench("lab-workbench-r1-s1", "r1-s1", str(tmp_path / "ws"), "9.9.9")
    argv = w["argv"]
    assert argv[1:3] == ["run", "-i"] and "lab-workbench-r1-s1" in argv and str(cli) == argv[-1]
    assert w["sock"] == "/tmp/lab-proxy-r1-s1/proxy.sock" and "UNIX-CONNECT:/tmp/lab-proxy-r1-s1/proxy.sock" in argv[-2]
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:4000" in argv and not any("sk-" in a for a in argv)


@pytest.mark.parametrize("said,unpaused", [(b"paused\n", True), (b"\n", False)])
def test_remote_pause_thaws_only_what_it_froze(said, unpaused):
    r = worker.Remote(["ssh", "host"], "~/BlameGraph", "python", {})
    calls = []
    r._run = lambda command, stdin=b"": calls.append(command) or (said if command.startswith("pause") else b"")
    with r.paused("lab-workbench-r1-s1"):
        assert calls == ["pause lab-workbench-r1-s1"]
    assert (calls[-1] == "unpause lab-workbench-r1-s1") is unpaused


def test_a_capture_profile_runs_with_the_targets_capture_env(tmp_path, monkeypatch):
    from lab import tools as T
    from lab.infra.runner import worker
    seen = {}
    monkeypatch.setattr(T, "stage_harness", lambda tree: tmp_path / "h")
    monkeypatch.setattr(T, "workload", lambda a, w: ([], [], {}))

    def runner(tree, window, warmup, out, env=None, **kw):
        seen["env"] = env
        return out
    for capture, want in ((["m:f"], {"CUSTOM_BACKEND_CUDA_GRAPH": "0"}), ([], {})):
        seen.clear()
        worker._profile({"tree": tmp_path}, tmp_path / f"out{len(capture)}", {"kind": "profile", "args": {"capture": capture}},
                        {"profile_runner": runner})
        assert seen["env"] == want


def test_a_capture_only_run_has_no_profiler_trace_and_leaves_its_samples_on_the_worker(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from lab import tools as T
    monkeypatch.setattr(T, "stage_harness", lambda tree: tmp_path / "h")
    monkeypatch.setattr(T, "workload", lambda a, w: ([], [], {}))
    monkeypatch.setenv("LAB_WORKER_CACHE", str(tmp_path / "cache"))
    tree = tmp_path / "tree"
    tree.mkdir()
    seen = []

    def runner(tree, window, warmup, out, profiler=None, capture=(), **kw):
        seen.append((profiler, capture))
        caps = out / "b1" / "captures"
        (caps / "samples").mkdir(parents=True)
        (caps / "samples" / "0.pt").write_text("tensor")
        (caps / "calls.jsonl").write_text("{}\n")
        return out / "b1"
    for only in (True, False):
        out = tmp_path / f"out{only}"
        worker._profile({"tree": tree}, out, {"kind": "profile", "args": {"capture": ["m:f"], **({"capture_only": True} if only else {})}},
                        {"profile_runner": runner})
        caps = out / "files" / "captures"
        assert (caps / "calls.jsonl").exists() and (caps / "samples").is_dir() != only
        assert seen[-1] == ("cuda-range" if only else "torch", ["m:f"])
    kept = Path((tmp_path / "outTrue" / "files" / "captures" / "samples.at").read_text())
    assert kept.is_relative_to(tmp_path / "cache") and (kept / "0.pt").read_text() == "tensor"


def test_a_capture_for_a_task_adds_the_tasks_own_env(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import types
    import lab.kernels.tasks
    from lab import tools as T
    seen = {}
    monkeypatch.setattr(T, "stage_harness", lambda tree: tmp_path / "h")
    monkeypatch.setattr(T, "workload", lambda a, w: ([], [], {}))
    monkeypatch.setattr(lab.kernels.tasks, "load", lambda name: types.SimpleNamespace(
        capture_env=(("KV_CACHE_DTYPE", "fp8"),)) if name == "region:norm:add" else None)

    def runner(tree, window, warmup, out, env=None, **kw):
        seen["env"] = env
        return out
    worker._profile({"tree": tmp_path}, tmp_path / "out", {"kind": "profile", "args": {
        "capture": ["m:f"], "capture_task": "region:norm:add"}}, {"profile_runner": runner})
    assert seen["env"] == {"CUSTOM_BACKEND_CUDA_GRAPH": "0", "KV_CACHE_DTYPE": "fp8"}


def test_a_job_whose_vm_stopped_runs_again_on_the_vm_brought_back(tmp_path, monkeypatch):
    r = worker.Remote(["ssh", "old"], "~/BlameGraph", "python", {}, rsh="ssh -i k")
    monkeypatch.setattr(worker.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 255, b"", b"closed"))
    with pytest.raises(worker.WorkerLost):                          # ssh's own exit code: the host is gone
        r._run("root")
    seen = []

    def job(*a):
        seen.append(r.prefix[-1])
        if len(seen) == 1:
            raise worker.WorkerLost("closed")
        return {"ok": True}
    r._call = job
    monkeypatch.setattr(worker, "recovered", lambda: worker.Remote(["ssh", "new"], "~/BlameGraph", "python", {}, rsh="ssh -i k2"))
    assert r.call("measure", {}, {}, tmp_path) == {"ok": True}
    assert seen == ["old", "new"] and r.rsh == "ssh -i k2"
    seen.clear()
    monkeypatch.setattr(worker, "recovered", lambda: None)          # no VM to bring back
    with pytest.raises(worker.WorkerLost):
        r.call("measure", {}, {}, tmp_path)
    assert len(seen) == 1


def test_ab_serves_base_and_change_in_a_b_b_a_order_at_one_load(tmp_path, monkeypatch):
    from evals.loadgen import ab
    from lab.infra.sandbox import build
    monkeypatch.setattr(worker.target, "load", lambda: type("T", (), {"engine": None})())
    monkeypatch.setattr(build, "python_for", lambda tree: sys.executable)
    served = []

    class Served:
        def __init__(self, tree, server, log=None, jailed=True):
            self.tree, self.url, self.ready_s = tree, f"u-{tree.name}", 1.0

        def __enter__(self):
            served.append(self.tree.name)
            return self

        def __exit__(self, *exc):
            pass

        def exclusive(self):
            pass
    monkeypatch.setattr(serve, "Served", Served)
    from evals.loadgen import suite
    monkeypatch.setattr(suite.Ctx, "from_target", classmethod(lambda cls, t, url, seed: url))
    speed = {"u-base": 100.0, "u-change": 105.0}
    monkeypatch.setattr(ab, "fixed_load", lambda ctx, c, n: {"valid": True, "output_tok_per_s": speed[ctx], "c": c, "n": n})
    out = worker.job_ab({"base": tmp_path / "base", "change": tmp_path / "change"}, tmp_path,
                        {"pairs": 2, "concurrency": 64, "requests": 500, "seed": 0, "jailed": False}, {})
    assert served == ["base", "change", "change", "base"]
    assert [(r["pair"], r["arm"]) for r in out["runs"]] == [(0, "A"), (0, "B"), (1, "B"), (1, "A")]
    assert out["runs"][0]["c"] == 64 and out["runs"][0]["n"] == 500
    assert abs(out["delta_pct"] - 5.0) < 1e-9 and out["ratios"] == [1.05, 1.05]
