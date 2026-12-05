"""Where the GPU work runs. A job takes input trees and JSON arguments, writes files into an output dir and returns
JSON. `Local` runs a job in this process; `Remote` ships each input by content hash, runs the job on the worker host
over SSH and brings the output dir back. The worker re-hashes every tree before use and refuses a mismatch. GpuBusy,
Contaminated, NotReady and ValueError are re-raised on the controller. measure, equiv and profile pause `workbench`
(the agent's container) for the job; its processes holding the GPU are killed and listed under `killed`.

  test     lint + the engine's suite on `tree`                      -> {lint, tests}
  measure  serve `tree`, run regimes; passive data into out          -> {results, ready_s}
  equiv    serve `tree`, the correctness gate against `reference`   -> the gate's result; outputs in out
  reference  continue the correctness reference in `prior`           -> {complete}; the reference dir in out
  profile  lab.profile.profile under torch, nsys, ncu or py-spy on `tree`   -> {returncode, output, ...}; files in out
  ab       serve `base` and `change` in turn, A B B A, at one fixed load    -> {runs, ratios, delta_pct, ci95}

    python -m lab.infra.runner.worker has SHA...  |  put SHA < tar  |  run JOB < json > tar      (the worker host's side)
    python -m lab.infra.runner.worker root  |  mkdir PATH  |  workbench < json > json  |  rm NAME    (the agent's side)
"""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from evals.targets import target
from lab.targets import engine
from lab import live
from lab.infra.runner import serve
from lab.infra.sandbox import container

RESULT = "_result.json"
ENGINE_LOG = "engine.log"          # the served engine's log, in every job's out dir


class WorkerError(RuntimeError):
    """The worker could not run the job (transport, hash mismatch, or an unexpected failure there)."""


class WorkerLost(WorkerError):
    """The ssh session to the worker host failed."""


def tree_sha(root: Path) -> str:
    """Content hash of a directory: every regular file's path, exec bit and bytes; refuses symlinks."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            raise WorkerError(f"symlink in a shipped tree: {rel}")
        if p.is_file():
            h.update(f"{rel}\0{os.access(p, os.X_OK):d}\0{p.stat().st_size}\0".encode())
            h.update(p.read_bytes())
    return h.hexdigest()


# -- jobs (run where the GPU is) ---------------------------------------------------------------------------------

def job_test(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    from lab.infra.sandbox import build
    from lab.infra.sandbox import grader
    tree = inputs["tree"]
    try:
        py = build.python_for(tree)
    except build.BuildFailed as e:              # returned as a failed run
        skipped = grader.Run(False, -1, str(e))
        return {"lint": dataclasses.asdict(skipped), "tests": dataclasses.asdict(skipped)}
    with engine.using(py):
        lint = grader.run_lint(tree)
        tests = grader.run_tests(tree) if lint.passed else grader.Run(False, -1, "skipped: lint failed")
    return {"lint": dataclasses.asdict(lint), "tests": dataclasses.asdict(tests)}


def job_measure(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """`args`: names, split, tier, seed, jailed, passive (keep device/telemetry/client rows in `out`), hints, bands,
    tol.
    One engine launch per profile, general first; every result and row carries its `profile` (None = general), and a
    profile's passive data lands in `out/profiles/<regime>/`. A failed profile launch makes its regimes invalid; a
    failed general launch, a busy GPU or a contaminated measurement raises."""
    from lab.infra.runner import artifacts, profiles
    from lab.infra.sandbox import build
    from lab.evaltools import _why, run_regimes
    t = target.load()
    rows = [] if args["passive"] else None
    results, ready, failed = [], {}, {}
    try:
        with engine.using(build.python_for(inputs["tree"])), container.quiet(args.get("workbench")) as killed:
            for prof, names in profiles.launches(inputs["tree"], t, args["names"]):
                where = None
                if args["passive"]:
                    where = out if prof is None else out / "profiles" / prof
                    where.mkdir(parents=True, exist_ok=True)
                k = len(rows) if rows is not None else 0
                try:
                    with serve.Served(inputs["tree"], t.engine, log=out / ENGINE_LOG, jailed=args["jailed"],
                                      artifacts=where, env_extra=profiles.env(t, prof)) as srv:
                        got = run_regimes(srv.url, t, names, args["split"], args["tier"], args["seed"], rows,
                                          args.get("hints"), args.get("bands"), args.get("tol"))
                        srv.exclusive()
                    ready[prof] = srv.ready_s
                except (serve.GpuBusy, serve.Contaminated):
                    raise
                except Exception as e:
                    if prof is None:
                        raise
                    failed[prof] = _why(e)
                    general = {r["regime"]: r for r in results}
                    got = [{"regime": n, "objective": general[n]["objective"], "better": general[n]["better"],
                            "value": None, "valid": False,
                            "invalid_reasons": [f"profile launch failed: {failed[prof]}"]} for n in names]
                for r in got + (rows or [])[k:]:
                    r["profile"] = prof
                results += got
        from lab.profile import gpu
        return {"results": results, "ready_s": ready[None], "profiles_ready_s": {p: s for p, s in ready.items() if p},
                "profiles_failed": failed, "gpu": gpu.query(), "killed": killed}
    finally:
        if rows is not None:
            artifacts.write_rows(out, rows)


def job_equiv(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """`args`: concurrency, jailed, profile (None = general). The gate's outputs land in `out` as equiv.json and
    equiv.outputs.jsonl; answers already in `prior`'s equiv.outputs.jsonl are reused, not asked again."""
    from lab.gate.correctness import client, run as crun
    from lab.gate.correctness.gate import Thresholds
    from lab.infra.sandbox import build
    from lab.infra.runner import profiles
    t = target.load()
    if (inputs["prior"] / "equiv.outputs.jsonl").exists():
        shutil.copyfile(inputs["prior"] / "equiv.outputs.jsonl", out / "equiv.outputs.jsonl")
    enc = hooks.get("encoder") or crun.HFEncoder(t.model, t.chat_kwargs)
    with engine.using(build.python_for(inputs["tree"])), container.quiet(args.get("workbench")) as killed, \
            serve.Served(inputs["tree"], t.engine, log=out / ENGINE_LOG, jailed=args["jailed"], artifacts=out,
                         env_extra=profiles.env(t, args.get("profile"))) as srv:
        api = client.Api(t.engine.api, t.chat_kwargs)
        res = crun.candidate(inputs["reference"], srv.url, t.model, out / "equiv.json", enc,
                             Thresholds(max_kl=t.max_kl, min_length_ratio=t.min_length_ratio),
                             concurrency=args["concurrency"], api=api)
        srv.exclusive()
    return {**res, "killed": killed}


def job_ab(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """`args`: pairs, concurrency, requests, seed, jailed, workbench. `base` (A) and `change` (B) served one at a time
    in `evals.loadgen.ab.order`, each at the same fixed load: {runs, ratios, geomean, median, ci95, delta_pct}."""
    from evals.loadgen import ab, suite
    from lab.infra.sandbox import build
    from lab.profile import gpu
    t = target.load()
    runs = []
    with container.quiet(args.get("workbench")) as killed:
        for i, arm in enumerate(ab.order(args["pairs"])):
            tree = inputs["base" if arm == "A" else "change"]
            with engine.using(build.python_for(tree)), \
                    serve.Served(tree, t.engine, log=out / f"engine-{i}.log", jailed=args["jailed"]) as srv:
                ctx = suite.Ctx.from_target(t, srv.url, seed=args["seed"])
                got = ab.fixed_load(ctx, args["concurrency"], args["requests"])
                srv.exclusive()
            runs.append({"pair": i // 2, "arm": arm, "ready_s": srv.ready_s, **got})
            live.emit("ab", pair=i // 2, arm=arm, tok_per_s=got["output_tok_per_s"])
    return {"runs": runs, **ab.compare(runs), "gpu": gpu.query(), "killed": killed}


def job_step_ab(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """`args`: candidate (a region override module's source), corpus_class, concurrency, seconds, seed, jailed,
    workbench, replay_every (optional). `tree` served once with step A/B on (lab/kernels/eval/stepab.py) under the
    load: the score, the replayed steps' score, and the client's summary."""
    from evals.loadgen import ab, suite
    from evals.loadgen.runner import summarize
    from lab.infra.sandbox import build
    from lab.kernels.eval import stepab
    t = target.load()
    tree, env = stepab.prepare(inputs["tree"], args["candidate"], out / "tree", args.get("replay_every", 0))
    with container.quiet(args.get("workbench")) as killed:
        with engine.using(build.python_for(tree)), \
                serve.Served(tree, t.engine, log=out / "engine.log", jailed=args["jailed"], env_extra=env) as srv:
            ctx = suite.Ctx.from_target(t, srv.url, seed=args["seed"])
            pool = ctx.pool(args["corpus_class"])
            reqs = ab.requests(pool, max(len(pool), 4 * args["concurrency"]), args["seed"])
            rows, elapsed = ctx.run_closed(reqs, args["concurrency"], args["seconds"])
            srv.exclusive()
    rows_ab = stepab.read(Path(env["STEP_AB_LOG"]))
    (out / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_ab))
    shutil.rmtree(tree, ignore_errors=True)
    return {**stepab.score(rows_ab), "replayed": stepab.replayed(rows_ab),
            "summary": summarize(rows, ctx.conversational, elapsed), "killed": killed}


def job_reference(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """`args`: tasks, seconds. The correctness reference in `prior` continued into `out` for about `seconds` of
    generation; `complete` when its meta.json is written."""
    from lab.gate.correctness import hf, tasks
    t = target.load()
    shutil.copytree(inputs["prior"], out, dirs_exist_ok=True)
    build = hooks.get("reference") or hf.reference
    meta = build(t.model, out, tasks.load(tuple(args["tasks"])), t.chat_kwargs, seconds=args["seconds"])
    return {"complete": meta is not None}


def job_profile(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """`args`: kind (profile | trace | kernel | hostprof), the tool's args, workbench. Files go to `out/files`."""
    from lab.infra.sandbox import build
    try:
        py = build.python_for(inputs["tree"])
    except build.BuildFailed as e:              # returned as a failed run
        return {"returncode": -1, "output": str(e)[-3000:], "instrument": None, "argv": [], "head": "", "killed": []}
    with engine.using(py), container.quiet(args.get("workbench")) as killed:
        return {**_profile(inputs, out, args, hooks), "killed": killed}


def _profile(inputs: dict, out: Path, args: dict, hooks: dict) -> dict:
    """Serve the tree under lab.profile.profile with the instrument before it (GpuBusy before, Contaminated after),
    then the instrument's report step."""
    from lab.profile import gpu
    from lab.infra.runner import profiles
    from lab import proftools, tools as T
    tree, kind, a = inputs["tree"], args["kind"], args["args"]
    env = profiles.env(target.load(), a["profile"]) if a.get("profile") else {}
    if a.get("capture"):                         # the target's capture env
        env = {**env, **((target.load().raw.get("kernels") or {}).get("capture_env") or {})}
    if a.get("capture_task"):                    # the task's capture env
        from lab.kernels.tasks import load as load_task
        env = {**env, **dict(load_task(a["capture_task"]).capture_env)}
    timeout = {"timeout_s": args["timeout_s"]} if args.get("timeout_s") else {}
    ins = proftools.instrument(kind, a)
    exe, read = None, []
    if ins["binary"]:
        exe = shutil.which(ins["binary"])
        if not exe:
            return {"refused": f"{ins['binary']} is not on PATH on this host"}
        exe = str(Path(exe).resolve())
        read = [Path(exe).parent, Path(exe).parent.parent]  # the binary's dir and its install root
        if Path("/opt/nvidia").is_dir():
            read.append(Path("/opt/nvidia"))                # the install behind CUDA's launchers
    work = tree / proftools.OUT
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    T.stage_harness(tree)
    window, warmup, source = T.workload(a, proftools.workload(a))
    prefix = ins["wrap"](exe, work)
    commands, log, code = [[*prefix, target.load().engine.launch]], "", 0
    run = hooks.get("profile_runner") or T.default_profile_runner
    try:
        run(tree, window, warmup, work / "bundle", source=source, prefix=prefix, read=read, env=env,
            **ins["run"](exe), **timeout)
    except (serve.GpuBusy, serve.Contaminated):
        raise
    except Exception as e:                       # noqa: BLE001  a failed run, returned as one
        log, code = f"{type(e).__name__}: {e}", 1
    bundles = sorted(p for p in (work / "bundle").glob("*") if p.is_dir()) if (work / "bundle").is_dir() else []
    if bundles and (bundles[-1] / "serve.log").exists():
        log = (bundles[-1] / "serve.log").read_text(errors="replace")[-3000:] + log
    T._drop_links(work)
    if ins["post"] and code == 0:
        pargv, dest = ins["post"](exe, work)
        commands.append(pargv)
        p = (hooks.get("post_runner") or T.default_post_runner)(tree, pargv, read=read, env=env, **timeout)
        if dest:
            dest.write_text(p.stdout)
        log += p.stderr if dest else p.stdout + p.stderr
        code = p.returncode
        T._drop_links(work)
    keep = (bundles[-1] if bundles else None) if ins["bundle_only"] else work
    if keep and any(p.is_file() for p in keep.rglob("*")):
        shutil.copytree(keep, out / "files")
    if a.get("capture_only"):
        _leave_samples(out / "files" / "captures")
    found = sorted(work.glob(ins["summary"])) if ins["summary"] else []
    return {"returncode": code, "instrument": exe, "argv": commands, "output": log[-3000:],
            "head": proftools._head(found[-1] if found else None), "gpu": gpu.query()}


def _leave_samples(captures: Path) -> None:
    """A capture's samples stay on this host: moved into the cache, their dir named in `samples.at`."""
    if (captures / "samples").is_dir():
        dest = cache_dir() / "captures" / uuid.uuid4().hex
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(captures / "samples"), str(dest))
        (captures / "samples.at").write_text(str(dest))


JOBS = {"test": job_test, "measure": job_measure, "equiv": job_equiv, "reference": job_reference,
        "profile": job_profile, "ab": job_ab, "step_ab": job_step_ab}

# Errors re-raised as themselves on the controller; anything else is a WorkerError.
_ERRORS = {"GpuBusy": lambda e: serve.GpuBusy(e["apps"]), "Contaminated": lambda e: serve.Contaminated(e["apps"]),
           "NotReady": lambda e: serve.NotReady(e["message"]), "ValueError": lambda e: ValueError(e["message"])}


def _error(e: BaseException) -> dict:
    return {"type": type(e).__name__, "message": str(e), "apps": getattr(e, "apps", None)}


def _raise(err: dict | None) -> None:
    if err:
        make = _ERRORS.get(err["type"])
        raise make(err) if make else WorkerError(f"{err['type']}: {err['message']}")


# -- transports ---------------------------------------------------------------------------------------------------

class Local:
    """Jobs in this process, on the controller's own paths. `hooks`: in-process stand-ins (an encoder, a profile
    runner)."""

    def __init__(self, **hooks):
        self.hooks = {k: v for k, v in hooks.items() if v is not None}

    def call(self, job: str, inputs: dict[str, Path], args: dict, out: Path) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        live.emit("job", job=job, state="start")
        try:
            return JOBS[job](inputs, out, args, self.hooks)
        finally:
            live.emit("job", job=job, state="end")


def _tar(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(root, arcname=".")
    return buf.getvalue()


def _untar(data: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dest, filter="data")


class Remote:
    """Jobs on another host. `prefix` is the argv that runs one shell command there (ssh ... user@host); empty runs
    it here through sh. `env_dir` is this repo on that host, `python` its interpreter."""

    def __init__(self, prefix: list[str], env_dir: str, python: str, env: dict[str, str], rsh: str | None = None,
                 sudo: bool = False):
        """`sudo`: run the worker's side as root, keeping the login user's HOME."""
        self.prefix, self.env_dir, self.python, self.env, self.rsh, self.sudo = prefix, env_dir, python, env, rsh, sudo
        self._root: str | None = None

    def _where(self, path: str) -> str:
        return f"{self.prefix[-1]}:{path}" if self.prefix else path

    def _rsync(self, src: str, dst: str) -> None:
        """Mirror `src` to `dst` by checksum, deleting extras; WorkerError on failure."""
        p = subprocess.run(["rsync", "-a", "--checksum", "--delete", *(["-e", self.rsh] if self.rsh else []),
                            *(["--rsync-path", "sudo -n rsync"] if self.sudo else []), src, dst],
                           capture_output=True, text=True)
        if p.returncode != 0:
            kind = WorkerLost if self.prefix and p.returncode == 255 else WorkerError
            raise kind(f"rsync {src} -> {dst}: {p.stderr.strip()[-1000:]}")

    def _retried(self, fn):
        """`fn()`, run once more after the worker's VM that stopped under it is started and set up again."""
        try:
            return fn()
        except WorkerLost:
            back = recovered()
            if back is None:
                raise
            self.prefix, self.rsh = back.prefix, back.rsh
            return fn()

    def root(self) -> str:
        """This repo's absolute path on the worker host."""
        if self._root is None:
            self._root = self._run("root").decode().strip()
        return self._root

    def workspace_path(self, run_id: str) -> str:
        return f"{self.root()}/local/runs/remote/{run_id}/workspace"

    def push(self, local: Path, remote: str) -> None:
        def go():
            self._run(f"mkdir {shlex.quote(remote)}")
            self._rsync(f"{local}/", self._where(f"{remote}/"))
        self._retried(go)

    def pull(self, remote: str, local: Path) -> None:
        Path(local).mkdir(parents=True, exist_ok=True)
        self._retried(lambda: self._rsync(self._where(f"{remote}/"), f"{local}/"))

    def workbench(self, name: str, session: str, workspace: str, sdk_version: str) -> dict:
        """{argv, sock}: that host's `docker run` for the CLI, and where the proxy's tunnel must land."""
        req = {"name": name, "session": session, "workspace": workspace, "sdk_version": sdk_version}
        return json.loads(self._run("workbench", json.dumps(req).encode()))

    @contextmanager
    def paused(self, name: str | None):
        """The workbench on the worker host frozen for the block."""
        did = bool(name) and self._run(f"pause {shlex.quote(name)}").decode().strip() == "paused"
        try:
            yield
        finally:
            if did:
                self._run(f"unpause {shlex.quote(name)}")

    def remove_workbench(self, name: str | None) -> None:
        if name:
            self._run(f"rm {shlex.quote(name)}")

    def _run(self, command: str, stdin: bytes = b"") -> bytes:
        for v in self.env.values():
            if any(c in v for c in '"`\\'):
                raise WorkerError(f"unsafe value in the worker's env: {v!r}")
        exports = " ".join(f'{k}="{v}"' for k, v in self.env.items())
        root = 'sudo -n env HOME="$HOME" PATH="$PATH" ' if self.sudo else ""
        line = f"cd {self.env_dir} && {root}{exports} {self.python} -m lab.infra.runner.worker {command}"
        argv = [*self.prefix, line] if self.prefix else ["sh", "-c", line]
        p = subprocess.run(argv, input=stdin, capture_output=True)
        if p.returncode != 0:
            kind = WorkerLost if self.prefix and p.returncode == 255 else WorkerError
            raise kind(f"worker `{command}` exited {p.returncode}: {p.stderr.decode(errors='replace')[-2000:]}")
        return p.stdout

    def call(self, job: str, inputs: dict[str, Path], args: dict, out: Path) -> dict:
        return self._retried(lambda: self._call(job, inputs, args, out))

    def _call(self, job: str, inputs: dict[str, Path], args: dict, out: Path) -> dict:
        shas = {k: tree_sha(p) for k, p in inputs.items()}
        have = set(self._run("has " + " ".join(shas.values())).decode().split()) if shas else set()
        for k, p in inputs.items():
            if shas[k] not in have:
                self._run(f"put {shas[k]}", _tar(p))
        live.emit("job", job=job, state="start")
        try:
            _untar(self._run(f"run {job}", json.dumps({"inputs": shas, "args": args}).encode()), out)
        finally:
            live.emit("job", job=job, state="end")
        reply = json.loads((out / RESULT).read_text())
        (out / RESULT).unlink()
        _raise(reply.get("error"))
        return reply["result"]


def load(**hooks):
    """The worker `LAB_WORKER` names: local (default) or ssh, the running VM `lab.infra.cloud.vm` names."""
    kind = os.environ.get("LAB_WORKER", "local")
    if kind == "local":
        return Local(**hooks)
    if kind != "ssh":
        raise ValueError(f"LAB_WORKER is local or ssh, not {kind!r}")
    from lab.infra.cloud import vm
    v = vm.VM()
    record = v.provider.get(v.name)
    if record is None or record.state != "running":
        raise WorkerError(f"{v.name} is not running: start it with `lab vm start` and set it up first")
    spec = Path(os.environ.get("LAB_TARGET", "")).resolve()
    if not spec.is_relative_to(engine.ENV_ROOT):
        raise WorkerError(f"LAB_TARGET must be inside this repo to be found on the worker: {spec}")
    home = lambda p: p.replace("~", "$HOME", 1)       # noqa: E731 - expanded by the worker's shell
    return Remote(["ssh", *v.ssh_opts, vm.ssh_target(v, record)], v.env_dir, home(v.remote_dir) + "/.venv/bin/python",
                  {"LAB_TARGET": spec.relative_to(engine.ENV_ROOT).as_posix(), "LAB_ENGINE_REPO": home(v.remote_dir)},
                  rsh=f"ssh {shlex.join(v.ssh_opts)}", sudo=v.login != "root")


def recovered():
    """The ssh worker again, once its VM that stopped under a job is started and set up again; None when the worker is
    not a VM or the VM did not stop."""
    if os.environ.get("LAB_WORKER") != "ssh":
        return None
    from lab.infra.cloud import vm
    from lab.infra.cloud.providers import ProviderError
    try:
        return load() if vm.restart(vm.VM()) else None
    except ProviderError as e:
        print(f"[lab.infra.runner.worker] the VM was not brought back: {e}", file=sys.stderr)
        return None


# -- the worker host's side ---------------------------------------------------------------------------------------

def cache_dir() -> Path:
    return Path(os.environ.get("LAB_WORKER_CACHE") or engine.ENV_ROOT / "local" / "runs" / "worker-cache")


def _put(sha: str, data: bytes) -> None:
    dest = cache_dir() / sha
    if dest.exists():
        return
    part = Path(tempfile.mkdtemp(prefix=f"{sha[:12]}-", dir=cache_dir()))
    _untar(data, part)
    got = tree_sha(part)
    if got != sha:
        shutil.rmtree(part)
        raise WorkerError(f"received tree hashes to {got}, not {sha}")
    part.rename(dest)


def _run_job(job: str, request: dict) -> bytes:
    """Run a job on fresh copies of its inputs, each re-hashed before use; returns the out dir as a tar."""
    work = Path(tempfile.mkdtemp(prefix=f"job-{job}-"))
    out = work / "out"
    out.mkdir()
    try:
        try:
            inputs = {}
            for name, sha in request["inputs"].items():
                src = cache_dir() / sha
                if not src.is_dir():
                    raise WorkerError(f"input {name} ({sha}) was never put")
                inputs[name] = work / name
                shutil.copytree(src, inputs[name])
                if tree_sha(inputs[name]) != sha:
                    raise WorkerError(f"input {name} changed after it was put")
            reply = {"result": JOBS[job](inputs, out, request["args"], {})}
        except Exception as e:                  # returned in the reply; the controller re-raises it
            reply = {"error": _error(e)}
        (out / RESULT).write_text(json.dumps(reply, default=str))
        return _tar(out)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def agent_cli(version: str) -> Path:
    """The Agent SDK's bundled CLI for this host at `version`, installed once into the cache."""
    d = cache_dir() / f"cli-{version}"
    exe = d / "claude_agent_sdk" / "_bundled" / "claude"
    if not exe.exists():
        uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        subprocess.run([uv, "pip", "install", "--quiet", "--no-deps", "--target", str(d), "--python", sys.executable,
                        f"claude-agent-sdk=={version}"], check=True, stdout=sys.stderr)
    return exe


def _workbench(req: dict) -> dict:
    from lab import agent
    sock_dir = Path(f"/tmp/lab-proxy-{req['session']}")
    sock_dir.mkdir(mode=0o700, exist_ok=True)
    if os.environ.get("SUDO_UID"):                  # sshd binds the tunnel's socket here as the login user
        os.chown(sock_dir, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    (sock_dir / "proxy.sock").unlink(missing_ok=True)
    scratch = engine.ENV_ROOT / "local" / "runs" / "remote" / "scratch" / req["session"]
    argv = agent.workbench_command(req["name"], Path(req["workspace"]), scratch, agent_cli(req["sdk_version"]),
                                   sock_dir=sock_dir)
    return {"argv": argv, "sock": str(sock_dir / "proxy.sock")}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cache_dir().mkdir(parents=True, exist_ok=True)
    if argv[:1] == ["has"]:
        print(" ".join(s for s in argv[1:] if (cache_dir() / s).is_dir()))
    elif argv[:1] == ["put"] and len(argv) == 2:
        _put(argv[1], sys.stdin.buffer.read())
    elif argv[:1] == ["run"] and len(argv) == 2 and argv[1] in JOBS:
        sys.stdout.buffer.write(_run_job(argv[1], json.loads(sys.stdin.buffer.read())))
    elif argv == ["root"]:
        print(engine.ENV_ROOT)
    elif argv[:1] == ["mkdir"] and len(argv) == 2:
        Path(argv[1]).mkdir(parents=True, exist_ok=True)
    elif argv == ["workbench"]:
        print(json.dumps(_workbench(json.loads(sys.stdin.buffer.read()))))
    elif argv[:1] == ["rm"] and len(argv) == 2:
        container.remove(argv[1])
    elif argv[:1] == ["pause"] and len(argv) == 2:        # prints "paused" only if this call froze it
        print("paused" if container.pause(argv[1]) else "")
    elif argv[:1] == ["unpause"] and len(argv) == 2:
        container.unpause(argv[1])
    else:
        print(f"usage: python -m lab.infra.runner.worker has SHA... | put SHA | run {{{','.join(JOBS)}}} | root | mkdir PATH | "
              "workbench | rm NAME | pause NAME | unpause NAME", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
