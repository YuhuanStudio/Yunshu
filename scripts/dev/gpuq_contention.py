"""CPU contamination contracts for gpuq and harnesses (stdlib, Python 3.9).

CPU is summed in percent of one core, never divided by the machine's core count.
ps supplies the initial estimate; subsequent samples use CPU-time deltas over the
actual wall interval. A job's descendants and process group are excluded, including
children reparented while its session remains alive. Sampling errors fail closed.
Foreign processes with nice >= 10 are background work: they never hold or delay ADMISSION (``foreign_cpu_pct``), but their CPU is sampled (``niced_cpu_pct``, the top
few in ``top_niced``) and COUNTS in a timing job's measurement: scripts/dev/cpu-heavy runs builds and suites niced at background QoS, which is not "quiet" for a host-bound
decode (W-GENGAP: a cpu-heavy build swung Qwen3-Omni reps 61-90 tok/s while gpuq said quiet). cpu-heavy also stops its commands while a timing job runs (D9).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from gpuq_swap import host_available_bytes, memory_verdict, process_memory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify.psrun import ps_run, ps_stdout  # noqa: E402

MAX_POLL_GAP_S = 5.0
STALE_FLAG_S = 10.0
# Foreign CPU is sampled every CPU_TICK_S for the whole job (one ps snapshot per tick); the swap and
# footprint reads cost far more, so they run at MEM_POLL_S. Every tick lands one compact row in
# <job>.cpu.jsonl; the job JSON keeps the periodic samples (sample_s) and a summary.
CPU_TICK_S = 1.0
MEM_POLL_S = 2.0
# The run-mean rule waits one minute of 1 Hz ticks before it may latch: a job's first minute carries
# its start-up load (model load, compile), which made the mean look sustained at tick 10 in the GLM fixture.
MEAN_MIN_TICKS = 60

# Foreign CPU (percent of one core) at which a timing run counts as contended: only a
# machine that is nearly saturated, 90% of all cores (1620% on an 18-core M5 Max). Lower
# thresholds flagged ordinary background work that did not move GPU-bound timings.
_DEFAULT_THRESHOLD = 90.0 * (os.cpu_count() or 8)
# A timing (--quiet) job counts as contended at a much lower foreign CPU WHILE IT RUNS: the 11-29 Flash-Next negative control read 764% peak / 183% mean
# (three Playwright suites, load average 6.5) under the 1620% bound, was never flagged, and its base arm drifted +39%. Host-bound decode (a 23 ms step)
# feels a quarter of the machine busy; admission keeps the saturation bound (a long quiet window is not required to START).
SUSTAINED_FRAC = 0.05  # of the elapsed window the polls at or above the measure bound (after the baseline) must cover
SUSTAINED_MEAN = 0.4  # of the measure bound: a mean excess this high is sustained load even without a single high poll
SUSTAINED_MIN_S = 60.0  # no decision before this much of the window has been observed
SUSTAINED_MEAN_MIN_S = 300.0  # the mean rule needs five minutes of window (the first polls after the start are the noisiest)
_MEASURE_THRESHOLD = 25.0 * (os.cpu_count() or 8)
DEFAULTS = dict(
    measure_pct=_MEASURE_THRESHOLD,
    threshold_pct=_DEFAULT_THRESHOLD,
    window_s=20.0,
    max_wait_s=300.0,
    sample_s=30.0,
    foreign_model_cpu_pct=15.0,
    # Timing (--quiet) runs only. A run whose mean foreign CPU above the pre-start baseline exceeds
    # foreign_mean_pct is contended; so is any one foreign process whose CPU averages above proc_pct
    # over a trailing window of proc_window_s or longer. (2026-12-05 study: a 290% foreign mean and one
    # bfs at 65-352% cost a decode row 24% with contended=False.) The baseline keeps the GLM-5.3 rerun
    # fixture clean: its raw mean is 161% but 17% above its 225% capped admission baseline.
    foreign_mean_pct=150.0,
    proc_pct=100.0,
    proc_window_s=10.0,
    swap_mb=64.0,
    host_swap_mb=1073.741824,  # 1 GiB, decimal MB like the existing job JSON
    memory_floor_mb=4096.0,  # 4 GB free+inactive; independent of old swap stock
)
ENV = dict(
    measure_pct="GPUQ_MEASURE_CPU_PCT",
    threshold_pct="GPUQ_CPU_THRESHOLD",
    window_s="GPUQ_QUIET_WINDOW_S",
    max_wait_s="GPUQ_QUIET_MAX_WAIT_S",
    sample_s="GPUQ_CPU_SAMPLE_S",
    foreign_model_cpu_pct="GPUQ_FOREIGN_MODEL_CPU",
    foreign_mean_pct="GPUQ_FOREIGN_MEAN_PCT",
    proc_pct="GPUQ_PROC_PCT",
    proc_window_s="GPUQ_PROC_WINDOW_S",
    swap_mb="GPUQ_SWAP_MB",
    host_swap_mb="GPUQ_HOST_SWAP_MB",
    memory_floor_mb="GPUQ_MEMORY_FLOOR_MB",
)

# Command lines of MLX model runtimes started outside gpuq. GPUQ_FOREIGN_MODEL_PATTERNS
# adds comma-separated regexes. Such a server can use the GPU while a timing job runs
# without ever reaching the summed-CPU threshold.
FOREIGN_MODEL_PATTERNS = (
    r"\byunshu(_cli)?\b.*\bserve\b",
    r"\buvicorn\b.*\byunshu_gateway\b",
    r"\bmlx_lm[./ ](server|generate)\b",
    r"\bmlx_vlm\b",
    r"\bmlx_audio\b",
)
_GPUQ_CMD = re.compile(r"(^|[/\s])gpuq(\.py)?(\s|$)")
# scripts/dev/ci-local runs the unit suite from a fresh clone under /tmp/ycl-<sha>: CPU only
# (the sandbox has no models), so its CLI and server-test processes are never GPU users.
_CI_SANDBOX = re.compile(r"(^|\s)/(private/)?tmp/ycl-[0-9a-f]+/")


#: programs that can run a model: an interpreter or a launcher. Anything else whose argv merely
#: mentions a model runtime (grep/rg searching for `yunshu_cli.serve`, du over a test env)
#: was flagged as a foreign model and discarded timings (13 of 17 hits, audit 2026-11-02).
_RUNTIME_PROGRAM = re.compile(
    r"^(python[0-9.]*|pythonw?|yunshu|uvicorn|uv|mlx_lm\.\w+|mlx_vlm\.\w+|mlx_audio\.\w+)$"
)


def is_foreign_model_cmd(cmd, patterns):
    """True when `cmd` looks like a model runtime that can use the GPU. Plain `yunshu` CLI
    calls (config, model info, top) are not: only `serve` loads a model in-process."""
    if _CI_SANDBOX.search(cmd):
        return False
    program = os.path.basename(cmd.split()[0]) if cmd.split() else ""
    runtime = bool(_RUNTIME_PROGRAM.match(program))
    # built-in patterns name Python/launcher runtimes; GPUQ_FOREIGN_MODEL_PATTERNS entries
    # name a user's own runner binary and match whatever program it is
    return any(
        rx.search(cmd)
        for rx in patterns
        if runtime or rx.pattern not in FOREIGN_MODEL_PATTERNS
    )


def foreign_model_patterns(env=None):
    env = os.environ if env is None else env
    extra = [
        x.strip() for x in str(env.get("GPUQ_FOREIGN_MODEL_PATTERNS", "")).split(",")
    ]
    out = []
    for p in (*FOREIGN_MODEL_PATTERNS, *[x for x in extra if x]):
        with contextlib.suppress(re.error):
            out.append(re.compile(p))
    return out


def process_args():
    """pid -> full command line (ps comm drops the arguments)."""
    text = ps_stdout(["ps", "-A", "-ww", "-o", "pid=,args="], timeout=5)
    out = {}
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            out[int(parts[0])] = parts[1]
    return out


def busy_foreign_models(sample, cfg):
    # The serving gate's own engine is not a foreign model: the gate starts a job only after it
    # has been idle and pauses the job while it serves. Its idle CPU (SSD cache writes, console
    # polls: ~15% on the production Qwen4 engine with no request in flight) marked every capture
    # contended, so no quality gate could pass while production was resident (2026-12-10).
    limit = cfg["foreign_model_cpu_pct"]
    return [
        m
        for m in sample.get("foreign_models") or []
        if m["cpu_pct"] >= limit and not m.get("serving")
    ]


def serving_ports() -> set[int]:
    """Ports of the serving gate's engines (serving.json / GPUQ_SERVING_URLS)."""
    try:
        from gpuq_serving import load_serving_config
    except ImportError:
        return set()
    ports = set()
    for url in load_serving_config().get("urls") or []:
        m = re.search(r":(\d+)(/|$)", str(url))
        if m:
            ports.add(int(m.group(1)))
    return ports


def is_serving_cmd(cmd: str, ports: set[int]) -> bool:
    return any(re.search(rf"--port[ =]{p}\b", cmd) for p in ports)


def foreign_model_reason(m):
    return f"foreign model process {m['pid']} busy {m['cpu_pct']:.1f}% ({m['cmd']})"


def contention_config(job=None):
    job = job or {}
    env = job.get("env", os.environ)
    cfg = {k: float(env.get(ENV[k], v)) for k, v in DEFAULTS.items()}
    cfg.update(job.get("contention_config", {}))
    for k, v in cfg.items():
        if (
            not math.isfinite(v)
            or v < 0
            or (k in ("sample_s", "proc_window_s") and v == 0)
        ):
            raise ValueError(f"invalid CPU contention setting: {k}")
    return cfg


def requires_quiet(job):
    # Only jobs that compare timings ask for a quiet CPU (--quiet); correctness and
    # smoke jobs run at once. Contention is still sampled and recorded for every job.
    return bool(job.get("quiet"))


def swapout_bytes():
    """Lifetime HOST swap-IN bytes (legacy name), or None when unreadable.

    Old swapped-out apps may page in without job pressure. This counter is only
    the large host backstop; job footprint and free+inactive are independent gates.
    """
    try:
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, check=True, timeout=5
        ).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = int(re.search(r"Swapins:\s+(\d+)", out).group(1))
        return pages * page
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
        return None


def process_snapshot():
    return ps_stdout(
        ["ps", "-A", "-o", "pid=,ppid=,pgid=,nice=,pcpu=,time=,comm="], timeout=5
    )


def _cpu_seconds(value):
    days, sep, rest = value.partition("-")
    if not sep:
        days, rest = "0", days
    parts = [float(x) for x in rest.split(":")]
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return float(days) * 86400 + total


@contextlib.contextmanager
def job_lock(path):
    """Exclusive per-job lock for read-modify-write of a job file (CLI cancel vs daemon updates)."""
    with open(str(path) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class CpuSampler:
    def __init__(self, env=None, window_s=10.0):
        self.previous = {}
        self.previous_time = None
        self.owned = set()
        self.env = env
        self.window_s = window_s
        self.history = {}  # foreign pid -> deque of (time, cumulative CPU seconds), trimmed to the window

    def sample(self, pid=None, now=None):
        now = time.time() if now is None else now
        since = self.previous_time if self.previous_time is not None else now
        row = dict(
            time=now,
            since=since,
            foreign_cpu_pct=None,
            niced_cpu_pct=None,
            top_niced=[],
            load_1m=None,
            load_5m=None,
            top_cpu=[],
            foreign_models=[],
            proc_avg=[],
            by_name={},
        )
        with contextlib.suppress(OSError):
            row["load_1m"], row["load_5m"], _ = os.getloadavg()
        try:
            processes = {}
            for line in process_snapshot().splitlines():
                fields = line.split(None, 6)
                if len(fields) != 7:
                    raise ValueError("incomplete ps row")
                p, parent, group, nice, pct, seconds, command = fields
                processes[int(p)] = (
                    int(parent),
                    int(group),
                    float(pct),
                    _cpu_seconds(seconds),
                    Path(command).name,
                    int(nice),
                )
            if not processes:
                raise ValueError("empty ps snapshot")
            # Drop exited children so PID reuse cannot hide a foreign consumer.
            self.owned.intersection_update(processes)
            if pid:
                self.owned.add(pid)
                self.owned.update(p for p, v in processes.items() if v[1] == pid)
                while True:
                    children = {p for p, v in processes.items() if v[0] in self.owned}
                    if children <= self.owned:
                        break
                    self.owned.update(children)
            consumers = []
            niced_consumers = []
            pcts = {}
            dt = now - since
            for p, (_, _, pct, seconds, name, nice) in processes.items():
                if dt > 0 and p in self.previous:
                    pct = max(0.0, seconds - self.previous[p]) * 100 / dt
                elif dt > 0 and p not in self.previous:
                    # A new process cannot have used more than one interval of
                    # its total CPU time. It can use several cores in that interval.
                    pct = seconds * 100 / dt
                pcts[p] = pct
                if p not in self.owned and p != os.getpid():
                    (consumers if nice < 10 else niced_consumers).append(
                        dict(pid=p, name=name, cpu_pct=round(pct, 2))
                    )
            row["foreign_cpu_pct"] = round(sum(p["cpu_pct"] for p in consumers), 2)
            row["top_cpu"] = sorted(consumers, key=lambda p: -p["cpu_pct"])[:8]
            row["niced_cpu_pct"] = round(sum(p["cpu_pct"] for p in niced_consumers), 2)
            row["top_niced"] = sorted(niced_consumers, key=lambda p: -p["cpu_pct"])[:5]
            row["foreign_models"] = self._foreign_models(processes, pcts)
            row["proc_avg"] = self._window_averages(consumers, processes, now)
            by_name = {}
            for c in consumers:
                by_name[c["name"]] = round(
                    by_name.get(c["name"], 0.0) + c["cpu_pct"], 2
                )
            row["by_name"] = by_name
            self.previous = {p: v[3] for p, v in processes.items()}
            self.previous_time = now
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            row["error"] = f"{type(e).__name__}: {e}"
        return row

    def _window_averages(self, consumers, processes, now):
        """Top foreign processes by their CPU averaged over the trailing ``window_s`` (cumulative ps
        CPU-time deltas, so a 1 s spike does not count as a 10 s average). A process needs a window
        of at least ``window_s`` of observed history before it has an average."""
        kept = {}
        averages = []
        for c in consumers:
            pid = c["pid"]
            seconds = processes[pid][3]
            hist = self.history.get(pid) or deque()
            hist.append((now, seconds))
            while len(hist) >= 2 and now - hist[1][0] >= self.window_s:
                hist.popleft()
            kept[pid] = hist
            t0, s0 = hist[0]
            if now - t0 >= self.window_s:
                avg = max(0.0, seconds - s0) * 100 / (now - t0)
                averages.append(dict(pid=pid, name=c["name"], avg_pct=round(avg, 2)))
        self.history = kept  # exited processes drop out here
        return sorted(averages, key=lambda a: -a["avg_pct"])[:3]

    def _foreign_models(self, processes, pcts):
        try:
            patterns = foreign_model_patterns(self.env)
            args = process_args()
        except (OSError, ValueError, subprocess.SubprocessError):
            return []
        found = []
        ports = serving_ports()
        for p, cmd in args.items():
            if p not in processes or p in self.owned or processes[p][5] >= 10:
                continue
            if p == os.getpid() or _GPUQ_CMD.search(cmd.split(" -- ")[0]):
                continue
            if is_foreign_model_cmd(cmd, patterns):
                found.append(
                    dict(
                        pid=p,
                        cmd=cmd[:120],
                        cpu_pct=round(pcts.get(p, 0.0), 2),
                        serving=is_serving_cmd(cmd, ports),
                    )
                )
        return sorted(found, key=lambda m: -m["cpu_pct"])


def is_quiet_sample(sample, cfg):
    """One definition of a quiet CPU sample, shared by the admission window and the carry-over."""
    cpu = sample["foreign_cpu_pct"]
    return not (
        cpu is None or cpu >= cfg["threshold_pct"] or busy_foreign_models(sample, cfg)
    )


HISTORY_S = 600.0


class QuietGate:
    """One shared pending snapshot per poll, individual continuous quiet windows.

    The sampler also runs while a job holds the lane (``observe``, called every daemon tick with
    the running job's pid; that job's process tree is excluded exactly as at admission). A quiet
    window that began during the previous job therefore counts at the next admission: the hold is
    ``window - already_quiet``. The guarantee is unchanged: the same foreign-CPU definition (the
    same sampler, with the lane job's tree as the only exclusion), the same thresholds and the
    same continuous ``window_s``; the carried part is observed time, not skipped time. A gap in
    sampling longer than ``MAX_POLL_GAP_S`` or any busy sample ends the carried window."""

    def __init__(self):
        self.sampler = CpuSampler(env=None)
        self.cached = None
        self.running_pid = None
        self.history = []

    def observe(self, now, running_pid=None):
        self.running_pid = running_pid
        return self.sample(now)

    def sample(self, now):
        if self.cached is None or now - self.cached["time"] >= 1.0:
            if self.running_pid is None:
                # No lane job: nothing is excluded (a finished job's leftovers are foreign).
                self.sampler.owned.clear()
            self.cached = self.sampler.sample(pid=self.running_pid, now=now)
            self.history.append(self.cached)
            while self.history and now - self.history[0]["time"] > HISTORY_S:
                self.history.pop(0)
        return self.cached

    def carried_quiet_since(self, cfg):
        """Start of the continuous quiet run ending at the newest sample, or None."""
        since = None
        newer = None
        for row in reversed(self.history):
            if not is_quiet_sample(row, cfg):
                break
            if newer is not None and newer["time"] - row["time"] > MAX_POLL_GAP_S:
                break
            since, newer = row["time"], row
        return since

    def blocked(self, job, sample, now):
        if not requires_quiet(job):
            return False
        cfg = contention_config(job)
        last = job.get("quiet_last_poll")
        if last is not None and now - last > MAX_POLL_GAP_S:
            # Waiting behind another GPU job is not observed CPU admission time.
            job["quiet_since"] = None
            if job.get("quiet_hold_started") is None:
                job.update(quiet_wait_started=now, quiet_timeout=False)
        job["quiet_last_poll"] = now
        job.setdefault("quiet_wait_started", now)
        cpu = sample["foreign_cpu_pct"]
        if (
            cpu is None
            or cpu >= cfg["threshold_pct"]
            or busy_foreign_models(sample, cfg)
        ):
            job["quiet_since"] = None
        elif job.get("quiet_since") is None:
            carried = self.carried_quiet_since(cfg)
            job["quiet_since"] = now if carried is None else min(now, carried)
        if (
            job.get("quiet_since") is not None
            and now - job["quiet_since"] >= cfg["window_s"]
        ):
            job["quiet_timeout"] = False
            return False
        start = job.get("quiet_hold_started")
        limit = cfg["max_wait_s"]
        if start is not None:
            limit = min(limit, job["quiet_hold_limit_s"])
        else:
            start = job["quiet_wait_started"]
        if now - start >= limit:
            job["quiet_timeout"] = True
            return False
        return True


def _process_gone(pid):
    """True when pid has exited or is a zombie (its memory is already released)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        stat = ps_run(["ps", "-o", "stat=", "-p", str(pid)], timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return not stat or stat.startswith("Z")


def _read_memory(pid, retry_s=0.2):
    """One process's memory row; None if it exited meanwhile; False if unreadable.

    Short-lived children (git, probes) often exit between the ps snapshot and the
    footprint read; 4 of the first 19 jobs under policy 2 latched job_swap_unreadable
    that way. A still-live process that stays unreadable after one retry is not
    evidence of zero swap and still fails closed.
    """
    for attempt in range(2):
        try:
            return process_memory(pid)
        except (OSError, ValueError, subprocess.SubprocessError):
            if _process_gone(pid):
                return None
            if attempt == 0:
                time.sleep(retry_s)
    return False


class ContentionMonitor:
    def __init__(self, job, path, logs, write, read):
        self.job, self.path, self.write, self.read = job, path, write, read
        self.flag = logs / (job["id"] + ".contention.json")
        self.cfg = contention_config(job)
        self.sampler = CpuSampler(
            env=job.get("env"), window_s=self.cfg["proc_window_s"]
        )
        self.trace = logs / (job["id"] + ".cpu.jsonl")
        self.name_sum = dict(job.get("cpu_name_sum_pct", {}))
        self.name_max = dict(job.get("cpu_name_max_pct", {}))
        self.last_mem = None
        self.excess_sum = float(job.get("foreign_excess_run_sum_pct", 0.0))
        self.models = {m["pid"]: m for m in job.get("foreign_model_processes", [])}
        self.samples = list(job.get("cpu_samples", []))
        self.events = list(job.get("contention_events", []))
        self.count = job.get("foreign_cpu_sample_count", 0)
        self.total = job.get("foreign_cpu_sum_pct", 0.0)
        self.maximum = job.get("foreign_cpu_max_pct", 0.0)
        self.memory_processes = dict(job.get("memory_processes", {}))
        self.swap_live_peak_bytes = int((job.get("job_swap_mb") or 0) * 1e6)
        self.last_poll = None
        self.last_saved_sample = None
        if job.get("quiet_timeout"):
            job["contended"] = True
            job.setdefault("contention_reasons", []).append("quiet_window_timeout")
            self.events.append(
                [job.get("started", time.time()), job.get("started", time.time())]
            )

    def _sustained(self, row, cpu, now):
        """A timing job is contended by SUSTAINED foreign load over its measurement window, not by a peak (a 30-60 min job always sees one: three GLM-5.3
        reruns were flagged by 2 s spikes of 537 / 585 / 627% that were 0.1-1.5% of the window, and ran three times). The pre-start baseline (the admission
        sample, capped at half the bound: a steady user process such as a status line is in it) is subtracted from every poll; the job is contended when
        the polls whose excess is at or above ``measure_pct`` cover at least ``SUSTAINED_FRAC`` of the elapsed window, or the mean excess stays at or above
        ``SUSTAINED_MEAN`` x ``measure_pct``. The peak stays a note (``foreign_cpu_max_pct``); the instantaneous saturation bound still applies."""
        measure = self.cfg.get("measure_pct", self.cfg["threshold_pct"])
        base = self._baseline()
        dt = (
            max(0.0, row["time"] - row["since"])
            if row.get("since") is not None and row.get("time") is not None
            else 0.0
        )
        excess = max(0.0, cpu - base)
        self.job["foreign_cpu_excess_sum_pct"] = (
            self.job.get("foreign_cpu_excess_sum_pct", 0.0) + excess
        )
        if excess >= measure:
            self.job["foreign_cpu_above_s"] = (
                self.job.get("foreign_cpu_above_s", 0.0) + dt
            )
        elapsed = now - float(self.job.get("started") or now)
        n = max(1, self.count)
        mean_excess = self.job["foreign_cpu_excess_sum_pct"] / n
        above = self.job.get("foreign_cpu_above_s", 0.0)
        if elapsed >= SUSTAINED_MIN_S and (
            above >= SUSTAINED_FRAC * elapsed
            or (
                elapsed >= SUSTAINED_MEAN_MIN_S
                and mean_excess >= SUSTAINED_MEAN * measure
            )
        ):
            self.job["contended"] = True
            reasons = self.job.setdefault("contention_reasons", [])
            if "foreign_cpu_sustained" not in reasons:
                reasons.append("foreign_cpu_sustained")
            if (
                self.job.get("niced_cpu_max_pct", 0.0) >= measure
                and "niced_cpu_present" not in reasons
            ):
                reasons.append(
                    "niced_cpu_present"
                )  # background-QoS work (cpu-heavy) was part of it
            self.events.append([row["since"], row["time"]])

    def record(self, phase, now=None):
        now = time.time() if now is None else now
        row = self.sampler.sample(self.job.get("pid"), now=now)
        if phase == "start" and self.job.get("cpu_admission_sample"):
            # Admission already has interval-based CPU history. Avoid replacing
            # a verified quiet start with ps's historical first-sample estimate.
            row.update(self.job["cpu_admission_sample"])
        row["phase"] = phase
        if (
            phase != "poll"
            or self.last_mem is None
            or now - self.last_mem >= MEM_POLL_S
        ):
            self._check_swap(phase, row["since"], now)
            self.last_mem = now
        cpu = row["foreign_cpu_pct"]
        if cpu is not None:
            self.count += 1
            self.total += cpu
            self.maximum = max(self.maximum, cpu)
        niced = row.get("niced_cpu_pct") or 0.0
        self.job["niced_cpu_sum_pct"] = self.job.get("niced_cpu_sum_pct", 0.0) + niced
        self.job["niced_cpu_max_pct"] = max(
            self.job.get("niced_cpu_max_pct", 0.0), niced
        )
        if (
            requires_quiet(self.job)
            and cpu is not None
            and cpu < self.cfg["threshold_pct"]
        ):
            self._sustained(
                row, cpu + niced, now
            )  # a timed job feels niced CPU too (the admission baseline stays the un-niced foreign load)
        if cpu is not None:
            self._sustained_rules(row, now)
            self._names(row)
        self._trace(row)
        if cpu is None or cpu >= self.cfg["threshold_pct"]:
            self.job["contended"] = True
            reason = "sampling_error" if cpu is None else "foreign_cpu"
            reasons = self.job.setdefault("contention_reasons", [])
            if reason not in reasons:
                reasons.append(reason)
            self.events.append([row["since"], row["time"]])
        for m in row.get("foreign_models") or []:
            seen = self.models.setdefault(
                m["pid"], dict(pid=m["pid"], cmd=m["cmd"], max_cpu_pct=0.0)
            )
            seen["max_cpu_pct"] = max(seen["max_cpu_pct"], m["cpu_pct"])
        for m in busy_foreign_models(row, self.cfg):
            self.job["contended"] = True
            reasons = self.job.setdefault("contention_reasons", [])
            reason = foreign_model_reason(m)
            if not any(
                r.startswith(f"foreign model process {m['pid']} ") for r in reasons
            ):
                reasons.append(reason)
            self.events.append([row["since"], row["time"]])
        if (
            phase != "poll"
            or self.last_saved_sample is None
            or now - self.last_saved_sample >= self.cfg["sample_s"]
        ):
            row["phase"] = "periodic" if phase == "poll" else phase
            self.samples.append(row)
            self.last_saved_sample = now
        fields = dict(
            contended=bool(self.job.get("contended")),
            contention_reasons=self.job.get("contention_reasons", []),
            cpu_samples=self.samples,
            contention_events=self.events,
            foreign_cpu_max_pct=self.maximum,
            foreign_cpu_mean_pct=self.total / self.count if self.count else None,
            foreign_cpu_sum_pct=self.total,
            foreign_cpu_baseline_pct=self.job.get("foreign_cpu_baseline_pct"),
            foreign_cpu_above_s=self.job.get("foreign_cpu_above_s", 0.0),
            foreign_cpu_excess_sum_pct=self.job.get("foreign_cpu_excess_sum_pct", 0.0),
            foreign_cpu_sample_count=self.count,
            niced_cpu_max_pct=self.job.get("niced_cpu_max_pct", 0.0),
            niced_cpu_mean_pct=(self.job.get("niced_cpu_sum_pct", 0.0) / self.count)
            if self.count
            else None,
            niced_cpu_sum_pct=self.job.get("niced_cpu_sum_pct", 0.0),
            contention_config=self.cfg,
            cpu_summary=self._cpu_summary(),
            foreign_excess_run_sum_pct=self.excess_sum,
            cpu_name_sum_pct=self.name_sum,
            cpu_name_max_pct=self.name_max,
            foreign_model_processes=list(self.models.values()),
            swapouts_start=self.job.get("swapouts_start"),
            swap_mb=self.job.get("swap_mb", 0.0),
            host_swap_mb=self.job.get("swap_mb", 0.0),
            job_swap_mb=self.job.get("job_swap_mb"),
            available_min_mb=self.job.get("available_min_mb"),
            memory_processes=self.memory_processes,
            memory_policy_version=2,
        )
        self.job.update(fields)
        with job_lock(self.path):
            data = self.read(self.path)
            data.update(fields)
            self.write(self.path, data)
        self.write(
            self.flag,
            dict(
                contended=fields["contended"],
                events=self.events,
                last_sample=row,
                threshold_pct=self.cfg["threshold_pct"],
            ),
        )
        self.last_poll = now

    def _baseline(self):
        """Pre-start foreign CPU, capped at half the measure bound: a steady process present at admission
        (a status line, a 250% user process) is the baseline, not load (see ``_sustained``)."""
        measure = self.cfg.get("measure_pct", self.cfg["threshold_pct"])
        if self.job.get("foreign_cpu_baseline_pct") is None:
            adm = (self.job.get("cpu_admission_sample") or {}).get("foreign_cpu_pct")
            self.job["foreign_cpu_baseline_pct"] = min(
                adm if adm is not None else 0.0, measure / 2
            )
        return self.job["foreign_cpu_baseline_pct"]

    def _sustained_rules(self, row, now):
        """Timing runs only. Latches when the run's mean foreign CPU above the pre-start baseline exceeds
        foreign_mean_pct, or when one foreign process averages above proc_pct over a trailing window of
        proc_window_s (the sampler's window). The mean is taken over every tick of the run so far."""
        if not requires_quiet(self.job):
            return
        cpu = row["foreign_cpu_pct"]
        if cpu is not None:
            self.excess_sum += max(0.0, cpu - self._baseline())
        if (
            self.count >= MEAN_MIN_TICKS
            and self.excess_sum / self.count > self.cfg["foreign_mean_pct"]
        ):
            self._latch(
                "foreign_cpu_sustained",
                f"foreign_cpu_sustained mean excess {self.excess_sum / self.count:.0f}% over {self.count} ticks "
                f"above the {self._baseline():.0f}% baseline (limit {self.cfg['foreign_mean_pct']:.0f}%)",
                row,
                now,
            )
        for a in row.get("proc_avg") or []:
            if a["avg_pct"] > self.cfg["proc_pct"]:
                self._latch(
                    f"foreign_process_sustained {a['name']} pid {a['pid']}",
                    f"foreign_process_sustained {a['name']} pid {a['pid']} averaged {a['avg_pct']:.0f}% "
                    f"over {self.cfg['proc_window_s']:g}s (limit {self.cfg['proc_pct']:.0f}%)",
                    row,
                    now,
                )

    def _latch(self, prefix, text, row, now):
        self.job["contended"] = True
        reasons = self.job.setdefault("contention_reasons", [])
        if not any(r.startswith(prefix) for r in reasons):
            reasons.append(text)
        # one interval per contended run: extend the last event while the rule keeps firing
        since = row["since"] if row.get("since") is not None else now
        if self.events and self.events[-1][1] >= since - MAX_POLL_GAP_S:
            self.events[-1][1] = now
        else:
            self.events.append([since, now])

    def _names(self, row):
        for name, pct in (row.get("by_name") or {}).items():
            self.name_sum[name] = self.name_sum.get(name, 0.0) + pct
            self.name_max[name] = max(self.name_max.get(name, 0.0), pct)

    def _trace(self, row):
        """One compact line per tick in <job>.cpu.jsonl: the whole run's foreign CPU, not a 30 s sample."""
        line = dict(
            t=round(row["time"], 2),
            phase=row.get("phase"),
            fg=row.get("foreign_cpu_pct"),
            ni=row.get("niced_cpu_pct"),
            top=[
                [c["name"], c["pid"], c["cpu_pct"]]
                for c in (row.get("top_cpu") or [])[:3]
            ],
            avg=[
                [a["name"], a["pid"], a["avg_pct"]]
                for a in (row.get("proc_avg") or [])[:1]
            ],
        )
        if row.get("error"):
            line["error"] = row["error"]
        with open(self.trace, "a") as f:
            f.write(json.dumps(line) + "\n")

    def _cpu_summary(self):
        n = self.count or 1
        top = sorted(self.name_sum, key=lambda k: -self.name_sum[k])[:5]
        return dict(
            ticks=self.count,
            mean_foreign_pct=round(self.total / self.count, 1) if self.count else None,
            max_foreign_pct=round(self.maximum, 1),
            offenders=[
                dict(
                    name=k,
                    mean_pct=round(self.name_sum[k] / n, 1),
                    max_pct=round(self.name_max[k], 1),
                )
                for k in top
            ],
            trace=self.trace.name,
        )

    def _check_swap(self, phase, since, now):
        cur = swapout_bytes()
        available = host_available_bytes()
        if cur is not None:
            if self.job.get("swapouts_start") is None:
                self.job["swapouts_start"] = cur
            self.job["swap_mb"] = round(
                max(
                    self.job.get("swap_mb", 0.0),
                    (cur - self.job["swapouts_start"]) / 1e6,
                ),
                6,
            )
        if available is not None:
            self.job["available_min_mb"] = min(
                self.job.get("available_min_mb", available / 1e6), available / 1e6
            )
        readable = True
        for pid in self.sampler.owned:
            row = _read_memory(pid)
            if row is None:  # exited (or a zombie) between ps and footprint
                continue
            if row is False:
                readable = False
                continue
            key = f"{pid}:{row['start']}"
            old = self.memory_processes.get(key, {})
            row["swapped_peak_bytes"] = max(
                old.get("swapped_peak_bytes", 0), row["swapped_bytes"]
            )
            self.memory_processes[key] = row
        if not self.sampler.owned and phase != "start":
            readable = False
        if phase != "start" and not self.memory_processes:
            readable = False
        # Peak over time of the swap held by processes alive together. Summing
        # per-process peaks counted every server restart and every transient
        # load-phase spike of the same GPU buffers again (223 GB from three
        # 70-78 GB servers on a 128 GB host).
        live = sum(
            r["swapped_bytes"]
            for r in self.memory_processes.values()
            if r["pid"] in self.sampler.owned
        )
        self.swap_live_peak_bytes = max(self.swap_live_peak_bytes, live)
        own_mb = self.swap_live_peak_bytes / 1e6
        self.job["job_swap_mb"] = round(own_mb, 6) if readable else None
        failures = memory_verdict(
            self.job.get("swap_mb") if cur is not None else None,
            self.job["job_swap_mb"],
            self.job.get("available_min_mb") if available is not None else None,
            self.cfg,
        )
        for reason in failures:
            if reason.startswith("job_swap"):
                # The job's OWN processes swapping is the engine's memory, not something
                # else competing for the machine: rerunning cannot fix it (152 jobs and 725
                # GPU-minutes were discarded and rerun for it, 10-23..11-02). Recorded for
                # the memory review, never a contention verdict.
                own = self.job.setdefault("own_memory_reasons", [])
                if reason not in own:
                    own.append(reason)
                continue
            self.job["contended"] = True
            reasons = self.job.setdefault("contention_reasons", [])
            if reason not in reasons:
                reasons.append(reason)
            self.events.append([since, now])

    def poll(self, now):
        if self.last_poll is None or now - self.last_poll >= 0.95 * CPU_TICK_S:
            self.record("poll", now)

    def summary(self):
        mean = self.job.get("foreign_cpu_mean_pct")
        state = "contended" if self.job.get("contended") else "quiet"
        mean_text = "unknown" if mean is None else f"{mean:.1f}"
        return (
            f"gpuq: CPU {state}; foreign CPU max={self.maximum:.1f}% "
            f"mean={mean_text}% threshold={self.cfg['threshold_pct']:.1f}% "
            f"samples={self.count} host_swap={self.job.get('swap_mb', 0.0):g}MB "
            f"job_swap={self.job.get('job_swap_mb')}MB "
            f"available_min={self.job.get('available_min_mb')}MB "
            f"reasons={self.job.get('contention_reasons', [])} "
            f"top={[o['name'] for o in self._cpu_summary()['offenders'][:3]]}"
        )


def flag_sample_time(data):
    """Last monitoring timestamp, or None for a missing/structurally bad flag."""
    try:
        value = float(data["last_sample"]["time"])
        return value if math.isfinite(value) else None
    except (KeyError, TypeError, ValueError):
        return None


def was_contended(t0=None, t1=None, path=None):
    """Latched job flag, or overlap with a single attempt. Bad files fail closed."""
    path = path or os.environ.get("GPUQ_CONTENTION_FILE")
    if not path:
        return False
    try:
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            return True
        last = flag_sample_time(data)
        if "last_sample" in data and last is None:
            return True
        contended = bool(data["contended"])
        if last is not None and time.time() - float(last) > STALE_FLAG_S:
            return True
        if t0 is None or t1 is None:
            return contended
        if "events" not in data:
            return contended
        return any(a <= t1 and b >= t0 for a, b in data["events"])
    except (OSError, ValueError, TypeError, KeyError):
        return True


def wait_for_quiet(pid=None):
    """Bounded quiet wait before retry; never clear the latched job flag."""
    cfg = contention_config()
    gate = QuietGate()
    job = dict(priority=0, contention_config=cfg)
    while True:
        now = time.time()
        if not gate.blocked(job, gate.sampler.sample(pid, now), now):
            return not job.get("quiet_timeout", False)
        time.sleep(min(2.0, max(0.1, cfg["max_wait_s"])))


def server_path_attempts(run, before_retry=None):
    """Retry a contended timing result once. Text mismatch/errors still fail."""
    attempts = []
    for n in range(2):
        row = run()
        attempts.append(dict(row))
        text_ok = (
            row.get("same_text") is True
            or row.get("text_check")
            == "recorded"  # stock speed floor: text agreement is recorded, not required
            or (row.get("text_check") == "sane" and row.get("text_sane") is True)
        )  # sane: the checkpoint's prefill is quality-gated, not bit-identical (check_server_path --text-check)
        correctness_ok = text_ok and row.get("spec_match", True)
        if row.get("status") not in ("PASS", "FAIL") or not correctness_ok:
            result = dict(row, status="FAIL")
            break
        if not row.get("contended"):
            result = dict(row)
            break
        result = dict(row, status="CONTENDED")
        if n == 0 and before_retry:
            before_retry()
    result["attempts"] = attempts
    return result
