#!/usr/bin/env python3
"""
run_queue.py  (v2: Windows + multi-GPU)
=======================================
Resumable experiment queue for the ADMM paper. Put this file (and
admm_diagnostics.py, analyze_results.py) beside your existing scripts and run
it with your usual venv python. Works on Linux/WSL and on native Windows.

ONE GPU (laptop, as before)
---------------------------
    python run_queue.py start          start in the background
    python run_queue.py status         done / running / failed / blocked, ETA
    python run_queue.py stop           finish the CURRENT run(s), then stop
    python run_queue.py stop --now     stop immediately
    python run_queue.py log            last lines of the newest job log

SEVERAL GPUs ON ONE MACHINE (the 2 x T4 VM)
-------------------------------------------
Start one worker per GPU. They share one job list and CLAIM jobs from it, so
the two GPUs never run the same job and each always takes the next job in
priority order.

    python run_queue.py run --gpu 0 --tiers 1,2,3     (window 1, foreground)
    python run_queue.py run --gpu 1 --tiers 1,2,3     (window 2, foreground)
or in the background:
    python run_queue.py start --gpu 0 --tiers 1,2,3
    python run_queue.py start --gpu 1 --tiers 1,2,3

`status`, `stop` and `stop --now` act on every worker on the machine.

SHARING THE GPUs WITH OTHER PEOPLE
----------------------------------
* Hand over one GPU, keep the other running:
      python run_queue.py stop --gpu 1          GPU 1 finishes its run, then stops
      python run_queue.py stop --now --gpu 1    GPU 1 is freed now (run restarts later)
  The other worker carries on and takes the remaining jobs by itself. Take the
  GPU back later with `start --gpu 1 --tiers 1,2,3`.
* Automatic: before starting each run, a worker checks nvidia-smi. If another
  program is using its GPU, it waits (re-checking every minute) and starts
  the run once the GPU is free; `status` shows it as WAITING. A run already in
  progress is not interrupted. `--no-yield` switches this off.

In multi-GPU mode each job's process is pinned with CUDA_VISIBLE_DEVICES and
gets its own Ray temp dir, and the global `ray stop --force` is never called
(it would kill the other GPU's run); a killed job has its own process tree
killed instead.

Keep tier 0 (solve-only diagnostics) OFF a multi-GPU machine: they rewrite
structure_admm_vgg.json for the length of each solve, and a solved-width VGG
run on the other GPU could read it mid-solve. Run tier 0 on a machine with
one worker (`python run_queue.py start --tiers 0` on the laptop).

OTHER COMMANDS
--------------
    python run_queue.py list                     every job, its id and tier
    python run_queue.py start --only RN-FedAvg@314
    python run_queue.py smoke all [--gpu 0]      1-round test of each job type,
                                                 in the foreground, saves nothing
    python run_queue.py reset <job-id>           forget a job's state
    python run_queue.py run [--gpu N]            the worker in the foreground
                                                 (Ctrl-C = stop that worker now)

HOW "DONE" IS DECIDED
---------------------
A federated job is done when run_local_study.run_csv_path(tag, seed) exists --
written only after the last round, so a half-finished run never counts, and a
run you already have is skipped. COPY YOUR PER-RUN CSVs TO A NEW MACHINE, or it
will redo everything. A diagnostic is done when diagnostics/<name>.json exists.

SAFETY
------
* Each job runs in its own process; a crash cannot take the queue down.
* all_results.csv is rebuilt under a file lock, so two runs finishing at the
  same moment cannot overwrite each other's merge.
* Solved-width structures are pinned once in queue_state/pinned/ and restored
  before every solved-width run.
* A failed job is retried once (MAX_ATTEMPTS = 2). A run longer than
  --timeout-hours is killed and counts as a failure.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

IS_WIN = os.name == "nt"
HERE = Path(__file__).resolve().parent
STATE_DIR = HERE / "queue_state"
PIN_DIR = STATE_DIR / "pinned"
CLAIM_DIR = STATE_DIR / "claims"
LOG_DIR = HERE / "queue_logs"
STATE_FILE = STATE_DIR / "state.json"
STOP_FILE = STATE_DIR / "STOP"
QUEUE_LOG = LOG_DIR / "queue.log"

PARTITION_SEED = 42
OLD_SEEDS = [42, 123, 2024]
NEW_SEEDS = [314, 2718]          # the two extra training seeds for n = 5
MAX_ATTEMPTS = 2
DEFAULT_TIMEOUT_H = 16.0

EXIT_OK, EXIT_FOUND = 0, 3       # child exit codes: ran it / already on disk

PINNED = {"resnet": "structure_admm.json", "vgg": "structure_admm_vgg.json"}

# ── VGG jobs whose launch command I could not see ─────────────────────────
# If you already filled these in your laptop copy, copy the same two strings
# here. {seed} is replaced by the seed. A leading "python " is replaced by
# this interpreter, so the venv is always the one used.
#
#   VGG fixed widths is the CSV condition "BEFLearn-noCAA" (the thesis's
#   BEFLearn, NO gamma correction). Do NOT use "BEFLearn" -- in your CSV that
#   name is the +gamma variant (62.61%).
#   Same call run_seeds.py made for seeds 7/99 (run_local_study.py has no
#   per-seed CLI).
_VGG_ONE = ("python -c \"import local_beflearn as lb, run_local_study as rls; "
            "rd = lb.run_experiment_local('{tag}', {seed}); "
            "rls.save_run('{tag}', {seed}, rd); rls.merge_all()\"")
VGG_CMDS = {
    "BEFLearn-noCAA": _VGG_ONE,
    "FedAvg": _VGG_ONE,
}
# Same call, but the saved tag differs from the condition (tier-swap jobs).
_VGG_ONE_AS = ("python -c \"import local_beflearn as lb, run_local_study as rls; "
               "rd = lb.run_experiment_local('{cond}', {seed}); "
               "rls.save_run('{tag}', {seed}, rd); rls.merge_all()\"")

# Tier map for the data-placement study (see heterofl_vgg11bn_kaggle.BEF_TIER_MAP).
SWAP_9L = "low:9,1,2,3,4|mid:5,6,7|high:0,8"
SWAP_SUFFIX = "-swap9L"
# Corrected partition (heterofl_vgg11bn_kaggle.BEF_PARTITION): NIID-Bench
# label-Dirichlet alpha = 0.5 at the same partition seed. The original rule
# sends every class after the 4th to client 9 (see CLAUDE.md, 2026-11-25).
NIID_ENV, NIID_SUFFIX = {"BEF_PARTITION": "niid"}, "-niid"
ALL_SEEDS = [42, 123, 2024, 314, 2718]


def _rand_struct(arch: str, s: int) -> str:
    return f"queue_state/pinned/structure_random_{arch}_seed{s}.json"


TRAP_STRUCT = "queue_state/pinned/structure_admm_trap_resnet.json"
# Exp 2: solved once at seed 42 with Low budget = param_count(uniform_vector(0.125))
# (2026-12-17, read-only, sha256 f9bb086b...). Never re-solve in place.
K0125_STRUCT = "structure_admm_k0125.json"


# ── the job list, in priority order ────────────────────────────────────────

def _diag_jobs():
    sys.path.insert(0, str(HERE))
    try:
        from admm_diagnostics import EXPERIMENTS
    except Exception:
        EXPERIMENTS = []
    return [dict(id=f"diag:{n}", tier=0, kind="diag", fn=n, arch="-", desc=d)
            for n, d in EXPERIMENTS]


def build_jobs() -> list:
    J = []
    # Tier 0 -- solve-only diagnostics (minutes each, no federated training)
    J += _diag_jobs()

    # Tier 1 starts with a hardware check. Your existing ResNet runs were
    # trained on the RTX 4070; the same config on a T4 is not bit-identical.
    # Two repeats of RN-BEFLearn seed 42 on this machine give (a) its own
    # repeatability floor and (b) the T4-vs-4070 shift, measured against the
    # laptop's RN-BEFLearn/42 and RN-floorA/B. Both GPUs take one each first.
    J += [dict(id=f"RN-hwfloor{r}@42", tier=1, kind="rn", arch="resnet", seed=42,
               tag=f"RN-hwfloor{r}", cond="BEFLearn", alloc="uniform",
               desc=f"ResNet fixed widths, repeat {r} on THIS machine's GPU")
          for r in ("A", "B")]

    # Tier 1 -- two more seeds of the core comparison, paired by seed. Ordered
    # seed by seed so that stopping early still leaves complete paired sets.
    for s in NEW_SEEDS:
        J += [
            dict(id=f"RN-BEFLearn@{s}", tier=1, kind="rn", arch="resnet", seed=s,
                 tag="RN-BEFLearn", cond="BEFLearn", alloc="uniform",
                 desc="ResNet fixed widths, plain"),
            dict(id=f"RN-BEFLearn-admm@{s}", tier=1, kind="rn", arch="resnet", seed=s,
                 tag="RN-BEFLearn-admm", cond="BEFLearn", alloc="admm",
                 desc="ResNet solved widths (pinned seed-42 structure), plain"),
            dict(id=f"RN-FedAvg@{s}", tier=1, kind="rn", arch="resnet", seed=s,
                 tag="RN-FedAvg", cond="FedAvg", alloc="uniform",
                 desc="ResNet FedAvg ceiling"),
        ]
    for s in NEW_SEEDS:
        J += [
            dict(id=f"BEFLearn-noCAA@{s}", tier=1, kind="cmd", arch="vgg", seed=s,
                 tag="BEFLearn-noCAA", cmd=VGG_CMDS["BEFLearn-noCAA"],
                 desc="VGG fixed widths, plain"),
            dict(id=f"VG-BEFLearn-admm@{s}", tier=1, kind="vg_admm", arch="vgg", seed=s,
                 tag="VG-BEFLearn-admm",
                 desc="VGG solved widths (pinned seed-42 structure), plain"),
            dict(id=f"FedAvg@{s}", tier=1, kind="cmd", arch="vgg", seed=s,
                 tag="FedAvg", cmd=VGG_CMDS["FedAvg"], desc="VGG FedAvg ceiling"),
        ]

    # Tier 2 -- complete the allocation x supervision grid on VGG
    # (all five seeds, so it pairs with VG-BEFLearn-admm at n = 5)
    for s in OLD_SEEDS + NEW_SEEDS:
        J.append(dict(
            id=f"VG-Sandwich-admm@{s}", tier=2, kind="vg_admm", arch="vgg", seed=s,
            tag="VG-Sandwich-admm", sandwich=True,
            desc="VGG solved widths (pinned seed-42 structure) + sandwich"))

    # Tier 3 -- data placement: the 64.8% client (9, High) swapped with client 0
    # (Low). Same partition, same widths; only which tier holds the data
    # changes. Data share L/M/H: protocol 25.5/7.0/67.5 %, swap 80.2/7.0/12.8 %.
    for s in OLD_SEEDS:
        env = {"BEF_TIER_MAP": SWAP_9L}
        J += [
            dict(id=f"BEFLearn-noCAA{SWAP_SUFFIX}@{s}", tier=3, kind="cmd", arch="vgg",
                 seed=s, tag=f"BEFLearn-noCAA{SWAP_SUFFIX}", cond="BEFLearn-noCAA",
                 cmd=_VGG_ONE_AS, env=env, desc="VGG fixed widths, plain, tier swap"),
            dict(id=f"VG-BEFLearn-admm{SWAP_SUFFIX}@{s}", tier=3, kind="vg_admm",
                 arch="vgg", seed=s, tag=f"VG-BEFLearn-admm{SWAP_SUFFIX}", env=env,
                 desc="VGG solved widths (pinned seed-42 structure), plain, tier swap"),
            dict(id=f"BEFLearn-NU{SWAP_SUFFIX}@{s}", tier=3, kind="vg_nu", arch="vgg",
                 seed=s, tag=f"BEFLearn-NU{SWAP_SUFFIX}", env=env,
                 desc="VGG Algorithm 3.1 greedy widths, plain, tier swap"),
        ]

    # Tier 4 -- "why ADMM?": the closed-form snapshot-saliency greedy
    for s in OLD_SEEDS + NEW_SEEDS:
        J.append(dict(id=f"RN-BEFLearn-path@{s}", tier=4, kind="rn", arch="resnet",
                      seed=s, tag="RN-BEFLearn-path", cond="BEFLearn", alloc="path",
                      desc="ResNet lambda-path greedy widths, plain"))
    for s in NEW_SEEDS:
        J.append(dict(id=f"BEFLearn-NU@{s}", tier=4, kind="vg_nu", arch="vgg", seed=s,
                      tag="BEFLearn-NU", desc="VGG Algorithm 3.1 greedy widths, plain"))

    # Tiers 5-7 -- the corrected partition (main setting from 2026-11-25).
    # Same widths, seeds and protocol; only the client split changes.
    N, E = NIID_SUFFIX, NIID_ENV
    # Tier 5: the core comparison + matched-budget random widths, seed by seed
    for s in ALL_SEEDS:
        J += [
            dict(id=f"RN-BEFLearn{N}@{s}", tier=5, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-BEFLearn{N}", cond="BEFLearn", alloc="uniform", env=E,
                 desc="ResNet fixed widths, plain, corrected partition"),
            dict(id=f"RN-BEFLearn-admm{N}@{s}", tier=5, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-BEFLearn-admm{N}", cond="BEFLearn", alloc="admm", env=E,
                 desc="ResNet solved widths (pinned), plain, corrected partition"),
            dict(id=f"RN-BEFLearn-random{N}@{s}", tier=5, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-BEFLearn-random{N}", cond="BEFLearn",
                 alloc="file:" + _rand_struct("resnet", s), env=E,
                 desc="ResNet matched-budget random widths, plain, corrected partition"),
            dict(id=f"RN-FedAvg{N}@{s}", tier=5, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-FedAvg{N}", cond="FedAvg", alloc="uniform", env=E,
                 desc="ResNet FedAvg ceiling, corrected partition"),
            dict(id=f"BEFLearn-noCAA{N}@{s}", tier=5, kind="cmd", arch="vgg", seed=s,
                 tag=f"BEFLearn-noCAA{N}", cond="BEFLearn-noCAA", cmd=_VGG_ONE_AS, env=E,
                 desc="VGG fixed widths, plain, corrected partition"),
            dict(id=f"VG-BEFLearn-admm{N}@{s}", tier=5, kind="vg_admm", arch="vgg", seed=s,
                 tag=f"VG-BEFLearn-admm{N}", env=E,
                 desc="VGG solved widths (pinned), plain, corrected partition"),
            dict(id=f"VG-BEFLearn-random{N}@{s}", tier=5, kind="vg_admm", arch="vgg", seed=s,
                 tag=f"VG-BEFLearn-random{N}", structure=_rand_struct("vgg", s), env=E,
                 desc="VGG matched-budget random widths, plain, corrected partition"),
            dict(id=f"FedAvg{N}@{s}", tier=5, kind="cmd", arch="vgg", seed=s,
                 tag=f"FedAvg{N}", cond="FedAvg", cmd=_VGG_ONE_AS, env=E,
                 desc="VGG FedAvg ceiling, corrected partition"),
        ]
    # repeatability floor on the corrected partition: 2 repeats of fixed @42
    for r in ("rep1", "rep2"):
        J += [
            dict(id=f"RN-BEFLearn-{r}{N}@42", tier=5, kind="rn", arch="resnet", seed=42,
                 tag=f"RN-BEFLearn-{r}{N}", cond="BEFLearn", alloc="uniform", env=E,
                 desc=f"ResNet fixed widths, {r} (floor), corrected partition"),
            dict(id=f"BEFLearn-noCAA-{r}{N}@42", tier=5, kind="cmd", arch="vgg", seed=42,
                 tag=f"BEFLearn-noCAA-{r}{N}", cond="BEFLearn-noCAA", cmd=_VGG_ONE_AS,
                 env=E, desc=f"VGG fixed widths, {r} (floor), corrected partition"),
        ]
    # Tier 6: supervision x allocation, and the initialisation trap in training
    for s in ALL_SEEDS:
        J += [
            dict(id=f"RN-Sandwich{N}@{s}", tier=6, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-Sandwich{N}", cond="Sandwich", alloc="uniform", env=E,
                 desc="ResNet fixed widths + sandwich, corrected partition"),
            dict(id=f"RN-Sandwich-admm{N}@{s}", tier=6, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-Sandwich-admm{N}", cond="Sandwich", alloc="admm", env=E,
                 desc="ResNet solved widths + sandwich, corrected partition"),
            dict(id=f"Sandwich{N}@{s}", tier=6, kind="vg_sw", arch="vgg", seed=s,
                 tag=f"Sandwich{N}", env=E,
                 desc="VGG fixed widths + sandwich, corrected partition"),
            dict(id=f"VG-Sandwich-admm{N}@{s}", tier=6, kind="vg_admm", arch="vgg", seed=s,
                 tag=f"VG-Sandwich-admm{N}", sandwich=True, env=E,
                 desc="VGG solved widths + sandwich, corrected partition"),
            dict(id=f"RN-BEFLearn-admmtrap{N}@{s}", tier=6, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-BEFLearn-admmtrap{N}", cond="BEFLearn",
                 alloc="file:" + TRAP_STRUCT, env=E,
                 desc="ResNet widths solved with the init trap left in, corrected partition"),
        ]
    # Tier 7: greedy baselines ("why ADMM?") on the corrected partition
    for s in ALL_SEEDS:
        J += [
            dict(id=f"RN-BEFLearn-path{N}@{s}", tier=7, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-BEFLearn-path{N}", cond="BEFLearn", alloc="path", env=E,
                 desc="ResNet lambda-path greedy widths, corrected partition"),
            dict(id=f"BEFLearn-NU{N}@{s}", tier=7, kind="vg_nu", arch="vgg", seed=s,
                 tag=f"BEFLearn-NU{N}", env=E,
                 desc="VGG Algorithm 3.1 greedy widths, corrected partition"),
        ]

    # Tier 8 -- Exp 1 (2026-12-17): triangular nesting pilot, ResNet, seed 42,
    # fixed widths, same SNIP channel order as RN-BEFLearn / RN-Sandwich.
    # Old split = the deliberate "tier-correlated label skew" scenario (-tcskew).
    for N_, E_, split in (("-tcskew", None, "tier-correlated label skew (old split)"),
                          (NIID_SUFFIX, NIID_ENV, "corrected partition")):
        for cond, what in (("Tri", "masks + one-pass prefix exits (KD only)"),
                           ("Tri-noexit", "masks only (ablation)")):
            j = dict(id=f"RN-{cond}{N_}@42", tier=8, kind="rn", arch="resnet", seed=42,
                     tag=f"RN-{cond}{N_}", cond=cond, alloc="uniform",
                     desc=f"ResNet triangular nesting, {what}, {split}")
            if E_:
                j["env"] = E_
            J.append(j)
    # Tier 9 -- Exp 2 (2026-12-17): kappa_L = 0.125 under sandwich, corrected split.
    for s in (42, 123, 2024):
        J += [
            dict(id=f"RN-Sandwich-k0125{N}@{s}", tier=9, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-Sandwich-k0125{N}", cond="Sandwich", alloc="uniform",
                 kappa_low=0.125, env=E,
                 desc="ResNet fixed widths kappa_L 0.125 + sandwich, corrected partition"),
            dict(id=f"RN-Sandwich-admm-k0125{N}@{s}", tier=9, kind="rn", arch="resnet", seed=s,
                 tag=f"RN-Sandwich-admm-k0125{N}", cond="Sandwich",
                 alloc="file:" + K0125_STRUCT, kappa_low=0.125, env=E,
                 desc="ResNet solved widths kappa_L 0.125 (structure_admm_k0125.json) + sandwich, corrected partition"),
        ]

    # Run order (2026-12-17): 1a ADMM n = 3 on the corrected split, 1b its
    # floor, Exp 1 (+ its corrected-split references), Exp 2, then the rest
    # in list order. Tiers stay as labelled; only the order changes.
    first = [f"RN-BEFLearn{N}@123", f"RN-BEFLearn-admm{N}@123",
             f"RN-BEFLearn{N}@2024", f"RN-BEFLearn-admm{N}@2024",
             f"RN-BEFLearn-rep1{N}@42",
             "RN-Tri-tcskew@42", "RN-Tri-noexit-tcskew@42",
             f"RN-Tri{N}@42", f"RN-Tri-noexit{N}@42",
             f"RN-Sandwich{N}@42", f"RN-FedAvg{N}@42"]
    first += [f"RN-Sandwich{a}-k0125{N}@{s}" for s in (42, 123, 2024) for a in ("", "-admm")]
    ids = [j["id"] for j in J]
    assert all(f in ids for f in first), [f for f in first if f not in ids]
    J = [J[ids.index(f)] for f in first] + [j for j in J if j["id"] not in first]

    for j in J:   # a non-protocol env must never save under a protocol tag
        if j.get("env"):
            suf = NIID_SUFFIX if "BEF_PARTITION" in j["env"] else SWAP_SUFFIX
            assert j["tag"].endswith(suf), j["id"]
    return J


JOBS = build_jobs()
BY_ID = {j["id"]: j for j in JOBS}


def blocked_reason(job: dict):
    if job["kind"] == "blocked":
        return job["reason"]
    if job["kind"] == "cmd" and not job.get("cmd"):
        return (f"fill VGG_CMDS['{job['tag']}'] at the top of run_queue.py "
                f"with the command you used for this condition")
    return None


# ── small cross-platform helpers ───────────────────────────────────────────

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def wlabel(gpu) -> str:
    return "" if gpu is None else f"gpu{gpu}"


def pid_alive(pid: int, needle: str = "run_queue.py") -> bool:
    """True if `pid` is a live process whose command line contains `needle`.
    Never uses os.kill(pid, 0): on Windows that TERMINATES the process."""
    if not pid:
        return False
    try:
        import psutil                      # ships with ray
        if not psutil.pid_exists(pid):
            return False
        try:
            return needle in " ".join(psutil.Process(pid).cmdline())
        except (psutil.AccessDenied, psutil.ZombieProcess):
            return True
        except psutil.NoSuchProcess:
            return False
    except ImportError:
        pass
    if IS_WIN:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="ignore")
        return needle in cmd
    except OSError:
        return True


def kill_tree(pid: int) -> None:
    """Kill a process and everything it started (Ray head, raylet, workers)."""
    if IS_WIN:
        subprocess.call(["taskkill", "/T", "/F", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    for sig, grace in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        t_end = time.time() + grace         # return as soon as the group is gone
        while time.time() < t_end:
            try:                             # reap it if it is our child, or
                os.waitpid(pid, os.WNOHANG)  # a zombie keeps the group alive
            except ChildProcessError:
                pass
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.2)


def popen_kwargs(detached_console: bool) -> dict:
    """Own process group, so Ctrl-C in the queue's window does not reach the
    job, and the job's tree can be killed as a unit."""
    if IS_WIN:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        flags |= subprocess.DETACHED_PROCESS if detached_console \
            else subprocess.CREATE_NO_WINDOW
        return {"creationflags": flags}
    return {"start_new_session": True}


@contextlib.contextmanager
def file_lock(path: Path, stale_s: float = 300.0):
    """Cross-process lock via an exclusively created file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > stale_s:
                    path.unlink()
                    continue
            except FileNotFoundError:
                continue
            time.sleep(0.2)
    try:
        yield
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def stop_file(gpu) -> Path:
    """Global STOP stops every worker; STOP_gpuN stops only that GPU's worker."""
    return STATE_DIR / (f"STOP_{wlabel(gpu)}" if gpu is not None else "STOP")


def waiting_file(gpu) -> Path:
    return STATE_DIR / f"waiting_{wlabel(gpu) or 'single'}"


def _our_pids() -> set:
    """Every queue worker on this machine and everything they started."""
    pids = set()
    try:
        import psutil
    except ImportError:
        return pids
    for p in STATE_DIR.glob("worker*.pid") if STATE_DIR.exists() else []:
        try:
            w = psutil.Process(int(p.read_text().strip()))
            pids.add(w.pid)
            pids.update(c.pid for c in w.children(recursive=True))
        except Exception:
            pass
    return pids


def foreign_gpu_procs(gpu: int) -> list:
    """Processes on GPU `gpu` (nvidia-smi numbering) that are not ours, as
    [(pid, name, MiB)]. Empty if nvidia-smi is missing or fails, so a broken
    query never blocks the queue."""
    def q(args):
        r = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        return [[x.strip() for x in ln.split(",")] for ln in r.stdout.splitlines()
                if ln.strip()]
    try:
        uuid = {row[0]: row[1] for row in q(["--query-gpu=index,uuid"])}.get(str(gpu))
        apps = q(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory"])
    except Exception:
        return []
    ours = _our_pids()
    out = []
    for row in apps:
        if len(row) < 4 or row[0] != uuid:
            continue
        try:
            pid = int(row[1])
        except ValueError:
            continue
        if pid not in ours:
            out.append((pid, os.path.basename(row[2].replace("\\", "/")), row[3]))
    return out


STATE_LOCK = STATE_DIR / "state.lock"
MERGE_LOCK = STATE_DIR / "merge.lock"


def qlog(msg: str, gpu=None) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    tag = f"[{wlabel(gpu)}] " if gpu is not None else ""
    line = f"[{now()}] {tag}{msg}"
    print(line, flush=True)
    with file_lock(STATE_DIR / "log.lock", stale_s=30):
        with open(QUEUE_LOG, "a") as fh:
            fh.write(line + "\n")


# ── shared state ───────────────────────────────────────────────────────────

def load_state() -> dict:
    for _ in range(5):
        try:
            return json.loads(STATE_FILE.read_text())
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.2)
    return {}


def _save_state(st: dict) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    tmp = STATE_FILE.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(st, indent=1))
    for _ in range(20):                    # Windows: os.replace fails if a
        try:                               # reader holds the file open
            os.replace(tmp, STATE_FILE)
            return
        except PermissionError:
            time.sleep(0.2)
    os.replace(tmp, STATE_FILE)


def update(job_id: str, **kw) -> None:
    with file_lock(STATE_LOCK):
        st = load_state()
        st.setdefault(job_id, {}).update(kw)
        _save_state(st)


def reset_jobs(ids) -> None:
    with file_lock(STATE_LOCK):
        st = load_state()
        for j in ids:
            st.pop(j, None)
        _save_state(st)


def job_log(job_id: str) -> Path:
    return LOG_DIR / (re.sub(r"[^A-Za-z0-9_.@-]", "_", job_id) + ".log")


# ── workers and claims ─────────────────────────────────────────────────────

def pid_file(gpu) -> Path:
    return STATE_DIR / (f"worker_{wlabel(gpu)}.pid" if gpu is not None else "worker.pid")


def live_workers() -> dict:
    """{label: pid} for every worker alive on this machine."""
    out = {}
    for p in STATE_DIR.glob("worker*.pid") if STATE_DIR.exists() else []:
        try:
            pid = int(p.read_text().strip())
        except (ValueError, OSError):
            continue
        if pid_alive(pid):
            out[p.stem.replace("worker_", "").replace("worker", "single")] = pid
    return out


def acquire_lock(gpu) -> bool:
    lw = live_workers()
    if gpu is None and lw:
        print(f"Worker(s) already running: {lw}.")
        return False
    if gpu is not None and ("single" in lw or wlabel(gpu) in lw):
        print(f"A worker for {wlabel(gpu) if wlabel(gpu) in lw else 'this machine'} "
              f"is already running: {lw}.")
        return False
    STATE_DIR.mkdir(exist_ok=True)
    pid_file(gpu).write_text(str(os.getpid()))
    return True


def release_lock(gpu) -> None:
    try:
        if int(pid_file(gpu).read_text().strip()) == os.getpid():
            pid_file(gpu).unlink()
    except (FileNotFoundError, ValueError):
        pass


def claim_path(job_id: str) -> Path:
    return CLAIM_DIR / (re.sub(r"[^A-Za-z0-9_.@-]", "_", job_id) + ".claim")


def try_claim(job_id: str) -> bool:
    CLAIM_DIR.mkdir(parents=True, exist_ok=True)
    p = claim_path(job_id)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            owner = int(p.read_text().strip() or 0)
        except (ValueError, OSError):
            owner = 0
        if owner and pid_alive(owner):
            return False
        try:                               # owner is dead: take it over
            p.unlink()
        except FileNotFoundError:
            pass
        return try_claim(job_id)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def release_claim(job_id: str) -> None:
    try:
        claim_path(job_id).unlink()
    except FileNotFoundError:
        pass


def claimed_by_other(job_id: str) -> bool:
    p = claim_path(job_id)
    try:
        owner = int(p.read_text().strip() or 0)
    except (FileNotFoundError, ValueError, OSError):
        return False
    return owner != os.getpid() and pid_alive(owner)


# ── pinned structures ──────────────────────────────────────────────────────

def pin_structures(gpu=None) -> None:
    PIN_DIR.mkdir(parents=True, exist_ok=True)
    for arch, name in PINNED.items():
        live, pin = HERE / name, PIN_DIR / name
        if pin.exists():
            continue
        if not live.exists():
            qlog(f"WARNING: {name} not found -- {arch} solved-width jobs will fail", gpu)
            continue
        seed = json.loads(live.read_text()).get("seed")
        if seed != 42:
            qlog(f"WARNING: {name} has seed {seed}, expected 42 -- NOT pinned. "
                 f"Restore the seed-42 structure your runs used, then start again.", gpu)
            continue
        with file_lock(STATE_DIR / "pin.lock"):
            if not pin.exists():
                shutil.copy2(live, pin)
                qlog(f"pinned {name} (seed 42) -> queue_state/pinned/", gpu)


def ensure_pinned(arch: str) -> None:
    name = PINNED[arch]
    live, pin = HERE / name, PIN_DIR / name
    if not pin.exists():
        raise RuntimeError(f"no pinned {name}; run `python run_queue.py start` once "
                           f"with the seed-42 structure in place")
    with file_lock(STATE_DIR / "pin.lock"):
        if not live.exists() or live.read_bytes() != pin.read_bytes():
            shutil.copy2(pin, live)
            print(f"[pin] restored {name} from queue_state/pinned/", flush=True)


# ── the child: runs exactly one job ────────────────────────────────────────

def _last_eval(rd):
    ev = [e for e in (rd or []) if isinstance(e, dict) and "accuracy" in e]
    return ev[-1] if ev else None


def _lock_merges(rls) -> None:
    """Every merge_all() in this process -- including the ones inside
    solve_and_run_v2.run() -- rebuilds all_results.csv under one lock shared
    by every job on the machine."""
    if getattr(rls.merge_all, "_locked", False):
        return
    real = rls.merge_all

    def merge_all(*a, **k):
        with file_lock(MERGE_LOCK, stale_s=600):
            for i in range(5):
                try:
                    return real(*a, **k)
                except PermissionError:    # Windows: file open elsewhere
                    time.sleep(2 * (i + 1))
            return real(*a, **k)
    merge_all._locked = True
    rls.merge_all = merge_all


def child_exec(job_id: str, smoke: bool = False) -> int:
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    job = BY_ID[job_id]
    k = job["kind"]
    # Before any experiment module is imported: they read it at import time,
    # and Ray actors / command jobs inherit it from this process.
    os.environ.update(job.get("env", {}))
    print(f"[{now()}] job {job_id}: {job['desc']}"
          f"  [CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}]"
          f"{'  [SMOKE: 1 round, not saved]' if smoke else ''}", flush=True)

    if k == "diag":
        import admm_diagnostics as dg
        if dg.output_path(job["fn"]).exists():
            print("[skip] output already exists")
            return EXIT_FOUND
        getattr(dg, job["fn"])()
        return EXIT_OK if dg.output_path(job["fn"]).exists() else 1

    reason = blocked_reason(job)
    if reason:
        print(f"[blocked] {reason}")
        return 2

    import run_local_study as rls
    _lock_merges(rls)
    csv = rls.run_csv_path(job["tag"], job["seed"])
    existed = os.path.exists(csv)
    if existed and not smoke:
        print(f"[skip] {job['tag']}/seed{job['seed']} already on disk: {csv}")
        return EXIT_FOUND
    rounds = 1 if smoke else None
    rd = None

    if k == "rn":
        if job["alloc"] == "admm":
            ensure_pinned("resnet")
        if job["alloc"].startswith("file:") and not (HERE / job["alloc"][5:]).exists():
            raise RuntimeError(f"structure {job['alloc'][5:]} missing")
        import run_resnet_study as rrs
        tag = job["tag"] + ("-SMOKE" if smoke else "")
        rd = rrs.run(job["cond"], job["seed"], alloc=job["alloc"], num_rounds=rounds,
                     partition_seed=PARTITION_SEED, tag=tag,
                     kappa_low=job.get("kappa_low", 0.25))
        if not smoke:
            rls.save_run(job["tag"], job["seed"], rd)
            rls.merge_all()

    elif k == "vg_admm":
        ensure_pinned("vgg")
        import solve_and_run_v2 as svr
        sw = bool(job.get("sandwich"))
        if smoke:
            q = json.loads((HERE / job.get("structure", PINNED["vgg"])).read_text())
            rd = svr.run_vgg_solved("Sandwich" if sw else "BEFLearn", job["seed"],
                                    {"low": q["low"], "mid": q["mid"]},
                                    1, PARTITION_SEED, job["tag"] + "-SMOKE")
        elif job["tag"] in ("VG-BEFLearn-admm", "VG-Sandwich-admm"):
            svr.run("admm", "vgg", job["seed"], sandwich=sw,
                    partition_seed=PARTITION_SEED)
        else:   # svr.run derives the tag itself; variants save under their own
            q = json.loads((HERE / job.get("structure", PINNED["vgg"])).read_text())
            rd = svr.run_vgg_solved("Sandwich" if sw else "BEFLearn", job["seed"],
                                    {"low": q["low"], "mid": q["mid"]},
                                    None, PARTITION_SEED, job["tag"])
            rls.save_run(job["tag"], job["seed"], rd)
            rls.merge_all()

    elif k == "vg_sw":
        import sandwich as swm
        rd = swm.run_sandwich(job["seed"], num_rounds=rounds,
                              partition_seed=PARTITION_SEED,
                              tag=job["tag"] + ("-SMOKE" if smoke else ""))
        if not smoke:
            rls.save_run(job["tag"], job["seed"], rd)
            rls.merge_all()

    elif k == "vg_nu":
        import nonuniform_budget as nub
        rd = nub.run_experiment_nu("BEFLearn-NU", job["seed"], num_rounds=rounds,
                                   partition_seed=PARTITION_SEED,
                                   tag=job["tag"] + ("-SMOKE" if smoke else ""))
        if not smoke:
            rls.save_run(job["tag"], job["seed"], rd)
            rls.merge_all()

    elif k == "cmd":
        if smoke:
            print("[smoke] command jobs are not smoke-tested; run the command "
                  "by hand once to check it")
            return 0
        cmd = job["cmd"].format(seed=job["seed"], tag=job["tag"],
                                cond=job.get("cond", job["tag"]),
                                partition_seed=PARTITION_SEED)
        if cmd.startswith("python "):
            cmd = f'"{sys.executable}" ' + cmd[len("python "):]
        print(f"[cmd] {cmd}", flush=True)
        rc = subprocess.call(cmd, shell=True, cwd=HERE)
        if rc != 0:
            return rc
        with file_lock(MERGE_LOCK, stale_s=600):
            pass                                  # the command merged itself

    else:
        raise ValueError(k)

    if smoke:
        if not existed and os.path.exists(csv):
            os.remove(csv)
            rls.merge_all()
            print(f"[smoke] removed {csv} written during the smoke test")
        e = _last_eval(rd)
        acc = "" if e is None else f"  -- round-1 global accuracy {100 * e['accuracy']:.2f}%"
        print(f"[smoke] OK{acc}")
        return 0

    if not os.path.exists(csv):
        print(f"[error] finished but {csv} does not exist -- check the tag name")
        return 1
    print(f"[{now()}] saved {job['tag']}/seed{job['seed']}", flush=True)
    return EXIT_OK


# ── the worker: walks the queue ────────────────────────────────────────────

INTERRUPT = {"flag": False}


def _on_signal(signum, frame):
    INTERRUPT["flag"] = True


def ray_stop() -> None:
    """Global `ray stop`. Only safe with ONE worker on the machine."""
    exe = shutil.which("ray")
    for cand in (Path(sys.executable).with_name("ray"),
                 Path(sys.executable).with_name("ray.exe"),
                 Path(sys.executable).parent / "Scripts" / "ray.exe"):
        if cand.exists():
            exe = str(cand)
            break
    if exe:
        try:
            subprocess.call([exe, "stop", "--force"], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, timeout=120)
        except Exception:
            pass


def child_env(gpu) -> dict:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # match nvidia-smi numbering
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # A separate Ray temp dir per GPU keeps the two Ray clusters apart.
        # Short path first: Ray on Windows dislikes long ones.
        for base in ((Path("C:/ray_tmp"),) if IS_WIN else (Path("/tmp/ray_q"),)) \
                + (STATE_DIR / "ray",):
            rt = base / wlabel(gpu)
            try:
                rt.mkdir(parents=True, exist_ok=True)
                env["RAY_TMPDIR"] = str(rt)
                break
            except OSError:
                continue
    env["PYTHONUNBUFFERED"] = "1"
    return env


def cleanup_after(p: subprocess.Popen, gpu) -> None:
    kill_tree(p.pid)
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    if gpu is None:
        ray_stop()


def run_one(job: dict, timeout_s: float, gpu) -> str:
    """Returns 'done', 'found', 'failed', 'timeout' or 'interrupted'."""
    LOG_DIR.mkdir(exist_ok=True)
    log = job_log(job["id"])
    with open(log, "a") as fh:
        fh.write(f"\n{'=' * 78}\n[{now()}] START {job['id']} on "
                 f"{wlabel(gpu) or 'default GPU'}\n{'=' * 78}\n")
        fh.flush()
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                              "_exec", job["id"]],
                             cwd=HERE, stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=child_env(gpu),
                             **popen_kwargs(detached_console=False))
    t0 = time.time()
    update(job["id"], state="running", pid=p.pid, worker=os.getpid(),
           gpu=wlabel(gpu) or "-", started=now(), log=str(log))
    qlog(f"START  {job['id']}  (log: {log.relative_to(HERE)})", gpu)
    rc = None
    while True:
        rc = p.poll()
        if rc is not None:
            break
        if INTERRUPT["flag"]:
            cleanup_after(p, gpu)
            update(job["id"], state="interrupted", finished=now())
            qlog(f"INTERRUPTED {job['id']} -- it will restart from round 1 next time", gpu)
            return "interrupted"
        if time.time() - t0 > timeout_s:
            cleanup_after(p, gpu)
            rc = "timeout"
            break
        time.sleep(2)

    secs = time.time() - t0
    if rc == EXIT_OK:
        update(job["id"], state="done", seconds=round(secs), finished=now(),
               gpu=wlabel(gpu) or "-")
        qlog(f"DONE   {job['id']}  in {secs/3600:.2f} h", gpu)
        return "done"
    if rc == EXIT_FOUND:
        update(job["id"], state="done", found_on_disk=True, finished=now())
        qlog(f"FOUND  {job['id']}  (already on disk, nothing run)", gpu)
        return "found"
    st = load_state().get(job["id"], {})
    att = st.get("attempts", 0) + 1
    why = "timed out" if rc == "timeout" else f"exit code {rc}"
    update(job["id"], state="failed", attempts=att, finished=now(),
           error=why, seconds=round(secs))
    qlog(f"FAILED {job['id']}  ({why}, attempt {att}/{MAX_ATTEMPTS}) -- "
         f"see {log.relative_to(HERE)}", gpu)
    if rc != "timeout":
        cleanup_after(p, gpu)        # a crashed job can leave Ray processes
    return "timeout" if rc == "timeout" else "failed"


def select(tiers=None, only=None, seeds=None) -> list:
    js = JOBS
    if only:
        missing = [o for o in only if o not in BY_ID]
        if missing:
            raise SystemExit(f"unknown job id(s): {missing}  (see `list`)")
        js = [BY_ID[o] for o in only]
    if tiers is not None:
        js = [j for j in js if j["tier"] in tiers]
    if seeds is not None:   # seedless jobs (diagnostics) are kept
        js = [j for j in js if "seed" not in j or j["seed"] in seeds]
    return js


def worker(tiers=None, only=None, retry_failed=False,
           timeout_h=DEFAULT_TIMEOUT_H, gpu=None, yield_gpu=True,
           seeds=None) -> None:
    if not acquire_lock(gpu):
        sys.exit(1)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    if IS_WIN and hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_signal)
    my_stop = stop_file(gpu)
    try:
        os.chdir(HERE)
        if gpu is not None and my_stop.exists():
            my_stop.unlink()                      # stale from an earlier stop
        pin_structures(gpu)
        jobs = select(tiers, only, seeds)
        if gpu is not None and any(j["kind"] == "diag" for j in jobs):
            qlog("NOTE: tier 0 diagnostics selected in multi-GPU mode -- they "
                 "rewrite structure_admm_vgg.json while solving. Prefer running "
                 "tier 0 on a single-worker machine.", gpu)

        # a run left 'running' by a dead worker (reboot, crash, kill)
        with file_lock(STATE_LOCK):
            st = load_state()
            for j in jobs:
                s = st.get(j["id"], {})
                if s.get("state") == "running" and not pid_alive(s.get("worker", 0)):
                    s["state"] = "interrupted"
            _save_state(st)

        todo = [j for j in jobs if load_state().get(j["id"], {}).get("state") != "done"]
        qlog(f"worker started (pid {os.getpid()}): {len(todo)} of {len(jobs)} "
             f"selected jobs not done", gpu)

        def eligible(j, final_pass=False):
            s = load_state().get(j["id"], {})
            if s.get("state") == "done":
                return False
            r = blocked_reason(j)
            if r:
                if s.get("state") != "blocked":
                    update(j["id"], state="blocked", reason=r)
                return False
            if s.get("state") == "failed" and s.get("attempts", 0) >= MAX_ATTEMPTS \
                    and not retry_failed:
                return False
            if final_pass and s.get("state") != "failed":
                return False
            return not claimed_by_other(j["id"])

        def stopping():
            return INTERRUPT["flag"] or STOP_FILE.exists() or my_stop.exists()

        def wait_for_gpu() -> bool:
            """Before starting a run, give the GPU way to anyone else using it.
            Returns False if a stop was requested while waiting."""
            if gpu is None or not yield_gpu:
                return True
            told = False
            while not stopping():
                procs = foreign_gpu_procs(gpu)
                if not procs:
                    if told:
                        qlog(f"GPU {gpu} is free again -- resuming", gpu)
                        waiting_file(gpu).unlink(missing_ok=True)
                    return True
                if not told:
                    desc = ", ".join(f"{n} (pid {p}, {m} MiB)" for p, n, m in procs)
                    qlog(f"GPU {gpu} is in use by another program: {desc}. Waiting "
                         f"for it to finish before starting the next run.", gpu)
                    waiting_file(gpu).write_text(f"{now()}  {desc}")
                    told = True
                for _ in range(12):               # re-check once a minute
                    if stopping():
                        break
                    time.sleep(5)
            waiting_file(gpu).unlink(missing_ok=True)
            return False

        for final_pass in (False, True):  # second pass = one retry of failures
            for j in jobs:
                if stopping():
                    break
                if not eligible(j, final_pass):
                    continue
                if not wait_for_gpu():
                    break
                if not try_claim(j["id"]):
                    continue
                try:
                    if eligible(j, final_pass):      # re-check after claiming
                        run_one(j, timeout_h * 3600, gpu)
                finally:
                    release_claim(j["id"])
            if stopping():
                break

        if STOP_FILE.exists() or my_stop.exists():
            qlog("stopped on request (stop). Resume with: python run_queue.py "
                 "start" + (f" --gpu {gpu}" if gpu is not None else ""), gpu)
            if gpu is not None:
                my_stop.unlink(missing_ok=True)
            if STOP_FILE.exists() and len(live_workers()) <= 1:  # last one out
                try:
                    STOP_FILE.unlink()
                except FileNotFoundError:
                    pass
        elif INTERRUPT["flag"]:
            qlog("stopped immediately. Resume with: python run_queue.py start"
                 + (f" --gpu {gpu}" if gpu is not None else ""), gpu)
        else:
            left = [j["id"] for j in jobs
                    if load_state().get(j["id"], {}).get("state") != "done"]
            qlog(f"worker finished. Not done: {len(left)} (blocked, failed, or "
                 f"running on another GPU -- see `python run_queue.py status`)", gpu)
    finally:
        waiting_file(gpu).unlink(missing_ok=True)
        release_lock(gpu)


# ── commands ───────────────────────────────────────────────────────────────

def _hours(s):
    return f"{s/3600:.2f} h" if s is not None else "-"


def cmd_status() -> None:
    st = load_state()
    lw = live_workers()
    def _wnote(k):
        g = None if k == "single" else int(k[3:])
        notes = []
        if g is not None and stop_file(g).exists():
            notes.append("stopping after its current run")
        w = waiting_file(g)
        if w.exists():
            notes.append("WAITING, GPU busy with: " + w.read_text().split("  ", 1)[-1])
        return f"{k} (pid {lw[k]})" + (f" [{'; '.join(notes)}]" if notes else "")
    print("workers: " + (", ".join(_wnote(k) for k in sorted(lw)) if lw else "none running")
          + ("   [stop requested: all workers stop after their current job]"
             if STOP_FILE.exists() else ""))

    durs = {}
    for j in JOBS:
        s = st.get(j["id"], {})
        if s.get("state") == "done" and not s.get("found_on_disk") and s.get("seconds"):
            durs.setdefault((j["arch"], j["kind"], s.get("gpu", "-")), []).append(s["seconds"])
    allfed = [x for (a, k, g), v in durs.items() if k != "diag" for x in v]

    def est(j):
        v = [x for (a, k, g), xs in durs.items()
             if a == j["arch"] and k == j["kind"] for x in xs]
        if v:
            return sum(v) / len(v)
        if j["kind"] != "diag" and allfed:
            return sum(allfed) / len(allfed)
        return None

    eta, unknown = 0.0, 0
    tier_names = {0: "solve-only diagnostics",
                  1: "hardware floor + extra seeds (core comparison)",
                  2: "VGG solved + sandwich", 3: "data placement (tier swap)",
                  4: "greedy-allocation baseline",
                  5: "CORRECTED PARTITION: core + random-width control + floor",
                  6: "CORRECTED PARTITION: sandwich x allocation + init trap",
                  7: "CORRECTED PARTITION: greedy baselines",
                  8: "Exp 1: triangular nesting pilot (old split = tier-correlated label skew; corrected)",
                  9: "Exp 2: kappa_L 0.125 under sandwich, corrected partition"}
    for t in sorted({j["tier"] for j in JOBS}):
        tj = [j for j in JOBS if j["tier"] == t]
        nd = sum(st.get(j["id"], {}).get("state") == "done" for j in tj)
        print(f"\nTier {t} -- {tier_names.get(t, '')}  ({nd}/{len(tj)} done)")
        for j in tj:
            s = st.get(j["id"], {})
            state = s.get("state", "pending")
            reason = blocked_reason(j)
            if reason and state != "done":
                state = "blocked"
            if state == "running" and not pid_alive(s.get("worker", 0)):
                state = "interrupted"
            extra = ""
            if state == "done":
                extra = ("already on disk" if s.get("found_on_disk")
                         else f"{_hours(s.get('seconds'))}  [{s.get('gpu', '-')}]")
            elif state == "running":
                started = datetime.strptime(s["started"], "%Y-%m-%d %H:%M:%S")
                extra = (f"{(datetime.now() - started).total_seconds()/3600:.2f} h so far"
                         f"  [{s.get('gpu', '-')}]")
            elif state == "failed":
                extra = (f"{s.get('error')}, attempt {s.get('attempts')}/{MAX_ATTEMPTS}"
                         f" -- {Path(s.get('log', '')).name}")
            elif state == "blocked":
                extra = reason
            if state in ("pending", "interrupted", "running") or \
                    (state == "failed" and s.get("attempts", 0) < MAX_ATTEMPTS):
                e = est(j)
                if e is None:
                    unknown += 1
                else:
                    eta += e
            print(f"  {state:<11} {j['id']:<26} {extra}")

    print("\nmeasured run time:")
    if not durs:
        print("  nothing finished yet")
    for (a, k, g), v in sorted(durs.items()):
        print(f"  {a:<6} {k:<8} {g:<5} {sum(v)/len(v)/3600:.2f} h average over {len(v)}")
    if eta or unknown:
        n = max(1, len(lw))
        print(f"\nremaining (not blocked): ~{eta/3600:.1f} GPU-h"
              f"  = ~{eta/3600/n:.1f} h wall-clock on {n} worker(s)"
              f"{f' + {unknown} job(s) with no estimate yet' if unknown else ''}")


def cmd_list() -> None:
    for j in JOBS:
        r = blocked_reason(j)
        print(f"  tier {j['tier']}  {j['id']:<26} {j['desc']}{'   [BLOCKED]' if r else ''}")


def cmd_start(a) -> None:
    lw = live_workers()
    me = wlabel(a.gpu) if a.gpu is not None else "single"
    if me in lw or (a.gpu is None and lw) or (a.gpu is not None and "single" in lw):
        print(f"Already running: {lw}.")
        return
    if STOP_FILE.exists() and not lw:
        STOP_FILE.unlink()
    LOG_DIR.mkdir(exist_ok=True)
    args = [sys.executable, "-u", str(Path(__file__).resolve()), "run"]
    if a.gpu is not None:
        args += ["--gpu", str(a.gpu)]
    if a.tiers:
        args += ["--tiers", a.tiers]
    if a.seeds:
        args += ["--seeds", a.seeds]
    if a.only:
        args += ["--only", *a.only]
    if a.retry_failed:
        args += ["--retry-failed"]
    if a.no_yield:
        args += ["--no-yield"]
    args += ["--timeout-hours", str(a.timeout_hours)]
    out = LOG_DIR / f"worker_{me}_stdout.log"
    with open(out, "a") as fh:
        p = subprocess.Popen(args, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL,
                             **popen_kwargs(detached_console=True))
    time.sleep(3)
    if p.poll() is not None:
        print(f"The worker exited immediately -- see {out.relative_to(HERE)}")
        return
    print(f"Worker {me} started in the background (pid {p.pid}).")
    print("  status:  python run_queue.py status")
    g = f" --gpu {a.gpu}" if a.gpu is not None else ""
    print(f"  stop:    python run_queue.py stop{g}        (after the current run)")
    print(f"           python run_queue.py stop --now{g}  (immediately)")


def cmd_stop(a) -> None:
    lw = live_workers()
    if a.gpu is not None:
        k = wlabel(a.gpu)
        if k not in lw:
            print(f"No worker is running on GPU {a.gpu}. Running: {lw or 'none'}")
            stop_file(a.gpu).unlink(missing_ok=True)
            return
        lw = {k: lw[k]}
    if not lw:
        print("No worker is running.")
        if STOP_FILE.exists():
            STOP_FILE.unlink()
        return
    if a.now:
        if IS_WIN:
            # TerminateProcess cannot be caught, so the worker cannot clean up:
            # kill each worker together with its job tree, then record it here.
            for pid in lw.values():
                kill_tree(pid)
            st = load_state()
            for jid, s in st.items():
                if s.get("state") == "running" and s.get("worker") in lw.values():
                    update(jid, state="interrupted", finished=now())
                    release_claim(jid)
        else:
            # Signal every worker at once; each kills its own job, records it
            # as interrupted and exits. Escalate only if one does not.
            for pid in lw.values():
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            t_end = time.time() + 45
            while time.time() < t_end and any(pid_alive(p) for p in lw.values()):
                time.sleep(0.5)
            st = load_state()
            for label, pid in lw.items():
                if not pid_alive(pid):
                    continue
                kill_tree(pid)
                for jid, s in st.items():
                    if s.get("state") == "running" and s.get("worker") == pid:
                        if s.get("pid"):
                            kill_tree(s["pid"])
                        update(jid, state="interrupted", finished=now())
                        release_claim(jid)
        for label, pid in lw.items():
            print(f"Stopped {label} (pid {pid}); its current run restarts from "
                  f"round 1 next time.")
        for p in STATE_DIR.glob("worker*.pid"):
            try:
                if not pid_alive(int(p.read_text().strip())):
                    p.unlink()
            except (ValueError, OSError):
                pass
    else:
        STATE_DIR.mkdir(exist_ok=True)
        if a.gpu is not None:
            stop_file(a.gpu).write_text(now())
        else:
            STOP_FILE.write_text(now())
        running = [f"{k} [{v.get('gpu', '-')}]" for k, v in load_state().items()
                   if v.get("state") == "running" and v.get("worker") in lw.values()]
        print(f"Worker(s) {list(lw)} will stop after the current run"
              f"{': ' + ', '.join(running) if running else ''}. "
              f"Other workers keep going.")


def cmd_log(a) -> None:
    st = load_state()
    jid = a.job
    if not jid:
        running = [k for k, v in st.items() if v.get("state") == "running"]
        recent = sorted(((v.get("started", ""), k) for k, v in st.items() if v.get("started")))
        jid = running[0] if running else (recent[-1][1] if recent else None)
    if not jid:
        print("No job has run yet.")
        return
    p = job_log(jid)
    if not p.exists():
        print(f"No log for {jid}.")
        return
    lines = p.read_text(errors="ignore").splitlines()
    print(f"--- {p.relative_to(HERE)} (last {a.n} lines) ---")
    print("\n".join(lines[-a.n:]))


def cmd_reset(a) -> None:
    bad = [j for j in a.jobs if j not in BY_ID]
    for j in bad:
        print(f"unknown job {j}")
    ok = [j for j in a.jobs if j in BY_ID]
    reset_jobs(ok)
    for j in ok:
        release_claim(j)
        print(f"reset {j}")


def cmd_smoke(a) -> None:
    lw = live_workers()
    if lw and a.gpu is None:
        print(f"Stop the workers first -- a smoke test would share a GPU with them: {lw}")
        return
    pin_structures(a.gpu)            # admm smoke jobs need the pinned structures
    if a.job == "all":
        seen, picks = set(), []
        for j in JOBS:
            key = (j["kind"], j.get("cond"), j.get("alloc"), j.get("sandwich"), bool(j.get("env")),
                   j.get("kappa_low"))
            if j["kind"] in ("diag", "blocked", "cmd") or blocked_reason(j) or key in seen:
                continue
            seen.add(key)
            picks.append(j["id"])
    else:
        picks = [a.job]
    for jid in picks:
        print(f"\n{'#' * 78}\n# SMOKE {jid} on {wlabel(a.gpu) or 'default GPU'}\n{'#' * 78}",
              flush=True)
        rc = subprocess.call([sys.executable, "-u", str(Path(__file__).resolve()),
                              "_exec", jid, "--smoke"], cwd=HERE, env=child_env(a.gpu))
        if a.gpu is None:
            ray_stop()
        print(f"# SMOKE {jid}: {'OK' if rc == 0 else f'FAILED (exit {rc})'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable experiment queue",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def add_sel(p):
        p.add_argument("--gpu", type=int, default=None,
                       help="pin this worker to one GPU (multi-GPU mode)")
        p.add_argument("--tiers", help="comma-separated, e.g. 1,2,3")
        p.add_argument("--seeds", help="comma-separated training seeds this worker takes, "
                                       "e.g. 314,2718 (keeps each seed's pairs on one GPU type)")
        p.add_argument("--only", nargs="+", help="job ids")
        p.add_argument("--retry-failed", action="store_true")
        p.add_argument("--timeout-hours", type=float, default=DEFAULT_TIMEOUT_H)
        p.add_argument("--no-yield", action="store_true",
                       help="start runs even when another program is using the GPU")

    add_sel(sub.add_parser("start"))
    add_sel(sub.add_parser("run"))
    sub.add_parser("status")
    sub.add_parser("list")
    p = sub.add_parser("stop"); p.add_argument("--now", action="store_true")
    p.add_argument("--gpu", type=int, default=None, help="stop only this GPU's worker")
    p = sub.add_parser("log"); p.add_argument("job", nargs="?"); p.add_argument("-n", type=int, default=40)
    p = sub.add_parser("reset"); p.add_argument("jobs", nargs="+")
    p = sub.add_parser("smoke"); p.add_argument("job")
    p.add_argument("--gpu", type=int, default=None)
    p = sub.add_parser("_exec"); p.add_argument("job"); p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.cmd == "_exec":
        sys.exit(child_exec(a.job, smoke=a.smoke))
    if a.cmd == "run":
        tiers = [int(x) for x in a.tiers.split(",")] if a.tiers else None
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
        worker(tiers, a.only, a.retry_failed, a.timeout_hours, a.gpu,
               yield_gpu=not a.no_yield, seeds=seeds)
    elif a.cmd == "start":
        cmd_start(a)
    elif a.cmd == "stop":
        cmd_stop(a)
    elif a.cmd == "list":
        cmd_list()
    elif a.cmd == "log":
        cmd_log(a)
    elif a.cmd == "reset":
        cmd_reset(a)
    elif a.cmd == "smoke":
        cmd_smoke(a)
    else:
        cmd_status()


if __name__ == "__main__":      # required on Windows (spawn, not fork)
    main()
