"""
run_revision.py — examiner-revision runs. Put this beside run_resnet_study.py.

Touches NOTHING in the existing pipeline. Proxy control is done by wrapping
local_fixes.build_datasets_v2 at import time, so run_resnet_study.run() is
used exactly as it already is.

    python run_revision.py probe            # DO THIS FIRST — timing + proxy size
    python run_revision.py repeats          # 8 identical runs -> repeatability floor
    python run_revision.py seeds            # core conditions, seeds 7 and 99
    python run_revision.py proxy            # proxy size sweep + one skewed proxy
    python run_revision.py parts            # extra Dirichlet draws, multi-seed
    python run_revision.py all              # everything, in priority order

Every command skips work whose CSV already exists, so it is safe to re-run
after a crash. Priority order if you run out of time: repeats > proxy > seeds
> parts.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

import local_fixes as lf
import run_local_study as rls
import run_resnet_study as R

# ── proxy control ──────────────────────────────────────────────────────────
# Set before calling R.run(). None = untouched default.
PROXY_N = None        # int: keep only this many proxy examples
PROXY_CLASSES = None  # list[int]: keep only these labels (distribution shift)

_orig_build = lf.build_datasets_v2


def _labels_of(ds):
    """Best-effort label vector for a torchvision dataset or Subset."""
    if hasattr(ds, "targets"):
        return np.asarray(ds.targets)
    if hasattr(ds, "dataset") and hasattr(ds.dataset, "targets"):
        base = np.asarray(ds.dataset.targets)
        return base[np.asarray(ds.indices)]
    return np.asarray([int(y) for _, y in ds])


def _patched_build(partition_seed):
    client_ds, test_ds, proxy = _orig_build(partition_seed)
    if PROXY_CLASSES is not None:
        lab = _labels_of(proxy)
        keep = np.flatnonzero(np.isin(lab, PROXY_CLASSES))
        proxy = torch.utils.data.Subset(proxy, keep.tolist())
        print(f"[proxy] class-restricted to {PROXY_CLASSES} -> {len(proxy)}")
    if PROXY_N is not None and PROXY_N < len(proxy):
        g = np.random.RandomState(0)
        keep = g.choice(len(proxy), PROXY_N, replace=False)
        proxy = torch.utils.data.Subset(proxy, keep.tolist())
        print(f"[proxy] subsampled to {len(proxy)}")
    return client_ds, test_ds, proxy


lf.build_datasets_v2 = _patched_build


# ── helpers ────────────────────────────────────────────────────────────────

def _do(tag, seed, cond="BEFLearn", **kw):
    """Run one (tag, seed) unless its CSV already exists. Never raises."""
    if os.path.exists(rls.run_csv_path(tag, seed)):
        print(f"[skip] {tag}/{seed}", flush=True)
        return
    t0 = time.time()
    try:
        rd = R.run(cond, seed, tag=tag, **kw)
        rls.save_run(tag, seed, rd)
        rls.merge_all()
        print(f"[done] {tag}/{seed} {(time.time()-t0)/60:.1f} min", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"[fail] {tag}/{seed}", flush=True)


def _reset_proxy():
    global PROXY_N, PROXY_CLASSES
    PROXY_N, PROXY_CLASSES = None, None


# ── 0. probe: measure before committing ────────────────────────────────────

def cmd_probe():
    """Prints default proxy size and times ONE run. Read this before
    launching anything long."""
    _, _, proxy = _orig_build(42)
    print(f"[probe] default proxy size = {len(proxy)}")
    lab = _labels_of(proxy)
    print(f"[probe] proxy class counts  = {np.bincount(lab).tolist()}")
    t0 = time.time()
    R.run("BEFLearn", 42, tag="RN-probe")
    mins = (time.time() - t0) / 60
    print(f"[probe] ONE RUN = {mins:.1f} min")
    print(f"[probe] repeats(8)={8*mins/60:.1f} h  seeds(12)={12*mins/60:.1f} h "
          f"proxy(5)={5*mins/60:.1f} h  parts(6)={6*mins/60:.1f} h")
    print(f"[probe] TOTAL for 'all' = {31*mins/60:.1f} h")


# ── 1. repeatability distribution (examiner A, p54) ────────────────────────
# The thesis floor rests on ONE pair. Eight identical runs give a
# distribution instead of a single difference.

N_REPEATS = 8


def cmd_repeats():
    _reset_proxy()
    for i in range(1, N_REPEATS + 1):
        _do(f"RN-rep{i:02d}", 42)
    print("[repeats] use SD across these as the nondeterminism bound", flush=True)


# ── 2. extra seeds on the core comparisons (examiner A, p54) ───────────────

EXTRA_SEEDS = [7, 99]


def cmd_seeds():
    _reset_proxy()
    for cond in R.CORE:
        for seed in EXTRA_SEEDS:
            _do(f"RN-{cond}", seed, cond=cond)


# ── 3. proxy sensitivity (BOTH reviewers) ──────────────────────────────────
# Sizes are fractions of whatever probe reported. Edit after probing.

PROXY_SIZES = [100, 250, 500, 1000]
SKEW_CLASSES = [0, 1, 2, 3, 4]      # half of CIFAR-10 -> distribution mismatch


def cmd_proxy():
    global PROXY_N, PROXY_CLASSES
    for n in PROXY_SIZES:
        _reset_proxy()
        PROXY_N = n
        _do(f"RN-BEFLearn-proxy{n}", 42)
    _reset_proxy()
    PROXY_CLASSES = SKEW_CLASSES
    _do("RN-BEFLearn-proxyskew", 42)
    _reset_proxy()
    print("[proxy] compare accuracy and tier accuracy against RN-BEFLearn/42",
          flush=True)


# ── 4. extra Dirichlet draws with seeds (examiner A, p48) ──────────────────

PARTITIONS = [7, 2026, 555]


def cmd_parts():
    _reset_proxy()
    for ps in PARTITIONS:
        for seed in [42, 123]:
            _do(f"RN-BEFLearn-part{ps}", seed, partition_seed=ps)


# ── dispatch ───────────────────────────────────────────────────────────────

CMDS = {"probe": cmd_probe, "repeats": cmd_repeats, "seeds": cmd_seeds,
        "proxy": cmd_proxy, "parts": cmd_parts}


def cmd_all():
    for name in ("repeats", "proxy", "seeds", "parts"):
        print(f"\n{'='*78}\n== {name.upper()}\n{'='*78}", flush=True)
        CMDS[name]()


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if c == "all":
        cmd_all()
    elif c in CMDS:
        CMDS[c]()
    else:
        print(__doc__)
