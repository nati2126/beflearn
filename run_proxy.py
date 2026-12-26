"""Proxy-set sensitivity sweep, VGG.

Patches lb.build_datasets_with_proxy, which is what run_experiment_local
actually calls. The proxy is held out pre-partition, so shrinking it leaves
every client's training data untouched — only the saliency scoring changes.
"""
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import local_beflearn as lb
import run_local_study as rls

COND, SEED = "BEFLearn-noCAA", 42
SIZES = [100, 250]
SKEW = [0, 1, 2, 3, 4]

PROXY_N = None
PROXY_CLASSES = None
_orig = lb.build_datasets_with_proxy


def _labels(ds):
    for a in ("targets", "labels", "y", "tl"):
        if hasattr(ds, a):
            return np.asarray(getattr(ds, a))
    return np.asarray([int(y) for _, y in ds])


def _patched(*a, **kw):
    cds, fe, pl = _orig(*a, **kw)
    base = pl.dataset
    print(f"[proxy] PATCH ACTIVE, default size {len(base)}", flush=True)
    idx = np.arange(len(base))
    if PROXY_CLASSES is not None:
        idx = idx[np.isin(_labels(base)[idx], PROXY_CLASSES)]
    if PROXY_N is not None and PROXY_N < len(idx):
        idx = np.random.RandomState(0).choice(idx, PROXY_N, replace=False)
    if len(idx) < len(base):
        pl = DataLoader(Subset(base, sorted(idx.tolist())),
                        batch_size=pl.batch_size, shuffle=True,
                        num_workers=getattr(pl, "num_workers", 0))
    print(f"[proxy] USING {len(pl.dataset)} examples", flush=True)
    return cds, fe, pl


lb.build_datasets_with_proxy = _patched


def go(tag):
    if rls.run_done(tag, SEED):
        print(f"[skip] {tag}", flush=True); return
    t0 = time.time()
    try:
        rd = lb.run_experiment_local(COND, SEED)
        rls.save_run(tag, SEED, rd); rls.merge_all()
        print(f"[done] {tag} {(time.time()-t0)/60:.1f} min", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
        print(f"[fail] {tag}", flush=True)


for n in SIZES:
    PROXY_N, PROXY_CLASSES = n, None
    go(f"BEFLearn-noCAA-proxy{n}")
PROXY_N, PROXY_CLASSES = None, SKEW
go("BEFLearn-noCAA-proxyskew")
