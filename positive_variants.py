import sys
from typing import Dict, List

import numpy as np
import torch

import local_beflearn as lb
import local_fixes as lf
import nonuniform_budget as nu


def tempered_aggregate(global_sd, client_params, use_gamma,
                       gamma_max=lb.GAMMA_MAX, alpha: float = 0.5):
    """Containment average with client weight n_i^alpha (gamma disabled)."""
    gkeys = list(global_sd.keys())
    num = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    den = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    cnt = {k: torch.zeros_like(v) for k, v in global_sd.items()}

    for params, n in client_params:
        w = float(n) ** alpha
        for gi, gkey in enumerate(gkeys):
            if gi >= len(params):
                continue
            sub = torch.as_tensor(np.asarray(params[gi])).float()
            gval = global_sd[gkey]
            slc = tuple(slice(0, min(sub.shape[d], gval.shape[d]))
                        if d < sub.ndim else slice(None)
                        for d in range(gval.ndim))
            num[gkey][slc] += w * sub
            den[gkey][slc] += w
            cnt[gkey][slc] += 1.0

    new_sd, tot, cov = {}, 0, 0
    for k, prev in global_sd.items():
        d = den[k]
        new_sd[k] = torch.where(d > 0, num[k] / d.clamp(min=1e-12), prev)
        tot += prev.numel()
        cov += int((cnt[k] > 0).sum().item())
    stats = {"gamma_on": 0.0, "gamma_frac_gt1": 0.0, "gamma_mean": 1.0,
             "gamma_max": 1.0, "coverage_frac": cov / max(tot, 1)}
    return new_sd, stats


def run_tempered(alpha: float, seed: int, num_rounds=None,
                 partition_seed: int = 42):
    orig_agg, orig_ckpt = lb.containment_caa_aggregate, lf.ckpt_path
    tag = f"a{alpha}".replace(".", "")

    def patched(global_sd, client_params, use_gamma, gamma_max=lb.GAMMA_MAX):
        return tempered_aggregate(global_sd, client_params, use_gamma,
                                  gamma_max, alpha=alpha)

    lb.containment_caa_aggregate = patched
    lf.ckpt_path = lambda c, s, ps: orig_ckpt(f"{c}-temp{tag}", s, ps)
    try:
        print(f"[tempered] client weights n_i^{alpha} "
              f"(alpha=1 is the study rule; 0 is uniform)")
        return lf.run_experiment_v2("BEFLearn-noCAA", seed,
                                    num_rounds=num_rounds,
                                    partition_seed=partition_seed)
    finally:
        lb.containment_caa_aggregate = orig_agg
        lf.ckpt_path = orig_ckpt


def quotas_with_fracs(scores, fracs: Dict[str, float]):
    """nested_nonuniform_quotas with custom per-tier budget fractions."""
    uni = {t: [max(1, int(c * w)) for c in nu.VGG11_BASE]
           for t, w in fracs.items()}
    budgets = {t: nu.param_count(uni[t], *nu.CLS_DIMS[t]) for t in uni}
    kL = nu.allocate_quotas(scores, budgets["low"], nu.CLS_DIMS["low"][0])
    kM = nu.allocate_quotas(scores, budgets["mid"], nu.CLS_DIMS["mid"][0],
                            start=kL)
    kH = list(nu.VGG11_BASE)
    assert all(a <= b <= c for a, b, c in zip(kL, kM, kH)), "nesting violated"
    return {"low": kL, "mid": kM, "high": kH, "budgets": budgets,
            "achieved": {"low": nu.param_count(kL, *nu.CLS_DIMS["low"]),
                         "mid": nu.param_count(kM, *nu.CLS_DIMS["mid"]),
                         "high": nu.param_count(kH, *nu.CLS_DIMS["high"])}}


def run_nu_lowbudget(frac_low: float, seed: int, num_rounds=None,
                     partition_seed: int = 42):
    fracs = {"low": frac_low, "mid": 0.50, "high": 1.00}
    orig_q, orig_ckpt = nu.nested_nonuniform_quotas, lf.ckpt_path
    tag = f"low{str(frac_low).replace('.', '')}"
    nu.nested_nonuniform_quotas = lambda scores: quotas_with_fracs(scores, fracs)
    lf.ckpt_path = lambda c, s, ps: orig_ckpt(f"{c}-{tag}", s, ps)
    try:
        print(f"[nu-lowbudget] tier budgets {fracs} "
              f"(Low upload ~{36.72 * frac_low ** 2:.2f} MB nominal)")
        return nu.run_experiment_nu("BEFLearn-NU", seed,
                                    num_rounds=num_rounds,
                                    partition_seed=partition_seed)
    finally:
        nu.nested_nonuniform_quotas = orig_q
        lf.ckpt_path = orig_ckpt


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tempered"
    val = float(sys.argv[2]) if len(sys.argv) > 2 else (0.5 if mode == "tempered" else 0.125)
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    nr = (int(sys.argv[sys.argv.index("--rounds") + 1])
          if "--rounds" in sys.argv else None)
    rd = (run_tempered(val, seed, nr) if mode == "tempered"
          else run_nu_lowbudget(val, seed, nr))
    ev = [e for e in rd if "accuracy" in e]
    if ev:
        print("final:", {k: ev[-1].get(k) for k in ("accuracy", "tier_acc", "jfi")})
