from typing import List, Tuple

import numpy as np
import torch

import local_beflearn as lb
import local_fixes as lf

UNIFORM_G = 1.469


def caa_aggregate_control(global_sd, client_params, use_gamma,
                          gamma_max=lb.GAMMA_MAX, mode="uniform"):
    """Same containment average as lb.containment_caa_aggregate, with the
    delta-scaling replaced by the selected control scheme."""
    gkeys = list(global_sd.keys())
    num = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    den = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    cnt = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    n_clients = float(len(client_params))

    for params, n in client_params:
        for gi, gkey in enumerate(gkeys):
            if gi >= len(params):
                continue
            sub = torch.as_tensor(np.asarray(params[gi])).float()
            gval = global_sd[gkey]
            slc = tuple(slice(0, min(sub.shape[d], gval.shape[d]))
                        if d < sub.ndim else slice(None)
                        for d in range(gval.ndim))
            num[gkey][slc] += float(n) * sub
            den[gkey][slc] += float(n)
            cnt[gkey][slc] += 1.0

    def buf(k):
        return ("running_mean" in k or "running_var" in k
                or "num_batches_tracked" in k)

    graw = {}
    if mode == "relative":
        s, c = 0.0, 0
        for k in gkeys:
            if buf(k):
                continue
            g = torch.where(cnt[k] > 0,
                            torch.clamp(n_clients / cnt[k].clamp(min=1.0),
                                        max=gamma_max),
                            torch.ones_like(cnt[k]))
            graw[k] = g
            covered = cnt[k] > 0
            s += float(g[covered].sum().item())
            c += int(covered.sum().item())
        gnorm = s / max(c, 1)
    else:
        gnorm = 1.0

    new_sd, tot, cov, act = {}, 0, 0, 0
    gsum, gmax_seen = 0.0, 0.0
    for k, prev in global_sd.items():
        d = den[k]
        wbar = torch.where(d > 0, num[k] / d.clamp(min=1e-12), prev)
        if not buf(k):
            if mode == "uniform":
                gamma = torch.where(cnt[k] > 0,
                                    torch.full_like(cnt[k], UNIFORM_G),
                                    torch.ones_like(cnt[k]))
            elif mode == "relative":
                gamma = torch.where(cnt[k] > 0, graw[k] / gnorm,
                                    torch.ones_like(cnt[k]))
            else:
                raise ValueError(mode)
            new_sd[k] = prev + gamma * (wbar - prev)
        else:
            gamma = torch.ones_like(cnt[k])
            new_sd[k] = wbar
        covered = cnt[k] > 0
        tot += prev.numel()
        if not buf(k):
            cov += int(covered.sum().item())
            act += int(((gamma > 1.0001) & covered).sum().item())
            if covered.any():
                gsum += float(gamma[covered].sum().item())
                gmax_seen = max(gmax_seen, float(gamma[covered].max().item()))

    stats = {"gamma_on": 1.0,
             "gamma_frac_gt1": act / max(cov, 1),
             "gamma_mean": gsum / max(cov, 1),
             "gamma_max": gmax_seen,
             "coverage_frac": cov / max(tot, 1)}
    return new_sd, stats


def run_gamma_control(mode: str, seed: int, num_rounds=None,
                      partition_seed: int = 42):
    """Run BEFLearn machinery with the control aggregation. Patches are
    driver-side only and restored afterwards. Checkpoint gets a mode tag."""
    assert mode in ("uniform", "relative")
    orig_agg = lb.containment_caa_aggregate
    orig_ckpt = lf.ckpt_path

    def patched_agg(global_sd, client_params, use_gamma,
                    gamma_max=lb.GAMMA_MAX):
        return caa_aggregate_control(global_sd, client_params, use_gamma,
                                     gamma_max, mode=mode)

    def patched_ckpt(cond, s, ps):
        return orig_ckpt(f"{cond}-{mode}", s, ps)

    lb.containment_caa_aggregate = patched_agg
    lf.ckpt_path = patched_ckpt
    try:
        print(f"[gamma-control] mode={mode}")
        rd = lf.run_experiment_v2("BEFLearn", seed, num_rounds=num_rounds,
                                  partition_seed=partition_seed)
    finally:
        lb.containment_caa_aggregate = orig_agg
        lf.ckpt_path = orig_ckpt
    return rd


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "uniform"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    nr = (int(sys.argv[sys.argv.index("--rounds") + 1])
          if "--rounds" in sys.argv else None)
    rd = run_gamma_control(mode, seed, num_rounds=nr)
    evald = [e for e in rd if "accuracy" in e]
    if evald:
        print("final:", {k: evald[-1].get(k) for k in ("accuracy", "tier_acc")})
