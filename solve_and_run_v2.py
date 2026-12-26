from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import heterofl_vgg11bn_kaggle as het
import local_fixes as lf

ARCHS = ("vgg", "resnet")
SOLVERS = ("admm", "path", "shadow")


def backend(arch: str):
    """Return (module, model_factory) for the requested architecture."""
    if arch == "resnet":
        import resnet_beflearn as rb
        return rb, lambda: rb.HeteroResNet(1.0)
    elif arch == "vgg":
        import vgg_groups as vg
        return vg, lambda: het.HeteroVGG(1.0)
    raise ValueError(arch)


def structure_file(solver: str, arch: str) -> str:
    return f"structure_{solver}_{arch}.json"


def solve(solver: str, arch: str, seed: int, partition_seed: int = 42,
          iters: int = 60, verbose: bool = True, tier_weights=None,
          out_path=None, neutralise_residual_gamma: bool = True,
          kappa_low: float = 0.25) -> dict:
    """out_path: where the structure JSON goes (default: the live
    structure_<solver>_<arch>.json). Diagnostics pass their own path so the
    pinned structure is never touched. tier_weights and
    neutralise_residual_gamma go to admm_structure (admm solver only)."""
    mod, make = backend(arch)
    het.SEED = seed
    het.set_seed(seed)
    _, _, proxy = lf.build_datasets_v2(partition_seed)
    model = make().to(lf.DEVICE)
    groups = mod.dependency_groups(model)
    caps = [g.width for g in groups]
    B = {"low": mod.param_count(mod.uniform_vector(kappa_low)),
         "mid": mod.param_count(mod.uniform_vector(0.50))}

    print("#" * 78)
    print(f"#  SOLVE  arch={arch} solver={solver} seed={seed}")
    print(f"#  groups={len(groups)}  budgets L={B['low']:,}  M={B['mid']:,}")
    print("#" * 78)
    t0 = time.time()

    if solver == "admm":
        import admm_solver as ad
        _hooks = {"rb": mod, "param_count": mod.param_count,
                  "uniform_vector": mod.uniform_vector,
                  "score_ctx": mod.score_ctx,
                  # ResNet has no gated_forward of its own: admm_solver's is it
                  "gated_forward": getattr(mod, "gated_forward", ad.gated_forward)}
        saved = {n: getattr(ad, n) for n in _hooks if hasattr(ad, n)}
        for n, v in _hooks.items():
            setattr(ad, n, v)

        _project = ad.project
        saved["project"] = _project
        _floor = mod.GROUP_FLOOR

        if arch == "vgg":
            _pc, _r = mod.param_count, 4.0

            def _project_arch(v, budgets, caps, floor=_floor,
                              ratio_bound=_r, n_coupled=None,
                              fill_budget=True):
                G = len(v)
                gain = [2.0 * np.asarray(x, float) - 1.0 for x in v]
                order = [np.argsort(-x) for x in gain]
                srt = [gain[i][order[i]] for i in range(G)]
                k = [min(floor, caps[i]) for i in range(G)]
                out, base = {}, _pc(k)

                def ok(i):
                    """Algorithm 3.1 step 3(b): no layer wider than r times
                    either neighbour."""
                    n = k[i] + 1
                    if i > 0 and n > ratio_bound * k[i - 1]:
                        return False
                    if i + 1 < G and n > ratio_bound * k[i + 1]:
                        return False
                    return True

                for tier, B in sorted(budgets.items(), key=lambda kv: kv[1]):
                    while True:
                        best, bg = -np.inf, -1
                        for gi in range(G):
                            if k[gi] + 1 > caps[gi] or not ok(gi):
                                continue
                            c = _pc(k[:gi] + [k[gi] + 1] + k[gi + 1:]) - _pc(k)
                            if c <= 0:
                                continue
                            r_ = srt[gi][k[gi]] / c
                            if (not fill_budget) and srt[gi][k[gi]] <= 0:
                                continue
                            if r_ > best:
                                best, bg = r_, gi
                        if bg < 0:
                            break
                        k[bg] += 1
                        if _pc(k) > B:
                            k[bg] -= 1
                            break
                    masks = []
                    for gi in range(G):
                        m = np.zeros(caps[gi], dtype=np.float32)
                        m[order[gi][:k[gi]]] = 1.0
                        masks.append(m)
                    out[tier] = {"quota": list(k), "mask": masks,
                                 "cost": _pc(k)}
                names = [t for t, _ in sorted(budgets.items(),
                                              key=lambda kv: kv[1])]
                for x_, y_ in zip(names, names[1:]):
                    assert all(p_ <= q_ for p_, q_ in
                               zip(out[x_]["quota"], out[y_]["quota"])), \
                        "nesting broken in projection"
                    for ma, mb in zip(out[x_]["mask"], out[y_]["mask"]):
                        assert np.all(ma <= mb), "mask nesting broken"
                return out
        else:
            _ncoup, _rbound = 4, mod.FREE_TO_COUPLED_MAX

            def _project_arch(v, budgets, caps, floor=_floor,
                              ratio_bound=_rbound, n_coupled=_ncoup,
                              fill_budget=True):
                return _project(v, budgets, caps, floor=floor,
                                ratio_bound=ratio_bound, n_coupled=n_coupled,
                                fill_budget=fill_budget)

        ad.project = _project_arch
        r = ad.admm_structure(model, proxy, lf.DEVICE, budgets=B,
                              rho=1e-3, rho_mult=1.15, rho_max=1.0,
                              lr_gate=1e-2, lr_w=0.0,
                              iters=iters, inner_batches=24, verbose=verbose,
                              tier_weights=tier_weights,
                              neutralise_residual_gamma=neutralise_residual_gamma)
        k = {t: list(r["z"][t]["quota"]) for t in ("low", "mid")}
        h = r["history"]
        extra = {"residual_first": h[0]["residual"],
                 "residual_last": h[-1]["residual"],
                 "binary_frac": h[-1].get("binary_frac"),
                 "grey_frac": h[-1].get("grey_frac"),
                 "ce_first": h[0]["ce"], "ce_last": h[-1]["ce"],
                 "iters": len(h)}
        for n, v in saved.items():
            setattr(ad, n, v)

    elif solver == "path":
        from lagrangian_solver import certify, primal_path
        sc = mod.group_snip_scores(model, proxy, lf.DEVICE,
                                   neutralise_residual_gamma=True)
        r = primal_path(sc, B, caps=caps)
        k = {t: list(v) for t, v in r["quotas"].items()}
        c = certify(sc, k["low"], B["low"], caps=caps)
        extra = {"duality_gap": c["gap"], "lambda": c["lambda"],
                 "binding": r["binding"]}

    elif solver == "shadow":
        import admm_solver as ad
        import shadow_solver as ss
        _ah = {"rb": mod, "param_count": mod.param_count,
               "uniform_vector": mod.uniform_vector,
               "score_ctx": mod.score_ctx,
               "gated_forward": mod.gated_forward}
        _sh = {"rb": mod, "param_count": mod.param_count,
               "uniform_vector": mod.uniform_vector,
               "gated_forward": mod.gated_forward}
        saved_a = {n: getattr(ad, n) for n in _ah if hasattr(ad, n)}
        saved_s = {n: getattr(ss, n) for n in _sh if hasattr(ss, n)}
        for n, v in _ah.items():
            setattr(ad, n, v)
        for n, v in _sh.items():
            setattr(ss, n, v)
        ds = proxy.dataset
        idx = np.random.RandomState(0).permutation(len(ds))
        tr = DataLoader(Subset(ds, idx[:1500].tolist()), batch_size=64,
                        shuffle=True)
        ho = DataLoader(Subset(ds, idx[1500:].tolist()), batch_size=64)
        r = ss.learn_structure(model, tr, ho, lf.DEVICE, budgets=B,
                               iters=iters, inner_batches=24,
                               lr_s=5e-2, lr_w=0.0, verbose=verbose)
        fam = r["best"]["family"]
        k = {t: list(fam[t]["quota"]) for t in ("low", "mid")}
        extra = {"best_iter": r["best"]["iter"],
                 "holdout_best": r["best"]["holdout"],
                 "lambda_low": fam["low"]["lambda"]}
        for n, v in saved_a.items():
            setattr(ad, n, v)
        for n, v in saved_s.items():
            setattr(ss, n, v)
    else:
        raise ValueError(solver)

    kH = mod.uniform_vector(1.0)
    for t in ("low", "mid"):
        assert mod.param_count(k[t]) <= B[t], \
            f"{t} infeasible: {mod.param_count(k[t]):,} > {B[t]:,}"
    assert all(a <= b <= c for a, b, c in zip(k["low"], k["mid"], kH)), \
        "solver returned a non-nested family"

    out = {"solver": solver, "arch": arch, "seed": seed,
           "low": k["low"], "mid": k["mid"],
           "cost_low": mod.param_count(k["low"]),
           "cost_mid": mod.param_count(k["mid"]),
           "budget_low": B["low"], "budget_mid": B["mid"],
           "n_groups": len(groups), "seconds": time.time() - t0, **extra}
    if tier_weights is not None:
        out["tier_weights"] = tier_weights
    if not neutralise_residual_gamma:
        out["neutralise_residual_gamma"] = False
    if kappa_low != 0.25:
        out["kappa_low"] = kappa_low
    dest = out_path or structure_file(solver, arch)
    json.dump(out, open(dest, "w"), indent=1)

    names = [g.name for g in groups]
    uL, uM = mod.uniform_vector(kappa_low), mod.uniform_vector(0.50)
    print(f"\n  {'group':<12}{'fixed L':>9}{'solved L':>10}"
          f"{'fixed M':>9}{'solved M':>10}")
    for i, nm in enumerate(names):
        print(f"  {nm:<12}{uL[i]:>9}{k['low'][i]:>10}"
              f"{uM[i]:>9}{k['mid'][i]:>10}")
    for t in ("low", "mid"):
        c, b = out[f"cost_{t}"], B[t]
        print(f"  {t}: {c:,} / {b:,} ({100*c/b:.2f}% of budget, "
              f"{c*4/1024**2:.2f} MB)")
    print(f"  nesting L <= M <= H: PASS (asserted)")
    print(f"  saved -> {dest}  ({out['seconds']:.0f}s)")
    return out


def run(solver: str, arch: str, seed: int, sandwich: bool = False,
        rounds=None, partition_seed: int = 42):
    import run_local_study as rls

    sf = structure_file(solver, arch)
    if not os.path.exists(sf):
        raise SystemExit(f"[run] {sf} missing — solve first")
    q = json.load(open(sf))
    W = {"low": q["low"], "mid": q["mid"]}

    prefix = "RN" if arch == "resnet" else "VG"
    cond = "Sandwich" if sandwich else "BEFLearn"
    tag = f"{prefix}-{cond}-{solver}"
    if os.path.exists(rls.run_csv_path(tag, seed)):
        print(f"[skip] {tag}/seed{seed} already on disk")
        return

    t0 = time.time()
    if arch == "resnet":
        import run_resnet_study as rrs
        rd = rrs.run(cond, seed, alloc=solver, num_rounds=rounds,
                     partition_seed=partition_seed, tag=tag)
    else:
        rd = run_vgg_solved(cond, seed, W, rounds, partition_seed, tag)

    rls.save_run(tag, seed, rd)
    rls.merge_all()
    ev = [e for e in rd if "tier_acc" in e]
    if ev:
        ta = ev[-1]["tier_acc"]
        print(f"\n[{tag}/seed{seed}] global {ev[-1]['accuracy']*100:.2f}%  "
              f"Low {ta['low']*100:.2f}%  Mid {ta['mid']*100:.2f}%  "
              f"JFI {ev[-1].get('jfi', float('nan')):.3f}")
    print(f"[done] {(time.time()-t0)/60:.1f} min")


def run_vgg_solved(cond: str, seed: int, W: dict, rounds, partition_seed: int,
                   tag: str):
    """Federated VGG run under a solved width vector. Reuses the non-uniform
    machinery of nonuniform_budget, which already instantiates VGGCustom at
    arbitrary per-layer widths; only the quotas are replaced."""
    import nonuniform_budget as nub

    orig = nub.nested_nonuniform_quotas
    nub.nested_nonuniform_quotas = lambda scores: {
        "low": list(W["low"]), "mid": list(W["mid"]),
        "high": list(nub.VGG11_BASE),
        "budgets": {"low": 0, "mid": 0},
        "achieved": {"low": 0, "mid": 0, "high": 0}}
    try:
        print(f"[widths] low={W['low']}")
        print(f"[widths] mid={W['mid']}")
        return nub.run_experiment_nu("BEFLearn-NU", seed, num_rounds=rounds,
                                     partition_seed=partition_seed,
                                     sandwich=(cond == "Sandwich"), tag=tag)
    finally:
        nub.nested_nonuniform_quotas = orig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", choices=SOLVERS)
    ap.add_argument("seed", type=int, nargs="?", default=42)
    ap.add_argument("--arch", choices=ARCHS, default="resnet")
    ap.add_argument("--sandwich", action="store_true")
    ap.add_argument("--solve-only", action="store_true")
    ap.add_argument("--run-only", action="store_true")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--partition-seed", type=int, default=42)
    a = ap.parse_args()

    if not a.run_only:
        solve(a.solver, a.arch, a.seed, a.partition_seed, iters=a.iters)
    if not a.solve_only:
        run(a.solver, a.arch, a.seed, sandwich=a.sandwich, rounds=a.rounds,
            partition_seed=a.partition_seed)
