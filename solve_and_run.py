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
import resnet_beflearn as rb
from resnet_beflearn import param_count, uniform_vector

SOLVERS = ("admm", "shadow", "path")


def structure_file(solver: str) -> str:
    return f"structure_{solver}.json"


def solve(solver: str, seed: int, partition_seed: int = 42,
          iters: int = 60, verbose: bool = True) -> dict:
    het.SEED = seed
    het.set_seed(seed)
    _, _, proxy = lf.build_datasets_v2(partition_seed)
    model = rb.HeteroResNet(1.0).to(lf.DEVICE)
    caps = [g.width for g in rb.dependency_groups(model)]
    B = {"low": param_count(uniform_vector(0.25)),
         "mid": param_count(uniform_vector(0.50))}

    print("#" * 78)
    print(f"#  SOLVE  solver={solver} seed={seed}  "
          f"budgets L={B['low']:,} M={B['mid']:,}")
    print("#" * 78)
    t0 = time.time()

    if solver == "path":
        from lagrangian_solver import certify, primal_path
        sc = rb.group_snip_scores(model, proxy, lf.DEVICE,
                                  neutralise_residual_gamma=True)
        r = primal_path(sc, B, caps=caps)
        k = {t: list(v) for t, v in r["quotas"].items()}
        c = certify(sc, k["low"], B["low"], caps=caps)
        extra = {"duality_gap": c["gap"], "lambda": c["lambda"],
                 "binding": r["binding"]}

    elif solver == "admm":
        import admm_solver as ad
        r = ad.admm_structure(model, proxy, lf.DEVICE, budgets=B,
                              rho=1e-3, rho_mult=1.15, rho_max=1.0,
                              lr_gate=1e-2, lr_w=0.0,
                              iters=iters, inner_batches=24, verbose=verbose)
        k = {t: list(r["z"][t]["quota"]) for t in ("low", "mid")}
        h = r["history"]
        extra = {"residual_first": h[0]["residual"],
                 "residual_last": h[-1]["residual"],
                 "binary_frac": h[-1].get("binary_frac"),
                 "grey_frac": h[-1].get("grey_frac"),
                 "ce_first": h[0]["ce"], "ce_last": h[-1]["ce"]}

    elif solver == "shadow":
        import shadow_solver as ss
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
        h = r["history"]
        extra = {"best_iter": r["best"]["iter"],
                 "holdout_best": r["best"]["holdout"],
                 "train_first": h[0]["train"], "train_last": h[-1]["train"],
                 "lambda_low": fam["low"]["lambda"]}
    else:
        raise ValueError(solver)

    kH = uniform_vector(1.0)
    for t in ("low", "mid"):
        assert param_count(k[t]) <= B[t], \
            f"{t} infeasible: {param_count(k[t]):,} > {B[t]:,}"
    assert all(a <= b <= c for a, b, c in zip(k["low"], k["mid"], kH)), \
        "solver returned a non-nested family"

    out = {"solver": solver, "seed": seed, "low": k["low"], "mid": k["mid"],
           "cost_low": param_count(k["low"]), "cost_mid": param_count(k["mid"]),
           "budget_low": B["low"], "budget_mid": B["mid"],
           "seconds": time.time() - t0, **extra}
    json.dump(out, open(structure_file(solver), "w"), indent=1)

    names = [g.name for g in rb.dependency_groups(model)]
    uL = uniform_vector(0.25)
    print(f"\n  {'group':<12}{'uniform L':>11}{'solved L':>10}{'solved M':>10}")
    for i, nm in enumerate(names):
        print(f"  {nm:<12}{uL[i]:>11}{k['low'][i]:>10}{k['mid'][i]:>10}")
    print(f"  Low  {out['cost_low']:,} / {B['low']:,} "
          f"({100*out['cost_low']/B['low']:.2f}% of budget, "
          f"{out['cost_low']*4/1024**2:.2f} MB)")
    print(f"  Mid  {out['cost_mid']:,} / {B['mid']:,} "
          f"({100*out['cost_mid']/B['mid']:.2f}%)")
    print(f"  nesting L <= M <= H: PASS (asserted)")
    print(f"  saved -> {structure_file(solver)}  ({out['seconds']:.0f}s)")
    return out


def run(solver: str, seed: int, sandwich: bool = False,
        rounds: int = None, partition_seed: int = 42):
    import run_local_study as rls
    import run_resnet_study as rrs

    if not os.path.exists(structure_file(solver)):
        raise SystemExit(f"[run] {structure_file(solver)} missing - solve first")

    cond = "Sandwich" if sandwich else "BEFLearn"
    tag = f"RN-{cond}-{solver}"
    if os.path.exists(rls.run_csv_path(tag, seed)):
        print(f"[skip] {tag}/seed{seed} already on disk")
        return
    t0 = time.time()
    rd = rrs.run(cond, seed, alloc=solver, num_rounds=rounds,
                 partition_seed=partition_seed, tag=tag)
    rls.save_run(tag, seed, rd)
    rls.merge_all()

    ev = [e for e in rd if "tier_acc" in e]
    if ev:
        last = ev[-1]
        ta = last["tier_acc"]
        print(f"\n[{tag}/seed{seed}] final global {last['accuracy']*100:.2f}%  "
              f"Low {ta['low']*100:.2f}%  Mid {ta['mid']*100:.2f}%  "
              f"JFI {last.get('jfi', float('nan')):.3f}")
    print(f"[done] {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", choices=SOLVERS)
    ap.add_argument("seed", type=int, nargs="?", default=42)
    ap.add_argument("--sandwich", action="store_true")
    ap.add_argument("--solve-only", action="store_true")
    ap.add_argument("--run-only", action="store_true")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--partition-seed", type=int, default=42)
    a = ap.parse_args()

    if not a.run_only:
        solve(a.solver, a.seed, a.partition_seed, iters=a.iters)
    if not a.solve_only:
        run(a.solver, a.seed, sandwich=a.sandwich, rounds=a.rounds,
            partition_seed=a.partition_seed)
