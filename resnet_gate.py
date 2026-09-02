from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import resnet_beflearn as rb
from lagrangian_solver import certify, primal_path


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without a scipy dependency."""
    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        return r
    ra, rb_ = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    ra -= ra.mean(); rb_ -= rb_.mean()
    d = np.sqrt((ra ** 2).sum() * (rb_ ** 2).sum())
    return float((ra * rb_).sum() / d) if d > 0 else float("nan")


def _halves(proxy_loader, seed: int = 0):
    """Two disjoint halves of the proxy set, as loaders."""
    ds = proxy_loader.dataset
    n = len(ds)
    idx = np.random.RandomState(seed).permutation(n)
    bs = proxy_loader.batch_size or 64
    mk = lambda ix: DataLoader(Subset(ds, ix.tolist()), batch_size=bs,
                               shuffle=False, num_workers=0)
    return mk(idx[: n // 2]), mk(idx[n // 2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--floor", type=int, default=rb.GROUP_FLOOR)
    a = ap.parse_args()

    try:
        import heterofl_vgg11bn_kaggle as het
        import local_fixes as lf
    except ImportError as e:
        print(f"[gate] cannot import your pipeline ({e}).")
        print("[gate] put resnet_*.py and lagrangian_solver.py in the SAME "
              "folder as local_fixes.py / heterofl_vgg11bn_kaggle.py.")
        sys.exit(1)

    het.SEED = a.seed
    het.set_seed(a.seed)
    device = lf.DEVICE
    print(f"[gate] device={device} partition_seed={a.partition_seed}")
    _, _, proxy = lf.build_datasets_v2(a.partition_seed)

    model = rb.HeteroResNet(1.0).to(device)
    groups = rb.dependency_groups(model)
    names = [g.name for g in groups]
    caps = [g.width for g in groups]

    print("\n" + "=" * 78)
    print("  1. ZERO-GRADIENT TRAP ON REAL PROXY DATA")
    print("=" * 78)
    sc_bad = rb.group_snip_scores(model, proxy, device,
                                  neutralise_residual_gamma=False)
    sc = rb.group_snip_scores(model, proxy, device,
                              neutralise_residual_gamma=True)
    print(f"  {'group':<12}{'kind':<9}{'n':>5}"
          f"{'zero% g=0':>12}{'CV g=0':>10}{'zero% g=1':>12}{'CV g=1':>10}")
    rb_bad = rb.degeneracy_report(sc_bad, groups)
    rb_ok = rb.degeneracy_report(sc, groups)
    for r0, r1 in zip(rb_bad, rb_ok):
        print(f"  {r0['group']:<12}{r0['kind']:<9}{r0['n']:>5}"
              f"{100*r0['frac_zero']:>11.1f}%{r0['cv']:>10.4f}"
              f"{100*r1['frac_zero']:>11.1f}%{r1['cv']:>10.4f}")
    free_zero = np.mean([r["frac_zero"] for r in rb_bad if r["kind"] == "free"])
    print(f"  free-group channels with EXACTLY zero saliency under the "
          f"default init: {100*free_zero:.1f}%")
    if free_zero > 0.99:
        print("  VERDICT: trap confirmed. Score with score_ctx (gamma=1) and "
              "report this table in Chapter 4.")
    else:
        print("  VERDICT: unexpected -- inspect before proceeding.")

    print("\n" + "=" * 78)
    print("  2. SALIENCY STABILITY  (disjoint proxy halves, gamma=1)")
    print("=" * 78)
    hA, hB = _halves(proxy, seed=a.seed)
    mA = rb.HeteroResNet(1.0).to(device)
    mA.load_state_dict(model.state_dict())
    mB = rb.HeteroResNet(1.0).to(device)
    mB.load_state_dict(model.state_dict())
    sA = rb.group_snip_scores(mA, hA, device, neutralise_residual_gamma=True)
    sB = rb.group_snip_scores(mB, hB, device, neutralise_residual_gamma=True)
    print(f"  {'group':<12}{'n':>6}{'spearman rho':>15}{'top-25% overlap':>18}")
    rhos = []
    for nm, x, y in zip(names, sA, sB):
        r = _spearman(x, y)
        rhos.append(r)
        kk = max(1, len(x) // 4)
        ov = len(set(np.argsort(-x)[:kk]) & set(np.argsort(-y)[:kk])) / kk
        print(f"  {nm:<12}{len(x):>6}{r:>15.3f}{100*ov:>17.1f}%")
    mrho = float(np.mean(rhos))
    print(f"  mean rho = {mrho:.3f}")
    print("  Read: rho near 0 means the ranking is sampling noise and NO "
          "criterion could\n        beat random at fixed budget -- which "
          "would explain Section 4.5.1 rather\n        than merely restate "
          "it. rho near 1 means the signal is real and the null\n        is "
          "about budgets, not stability.")

    print("\n" + "=" * 78)
    print("  3. SIZE MAPPING AND DEADLINE")
    print("=" * 78)
    full = rb.param_count(rb.uniform_vector(1.0))
    print(f"  {'tier':<6}{'kappa':>7}{'params':>12}{'MB':>9}{'%full':>8}"
          f"{'Mbps':>7}{'upload s':>10}")
    for tier, mult, bw in (("low", 0.25, het.TIER_SPEEDS_MBPS["low"]),
                           ("mid", 0.50, het.TIER_SPEEDS_MBPS["mid"]),
                           ("high", 1.0, het.TIER_SPEEDS_MBPS["high"])):
        p = rb.param_count(rb.uniform_vector(mult))
        mb = p * 4 / 1024 ** 2
        print(f"  {tier:<6}{mult:>7.2f}{p:>12,}{mb:>9.2f}"
              f"{100*p/full:>7.1f}%{bw:>7}{mb*8/bw:>10.1f}")
    tL = rb.param_count(rb.uniform_vector(0.25)) * 4 / 1024 ** 2 * 8 / \
        het.TIER_SPEEDS_MBPS["low"]
    print(f"  T_max=300 s, Low tier {tL:.1f} s -> "
          f"{'PASS' if tL < 300 else 'FAIL: reduce kappa_L'}")

    print("\n" + "=" * 78)
    print("  4. LAMBDA-PATH ALLOCATION ON REAL SNIP SCORES")
    print("=" * 78)
    B = {"low": rb.param_count(rb.uniform_vector(0.25)),
         "mid": rb.param_count(rb.uniform_vector(0.50))}
    res = primal_path(sc, B, caps=caps, floor=a.floor)
    uL, uM = rb.uniform_vector(0.25), rb.uniform_vector(0.50)
    print(f"  {'group':<12}{'uni L':>7}{'path L':>8}{'uni M':>8}{'path M':>8}")
    at_floor = []
    for i, nm in enumerate(names):
        kl = res["quotas"]["low"][i]
        if kl <= a.floor:
            at_floor.append(nm)
        print(f"  {nm:<12}{uL[i]:>7}{kl:>8}{uM[i]:>8}"
              f"{res['quotas']['mid'][i]:>8}")
    for t in ("low", "mid"):
        print(f"  {t}: {res['achieved'][t]:,} / {B[t]:,} = "
              f"{100*res['achieved'][t]/B[t]:.2f}% of budget")
    print(f"  constraint hits during search: {res['binding']}")
    if at_floor:
        print(f"  REVIEW: at the floor -> {at_floor}. Raise --floor or relax "
              f"FREE_TO_COUPLED_MAX; a group pinned at the floor makes the "
              f"shape constraint-determined rather than saliency-determined.")
    for label, k, b in (("lambda-path", res["quotas"]["low"], B["low"]),
                        ("uniform 0.25", uL, B["low"])):
        c = certify(sc, k, b, caps=caps, floor=a.floor)
        print(f"  [{label:<12}] V={c['primal_value']:.2f} "
              f"L={c['dual_bound']:.2f} gap={100*c['gap']:.2f}% "
              f"(valid iterates {c['n_valid']}/{c['n_iters']})")

    np.savez("resnet_gate_scores.npz",
             scores=np.array(sc, dtype=object),
             scores_zeroinit=np.array(sc_bad, dtype=object),
             names=np.array(names), rhos=np.array(rhos),
             quotas_low=np.array(res["quotas"]["low"]),
             quotas_mid=np.array(res["quotas"]["mid"]),
             allow_pickle=True)
    print("\n[gate] saved -> resnet_gate_scores.npz")
    print("[gate] if sections 1-4 all read sane, proceed to the federated "
          "gate run.")


if __name__ == "__main__":
    main()
