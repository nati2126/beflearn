from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import resnet_beflearn as rb
from admm_solver import gated_forward
from resnet_beflearn import HeteroResNet, param_count, uniform_vector


def quotas_at_lambda(srt: Sequence[np.ndarray], lam: float,
                     caps: Sequence[int], floors: Sequence[int],
                     inner: int = 6) -> List[int]:
    """k_g(lambda) = #{ j : s_g(j)/c_g >= lambda }, with the marginal cost c_g
    refreshed a few times because it depends on neighbouring widths."""
    G = len(srt)
    k = list(floors)
    for _ in range(inner):
        base = param_count(k)
        costs = [param_count(k[:g] + [k[g] + 1] + k[g + 1:]) - base
                 for g in range(G)]
        new = []
        for g in range(G):
            c = max(costs[g], 1e-9)
            j = floors[g]
            while j < caps[g] and srt[g][j] / c >= lam:
                j += 1
            new.append(j)
        if new == k:
            break
        k = new
    return k


def solve_lambda(scores: Sequence[np.ndarray], budget: float,
                 caps: Sequence[int], floors: Sequence[int],
                 iters: int = 60) -> Tuple[float, List[int]]:
    """Bisect the shadow price until the budget binds. This IS complementary
    slackness: lambda moves until C(k) = B."""
    srt = [np.sort(np.asarray(s, float))[::-1] for s in scores]
    lo, hi = 0.0, max(float(np.max(s)) for s in srt) + 1.0
    k = quotas_at_lambda(srt, lo, caps, floors)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        k = quotas_at_lambda(srt, mid, caps, floors)
        if param_count(k) > budget:
            lo = mid
        else:
            hi = mid
    k = quotas_at_lambda(srt, hi, caps, floors)
    return hi, k


def tier_family(scores: Sequence[np.ndarray], budgets: Dict[str, int],
                caps: Sequence[int], floors: Sequence[int]
                ) -> Dict[str, dict]:
    """One learned ordering, one shadow price per tier. Nesting asserted, not
    enforced."""
    out: Dict[str, dict] = {}
    for t, B in sorted(budgets.items(), key=lambda kv: kv[1]):
        lam, k = solve_lambda(scores, B, caps, floors)
        out[t] = {"lambda": lam, "quota": k, "cost": param_count(k)}
    ts = list(out.keys())
    for x, y in zip(ts, ts[1:]):
        assert all(p <= q for p, q in zip(out[x]["quota"], out[y]["quota"])), \
            f"nesting broken between {x} and {y}"
    return out


def st_masks(s: Sequence[torch.Tensor], quota: Sequence[int],
             tau: float = 0.1) -> List[torch.Tensor]:
    """Hard top-k forward, sigmoid surrogate backward.

    The surrogate is centred on the k-th largest score, so a channel just
    outside the cut receives gradient pushing it in, and one just inside
    receives gradient pushing it out -- which is what lets the ORDERING learn
    rather than only the budget split."""
    out = []
    for g, sg in enumerate(s):
        k = int(quota[g])
        k = max(1, min(k, sg.numel()))
        thresh = torch.topk(sg, k).values[-1]
        hard = (sg >= thresh).float()
        soft = torch.sigmoid((sg - thresh) / tau)
        out.append(hard + (soft - soft.detach()))
    return out


def learn_structure(model: HeteroResNet, train_loader, holdout_loader, device,
                    budgets: Optional[Dict[str, int]] = None,
                    iters: int = 40, inner_batches: int = 16,
                    lr_s: float = 5e-2, lr_w: float = 0.0,
                    tau: float = 0.1, floor: int = rb.GROUP_FLOOR,
                    tier_weights: Optional[Dict[str, float]] = None,
                    seed: int = 0, verbose: bool = True) -> dict:
    """Learn one score vector per dependency group; re-solve lambda each
    iteration so the budget binds exactly at all times.

    lr_w = 0.0 keeps weights at initialisation (a pure structure decision,
    comparable to one-shot SNIP). lr_w > 0 co-adapts weights and structure and
    memorises a 2,000-sample proxy within ~40 epochs -- watch the held-out
    curve, not the training curve."""
    torch.manual_seed(seed)
    groups = rb.dependency_groups(model)
    caps = [g.width for g in groups]
    floors = [min(floor, c) for c in caps]
    budgets = budgets or {"low": param_count(uniform_vector(0.25)),
                          "mid": param_count(uniform_vector(0.50))}
    tw = tier_weights or {t: 1.0 / len(budgets) for t in budgets}

    rng = np.random.RandomState(seed)
    kref = uniform_vector(0.5)
    base0 = param_count(kref)
    cref = [param_count(kref[:g] + [kref[g] + 1] + kref[g + 1:]) - base0
            for g in range(len(caps))]
    s = []
    for g, c in enumerate(caps):
        u = (np.arange(c) + 0.5) / c
        prof = 1.0 / (u + 0.25)
        prof = prof[rng.permutation(c)]
        v = cref[g] * prof * (1.0 + 0.01 * rng.randn(c))
        s.append(torch.tensor(v, dtype=torch.float32, device=device))
    for t in s:
        t.requires_grad_(True)
    opt = torch.optim.Adam(
        [{"params": s, "lr": lr_s}] +
        ([{"params": list(model.parameters()), "lr": lr_w}] if lr_w > 0 else []))

    hist: List[dict] = []
    best = {"holdout": float("inf")}
    with rb.score_ctx(model, neutralise_residual_gamma=True):
        for it in range(iters):
            snp = [t.detach().cpu().numpy() for t in s]
            fam = tier_family(snp, budgets, caps, floors)

            model.train()
            tot, nb = 0.0, 0
            loader = iter(train_loader)
            for _ in range(inner_batches):
                try:
                    x, y = next(loader)
                except StopIteration:
                    loader = iter(train_loader); x, y = next(loader)
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = 0.0
                for t in budgets:
                    m = st_masks(s, fam[t]["quota"], tau)
                    loss = loss + tw[t] * F.cross_entropy(
                        gated_forward(model, x, m), y)
                loss.backward()
                opt.step()
                tot += float(loss.item()); nb += 1

            ho = _eval(model, s, fam, budgets, tw, holdout_loader, device, tau)
            rec = {"iter": it, "train": tot / max(nb, 1), "holdout": ho,
                   "lambda_low": fam["low"]["lambda"],
                   "cost_low": fam["low"]["cost"],
                   "quota_low": fam["low"]["quota"]}
            hist.append(rec)
            if ho < best["holdout"]:
                best = {"holdout": ho, "iter": it, "family": fam,
                        "scores": [t.detach().cpu().numpy().copy() for t in s]}
            if verbose:
                print(f"  it {it:>3}  train {rec['train']:7.4f}  "
                      f"holdout {ho:7.4f}  lam {fam['low']['lambda']:.4g}  "
                      f"cost {fam['low']['cost']:,}  "
                      f"low={fam['low']['quota']}")

    return {"best": best, "history": hist, "caps": caps,
            "names": [g.name for g in groups], "budgets": budgets}


def _eval(model, s, fam, budgets, tw, loader, device, tau) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            l = 0.0
            for t in budgets:
                m = st_masks(s, fam[t]["quota"], tau)
                l = l + tw[t] * F.cross_entropy(gated_forward(model, x, m), y)
            tot += float(l) * len(y); n += len(y)
    return tot / max(n, 1)


def selftest() -> bool:
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device("cpu"); torch.set_num_threads(4)
    ok = True
    m = HeteroResNet(1.0)
    caps = [g.width for g in rb.dependency_groups(m)]
    floors = [min(rb.GROUP_FLOOR, c) for c in caps]
    B = {"low": param_count(uniform_vector(0.25)),
         "mid": param_count(uniform_vector(0.50))}

    print("=" * 76)
    print("  1. LAMBDA BISECTION -> BUDGET BINDS (complementary slackness)")
    print("=" * 76)
    rng = np.random.RandomState(0)
    sc = [rng.rand(c) + 0.5 for c in caps]
    fam = tier_family(sc, B, caps, floors)
    for t in ("low", "mid"):
        u = 100 * fam[t]["cost"] / B[t]
        print(f"  {t}: lambda {fam[t]['lambda']:.5g}  cost "
              f"{fam[t]['cost']:>9,} / {B[t]:,}  ({u:.2f}% of budget)")
        ok &= fam[t]["cost"] <= B[t] and u > 95.0
    print(f"  lambda_low > lambda_mid: "
          f"{'PASS' if fam['low']['lambda'] > fam['mid']['lambda'] else 'FAIL'}")
    ok &= fam["low"]["lambda"] > fam["mid"]["lambda"]

    print("\n" + "=" * 76)
    print("  2. NESTING IS AUTOMATIC, NEVER ENFORCED")
    print("=" * 76)
    nested = all(p <= q for p, q in zip(fam["low"]["quota"],
                                        fam["mid"]["quota"]))
    print(f"  k^L <= k^M componentwise: {'PASS' if nested else 'FAIL'}")
    print("  no consensus variable, so NO GREY BAND exists by construction")
    ok &= nested

    print("\n" + "=" * 76)
    print("  3. STRAIGHT-THROUGH GRADIENT REACHES THE ORDERING")
    print("=" * 76)
    s = [torch.randn(c, requires_grad=True) for c in caps]
    ms = st_masks(s, fam["low"]["quota"])
    hard_ok = all(float(((mm == 0) | (mm == 1)).float().mean()) == 1.0
                  for mm in [x.detach() for x in ms])
    ms[0].sum().backward()
    gnz = int((s[0].grad.abs() > 0).sum())
    print(f"  forward mask is exactly binary: {'PASS' if hard_ok else 'FAIL'}")
    print(f"  backward reaches {gnz}/{caps[0]} scores in group 0: "
          f"{'PASS' if gnz > 0 else 'FAIL'}")
    ok &= hard_ok and gnz > 0

    print("\n" + "=" * 76)
    print("  4. SHORT SEARCH (synthetic, mechanism only)")
    print("=" * 76)
    xs = torch.randn(64, 3, 32, 32); ys = torch.randint(0, 10, (64,))
    tr = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xs, ys), batch_size=32)
    res = learn_structure(HeteroResNet(1.0), tr, tr, dev, budgets=B,
                          iters=4, inner_batches=2, verbose=True)
    feas = all(h["cost_low"] <= B["low"] for h in res["history"])
    print(f"  budget respected every iteration: {'PASS' if feas else 'FAIL'}")
    print(f"  best held-out at iter {res['best']['iter']}")
    ok &= feas

    print("\n" + "#" * 76)
    print(f"#  {'SHADOW SOLVER VERIFIED' if ok else 'FAILURES ABOVE'}")
    print("#" * 76)
    return ok


if __name__ == "__main__":
    selftest()
