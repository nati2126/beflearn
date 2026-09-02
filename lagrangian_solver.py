from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from resnet_beflearn import (GROUP_FLOOR, FREE_TO_COUPLED_MAX, param_count,
                             uniform_vector)


def sorted_scores(scores: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [np.sort(np.asarray(s, dtype=float))[::-1] for s in scores]


def value(srt: Sequence[np.ndarray], k: Sequence[int]) -> float:
    return float(sum(srt[g][:k[g]].sum() for g in range(len(k))))


def marginal_costs(k: Sequence[int]) -> List[int]:
    """Exact marginal parameter cost of one more channel in each group, at the
    current widths. Finite difference on the closed-form size mapping, so it
    inherits the quadratic coupling automatically."""
    base = param_count(k)
    out = []
    for g in range(len(k)):
        kk = list(k); kk[g] += 1
        out.append(param_count(kk) - base)
    return out


def primal_path(scores: Sequence[np.ndarray], budgets: Dict[str, int],
                caps: Optional[Sequence[int]] = None,
                floor: int = GROUP_FLOOR,
                ratio_bound: float = FREE_TO_COUPLED_MAX,
                n_coupled: int = 4) -> dict:
    """Grant channels one at a time to the best gain/cost group, snapshotting
    at each tier budget. Tiers are prefixes of ONE addition sequence, so
    nesting holds by construction."""
    G = len(scores)
    caps = list(caps) if caps is not None else [len(s) for s in scores]
    srt = sorted_scores(scores)
    k = [min(floor, caps[g]) for g in range(G)]
    tiers = sorted(budgets.items(), key=lambda kv: kv[1])

    quotas: Dict[str, List[int]] = {}
    path: List[dict] = []
    binding = {"cap": 0, "ratio": 0}
    for tier, budget in tiers:
        while True:
            best_r, best_g = -1.0, -1
            for g in range(G):
                if k[g] + 1 > caps[g]:
                    binding["cap"] += 1
                    continue
                if g >= n_coupled:
                    s = (g - n_coupled) // 2
                    if k[g] + 1 > ratio_bound * k[s]:
                        binding["ratio"] += 1
                        continue
                c = param_count(k[:g] + [k[g] + 1] + k[g + 1:]) - param_count(k)
                if c <= 0:
                    continue
                r = srt[g][k[g]] / c
                if r > best_r:
                    best_r, best_g = r, g
            if best_g < 0:
                break
            k[best_g] += 1
            if param_count(k) > budget:
                k[best_g] -= 1
                break
            path.append({"group": best_g, "ratio": best_r,
                         "cum_cost": param_count(k)})
        quotas[tier] = list(k)

    names = [t for t, _ in tiers]
    for a, b in zip(names, names[1:]):
        assert all(x <= y for x, y in zip(quotas[a], quotas[b])), "nesting broken"
    return {"quotas": quotas, "path": path, "binding": binding,
            "achieved": {t: param_count(v) for t, v in quotas.items()},
            "value": {t: value(srt, v) for t, v in quotas.items()}}


def dual_at(srt: Sequence[np.ndarray], costs: Sequence[float], lam: float,
            budget: float, cost_offset: float,
            floors: Sequence[int], caps: Sequence[int]
            ) -> Tuple[float, List[int]]:
    """L(lambda) for the cost function linearised at the incumbent.

    Each group independently keeps every channel whose normalised saliency
    pays its shadow-priced cost: Shat_g(j) >= lambda * c_g. Because Shat_g is
    sorted descending this is a PREFIX, which is the whole reason nesting
    comes free."""
    total_v, total_c, k = 0.0, cost_offset, []
    for g in range(len(srt)):
        s, c = srt[g], costs[g]
        lo, hi = floors[g], caps[g]
        j = lo
        while j < hi and s[j] >= lam * c:
            j += 1
        k.append(j)
        total_v += float(s[:j].sum())
        total_c += c * (j - lo)
    return total_v - lam * (total_c - budget), k


def solve_dual(scores: Sequence[np.ndarray], budget: float,
               incumbent: Sequence[int],
               caps: Optional[Sequence[int]] = None,
               floor: int = GROUP_FLOOR,
               outer_iters: int = 40, tol: float = 1e-4) -> dict:
    """Minimise L(lambda) by ternary search (L is convex in lambda), with the
    cost linearisation point refreshed each outer iteration (Gauss-Seidel on
    the neighbour coupling). Returns the bound and the linearisation
    residual.

    Validity. C(k) is MULTILINEAR, not convex: the cost of a channel in group
    g scales with its neighbours' widths. Linearising at a point p gives
    C(k) - C_lin(k) = sum of (k_i - p_i)(k_j - p_j) terms, which is >= 0 only
    when k >= p componentwise. So a linearised bound is valid ONLY IF the
    dual maximiser lies above its own linearisation point -- otherwise the
    cost is over-estimated somewhere and the "bound" can drop below V*. Every
    iterate is therefore checked, invalid ones are discarded, and the tightest
    surviving bound is returned. Silently skipping this check is how a
    duality gap gets reported that is not a bound on anything.
    """
    G = len(scores)
    caps = list(caps) if caps is not None else [len(s) for s in scores]
    floors = [min(floor, caps[g]) for g in range(G)]
    srt = sorted_scores(scores)
    offset = float(param_count(floors))
    point = list(floors)
    best, best_lam, best_k = float("inf"), None, None
    hist = []

    for it in range(outer_iters):
        costs = marginal_costs(point)
        lo, hi = 0.0, max(float(srt[g][floors[g]] / max(costs[g], 1e-9))
                          for g in range(G)) * 2.0 + 1e-9
        for _ in range(200):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if dual_at(srt, costs, m1, budget, offset, floors, caps)[0] <= \
               dual_at(srt, costs, m2, budget, offset, floors, caps)[0]:
                hi = m2
            else:
                lo = m1
            if hi - lo < 1e-12:
                break
        lam = 0.5 * (lo + hi)
        L, k_lam = dual_at(srt, costs, lam, budget, offset, floors, caps)
        valid = all(a >= b for a, b in zip(k_lam, point))
        shift = max(abs(a - b) for a, b in zip(k_lam, point))
        hist.append({"iter": it, "lambda": lam, "L": L, "shift": shift,
                     "valid": valid})
        if valid and L < best:
            best, best_lam, best_k = L, lam, list(k_lam)
        if shift == 0:
            break
        point = [max(floors[g], int(round(0.5 * point[g] + 0.5 * k_lam[g])))
                 for g in range(G)]

    n_valid = sum(h["valid"] for h in hist)
    return {"bound": best, "lambda": best_lam, "k_lambda": best_k,
            "residual": hist[-1]["shift"], "n_valid": n_valid,
            "n_iters": len(hist), "history": hist}


def certify(scores: Sequence[np.ndarray], primal_k: Sequence[int],
            budget: float, caps: Optional[Sequence[int]] = None,
            floor: int = GROUP_FLOOR) -> dict:
    """Duality gap of a primal allocation: how much saliency mass any feasible
    allocation could still be holding that this one is not."""
    srt = sorted_scores(scores)
    v = value(srt, primal_k)
    d = solve_dual(scores, budget, primal_k, caps=caps, floor=floor)
    L = d["bound"]
    gap = (L - v) / L if L > 0 else float("nan")
    return {"primal_value": v, "dual_bound": L, "gap": gap,
            "lambda": d["lambda"], "residual": d["residual"],
            "n_valid": d["n_valid"], "n_iters": d["n_iters"],
            "history": d["history"]}


def _demo_scores(seed: int = 0):
    """Real group SNIP on synthetic proxy data -- mechanism check only; run
    the same call on the CIFAR proxy loader for the numbers that go in the
    thesis."""
    import torch
    from resnet_beflearn import (HeteroResNet, dependency_groups,
                                 group_snip_scores, _fake_proxy)
    torch.manual_seed(seed)
    m = HeteroResNet(1.0)
    sc = group_snip_scores(m, _fake_proxy(seed=seed), torch.device("cpu"),
                           neutralise_residual_gamma=True)
    return sc, [g.name for g in dependency_groups(m)], \
        [g.width for g in dependency_groups(m)]


def selftest() -> bool:
    ok = True
    scores, names, caps = _demo_scores()
    B_low = param_count(uniform_vector(0.25))
    B_mid = param_count(uniform_vector(0.50))

    print("=" * 78)
    print("  1. PRIMAL PATH vs UNIFORM kappa, AT MATCHED TRANSMITTED SIZE")
    print("=" * 78)
    res = primal_path(scores, {"low": B_low, "mid": B_mid}, caps=caps)
    uL, uM = uniform_vector(0.25), uniform_vector(0.50)
    print(f"  {'group':<12}{'uni L':>7}{'path L':>8}{'uni M':>8}{'path M':>8}")
    for i, nm in enumerate(names):
        print(f"  {nm:<12}{uL[i]:>7}{res['quotas']['low'][i]:>8}"
              f"{uM[i]:>8}{res['quotas']['mid'][i]:>8}")
    for t, B in (("low", B_low), ("mid", B_mid)):
        a = res["achieved"][t]
        print(f"  {t}: {a:,} / {B:,} = {100*a/B:.2f}% of budget used")
    print(f"  constraint hits during search: {res['binding']}")

    print("\n" + "=" * 78)
    print("  2. NESTING FROM MONOTONICITY  (sweep lambda, never enforce C4)")
    print("=" * 78)
    srt = sorted_scores(scores)
    floors = [min(GROUP_FLOOR, c) for c in caps]
    costs = marginal_costs(uniform_vector(0.5))
    offset = float(param_count(floors))
    lams = np.geomspace(1e-6, 1e-1, 24)[::-1]
    prev, mono = None, True
    for lam in lams:
        _, k = dual_at(srt, costs, float(lam), B_mid, offset, floors, caps)
        if prev is not None and not all(a <= b for a, b in zip(prev, k)):
            mono = False
        prev = k
    print(f"  24 shadow prices, high -> low, k_g(lambda) non-increasing in "
          f"lambda: {'PASS' if mono else 'FAIL'}")
    print("  => every tier pair in the sweep is automatically nested; the")
    print("     mu_1, mu_2 multipliers of Eq. (3.14) are never needed.")
    ok &= mono

    print("\n" + "=" * 78)
    print("  3. DUALITY GAP CERTIFICATE")
    print("=" * 78)
    print(f"  {'allocation':<22}{'primal V':>12}{'dual L':>12}{'gap':>9}"
          f"{'lambda':>12}")
    rows = [("lambda-path Low", res["quotas"]["low"], B_low),
            ("uniform kappa=0.25", uL, B_low),
            ("lambda-path Mid", res["quotas"]["mid"], B_mid),
            ("uniform kappa=0.50", uM, B_mid)]
    gaps = {}
    for label, k, B in rows:
        c = certify(scores, k, B, caps=caps)
        gaps[label] = c
        print(f"  {label:<22}{c['primal_value']:>12.2f}{c['dual_bound']:>12.2f}"
              f"{100*c['gap']:>8.2f}%{c['lambda']:>12.3e}")
    gl = gaps["lambda-path Low"]
    print(f"  Low solution: {gl['n_valid']}/{gl['n_iters']} iterates passed the "
          f"validity check; terminal shift {gl['residual']} channels")
    better = (gaps["uniform kappa=0.25"]["gap"]
              > gaps["lambda-path Low"]["gap"])
    print(f"  path gap < uniform gap at matched size: "
          f"{'PASS' if better else 'FAIL -- investigate'}")
    ok &= better

    print("\n" + "#" * 78)
    print(f"#  {'SOLVER VERIFIED' if ok else 'FAILURES ABOVE'}")
    print("#" * 78)
    return ok


if __name__ == "__main__":
    selftest()
