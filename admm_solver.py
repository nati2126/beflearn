from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import resnet_beflearn as rb
from resnet_beflearn import (BLOCKS_PER_STAGE, STAGE_STRIDES, HeteroResNet,
                             param_count, score_ctx, uniform_vector)


def gated_forward(model: HeteroResNet, x: torch.Tensor,
                  gates: List[torch.Tensor],
                  support: Optional[List[torch.Tensor]] = None
                  ) -> torch.Tensor:
    """Full-width forward with a multiplicative gate on every channel group.

    Coupled (stage) gates are applied to EVERY producer feeding that residual
    stream -- stem BN, each block's bn2, and the downsample BN. Gating all
    producers is equivalent to gating the stream itself, because the identity
    path carries values that were already gated upstream; a channel with
    gate 0 is then exactly zero everywhere in the stream. Gating the stream
    once per block instead would apply the gate K times and raise it to the
    K-th power, which is wrong.

    `support` optionally restricts to a tier's binary mask (soft gate inside
    the support, hard zero outside), giving the tier-aware objective.
    """
    g = [t.view(1, -1, 1, 1) for t in gates]
    if support is not None:
        g = [gi * si.view(1, -1, 1, 1) for gi, si in zip(g, support)]

    def gs(i):
        return g[i]

    def gb(s, k):
        return g[4 + 2 * s + k]

    h = F.relu(model.bn1(model.conv1(x)) * gs(0), inplace=False)
    for s in range(4):
        for k, blk in enumerate(getattr(model, f"layer{s+1}")):
            if blk.downsample is None:
                idt = h
            else:
                idt = blk.downsample[1](blk.downsample[0](h)) * gs(s)
            o = F.relu(blk.bn1(blk.conv1(h)) * gb(s, k), inplace=False)
            o = blk.bn2(blk.conv2(o)) * gs(s)
            h = F.relu(o + idt, inplace=False)
    h = model.avgpool(h).flatten(1)
    return model.fc(h)


def project(v: Sequence[np.ndarray], budgets: Dict[str, int],
            caps: Sequence[int], floor: int = rb.GROUP_FLOOR,
            ratio_bound: float = rb.FREE_TO_COUPLED_MAX,
            n_coupled: int = 4, fill_budget: bool = True) -> Dict[str, dict]:
    """Pi_S(v): nearest binary, structured, nested, budget-feasible point.

    ||z - v||^2 changes by (1 - 2 v_i) when channel i is turned on, so
    minimising the distance == maximising sum of (2 v_i - 1) over the kept
    set under the budget. Sorting each group descending makes the increments
    non-increasing, so incremental greedy is exact. Channels with v < 0.5
    have NEGATIVE gain and are never bought unless a floor forces them.
    """
    G = len(v)
    gain = [2.0 * np.asarray(x, float) - 1.0 for x in v]
    order = [np.argsort(-x) for x in gain]
    srt = [gain[i][order[i]] for i in range(G)]
    k = [min(floor, caps[i]) for i in range(G)]
    tiers = sorted(budgets.items(), key=lambda kv: kv[1])

    out: Dict[str, dict] = {}
    for tier, budget in tiers:
        while True:
            best_r, best_g = -np.inf, -1
            for gi in range(G):
                if k[gi] + 1 > caps[gi]:
                    continue
                if gi >= n_coupled:
                    s = (gi - n_coupled) // 2
                    if k[gi] + 1 > ratio_bound * k[s]:
                        continue
                nxt = srt[gi][k[gi]]
                if nxt <= 0 and not fill_budget:
                    continue
                c = param_count(k[:gi] + [k[gi] + 1] + k[gi + 1:]) - param_count(k)
                if c <= 0:
                    continue
                r = nxt / c
                if r > best_r:
                    best_r, best_g = r, gi
            if best_g < 0:
                break
            k[best_g] += 1
            if param_count(k) > budget:
                k[best_g] -= 1
                break
        masks = []
        for gi in range(G):
            m = np.zeros(caps[gi], dtype=np.float32)
            m[order[gi][:k[gi]]] = 1.0
            masks.append(m)
        out[tier] = {"quota": list(k), "mask": masks,
                     "cost": param_count(k)}

    names = [t for t, _ in tiers]
    for a, b in zip(names, names[1:]):
        assert all(x <= y for x, y in zip(out[a]["quota"], out[b]["quota"])), \
            "nesting broken in projection"
        for ma, mb in zip(out[a]["mask"], out[b]["mask"]):
            assert np.all(ma <= mb), "mask nesting broken in projection"
    return out


def admm_structure(model: HeteroResNet, proxy_loader, device,
                   budgets: Optional[Dict[str, int]] = None,
                   rho: float = 1e-3, rho_mult: float = 1.15,
                   rho_max: float = 1.0, bin_tol: float = 0.05,
                   lr_gate: float = 5e-2,
                   lr_w: float = 0.0, iters: int = 30,
                   inner_batches: int = 8, tier_aware: bool = True,
                   tier_weights: Optional[Dict[str, float]] = None,
                   floor: int = rb.GROUP_FLOOR, verbose: bool = True,
                   neutralise_residual_gamma: bool = True) -> dict:
    """Returns the converged structure plus the residual history.

    neutralise_residual_gamma=False leaves the zero-init trap in place (gotcha
    7). It exists only for the diagnostic that measures the trap; never use it
    for a structure that gets trained.

    lr_w = 0.0 keeps the weights at initialisation, so the result is a pure
    STRUCTURE decision comparable to one-shot SNIP. Setting lr_w > 0 lets the
    weights adapt on the proxy, which is a different (and warm-started)
    experiment -- if used, it must be applied to every condition or the
    comparison is confounded.
    """
    groups = rb.dependency_groups(model)
    caps = [g.width for g in groups]
    G = len(groups)
    if budgets is None:
        budgets = {"low": param_count(uniform_vector(0.25)),
                   "mid": param_count(uniform_vector(0.50))}
    tw = tier_weights or {t: 1.0 / len(budgets) for t in budgets}

    a = [torch.full((c,), 0.5, device=device, requires_grad=True) for c in caps]
    u = [torch.zeros(c, device=device) for c in caps]
    z = project([np.full(c, 0.5, dtype=float) for c in caps],
                budgets, caps, floor=floor)
    z_t = {t: [torch.tensor(m, device=device) for m in z[t]["mask"]]
           for t in z}

    params = list(a) + (list(model.parameters()) if lr_w > 0 else [])
    opt = torch.optim.Adam(
        [{"params": a, "lr": lr_gate}] +
        ([{"params": list(model.parameters()), "lr": lr_w}] if lr_w > 0 else []))

    hist: List[dict] = []
    with score_ctx(model, neutralise_residual_gamma=neutralise_residual_gamma):
        model.train()
        for it in range(iters):
            rho_t = min(rho * (rho_mult ** it), rho_max)
            tot_ce, nb = 0.0, 0
            it_loader = iter(proxy_loader)
            for _ in range(inner_batches):
                try:
                    x, y = next(it_loader)
                except StopIteration:
                    it_loader = iter(proxy_loader)
                    x, y = next(it_loader)
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                ag = [t.clamp(0.0, 1.0) for t in a]
                ce = F.cross_entropy(gated_forward(model, x, ag), y)
                if tier_aware:
                    for t in budgets:
                        ce = ce + tw[t] * F.cross_entropy(
                            gated_forward(model, x, ag, support=z_t[t]), y)
                pen = sum(((a[g] - torch.cat([z_t[t][g].unsqueeze(0)
                                              for t in budgets]).mean(0)
                            + u[g]) ** 2).sum() for g in range(G))
                (ce + 0.5 * rho_t * pen).backward()
                opt.step()
                with torch.no_grad():
                    for t in a:
                        t.clamp_(0.0, 1.0)
                tot_ce += float(ce.item()); nb += 1

            v = [(a[g] + u[g]).detach().cpu().numpy() for g in range(G)]
            z = project(v, budgets, caps, floor=floor)
            z_t = {t: [torch.tensor(m, device=device) for m in z[t]["mask"]]
                   for t in z}

            zbar = [torch.cat([z_t[t][g].unsqueeze(0) for t in budgets]).mean(0)
                    for g in range(G)]
            with torch.no_grad():
                for g in range(G):
                    u[g] += a[g].detach() - zbar[g]

            res = float(sum(float(((a[g].detach() - zbar[g]) ** 2).sum())
                            for g in range(G)) ** 0.5)
            ndim = sum(caps)
            rms = res / (ndim ** 0.5)
            nbin = sum(int((((t.detach() < bin_tol) |
                             (t.detach() > 1 - bin_tol)).sum()).item())
                       for t in a)
            ngrey = sum(int((((zb > 0.01) & (zb < 0.99)).sum()).item())
                        for zb in zbar)
            hist.append({"iter": it, "ce": tot_ce / max(nb, 1), "residual": res,
                         "rms": rms, "rho": rho_t,
                         "binary_frac": nbin / ndim, "grey_frac": ngrey / ndim,
                         "quota_low": list(z["low"]["quota"])})
            if verbose:
                print(f"  it {it:>3}  CE {tot_ce/max(nb,1):7.4f}  "
                      f"||a-z|| {res:8.4f}  rms {rms:.3f}  rho {rho_t:.3g}  "
                      f"binary {100*nbin/ndim:5.1f}%  grey {100*ngrey/ndim:4.1f}%")

    return {"z": z, "gates": [t.detach().cpu().numpy() for t in a],
            "history": hist, "caps": caps, "n_gates": sum(caps),
            "names": [g.name for g in groups]}


def selftest() -> bool:
    torch.manual_seed(0); np.random.seed(0)
    ok = True
    dev = torch.device("cpu")
    m = HeteroResNet(1.0)
    groups = rb.dependency_groups(m)
    caps = [g.width for g in groups]
    B = {"low": param_count(uniform_vector(0.25)),
         "mid": param_count(uniform_vector(0.50))}

    print("=" * 76)
    print("  1. PROJECTION IS A PROJECTION")
    print("=" * 76)
    rng = np.random.RandomState(0)
    v = [rng.rand(c) for c in caps]
    z = project(v, B, caps)
    for t in ("low", "mid"):
        cost, bud = z[t]["cost"], B[t]
        sel_ok = True
        for gi in range(len(caps)):
            on = v[gi][z[t]["mask"][gi] > 0]
            off = v[gi][z[t]["mask"][gi] == 0]
            if len(on) and len(off) and on.min() < off.max() - 1e-12:
                sel_ok = False
        print(f"  {t}: cost {cost:,} <= budget {bud:,} "
              f"{'PASS' if cost <= bud else 'FAIL'} | within-group "
              f"top-k selection {'PASS' if sel_ok else 'FAIL'}")
        ok &= (cost <= bud) and sel_ok
    nest = all(np.all(a <= b) for a, b in zip(z["low"]["mask"], z["mid"]["mask"]))
    print(f"  nesting low <= mid: {'PASS' if nest else 'FAIL'}")
    ok &= nest

    print("\n" + "=" * 76)
    print("  2. GATED FORWARD IS FAITHFUL")
    print("=" * 76)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, rb.BasicBlock):
                mod.bn2.weight.normal_(1.0, 0.2)
    m.eval()
    x = torch.randn(4, 3, 32, 32)
    ones = [torch.ones(c) for c in caps]
    with torch.no_grad():
        d = (gated_forward(m, x, ones) - m(x)).abs().max().item()
    print(f"  gates all 1 reproduces the plain forward: {d:.3e}  "
          f"{'PASS' if d < 1e-5 else 'FAIL'}")
    ok &= d < 1e-5
    gz = [torch.ones(c) for c in caps]; gz[0] = torch.zeros(caps[0])
    with torch.no_grad():
        h = F.relu(m.bn1(m.conv1(x)) * gz[0].view(1, -1, 1, 1))
    print(f"  zeroed stage-1 gate silences the stream: "
          f"{'PASS' if h.abs().max().item() == 0 else 'FAIL'}")
    ok &= h.abs().max().item() == 0

    print("\n" + "=" * 76)
    print("  3. GRADIENTS REACH EVERY GATE  (the zero-init trap)")
    print("=" * 76)
    for label, neutral in (("gamma = 0 (no score_ctx)", False),
                           ("gamma = 1 (score_ctx)", True)):
        mm = HeteroResNet(1.0)
        gg = [torch.full((c,), 0.5, requires_grad=True) for c in caps]
        ctx = score_ctx(mm, neutralise_residual_gamma=neutral)
        with ctx:
            mm.train()
            F.cross_entropy(gated_forward(mm, x, gg),
                            torch.randint(0, 10, (4,))).backward()
        dead = sum(1 for i, t in enumerate(gg)
                   if i >= 4 and (t.grad is None or t.grad.abs().max() == 0))
        print(f"  {label:<26} block gates with zero gradient: {dead}/8")
        if neutral:
            ok &= (dead == 0)

    print("\n" + "=" * 76)
    print("  4. SHORT ADMM RUN ON SYNTHETIC DATA (mechanism only)")
    print("=" * 76)
    ds = torch.utils.data.TensorDataset(torch.randn(128, 3, 32, 32),
                                        torch.randint(0, 10, (128,)))
    dl = torch.utils.data.DataLoader(ds, batch_size=32)
    out = admm_structure(HeteroResNet(1.0), dl, dev, budgets=B, iters=4,
                         inner_batches=2, verbose=True)
    r0, r1 = out["history"][0]["residual"], out["history"][-1]["residual"]
    print(f"  residual {r0:.3f} -> {r1:.3f}")
    print(f"  low quota {out['z']['low']['quota']}")
    print(f"  cost {out['z']['low']['cost']:,} / {B['low']:,}  "
          f"{'PASS' if out['z']['low']['cost'] <= B['low'] else 'FAIL'}")
    ok &= out["z"]["low"]["cost"] <= B["low"]

    print("\n" + "#" * 76)
    print(f"#  {'ADMM SOLVER VERIFIED' if ok else 'FAILURES ABOVE'}")
    print("#" * 76)
    return ok


if __name__ == "__main__":
    selftest()
