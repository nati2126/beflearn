import argparse
import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

CRITERIA = ("abs_sum", "taylor_signed", "taylor_bn")


def _snapshot_bn(model):
    return {n: (m.running_mean.detach().clone(),
                m.running_var.detach().clone(),
                m.num_batches_tracked.detach().clone())
            for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}


def _restore_bn(model, snap):
    for n, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            rm, rv, nb = snap[n]
            m.running_mean.data.copy_(rm)
            m.running_var.data.copy_(rv)
            m.num_batches_tracked.data.copy_(nb)


def _conv_bn_pairs(model) -> List[Tuple[nn.Conv2d, Optional[nn.BatchNorm2d]]]:
    """Conv layers in forward order, each paired with the BN that follows it."""
    mods = [m for m in model.modules()
            if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    pairs, i = [], 0
    while i < len(mods):
        if isinstance(mods[i], nn.Conv2d):
            bn = mods[i + 1] if (i + 1 < len(mods)
                                 and isinstance(mods[i + 1], nn.BatchNorm2d)) else None
            pairs.append((mods[i], bn))
            i += 2 if bn is not None else 1
        else:
            i += 1
    return pairs


def score_filters(model: nn.Module, proxy_loader, device,
                  criterion: str = "taylor_bn",
                  warmup_epochs: int = 0,
                  warmup_lr: float = 0.01,
                  verbose: bool = True) -> Tuple[List[np.ndarray], nn.Module]:
    """Filter saliencies under the chosen criterion.

    Returns (scores_per_conv_layer, model). If warmup_epochs > 0 the returned
    model carries the warmed weights and MUST be used as the initial global
    model — otherwise scoring and training start from different points.
    """
    assert criterion in CRITERIA, f"unknown criterion {criterion}"
    model = model.to(device)

    if warmup_epochs > 0:
        opt = torch.optim.SGD(model.parameters(), lr=warmup_lr, momentum=0.9,
                              weight_decay=5e-4)
        crit = nn.CrossEntropyLoss()
        model.train()
        for ep in range(warmup_epochs):
            tot = n = 0
            for x, y in proxy_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
                tot += loss.item() * y.size(0); n += y.size(0)
            if verbose:
                print(f"[warmup] proxy epoch {ep+1}/{warmup_epochs} "
                      f"loss {tot/max(n,1):.4f}")

    snap = _snapshot_bn(model)
    model.train()
    model.zero_grad()
    crit = nn.CrossEntropyLoss()
    for x, y in proxy_loader:
        crit(model(x.to(device)), y.to(device)).backward()

    scores = []
    for conv, bn in _conv_bn_pairs(model):
        w, g = conv.weight, conv.weight.grad
        if g is None:
            scores.append(np.ones(conv.out_channels)); continue
        if criterion == "abs_sum":
            s = (w * g).abs().sum(dim=(1, 2, 3))
        elif criterion == "taylor_signed":
            s = (w * g).sum(dim=(1, 2, 3)).abs()
        else:
            if bn is None or bn.weight.grad is None:
                s = (w * g).sum(dim=(1, 2, 3)).abs()
            else:
                s = (bn.weight * bn.weight.grad).abs()
        scores.append(s.detach().cpu().numpy())

    model.zero_grad()
    _restore_bn(model, snap)
    if verbose:
        print(f"[SNIP] criterion={criterion} warmup={warmup_epochs} "
              f"| layers scored: {len(scores)} | BN state restored")
    return scores, model


def permutations_from_scores(scores: List[np.ndarray]) -> List[np.ndarray]:
    return [np.argsort(-s) for s in scores]


def diagnose(model, proxy_loader, device, warmup_epochs: int = 0):
    """Compare the three criteria: discriminative variance and rank agreement.

    Low CV  => filters within a layer are near-indistinguishable, so the
               ranking is dominated by sampling noise.
    Low rho => the criteria select genuinely different filters.
    """
    from scipy.stats import spearmanr
    base = copy.deepcopy(model)
    out = {}
    for c in CRITERIA:
        m = copy.deepcopy(base)
        s, _ = score_filters(m, proxy_loader, device, criterion=c,
                             warmup_epochs=warmup_epochs, verbose=False)
        out[c] = s

    print("\n" + "=" * 78)
    print(f"  SALIENCY DIAGNOSTIC   (warm-up = {warmup_epochs} proxy epochs)")
    print("=" * 78)
    print("\nCoefficient of variation within each layer "
          "(higher = more discriminative):")
    print(f"  {'layer':<9}{'n_filters':>10}" + "".join(f"{c:>16}" for c in CRITERIA))
    cvs = {c: [] for c in CRITERIA}
    for li in range(len(out[CRITERIA[0]])):
        row = f"  conv{li+1:<5}{len(out[CRITERIA[0]][li]):>10}"
        for c in CRITERIA:
            v = out[c][li]
            cv = float(v.std() / (abs(v.mean()) + 1e-12))
            cvs[c].append(cv)
            row += f"{cv:>16.4f}"
        print(row)
    print(f"  {'MEAN':<9}{'':>10}" + "".join(f"{np.mean(cvs[c]):>16.4f}"
                                             for c in CRITERIA))

    print("\nRank agreement between criteria (Spearman rho per layer):")
    print(f"  {'layer':<9}{'abs~signed':>14}{'abs~bn':>12}{'signed~bn':>14}")
    agg = {"abs~signed": [], "abs~bn": [], "signed~bn": []}
    for li in range(len(out[CRITERIA[0]])):
        a, s, b = out["abs_sum"][li], out["taylor_signed"][li], out["taylor_bn"][li]
        r1 = spearmanr(a, s).correlation
        r2 = spearmanr(a, b).correlation
        r3 = spearmanr(s, b).correlation
        agg["abs~signed"].append(r1); agg["abs~bn"].append(r2); agg["signed~bn"].append(r3)
        print(f"  conv{li+1:<5}{r1:>14.3f}{r2:>12.3f}{r3:>14.3f}")
    print(f"  {'MEAN':<9}" + "".join(f"{np.mean(agg[k]):>14.3f}" if i == 0 else
                                     (f"{np.mean(agg[k]):>12.3f}" if i == 1 else
                                      f"{np.mean(agg[k]):>14.3f}")
                                     for i, k in enumerate(agg)))

    print("\nHow to read this:")
    print("  * If abs_sum has much lower CV than the other two, equation (3.18)")
    print("    is ranking sampling noise and the SNIP-vs-random null is confounded.")
    print("  * If taylor_signed and taylor_bn agree with each other (rho high)")
    print("    but both disagree with abs_sum, the two principled criteria are")
    print("    measuring a real signal that abs_sum misses.")
    print("  * Compare warm-up 0 vs 3: if CV rises, channel exchangeability at")
    print("    initialization was limiting every criterion (reviewer Sec. 1.5).")
    print("=" * 78 + "\n")
    return out


def build_permutations_v3(model, experiment, proxy_loader=None, seed=42,
                          criterion="taylor_bn", warmup_epochs=0, device=None):
    """Drop-in replacement for local_fixes.build_permutations_v2.

    Returns (perms, model). The model is returned because warm-start modifies
    it; the caller MUST use the returned model as the initial global model.
    """
    import structural_beflearn_kaggle as sb
    import local_beflearn as lb
    device = device or lb.DEVICE
    convs = sb.conv_layers_in_order(model)

    if experiment in lb.SNIP_CONDS or "NU" in experiment:
        scores, model = score_filters(model, proxy_loader, device,
                                      criterion=criterion,
                                      warmup_epochs=warmup_epochs)
        return permutations_from_scores(scores), model

    if warmup_epochs > 0:
        _, model = score_filters(model, proxy_loader, device,
                                 criterion="taylor_bn",
                                 warmup_epochs=warmup_epochs, verbose=False)
    if experiment == "Random":
        rng = np.random.RandomState(seed)
        return [rng.permutation(m.out_channels) for _, m in convs], model
    return [np.arange(m.out_channels) for _, m in convs], model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--partition-seed", type=int, default=42)
    a = ap.parse_args()

    import heterofl_vgg11bn_kaggle as het
    import local_fixes as lf
    het.set_seed(42)
    _, _, proxy = lf.build_datasets_v2(a.partition_seed)
    model = het.HeteroVGG(1.0).to(lf.DEVICE)
    if a.diagnose:
        diagnose(model, proxy, lf.DEVICE, warmup_epochs=a.warmup)
    else:
        s, m = score_filters(model, proxy, lf.DEVICE, criterion="taylor_bn",
                             warmup_epochs=a.warmup)
        print("per-layer score means:", [float(x.mean()) for x in s])
