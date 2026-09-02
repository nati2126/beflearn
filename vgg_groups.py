from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb

VGG11_BASE = [64, 128, 256, 256, 512, 512, 512, 512]
KERNEL = 9
CLS_FLOOR = (64, 32)
GROUP_FLOOR = 8
FREE_TO_COUPLED_MAX = 1e9


class Group:
    """Mirrors resnet_beflearn.Group. Every VGG conv layer is its own group."""

    def __init__(self, name: str, width: int, kind: str = "free"):
        self.name, self.width, self.kind = name, width, kind

    def __repr__(self):
        return f"Group({self.name}, {self.kind}, w={self.width})"


def dependency_groups(model=None) -> List[Group]:
    """Eight independent groups, one per convolutional layer. No element-wise
    operation joins two layers in VGG, so no group is coupled."""
    return [Group(f"conv{i+1}", c, "free") for i, c in enumerate(VGG11_BASE)]


def _cls_dims(k_last: int) -> tuple:
    """Classifier hidden widths, scaled with the final conv width and floored."""
    frac = k_last / VGG11_BASE[-1]
    return (max(CLS_FLOOR[0], int(round(512 * frac))),
            max(CLS_FLOOR[1], int(round(256 * frac))))


def param_count(k: Sequence[int], num_classes: int = 10,
                count_bn_buffers: bool = True) -> int:
    """Transmitted values for a width vector, by the mapping of Section 3.2.1.
    BN contributes 4 per channel when buffers are counted: two affine parameters
    and two running statistics, all transmitted each round."""
    k = [int(v) for v in k]
    bnf = 4 if count_bn_buffers else 2
    n = 0
    for i, w in enumerate(k):
        in_ch = 3 if i == 0 else k[i - 1]
        n += in_ch * w * KERNEL + bnf * w
    f1, f2 = _cls_dims(k[-1])
    n += k[-1] * f1 + f1 + f1 * f2 + f2 + f2 * num_classes + num_classes
    return n


def uniform_vector(mult: float) -> List[int]:
    return [max(GROUP_FLOOR, int(round(c * mult))) for c in VGG11_BASE]


def widths_from_vector(k: Sequence[int]) -> dict:
    """Constructor kwargs for a VGG of arbitrary per-layer widths."""
    k = [int(v) for v in k]
    f1, f2 = _cls_dims(k[-1])
    return {"channels": k, "fc1": f1, "fc2": f2}


def gated_forward(model: nn.Module, x: torch.Tensor,
                  gates: Sequence[torch.Tensor],
                  support=None) -> torch.Tensor:
    """Forward with one continuous gate per convolutional layer.

    Each gate multiplies its layer's BatchNorm output, before the ReLU. VGG is a
    chain, so a gate is applied exactly once and no compounding arises — unlike
    the residual case, where the gate must sit on every producer of a stream so
    that g*A + g*B = g*(A+B) keeps it first-order.

    `support` optionally restricts to a tier's binary mask — soft gate inside
    the support, hard zero outside — giving the tier-aware objective. The
    signature must match admm_solver.gated_forward exactly, since the solver
    calls it with this keyword.
    """
    gs = list(gates)
    if support is not None:
        gs = [gi * si for gi, si in zip(gs, support)]
    li = 0
    h = x
    for m in model.features:
        if isinstance(m, nn.Conv2d):
            h = m(h)
        elif isinstance(m, nn.BatchNorm2d):
            h = m(h) * gs[li].view(1, -1, 1, 1)
            li += 1
        elif isinstance(m, nn.ReLU):
            h = F.relu(h, inplace=False)
        elif isinstance(m, nn.MaxPool2d):
            h = F.max_pool2d(h, m.kernel_size, m.stride)
        else:
            h = m(h)
    h = model.avgpool(h).flatten(1)
    for m in model.classifier:
        if isinstance(m, nn.Dropout):
            continue
        h = m(h)
    return h


class score_ctx:
    """BatchNorm snapshot/restore, matching resnet_beflearn.score_ctx.

    VGG has no residual branch, so the zero-init trap of Section 3.3.1 does not
    arise and `neutralise_residual_gamma` is accepted and ignored. The running
    statistics are still snapshotted, so the scored condition begins federated
    training from the same state as every baseline."""

    def __init__(self, model: nn.Module, neutralise_residual_gamma: bool = True):
        self.model = model
        self.snap: Dict[str, tuple] = {}

    def __enter__(self):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                self.snap[n] = (m.running_mean.detach().clone(),
                                m.running_var.detach().clone(),
                                m.num_batches_tracked.detach().clone())
        return self

    def __exit__(self, *exc):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.BatchNorm2d) and n in self.snap:
                rm, rv, nb = self.snap[n]
                m.running_mean.data.copy_(rm)
                m.running_var.data.copy_(rv)
                m.num_batches_tracked.data.copy_(nb)
        self.model.zero_grad(set_to_none=False)
        return False


def group_snip_scores(model, proxy_loader, device,
                      neutralise_residual_gamma: bool = True,
                      criterion: str = "abs_sum") -> List[np.ndarray]:
    """Per-layer SNIP saliency, Eq. (3.14). Each VGG group is a single layer, so
    the group aggregation of Eq. (3.15) reduces to a rescaling that leaves the
    ordering unchanged; it is applied anyway for symmetry with the ResNet path."""
    model = model.to(device)
    with score_ctx(model):
        model.train()
        model.zero_grad()
        ce = nn.CrossEntropyLoss()
        for x, y in proxy_loader:
            ce(model(x.to(device)), y.to(device)).backward()
        scores = []
        for _, conv in sb.conv_layers_in_order(model):
            w, g = conv.weight, conv.weight.grad
            if g is None:
                scores.append(np.ones(conv.out_channels)); continue
            if criterion == "abs_sum":
                s = (w * g).abs().sum(dim=(1, 2, 3))
            else:
                s = (w * g).sum(dim=(1, 2, 3)).abs()
            s = s.detach().float().cpu().numpy()
            scores.append(s / (s.mean() + 1e-12))
    return scores


def apply_group_permutation(model, perms: Sequence[np.ndarray]) -> None:
    """Delegates to the existing VGG permutation, which already handles the
    conv/BN/next-input/classifier retargeting for a sequential network."""
    sb.apply_channel_permutation(model, [np.asarray(p) for p in perms])


def selftest() -> bool:
    ok = True
    print("=" * 74)
    print("  VGG GROUP ADAPTER")
    print("=" * 74)
    gs = dependency_groups()
    print(f"  groups: {len(gs)}  ({sum(g.kind=='coupled' for g in gs)} coupled, "
          f"{sum(g.kind=='free' for g in gs)} free)")
    ok &= len(gs) == 8

    print(f"\n  {'tier':<6}{'kappa':>7}{'params':>12}{'MB':>9}{'% full':>9}")
    full = param_count(uniform_vector(1.0))
    for tier, mult in (("low", 0.25), ("mid", 0.50), ("high", 1.0)):
        k = uniform_vector(mult)
        p = param_count(k)
        print(f"  {tier:<6}{mult:>7.2f}{p:>12,}{p*4/1024**2:>9.2f}"
              f"{100*p/full:>9.1f}")
    W = {t: uniform_vector(m) for t, m in
         (("low", .25), ("mid", .5), ("high", 1.0))}
    nested = all(a <= b <= c for a, b, c in
                 zip(W["low"], W["mid"], W["high"]))
    print(f"  nesting L <= M <= H: {'PASS' if nested else 'FAIL'}")
    ok &= nested

    torch.manual_seed(0)
    m = het.HeteroVGG(1.0)
    m.eval()
    x = torch.randn(4, 3, 32, 32)
    caps = [g.width for g in gs]
    with torch.no_grad():
        a = m(x)
        b = gated_forward(m, x, [torch.ones(c) for c in caps])
    d = (a - b).abs().max().item()
    print(f"  gates=1 reproduces model(x): dev {d:.3e}  "
          f"{'PASS' if d < 1e-5 else 'FAIL'}")
    ok &= d < 1e-5

    g0 = [torch.ones(c) for c in caps]; g0[3] = torch.zeros(caps[3])
    with torch.no_grad():
        y0 = gated_forward(m, x, g0)
        convs = sb.conv_layers_in_order(m)
        convs[3][1].weight.mul_(3.0)
        y1 = gated_forward(m, x, g0)
        convs[3][1].weight.div_(3.0)
    sev = (y0 - y1).abs().max().item()
    print(f"  gate=0 severs conv4 weights: dev {sev:.3e}  "
          f"{'PASS' if sev < 1e-6 else 'FAIL'}")
    ok &= sev < 1e-6

    print("\n" + "#" * 74)
    print(f"#  {'VGG ADAPTER VERIFIED' if ok else 'FAILURES ABOVE'}")
    print("#" * 74)
    return ok


if __name__ == "__main__":
    selftest()
