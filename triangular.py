"""Triangular nesting for ResNet-18 (Exp 1, 2026-12-17).

Every channel of every dependency group gets a tier from its index:
    Low = [0, kL[g]),  Mid = [kL[g], kM[g]),  High = [kM[g], width)
and every block conv (conv1, conv2, the 1x1 downsample) keeps entry
W[out, in] only if tier(out) >= tier(in). A prefix's features then never
depend on wider channels, so the Low/Mid sub-network's activations are
EXACTLY the prefix of a wider network's activations (BN is per-channel, the
residual add is per-channel). The stem conv (RGB input) and the fc layer
stay dense.

Prefix exits: on a Mid/High client, the logits of each narrower tier come
from the SAME forward pass: the pooled feature's first S4_t channels times
the matching fc columns, plus the shared bias. Loss = CE(own) + KD into each
exit with the sandwich settings (lambda 1.0, T 2.0), KD only (no CE on the
exits), matching resnet_sandwich.sandwich_loss. Exits run on every batch.

Masks are re-applied to the gradients before clipping (a zero weight still
gets a nonzero gradient, which would inflate the clip norm) and to the
weights after every optimizer step.

    python triangular.py selftest       # CPU; all checks must pass before any run
"""

from __future__ import annotations

import sys
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import heterofl_vgg11bn_kaggle as het
from resnet_beflearn import (BLOCKS_PER_STAGE, HeteroResNet, param_count,
                             uniform_vector, widths_from_vector)

TIER_ORDER = ["low", "mid", "high"]
LAMBDA_KD = 1.0
KD_T = 2.0


# ── masks ──────────────────────────────────────────────────────────────────

def _tier_of(n: int, bounds: Sequence[int]) -> torch.Tensor:
    """Tier index (0/1/2) of channels 0..n-1 given the [kL, kM] boundaries."""
    j = torch.arange(n)
    return (j >= bounds[0]).long() + (j >= bounds[1]).long()


def block_convs(k: Sequence[int]):
    """(state-dict key, out group, in group, out width, in width) for every
    masked conv of a ResNet-18 at width vector k. Group order follows
    resnet_beflearn.dependency_groups: streams 0..3, then block internals."""
    w = widths_from_vector(k)
    S, B = w["stage"], w["block"]
    out = []
    for s in range(4):
        for j in range(BLOCKS_PER_STAGE[s]):
            g_in = s - 1 if (j == 0 and s > 0) else s
            g_blk = 4 + 2 * s + j
            in_w = S[g_in]
            p = f"layer{s+1}.{j}"
            out.append((f"{p}.conv1.weight", g_blk, g_in, B[s][j], in_w))
            out.append((f"{p}.conv2.weight", s, g_blk, S[s], B[s][j]))
            if j == 0 and s > 0:
                out.append((f"{p}.downsample.0.weight", s, g_in, S[s], in_w))
    return out


def tri_masks(own_k: Sequence[int], tier_ks: Dict[str, Sequence[int]]
              ) -> Dict[str, torch.Tensor]:
    """{state-dict key: float mask [out, in, 1, 1]} for a model at width own_k.
    tier_ks holds the low and mid width vectors that set the boundaries."""
    kL, kM = list(tier_ks["low"]), list(tier_ks["mid"])
    masks = {}
    for key, g_out, g_in, n_out, n_in in block_convs(own_k):
        t_out = _tier_of(n_out, (kL[g_out], kM[g_out]))
        t_in = _tier_of(n_in, (kL[g_in], kM[g_in]))
        masks[key] = (t_out[:, None] >= t_in[None, :]).float()[:, :, None, None]
    return masks


@torch.no_grad()
def apply_masks(model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    sd = dict(model.named_parameters())
    for key, m in masks.items():
        p = sd[key]
        assert p.shape[:2] == m.shape[:2], f"{key}: {tuple(p.shape)} vs {tuple(m.shape)}"
        p.mul_(m.to(p.device))


def mask_report(widths: Dict[str, Sequence[int]]) -> List[dict]:
    """Dense vs nonzero transmitted values per tier model (masked convs only
    change; stem, fc, BN unchanged)."""
    rows = []
    for t in TIER_ORDER:
        k = widths[t]
        dense = param_count(k)
        ms = tri_masks(k, widths)
        conv_dense = sum(int(np.prod(m.shape[:2])) * 9 if "downsample" not in key
                         else int(np.prod(m.shape[:2])) for key, m in ms.items())
        conv_kept = sum(int(m.sum().item()) * (1 if "downsample" in key else 9)
                        for key, m in ms.items())
        rows.append({"tier": t, "dense": dense, "nonzero": dense - conv_dense + conv_kept,
                     "block_conv_dense": conv_dense, "block_conv_kept": conv_kept})
    return rows


# ── forward with prefix exits ──────────────────────────────────────────────

def forward_features(model: HeteroResNet, x: torch.Tensor) -> torch.Tensor:
    """HeteroResNet.forward without the fc layer: the pooled feature."""
    x = F.relu(model.bn1(model.conv1(x)), inplace=False)
    for s in range(4):
        x = getattr(model, f"layer{s+1}")(x)
    return model.avgpool(x).flatten(1)


def exit_logits(model: HeteroResNet, h: torch.Tensor, s4: int) -> torch.Tensor:
    return F.linear(h[:, :s4], model.fc.weight[:, :s4], model.fc.bias)


def block_outputs(model: HeteroResNet, x: torch.Tensor) -> List[torch.Tensor]:
    """Every block output plus the pooled feature (self-test only)."""
    outs = []
    h = F.relu(model.bn1(model.conv1(x)), inplace=False)
    outs.append(h)
    for s in range(4):
        for blk in getattr(model, f"layer{s+1}"):
            h = blk(h)
            outs.append(h)
    outs.append(model.avgpool(h).flatten(1))
    return outs


# ── the client ─────────────────────────────────────────────────────────────

def make_tri_client_class():
    """Imported lazily: run_resnet_study imports this module."""
    import run_resnet_study as rrs

    class ResNetTriClient(rrs.ResNetClient):
        """Masks (and, with exits=True, one-pass prefix exits). Widths, masks
        and the exit switch are per-instance (gotcha 1: Ray ships imported
        classes by reference, so nothing here lives on the class)."""

        def __init__(self, cid, train_dataset, test_dataset, global_model,
                     tier, widths, exits: bool = True):
            super().__init__(cid, train_dataset, test_dataset, global_model,
                             tier, widths)
            self.exits = bool(exits)
            self.masks = tri_masks(widths[tier], widths)
            below = TIER_ORDER[:TIER_ORDER.index(tier)]
            self.exit_s4 = [min(int(widths[t][3]), int(widths[tier][3]))
                            for t in below]

        def _local_train(self, sub) -> float:
            masks = {k: m.to(self.device) for k, m in self.masks.items()}
            named = dict(sub.named_parameters())
            apply_masks(sub, masks)
            sub.train()
            opt = torch.optim.Adam(sub.parameters(), lr=het.LEARNING_RATE)
            gn = []
            for _ in range(het.LOCAL_EPOCHS):
                for x, y in self.train_loader:
                    x, y = x.to(self.device), y.to(self.device)
                    opt.zero_grad()
                    h = forward_features(sub, x)
                    out = sub.fc(h)
                    loss = F.cross_entropy(out, y)
                    if self.exits and self.exit_s4:
                        teacher = F.softmax(out.detach() / KD_T, dim=1)
                        for s4 in self.exit_s4:
                            o = exit_logits(sub, h, s4)
                            loss = loss + LAMBDA_KD * KD_T ** 2 * F.kl_div(
                                F.log_softmax(o / KD_T, dim=1), teacher,
                                reduction="batchmean")
                    loss.backward()
                    with torch.no_grad():
                        for key, m in masks.items():
                            if named[key].grad is not None:
                                named[key].grad.mul_(m)
                    gn.append(sum(p.grad.detach().norm(2).item() ** 2
                                  for p in sub.parameters()
                                  if p.grad is not None) ** 0.5)
                    torch.nn.utils.clip_grad_norm_(sub.parameters(), het.GRAD_CLIP)
                    opt.step()
                    apply_masks(sub, masks)
            return float(np.mean(gn)) if gn else 0.0

    return ResNetTriClient


# ── self-test ──────────────────────────────────────────────────────────────

def _prefix_load(sub: nn.Module, full: nn.Module) -> None:
    from resnet_sandwich import _prefix_load as pl
    pl(sub, full)


def _randomise(model: nn.Module, seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.copy_(1.0 + 0.3 * torch.randn(m.weight.shape, generator=g))
                m.bias.copy_(0.1 * torch.randn(m.bias.shape, generator=g))
                m.running_mean.copy_(0.2 * torch.randn(m.running_mean.shape, generator=g))
                m.running_var.copy_(0.5 + torch.rand(m.running_var.shape, generator=g))


def selftest(widths=None) -> bool:
    torch.manual_seed(0)
    if widths is None:
        widths = {t: uniform_vector(m) for t, m in
                  (("low", 0.25), ("mid", 0.5), ("high", 1.0))}
    ok = True
    W = widths

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    print("=" * 74)
    print(f"  1. PREFIX EQUIVALENCE  low={W['low']}  mid={W['mid']}")
    print("=" * 74)
    models = {t: HeteroResNet(1.0, widths=widths_from_vector(W[t])) for t in TIER_ORDER}
    full = models["high"]
    _randomise(full)
    apply_masks(full, tri_masks(W["high"], W))
    for t in ("low", "mid"):
        _prefix_load(models[t], full)
    x = torch.randn(8, 3, 32, 32)
    for mode in ("eval", "train"):
        for big, small in (("high", "low"), ("high", "mid"), ("mid", "low")):
            mb, ms = models[big], models[small]
            for m in (mb, ms):
                m.train(mode == "train")
            with torch.no_grad():
                ob, os_ = block_outputs(mb, x), block_outputs(ms, x)
                d = max((a[:, :b.shape[1]] - b).abs().max().item()
                        for a, b in zip(ob, os_))
                hb = forward_features(mb, x)
                de = (exit_logits(mb, hb, W[small][3]) - ms(x)).abs().max().item()
            check(f"{mode:5s} {small}-prefix of {big}: blocks+pool", d < 1e-5, f"max|diff|={d:.2e}")
            check(f"{mode:5s} {small}-exit of {big} == {small} logits", de < 1e-5, f"max|diff|={de:.2e}")
    # control: without masks the prefix property must FAIL (the test can detect)
    dense = HeteroResNet(1.0); _randomise(dense); low = models["low"]
    _prefix_load(low, dense); dense.eval(); low.eval()
    with torch.no_grad():
        d = max((a[:, :b.shape[1]] - b).abs().max().item()
                for a, b in zip(block_outputs(dense, x), block_outputs(low, x)))
    check("control: unmasked model is NOT prefix-equivalent", d > 1e-3, f"max|diff|={d:.2e}")

    print("=" * 74)
    print("  2. MASKED ENTRIES STAY EXACTLY 0 (5 local steps, then aggregation)")
    print("=" * 74)
    import local_beflearn as lb
    from torch.utils.data import TensorDataset
    Tri = make_tri_client_class()
    gfull = HeteroResNet(1.0); _randomise(gfull, 1)
    apply_masks(gfull, tri_masks(W["high"], W))
    params = [v.cpu().numpy() for v in gfull.state_dict().values()]
    ds = TensorDataset(torch.randn(80, 3, 32, 32), torch.randint(0, 10, (80,)))
    old_ep = het.LOCAL_EPOCHS
    het.LOCAL_EPOCHS = 1
    uploads = []
    try:
        for t in TIER_ORDER:
            c = Tri(cid=0, train_dataset=ds, test_dataset=ds, global_model=gfull,
                    tier=t, widths=W, exits=True)
            c.device = torch.device("cpu")
            sub = c._build_sub_model().cpu()
            from collections import OrderedDict
            sub.load_state_dict(OrderedDict(
                {k: torch.tensor(v) for k, v in
                 zip(sub.state_dict().keys(), c._extract_sub_params(params))}), strict=True)
            n_batches = len(c.train_loader)
            c._local_train(sub)
            bad = 0
            for key, m in c.masks.items():
                bad += int((dict(sub.named_parameters())[key].detach()[m.expand_as(
                    dict(sub.named_parameters())[key]) == 0] != 0).sum().item())
            check(f"{t:4s} client: masked entries after {n_batches} steps", bad == 0,
                  f"nonzero={bad}")
            uploads.append(([v.cpu().numpy() for v in sub.state_dict().values()], 50.0 + 10 * len(uploads)))
    finally:
        het.LOCAL_EPOCHS = old_ep
    gsd = OrderedDict((k, v.float()) for k, v in gfull.state_dict().items())
    new_sd, _ = lb.containment_caa_aggregate(gsd, uploads, use_gamma=False)
    fm = tri_masks(W["high"], W)
    bad = sum(int((new_sd[k][m.expand_as(new_sd[k]) == 0] != 0).sum().item())
              for k, m in fm.items())
    check("after containment aggregation", bad == 0, f"nonzero={bad}")

    print("=" * 74)
    print("  3. TRANSMITTED VALUES (params + BN buffers), dense vs nonzero")
    print("=" * 74)
    print(f"  {'tier':<6}{'dense':>12}{'nonzero':>12}{'saved':>8}   "
          f"{'block convs dense':>18}{'kept':>12}{'saved':>8}")
    for r in mask_report(W):
        print(f"  {r['tier']:<6}{r['dense']:>12,}{r['nonzero']:>12,}"
              f"{100*(1-r['nonzero']/r['dense']):>7.1f}%   "
              f"{r['block_conv_dense']:>18,}{r['block_conv_kept']:>12,}"
              f"{100*(1-r['block_conv_kept']/r['block_conv_dense']):>7.1f}%")

    print("=" * 74)
    print("  4. RAY CLOUDPICKLE ROUND TRIP (per-instance state survives)")
    print("=" * 74)
    from ray import cloudpickle
    c = Tri(cid=0, train_dataset=ds, test_dataset=ds, global_model=gfull,
            tier="mid", widths=W, exits=False)
    c2 = cloudpickle.loads(cloudpickle.dumps(c))
    same = (c2.exits is False and c2.widths == W and c2.exit_s4 == c.exit_s4
            and all(torch.equal(c.masks[k], c2.masks[k]) for k in c.masks))
    check("widths / masks / exits per instance", same)
    check("nothing tier-specific on the class",
          not any(hasattr(Tri, a) for a in ("masks", "exits", "exit_s4", "widths")))

    print(f"\n  SELFTEST {'PASSED' if ok else 'FAILED'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(0 if selftest() else 1)
    print(__doc__)
