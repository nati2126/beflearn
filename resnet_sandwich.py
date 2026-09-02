from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from resnet_beflearn import (BLOCKS_PER_STAGE, STAGE_STRIDES, BasicBlock,
                             HeteroResNet, uniform_vector, widths_from_vector)


def _bn(h, bn: nn.BatchNorm2d, k: int):
    """BatchNorm on the first k channels, batch statistics, buffers untouched."""
    return F.batch_norm(h, None, None, bn.weight[:k], bn.bias[:k],
                        True, 0.0, bn.eps)


def slim_forward_resnet(model: HeteroResNet, x: torch.Tensor,
                        k: Sequence[int]) -> torch.Tensor:
    """Forward `model` restricted to the width vector k
    ([W1..W4, B10,B11, ..., B40,B41]). Gradients flow into the sliced prefixes
    of the model's own parameters, so a single optimizer step updates every
    width coherently -- no parameter copying, no separate model objects."""
    w = widths_from_vector(k)
    S, B = w["stage"], w["block"]

    h = F.conv2d(x, model.conv1.weight[:S[0], :x.shape[1]], None, 1, 1)
    h = F.relu(_bn(h, model.bn1, S[0]), inplace=False)

    for s in range(4):
        layer = getattr(model, f"layer{s+1}")
        for j, blk in enumerate(layer):
            in_ch = S[s] if j > 0 else (S[0] if s == 0 else S[s - 1])
            out_ch, mid = S[s], B[s][j]
            stride = STAGE_STRIDES[s] if j == 0 else 1

            if blk.downsample is None:
                idt = h
            else:
                idt = F.conv2d(h, blk.downsample[0].weight[:out_ch, :in_ch],
                               None, stride)
                idt = _bn(idt, blk.downsample[1], out_ch)

            o = F.conv2d(h, blk.conv1.weight[:mid, :in_ch], None, stride, 1)
            o = F.relu(_bn(o, blk.bn1, mid), inplace=False)
            o = F.conv2d(o, blk.conv2.weight[:out_ch, :mid], None, 1, 1)
            o = _bn(o, blk.bn2, out_ch)
            h = F.relu(o + idt, inplace=False)

    h = model.avgpool(h).flatten(1)[:, :S[3]]
    return F.linear(h, model.fc.weight[:, :S[3]], model.fc.bias)


TIER_ORDER = ["low", "mid", "high"]


def nested_below(tier: str) -> List[str]:
    return TIER_ORDER[:TIER_ORDER.index(tier)]


def tier_width_vectors(quotas: Optional[Dict[str, Sequence[int]]] = None
                       ) -> Dict[str, List[int]]:
    """Uniform kappa by default; pass `quotas` to use the lambda-path
    allocation instead."""
    if quotas is not None:
        return {t: list(quotas[t]) for t in TIER_ORDER}
    return {t: uniform_vector(m)
            for t, m in (("low", 0.25), ("mid", 0.50), ("high", 1.0))}


def clip_to_own(sub_k: Sequence[int], own_k: Sequence[int]) -> List[int]:
    """A narrower tier's widths, clipped to what this client actually holds."""
    return [min(int(a), int(b)) for a, b in zip(sub_k, own_k)]


def sandwich_loss(sub_model: HeteroResNet, x: torch.Tensor, y: torch.Tensor,
                  nested_ks: Sequence[Sequence[int]],
                  lambda_kd: float = 1.0, temperature: float = 2.0):
    """CE on the client's own width + inplace distillation into each nested
    width, the own-width logits acting as the soft target. Returns
    (loss, own_width_logits)."""
    out = sub_model(x)
    loss = F.cross_entropy(out, y)
    if nested_ks:
        teacher = F.softmax(out.detach() / temperature, dim=1)
        for k in nested_ks:
            o = slim_forward_resnet(sub_model, x, k)
            loss = loss + lambda_kd * (temperature ** 2) * F.kl_div(
                F.log_softmax(o / temperature, dim=1), teacher,
                reduction="batchmean")
    return loss, out


def _prefix_load(sub: nn.Module, full: nn.Module) -> None:
    """Prefix-slice the full model into the sub-model, exactly as
    het.HeteroFLClient._extract_sub_params does (positional, min-shape)."""
    fsd, ssd = full.state_dict(), sub.state_dict()
    new = {}
    for (sk, sv), (fk, fv) in zip(ssd.items(), fsd.items()):
        assert sk == fk, f"key order mismatch {sk} vs {fk}"
        slc = tuple(slice(0, min(sv.shape[d], fv.shape[d]))
                    for d in range(sv.dim()))
        new[sk] = fv[slc].clone() if sv.dim() else fv.clone()
    sub.load_state_dict(new, strict=True)


def selftest() -> bool:
    torch.manual_seed(0)
    ok = True
    print("=" * 74)
    print("  SLIM FORWARD == EXTRACTED SUB-MODEL  (the load-bearing property)")
    print("=" * 74)

    full = HeteroResNet(1.0)
    with torch.no_grad():
        for m in full.modules():
            if isinstance(m, BasicBlock):
                m.bn2.weight.normal_(1.0, 0.2)
    full.train()
    x = torch.randn(16, 3, 32, 32)

    for tier, mult in (("low", 0.25), ("mid", 0.50), ("high", 1.0)):
        sub = HeteroResNet(mult)
        _prefix_load(sub, full)
        sub.train()
        with torch.no_grad():
            a = sub(x)
            b = slim_forward_resnet(full, x, uniform_vector(mult))
        dev = (a - b).abs().max().item()
        good = dev < 1e-4
        ok &= good
        print(f"  {tier:<5} kappa={mult:<5} max|dev| = {dev:.3e}   "
              f"{'PASS' if good else 'FAIL'}")

    print("\n" + "=" * 74)
    print("  GRADIENT CONFINEMENT  (narrow pass must not touch the suffix)")
    print("=" * 74)
    full.zero_grad()
    kL = uniform_vector(0.25)
    slim_forward_resnet(full, x, kL).sum().backward()
    g = full.layer4[1].conv2.weight.grad
    W4 = kL[3]
    inside = g[:W4].abs().sum().item()
    outside = g[W4:].abs().sum().item()
    print(f"  layer4.1.conv2 grad mass: prefix {inside:.4e} | "
          f"suffix {outside:.4e}   {'PASS' if outside == 0.0 else 'FAIL'}")
    ok &= (outside == 0.0)

    print("\n" + "=" * 74)
    print("  BN BUFFER SAFETY  (narrow pass must not write running stats)")
    print("=" * 74)
    before = full.layer2[0].bn1.running_mean.detach().clone()
    nb_before = full.layer2[0].bn1.num_batches_tracked.item()
    slim_forward_resnet(full, x, kL).sum().backward()
    moved = (full.layer2[0].bn1.running_mean - before).abs().max().item()
    nb_after = full.layer2[0].bn1.num_batches_tracked.item()
    clean = moved == 0.0 and nb_before == nb_after
    print(f"  running_mean drift {moved:.3e} | num_batches "
          f"{nb_before}->{nb_after}   {'PASS' if clean else 'FAIL'}")
    ok &= clean

    print("\n" + "#" * 74)
    print(f"#  {'SANDWICH FORWARD VERIFIED' if ok else 'FAILURES ABOVE'}")
    print("#" * 74)
    return ok


if __name__ == "__main__":
    selftest()
