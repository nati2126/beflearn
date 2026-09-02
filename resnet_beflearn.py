from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


RESNET18_STAGES = [64, 128, 256, 512]
BLOCKS_PER_STAGE = [2, 2, 2, 2]
STAGE_STRIDES = [1, 2, 2, 2]
CH_FLOOR = 8


def _w(c: int, mult: float) -> int:
    return max(CH_FLOOR, int(round(c * mult)))


class BasicBlock(nn.Module):
    """Standard BasicBlock, but with the internal width decoupled from the
    stage width so the allocator can size it independently."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, stride: int,
                 downsample: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = (nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
            nn.BatchNorm2d(out_ch)) if downsample else None)

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)
        out = self.bn2(self.conv2(out))
        return F.relu(out + idt, inplace=False)


class HeteroResNet(nn.Module):
    """CIFAR ResNet-18. `widths` overrides the uniform multiplier and is what
    the lambda-path allocator produces:
        widths = {"stage": [W1..W4], "block": [[B10,B11],[B20,B21],...]}
    """

    def __init__(self, width_mult: float = 1.0, num_classes: int = 10,
                 widths: Optional[dict] = None):
        super().__init__()
        self.width_mult = width_mult
        if widths is None:
            stage = [_w(c, width_mult) for c in RESNET18_STAGES]
            block = [[stage[s]] * BLOCKS_PER_STAGE[s] for s in range(4)]
        else:
            stage = list(widths["stage"])
            block = [list(b) for b in widths["block"]]
        self.stage_widths, self.block_widths = stage, block

        self.conv1 = nn.Conv2d(3, stage[0], 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(stage[0])
        in_ch = stage[0]
        for s in range(4):
            blocks = []
            for k in range(BLOCKS_PER_STAGE[s]):
                stride = STAGE_STRIDES[s] if k == 0 else 1
                need_ds = (k == 0 and (stride != 1 or in_ch != stage[s]))
                blocks.append(BasicBlock(in_ch, block[s][k], stage[s],
                                         stride, need_ds))
                in_ch = stage[s]
            setattr(self, f"layer{s+1}", nn.Sequential(*blocks))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage[3], num_classes)
        self._init_weights(zero_init_residual=True)

    def _init_weights(self, zero_init_residual: bool = True):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0.0)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=False)
        for s in range(4):
            x = getattr(self, f"layer{s+1}")(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class Group:
    """A zero-invariant coupled channel set.

    producers : modules whose OUTPUT dim (dim 0) is this group's width
    bns       : BatchNorms normalising this group's channels
    consumers : modules whose INPUT dim (dim 1) is this group's width
    """

    def __init__(self, name: str, width: int, kind: str):
        self.name, self.width, self.kind = name, width, kind
        self.producers: List[nn.Module] = []
        self.bns: List[nn.BatchNorm2d] = []
        self.consumers: List[nn.Module] = []

    def __repr__(self):
        return (f"Group({self.name}, {self.kind}, w={self.width}, "
                f"prod={len(self.producers)}, bn={len(self.bns)}, "
                f"cons={len(self.consumers)})")


def dependency_groups(model: HeteroResNet) -> List[Group]:
    """12 groups for ResNet-18: 4 coupled residual streams + 8 free block
    internals. Order is [stage1..4, block(1,0), block(1,1), ..., block(4,1)]
    and is FIXED — the score vectors and quota vectors follow this order."""
    S = model.stage_widths
    groups: List[Group] = []

    for s in range(4):
        g = Group(f"stage{s+1}", S[s], "coupled")
        layer = getattr(model, f"layer{s+1}")
        if s == 0:
            g.producers.append(model.conv1)
            g.bns.append(model.bn1)
        for k, blk in enumerate(layer):
            g.producers.append(blk.conv2)
            g.bns.append(blk.bn2)
            if blk.downsample is not None:
                g.producers.append(blk.downsample[0])
                g.bns.append(blk.downsample[1])
            if k > 0 or s == 0:
                g.consumers.append(blk.conv1)
                if blk.downsample is not None:
                    g.consumers.append(blk.downsample[0])
        if s < 3:
            nxt = getattr(model, f"layer{s+2}")[0]
            g.consumers.append(nxt.conv1)
            if nxt.downsample is not None:
                g.consumers.append(nxt.downsample[0])
        else:
            g.consumers.append(model.fc)
        groups.append(g)

    for s in range(4):
        for k, blk in enumerate(getattr(model, f"layer{s+1}")):
            g = Group(f"block{s+1}_{k}", blk.conv1.out_channels, "free")
            g.producers.append(blk.conv1)
            g.bns.append(blk.bn1)
            g.consumers.append(blk.conv2)
            groups.append(g)
    return groups


def apply_group_permutation(model: HeteroResNet,
                            perms: Sequence[np.ndarray]) -> None:
    """Function-preserving channel relabelling, one permutation per group.
    After this, 'first k channels' == 'top-k by group saliency', so the
    existing prefix-slicing extraction implements structured ResNet BEFLearn
    unchanged."""
    groups = dependency_groups(model)
    assert len(perms) == len(groups), f"{len(perms)} perms, {len(groups)} groups"
    with torch.no_grad():
        for g, p_np in zip(groups, perms):
            p = torch.as_tensor(np.asarray(p_np).copy(), dtype=torch.long)
            assert p.numel() == g.width, f"{g.name}: perm {p.numel()} vs {g.width}"
            for m in g.producers:
                m.weight.data = m.weight.data[p].clone()
                if getattr(m, "bias", None) is not None:
                    m.bias.data = m.bias.data[p].clone()
            for bn in g.bns:
                bn.weight.data = bn.weight.data[p].clone()
                bn.bias.data = bn.bias.data[p].clone()
                bn.running_mean.data = bn.running_mean.data[p].clone()
                bn.running_var.data = bn.running_var.data[p].clone()
            for m in g.consumers:
                m.weight.data = m.weight.data[:, p].clone()


class score_ctx:
    """Scoring context. Snapshots BN running statistics AND the residual-branch
    gamma, sets every bn2.weight to 1.0 for the duration, restores on exit.

    Rationale: the mask is a STRUCTURAL decision made once on the server, not
    a weight decision. It need not be taken at the same point in parameter
    space that training starts from. Scoring at gamma = 0 measures nothing
    (see selftest 4); scoring at gamma = 1 measures the branch."""

    def __init__(self, model: nn.Module, neutralise_residual_gamma: bool = True):
        self.model, self.neutralise = model, neutralise_residual_gamma
        self.bn_snap: Dict[str, tuple] = {}
        self.gamma_snap: Dict[str, torch.Tensor] = {}

    def __enter__(self):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                self.bn_snap[n] = (m.running_mean.detach().clone(),
                                   m.running_var.detach().clone(),
                                   m.num_batches_tracked.detach().clone())
        if self.neutralise:
            for n, m in self.model.named_modules():
                if isinstance(m, BasicBlock):
                    self.gamma_snap[n] = m.bn2.weight.detach().clone()
                    with torch.no_grad():
                        m.bn2.weight.fill_(1.0)
        return self

    def __exit__(self, *exc):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.BatchNorm2d) and n in self.bn_snap:
                rm, rv, nb = self.bn_snap[n]
                m.running_mean.data.copy_(rm)
                m.running_var.data.copy_(rv)
                m.num_batches_tracked.data.copy_(nb)
            if isinstance(m, BasicBlock) and n in self.gamma_snap:
                with torch.no_grad():
                    m.bn2.weight.copy_(self.gamma_snap[n])
        self.model.zero_grad(set_to_none=False)
        return False


def group_snip_scores(model: HeteroResNet, proxy_loader, device,
                      neutralise_residual_gamma: bool = True,
                      criterion: str = "abs_sum") -> List[np.ndarray]:
    """One saliency vector per dependency group.

    NORMALISE-THEN-AVERAGE, not sum. Two scale problems compound on ResNet:
    gradient magnitude varies with depth (so raw scores are not comparable
    across the layers of one group), and groups have DIFFERENT CARDINALITY
    (stage1 draws from 3 convs, stage4 from 5). Summing biases the allocator
    toward large groups. It would not affect ranking WITHIN a group -- so
    nesting and extraction stay safe either way -- but the budget allocator
    compares marginal value ACROSS groups, and there it matters.
    """
    model = model.to(device)
    with score_ctx(model, neutralise_residual_gamma):
        model.train()
        model.zero_grad()
        ce = nn.CrossEntropyLoss()
        for x, y in proxy_loader:
            ce(model(x.to(device)), y.to(device)).backward()

        scores = []
        for g in dependency_groups(model):
            per_member = []
            for m in g.producers:
                w, gr = m.weight, m.weight.grad
                if gr is None:
                    continue
                if criterion == "abs_sum":
                    s = (w * gr).abs().sum(dim=(1, 2, 3))
                elif criterion == "taylor_signed":
                    s = (w * gr).sum(dim=(1, 2, 3)).abs()
                else:
                    raise ValueError(criterion)
                s = s.detach().float().cpu().numpy()
                per_member.append(s / (s.mean() + 1e-12))
            scores.append(np.mean(per_member, axis=0) if per_member
                          else np.ones(g.width))
    return scores


def degeneracy_report(scores: Sequence[np.ndarray], groups: Sequence[Group],
                      eps: float = 1e-10) -> List[dict]:
    """Fraction of channels per group whose saliency is numerically zero, and
    the coefficient of variation. Report this in the thesis: under the default
    zero-init it is ~100% in every block group, which is the diagnostic that
    turns a silent failure into a finding."""
    out = []
    for g, s in zip(groups, scores):
        s = np.asarray(s, dtype=float)
        out.append({"group": g.name, "kind": g.kind, "n": int(s.size),
                    "frac_zero": float((np.abs(s) < eps).mean()),
                    "cv": float(s.std() / (abs(s.mean()) + 1e-12))})
    return out


def widths_from_vector(k: Sequence[int]) -> dict:
    """[W1..W4, B10,B11, B20,B21, B30,B31, B40,B41] -> widths dict."""
    k = list(int(v) for v in k)
    return {"stage": k[:4],
            "block": [[k[4 + 2 * s], k[5 + 2 * s]] for s in range(4)]}


def param_count(k: Sequence[int], num_classes: int = 10,
                count_bn_buffers: bool = True) -> int:
    """Transmitted values. BN contributes 4 per channel when buffers are
    counted (2 affine + 2 running statistics), matching Eq. (3.6)."""
    w = widths_from_vector(k)
    S, B = w["stage"], w["block"]
    bnf = 4 if count_bn_buffers else 2
    n = 3 * S[0] * 9 + bnf * S[0]
    for s in range(4):
        for j in range(BLOCKS_PER_STAGE[s]):
            in_ch = S[s] if j > 0 else (S[0] if s == 0 else S[s - 1])
            mid = B[s][j]
            n += in_ch * mid * 9 + bnf * mid
            n += mid * S[s] * 9 + bnf * S[s]
            if j == 0 and s > 0:
                n += in_ch * S[s] + bnf * S[s]
    n += S[3] * num_classes + num_classes
    return n


def uniform_vector(mult: float) -> List[int]:
    st = [_w(c, mult) for c in RESNET18_STAGES]
    return st + [st[s] for s in range(4) for _ in range(2)]


GROUP_FLOOR = 8
FREE_TO_COUPLED_MAX = 2.0


def _marginal_cost(k: List[int], g: int) -> int:
    kk = list(k); kk[g] += 1
    return param_count(kk) - param_count(k)


def _admissible(k: List[int], g: int, caps: Sequence[int]) -> bool:
    if k[g] + 1 > caps[g]:
        return False
    if g >= 4:
        s = (g - 4) // 2
        if k[g] + 1 > FREE_TO_COUPLED_MAX * k[s]:
            return False
    return True


def lambda_path(scores: Sequence[np.ndarray], budgets: Dict[str, int],
                caps: Optional[Sequence[int]] = None,
                floor: int = GROUP_FLOOR) -> dict:
    """Returns per-tier quota vectors plus the addition sequence and the
    ratio at which each channel entered (the discrete lambda path)."""
    G = len(scores)
    caps = list(caps) if caps is not None else [len(s) for s in scores]
    srt = [np.sort(np.asarray(s, dtype=float))[::-1] for s in scores]
    k = [min(floor, caps[g]) for g in range(G)]
    order = sorted(budgets.items(), key=lambda kv: kv[1])

    seq: List[Tuple[int, float, int]] = []
    quotas: Dict[str, List[int]] = {}
    for tier, budget in order:
        while True:
            best, best_g, best_c = -1.0, -1, 0
            for g in range(G):
                if not _admissible(k, g, caps):
                    continue
                c = _marginal_cost(k, g)
                if c <= 0:
                    continue
                r = srt[g][k[g]] / c
                if r > best:
                    best, best_g, best_c = r, g, c
            if best_g < 0:
                break
            k[best_g] += 1
            if param_count(k) > budget:
                k[best_g] -= 1
                break
            seq.append((best_g, best, best_c))
        quotas[tier] = list(k)

    tiers = [t for t, _ in order]
    for a, b in zip(tiers, tiers[1:]):
        assert all(x <= y for x, y in zip(quotas[a], quotas[b])), \
            "nesting violated -- greedy is not monotone, investigate"
    return {"quotas": quotas, "sequence": seq,
            "achieved": {t: param_count(v) for t, v in quotas.items()},
            "budgets": dict(budgets)}


def _fake_proxy(n=256, bs=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=bs)


def selftest():
    torch.manual_seed(0); np.random.seed(0)
    ok = True

    print("=" * 74); print("  1. FUNCTION-PRESERVING GROUP PERMUTATION"); print("=" * 74)
    m = HeteroResNet(1.0); m.eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, BasicBlock):
                mod.bn2.weight.normal_(1.0, 0.2)
            if isinstance(mod, nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.3); mod.running_var.uniform_(0.5, 1.5)
    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        y0 = m(x)
    gs = dependency_groups(m)
    rng = np.random.RandomState(1)
    apply_group_permutation(m, [rng.permutation(g.width) for g in gs])
    with torch.no_grad():
        y1 = m(x)
    dev = (y0 - y1).abs().max().item()
    print(f"  groups: {len(gs)}  ({sum(g.kind=='coupled' for g in gs)} coupled, "
          f"{sum(g.kind=='free' for g in gs)} free)")
    for g in gs[:4]:
        print(f"    {g}")
    print(f"  max |output deviation| = {dev:.3e}   "
          f"{'PASS' if dev < 1e-4 else 'FAIL'}")
    ok &= dev < 1e-4

    print("\n" + "=" * 74); print("  2. SIZE MAPPING AND DEADLINE"); print("=" * 74)
    print(f"  {'tier':<6}{'kappa':>7}{'params':>12}{'MB':>9}{'% full':>9}"
          f"{'uplink':>9}{'upload s':>11}")
    for tier, mult, bw in (("low", 0.25, 0.1), ("mid", 0.50, 2.0), ("high", 1.0, 10.0)):
        k = uniform_vector(mult)
        pred = param_count(k)
        net = HeteroResNet(mult)
        real = (sum(p.numel() for p in net.parameters())
                + sum(b.numel() for b in net.buffers()
                      if b.dtype.is_floating_point))
        mb = pred * 4 / 1024 ** 2
        full = param_count(uniform_vector(1.0))
        t = mb * 8 / bw
        flag = "OK" if pred == real else f"MISMATCH real={real}"
        print(f"  {tier:<6}{mult:>7.2f}{pred:>12,}{mb:>9.2f}"
              f"{100*pred/full:>9.1f}{bw:>9}{t:>11.1f}  {flag}")
        ok &= (pred == real)
    print(f"  T_max = 300 s -> Low tier {'inside' if t is not None else ''} "
          f"deadline: {'PASS' if param_count(uniform_vector(0.25))*4/1024**2*8/0.1 < 300 else 'FAIL'}")

    print("\n" + "=" * 74); print("  3. NESTING UNDER PREFIX SLICING"); print("=" * 74)
    keys = list(HeteroResNet(1.0).state_dict().keys())
    same_order = all(list(HeteroResNet(w).state_dict().keys()) == keys
                     for w in (0.25, 0.5))
    print(f"  state_dict key order identical across widths: "
          f"{'PASS' if same_order else 'FAIL'}  ({len(keys)} entries)")
    ok &= same_order
    shapes_ok = True
    sdL, sdM, sdH = (HeteroResNet(w).state_dict() for w in (0.25, 0.5, 1.0))
    for kk in keys:
        a, b, c = sdL[kk].shape, sdM[kk].shape, sdH[kk].shape
        if not (len(a) == len(b) == len(c)
                and all(u <= v <= w2 for u, v, w2 in zip(a, b, c))):
            shapes_ok = False; print(f"    FAIL {kk}: {a} {b} {c}")
    print(f"  every tensor L <= M <= H dimension-wise: "
          f"{'PASS' if shapes_ok else 'FAIL'}")
    ok &= shapes_ok

    print("\n" + "=" * 74); print("  4. SNIP ZERO-GRADIENT TRAP (zero_init_residual)"); print("=" * 74)
    proxy = _fake_proxy()
    for label, neutral in (("gamma = 0 (default init)", False),
                           ("gamma = 1 (score_ctx fix)", True)):
        mm = HeteroResNet(1.0)
        sc = group_snip_scores(mm, proxy, torch.device("cpu"),
                               neutralise_residual_gamma=neutral)
        rep = degeneracy_report(sc, dependency_groups(mm))
        fz_free = np.mean([r["frac_zero"] for r in rep if r["kind"] == "free"])
        fz_coup = np.mean([r["frac_zero"] for r in rep if r["kind"] == "coupled"])
        cv_free = np.mean([r["cv"] for r in rep if r["kind"] == "free"])
        print(f"  {label:<28} free groups: frac_zero {fz_free:5.1%}  "
              f"CV {cv_free:6.4f} | coupled: frac_zero {fz_coup:5.1%}")
    print("  -> under the default init EVERY block-internal saliency is exactly")
    print("     zero, so the ranking inside every block is tie-breaking noise.")

    print("\n" + "=" * 74); print("  5. LAMBDA-PATH ALLOCATOR"); print("=" * 74)
    mm = HeteroResNet(1.0)
    sc = group_snip_scores(mm, proxy, torch.device("cpu"),
                           neutralise_residual_gamma=True)
    budgets = {"low": param_count(uniform_vector(0.25)),
               "mid": param_count(uniform_vector(0.50))}
    res = lambda_path(sc, budgets, caps=[g.width for g in dependency_groups(mm)])
    names = [g.name for g in dependency_groups(mm)]
    print(f"  {'group':<12}{'uniform L':>11}{'path L':>9}"
          f"{'uniform M':>11}{'path M':>9}")
    uL, uM = uniform_vector(0.25), uniform_vector(0.50)
    for i, nm in enumerate(names):
        print(f"  {nm:<12}{uL[i]:>11}{res['quotas']['low'][i]:>9}"
              f"{uM[i]:>11}{res['quotas']['mid'][i]:>9}")
    for t in ("low", "mid"):
        a, b = res["achieved"][t], res["budgets"][t]
        print(f"  {t}: achieved {a:,} / budget {b:,}  ({100*a/b:.2f}% of budget)")
    print(f"  nesting L <= M: PASS (asserted inside lambda_path)")

    print("\n" + "#" * 74)
    print(f"#  SELFTEST: {'ALL STRUCTURAL CHECKS PASS' if ok else 'FAILURES ABOVE'}")
    print("#" * 74)
    return ok


if __name__ == "__main__":
    selftest()
