import os
import sys
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


VGG11_BASE = [64, 128, 256, 256, 512, 512, 512, 512]
KERNEL     = 9
LAYER_FLOOR = 16
MAX_NEIGHBOR_RATIO = 4
CLS_DIMS = {"low": (128, 64), "mid": (256, 128), "high": (512, 256)}


class VGGCustom(nn.Module):
    """VGG-11-BN with an ARBITRARY per-layer channel list (nested-compatible:
    state-dict structure identical to HeteroVGG, so min-shape prefix slicing
    in the existing extraction/aggregation works unchanged)."""

    def __init__(self, channels: List[int], fc1: int, fc2: int,
                 num_classes: int = 10):
        super().__init__()
        assert len(channels) == 8
        layers: List[nn.Module] = []
        in_ch = 3
        block_sizes = [1, 1, 2, 2, 2]
        ci = 0
        for n_convs in block_sizes:
            for _ in range(n_convs):
                oc = channels[ci]
                layers += [nn.Conv2d(in_ch, oc, 3, padding=1, bias=False),
                           nn.BatchNorm2d(oc), nn.ReLU(inplace=True)]
                in_ch = oc; ci += 1
            layers.append(nn.MaxPool2d(2, 2))
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(channels[-1], fc1), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(fc1, fc2), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(fc2, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def param_count(channels: List[int], fc1: int, fc2: int) -> int:
    """Learned parameters (conv no-bias + BN affine + classifier), matching
    HeteroVGG's counting; the exact quadratic size mapping of Section 3.3."""
    conv = sum((3 if i == 0 else channels[i - 1]) * channels[i] * KERNEL
               for i in range(8))
    bn = 2 * sum(channels)
    cls = channels[-1] * fc1 + fc1 + fc1 * fc2 + fc2 + fc2 * 10 + 10
    return conv + bn + cls


def marginal_cost(channels: List[int], layer: int, fc1: int) -> int:
    """Parameter cost of adding ONE output channel to `layer` at the current
    widths: its own kernel row (in_ch*9) + BN affine (2) + the input column it
    adds to the NEXT layer (next_out*9), or to the classifier if last layer."""
    in_ch = 3 if layer == 0 else channels[layer - 1]
    cost = in_ch * KERNEL + 2
    if layer + 1 < 8:
        cost += channels[layer + 1] * KERNEL
    else:
        cost += fc1
    return cost


def allocate_quotas(scores: List[np.ndarray],
                    budget: int, fc1: int,
                    start: Optional[List[int]] = None,
                    floor: int = LAYER_FLOOR,
                    normalise: str = "layer_mean") -> List[int]:
    """Grow per-layer quotas greedily from `start` (or the floors) until the
    learned-parameter budget is exhausted. Gain = layer-normalised saliency of
    the layer's next channel; cost = marginal_cost. Channels are assumed
    already sorted descending per layer (i.e. AFTER the saliency permutation),
    so quota k means 'the k best channels of that layer'."""
    L = len(scores)
    norm = [np.maximum(s, 1e-12) for s in scores]
    if normalise == "layer_mean":
        norm = [s / s.mean() for s in norm]
    sorted_scores = [np.sort(s)[::-1] for s in norm]

    k = list(start) if start is not None else [min(floor, len(s))
                                               for s in scores]

    def ratio_ok(l: int) -> bool:
        """Adding one channel to layer l must not exceed MAX_NEIGHBOR_RATIO x
        either neighbour's current width (architectural continuity)."""
        new = k[l] + 1
        if l > 0 and new > MAX_NEIGHBOR_RATIO * k[l - 1]:
            return False
        if l + 1 < L and new > MAX_NEIGHBOR_RATIO * k[l + 1]:
            return False
        return True
    def used():
        return param_count(k, fc1_of(k, fc1), fc2_of(fc1))
    def fc1_of(_k, f): return f
    def fc2_of(f):     return {128: 64, 256: 128, 512: 256}[f]

    while True:
        best_gain, best_l = -1.0, -1
        for l in range(L):
            if k[l] >= len(scores[l]) or not ratio_ok(l):
                continue
            cost = marginal_cost(k, l, fc1)
            gain = sorted_scores[l][k[l]] / cost
            if gain > best_gain:
                best_gain, best_l = gain, l
        if best_l < 0:
            break
        k[best_l] += 1
        if param_count(k, fc1, fc2_of(fc1)) > budget:
            k[best_l] -= 1
            placed = False
            order = sorted(range(L),
                           key=lambda l: -(sorted_scores[l][k[l]]
                                           / marginal_cost(k, l, fc1))
                           if k[l] < len(scores[l]) else 1.0)
            for l in order:
                if k[l] >= len(scores[l]) or not ratio_ok(l):
                    continue
                k[l] += 1
                if param_count(k, fc1, fc2_of(fc1)) <= budget:
                    placed = True
                    break
                k[l] -= 1
            if not placed:
                break
    return k


def nested_nonuniform_quotas(scores: List[np.ndarray]
                             ) -> Dict[str, List[int]]:
    """Low allocated from floors; Mid continues FROM Low's quotas; High=full.
    Budgets = the uniform tiers' learned-parameter counts, so total size is
    matched to the main study exactly."""
    uni = {t: [max(1, int(c * w)) for c in VGG11_BASE]
           for t, w in (("low", .25), ("mid", .5), ("high", 1.0))}
    budgets = {t: param_count(uni[t], *CLS_DIMS[t]) for t in uni}
    kL = allocate_quotas(scores, budgets["low"], CLS_DIMS["low"][0])
    kM = allocate_quotas(scores, budgets["mid"], CLS_DIMS["mid"][0], start=kL)
    kH = list(VGG11_BASE)
    assert all(a <= b <= c for a, b, c in zip(kL, kM, kH)), "nesting violated"
    return {"low": kL, "mid": kM, "high": kH,
            "budgets": budgets,
            "achieved": {"low": param_count(kL, *CLS_DIMS["low"]),
                         "mid": param_count(kM, *CLS_DIMS["mid"]),
                         "high": param_count(kH, *CLS_DIMS["high"])}}


def make_nu_client_class(tier_channels: Dict[str, List[int]],
                         sandwich: bool = False):
    """Client class for per-tier channel lists. Defined inside a function so
    Ray pickles it BY VALUE, widths included (gotcha 1: an importable class
    would be re-imported in the actor with its defaults).

    sandwich=True adds nested sub-width distillation (sandwich.SandwichClient)
    at the SOLVED widths of every lower tier, with the same lambda_kd / T /
    sub_fraction defaults as the fixed-width Sandwich condition."""
    import local_fixes as lf
    if sandwich:
        import sandwich as sw
        base = sw.SandwichClient
    else:
        base = lf.FixedRecalClient

    class NUClient(base):
        if sandwich:      # pinned here, not inherited by reference from sandwich.py
            LAMBDA_KD, KD_T, SUB_FRACTION = 1.0, 2.0, 0.34

        def _build_sub_model(self):
            ch = tier_channels[self.tier]
            f1, f2 = CLS_DIMS[self.tier]
            return VGGCustom(ch, f1, f2).to(self.device)

        def _sub_widths(self, tier):
            return {"conv": list(tier_channels[tier]), "fc": list(CLS_DIMS[tier])}

    return NUClient


def run_experiment_nu(experiment: str, seed: int,
                      num_rounds: Optional[int] = None,
                      partition_seed: int = 42, sandwich: bool = False,
                      tag: Optional[str] = None) -> List[dict]:
    """tag names the checkpoint (default: experiment). Solved-width runs MUST
    pass their own tag, or they overwrite the BEFLearn-NU checkpoint."""
    import flwr as fl
    from flwr.common import ndarrays_to_parameters
    import heterofl_vgg11bn_kaggle as het
    import structural_beflearn_kaggle as sb
    import local_beflearn as lb
    import local_fixes as lf

    assert experiment in ("BEFLearn-NU", "Random-NU")
    nr = num_rounds or het.NUM_ROUNDS
    het.SEED = seed; het.set_seed(seed)
    client_ds, test_ds, proxy_loader = lf.build_datasets_v2(partition_seed)
    tier_map = {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)}

    global_model = het.HeteroVGG(1.0).to(lf.DEVICE)
    scores = lf.snip_scores_full_proxy(global_model, proxy_loader, lf.DEVICE)

    if experiment == "BEFLearn-NU":
        perms = [np.argsort(-s) for s in scores]
    else:
        rng = np.random.RandomState(seed)
        perms = [rng.permutation(len(s)) for s in scores]
    sb.apply_channel_permutation(global_model, perms)

    q = nested_nonuniform_quotas(scores)
    print("[NU] per-layer quotas (uniform in parentheses):")
    for li in range(8):
        print(f"     conv{li+1}: L {q['low'][li]:>3} ({int(VGG11_BASE[li]*.25):>3}) "
              f"| M {q['mid'][li]:>3} ({int(VGG11_BASE[li]*.5):>3}) "
              f"| H {q['high'][li]:>3}")
    print(f"[NU] params L/M/H: {q['achieved']['low']:,} / "
          f"{q['achieved']['mid']:,} / {q['achieved']['high']:,} "
          f"(budgets {q['budgets']['low']:,} / {q['budgets']['mid']:,})")

    tier_channels = {t: q[t] for t in ("low", "mid", "high")}
    NUClient = make_nu_client_class(tier_channels, sandwich=sandwich)
    if sandwich:
        print(f"[NU] sandwich supervision ON (lambda_kd={NUClient.LAMBDA_KD}, "
              f"T={NUClient.KD_T}, sub_fraction={NUClient.SUB_FRACTION})")

    def client_fn(cid: str):
        c = int(cid)
        return NUClient(cid=c, train_dataset=client_ds[c],
                        test_dataset=test_ds, global_model=global_model,
                        tier=tier_map[c]).to_client()

    round_data: List[dict] = []
    strategy = lb.CAAStrategy(
        global_model=global_model, client_tier_map=tier_map,
        global_round_tracker=round_data, use_gamma=False,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=het.NUM_CLIENTS, min_evaluate_clients=het.NUM_CLIENTS,
        min_available_clients=het.NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            [v.cpu().numpy() for v in global_model.state_dict().values()]))

    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=het.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=nr), strategy=strategy,
        client_resources=lb.LOCAL_CLIENT_RESOURCES,
        ray_init_args=lb.LOCAL_RAY_INIT)

    os.makedirs(lf.CKPT_DIR, exist_ok=True)
    ck_tag = tag or experiment
    torch.save({"condition": ck_tag, "seed": seed,
                "partition_seed": partition_seed, "sandwich": sandwich,
                "state_dict": {k: v.cpu() for k, v
                               in strategy.global_model.state_dict().items()},
                "perms": [p.tolist() for p in perms],
                "quotas": {t: q[t] for t in ("low", "mid", "high")},
                "tier_map": tier_map, "rounds": nr},
               lf.ckpt_path(ck_tag, seed, partition_seed))
    return round_data


if __name__ == "__main__":
    if "--print-quotas" in sys.argv:
        rng = np.random.RandomState(int(sys.argv[-1]) if sys.argv[-1].isdigit()
                                    else 42)
        scores = [np.abs(rng.randn(c)) * (1 + 0.5 * i)
                  for i, c in enumerate(VGG11_BASE)]
        q = nested_nonuniform_quotas(scores)
        print("dry-run quotas:", {t: q[t] for t in ("low", "mid", "high")})
        print("achieved vs budget:",
              {t: (q["achieved"][t], q["budgets"].get(t)) for t in
               ("low", "mid", "high")})
        sys.exit(0)
    cond = sys.argv[1] if len(sys.argv) > 1 else "BEFLearn-NU"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    rd = run_experiment_nu(cond, seed)
    evald = [e for e in rd if "accuracy" in e]
    if evald:
        print("\nfinal:", {k: evald[-1].get(k)
                           for k in ("accuracy", "tier_acc", "jfi")})
