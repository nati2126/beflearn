import os
import sys
from collections import OrderedDict
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import flwr as fl
from flwr.common import ndarrays_to_parameters

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb
import local_beflearn as lb
import local_fixes as lf
import posthoc_tier_eval as pt

DEVICE = lf.DEVICE
TIER_QUOTA_FRAC = {"low": 0.25, "mid": 0.50, "high": 1.00}


def tier_quotas(model) -> Dict[str, List[int]]:
    convs = sb.conv_layers_in_order(model)
    return {t: [max(1, int(c.out_channels * f)) for _, c in convs]
            for t, f in TIER_QUOTA_FRAC.items()}


class MaskedClient(fl.client.NumPyClient):
    """Full-width training with gradients zeroed outside the tier's prefix
    (conv output-channel rows only — BN, biases, classifier full-width and
    trained by every client, mirroring the original design)."""

    def __init__(self, cid, train_dataset, test_dataset, tier, quotas):
        self.cid, self.tier, self.quotas = cid, tier, quotas
        self.device = DEVICE
        self.train_loader = DataLoader(train_dataset, batch_size=het.BATCH_SIZE,
                                       shuffle=True, num_workers=0)
        self.test_loader = DataLoader(test_dataset, batch_size=256,
                                      shuffle=False, num_workers=0)

    def _full(self, parameters):
        m = het.HeteroVGG(1.0).to(self.device)
        sd = OrderedDict({k: torch.tensor(v).to(self.device)
                          for k, v in zip(m.state_dict().keys(), parameters)})
        m.load_state_dict(sd, strict=True)
        return m

    def fit(self, parameters, config):
        model = self._full(parameters)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=het.LEARNING_RATE)
        crit = nn.CrossEntropyLoss()
        convs = sb.conv_layers_in_order(model)
        ks = self.quotas[self.tier]
        gnorms = []
        for _ in range(het.LOCAL_EPOCHS):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                crit(model(x), y).backward()
                with torch.no_grad():
                    for li, (_, conv) in enumerate(convs):
                        if ks[li] < conv.out_channels and conv.weight.grad is not None:
                            conv.weight.grad[ks[li]:] = 0.0
                gn = sum(p.grad.detach().norm(2).item() ** 2
                         for p in model.parameters() if p.grad is not None) ** 0.5
                gnorms.append(gn)
                torch.nn.utils.clip_grad_norm_(model.parameters(), het.GRAD_CLIP)
                opt.step()
        active = sum(ks[li] * (3 if li == 0 else convs[li - 1][1].out_channels) * 9
                     for li in range(len(convs)))
        nonconv = (sum(p.numel() for p in model.parameters())
                   - sum(c.weight.numel() for _, c in convs))
        comm = (active + nonconv) * 4 / 1024 ** 2
        sim_t = comm * 8 / het.TIER_SPEEDS_MBPS[self.tier]
        return ([v.cpu().numpy() for v in model.state_dict().values()],
                len(self.train_loader.dataset),
                {"comm_mb": comm, "sim_time": sim_t, "tier": self.tier,
                 "cid": self.cid, "grad_norm": float(np.mean(gnorms))})

    def evaluate(self, parameters, config):
        model = self._full(parameters)
        model.eval()
        crit = nn.CrossEntropyLoss()
        tl = c = t = 0
        with torch.no_grad():
            for x, y in self.test_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = model(x)
                tl += crit(out, y).item() * y.size(0)
                c += (out.argmax(1) == y).sum().item()
                t += y.size(0)
        acc_full = c / t
        if self.tier == "high":
            acc_tier = acc_full
        else:
            mm = self._full(parameters)
            with torch.no_grad():
                for li, (_, conv) in enumerate(sb.conv_layers_in_order(mm)):
                    k = self.quotas[self.tier][li]
                    if k < conv.out_channels:
                        conv.weight[k:] = 0.0
            mm.eval()
            c2 = t2 = 0
            with torch.no_grad():
                for x, y in self.test_loader:
                    x, y = x.to(self.device), y.to(self.device)
                    c2 += (mm(x).argmax(1) == y).sum().item()
                    t2 += y.size(0)
            acc_tier = c2 / t2
        return tl / t, t, {"accuracy": acc_full, "acc_tier": acc_tier,
                           "tier": self.tier, "cid": self.cid}


def run_masked(seed: int, num_rounds=None, partition_seed: int = 42):
    nr = num_rounds or het.NUM_ROUNDS
    print("#" * 78)
    print(f"#  MASKED (gradient-masking, controlled)  seed={seed} rounds={nr} "
          f"partition={partition_seed}")
    print("#" * 78)
    het.SEED = seed
    het.set_seed(seed)
    client_ds, test_ds, proxy_loader = lf.build_datasets_v2(partition_seed)
    tier_map = {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)}
    global_model = het.HeteroVGG(1.0).to(DEVICE)
    scores = lf.snip_scores_full_proxy(global_model, proxy_loader, DEVICE)
    perms = [np.argsort(-s) for s in scores]
    sb.apply_channel_permutation(global_model, perms)
    quotas = tier_quotas(global_model)

    round_data: List[dict] = []
    strategy = lb.CAAStrategy(
        global_model=global_model, client_tier_map=tier_map,
        global_round_tracker=round_data, use_gamma=False,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=het.NUM_CLIENTS, min_evaluate_clients=het.NUM_CLIENTS,
        min_available_clients=het.NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            [v.cpu().numpy() for v in global_model.state_dict().values()]))

    def client_fn(cid: str):
        c = int(cid)
        return MaskedClient(c, client_ds[c], test_ds, tier_map[c],
                            quotas).to_client()

    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=het.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=nr), strategy=strategy,
        client_resources=lb.LOCAL_CLIENT_RESOURCES,
        ray_init_args=lb.LOCAL_RAY_INIT)

    os.makedirs(lf.CKPT_DIR, exist_ok=True)
    path = lf.ckpt_path("Masked", seed, partition_seed)
    torch.save({"condition": "Masked", "seed": seed,
                "partition_seed": partition_seed,
                "state_dict": {k: v.cpu() for k, v
                               in strategy.global_model.state_dict().items()},
                "perms": [p.tolist() for p in perms],
                "quotas": quotas, "tier_map": tier_map, "rounds": nr},
               path)
    print(f"[ckpt] saved -> {path}")
    return round_data


def masked_eval(ckpt: str):
    """The 3-way BN-symmetric extraction comparison for Section 4.6.1."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    seed, pseed = ck["seed"], ck["partition_seed"]
    het.SEED = seed; het.set_seed(seed)
    client_ds, test_ds, _ = lf.build_datasets_v2(pseed)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    gvals = [v.numpy() for v in ck["state_dict"].values()]
    tier_map = {int(k): v for k, v in ck["tier_map"].items()}
    quotas = ck["quotas"]

    def zero_masked(tier):
        m = het.HeteroVGG(1.0).to(DEVICE)
        sd = OrderedDict({k: torch.tensor(v).to(DEVICE)
                          for k, v in zip(m.state_dict().keys(), gvals)})
        m.load_state_dict(sd, strict=True)
        with torch.no_grad():
            for li, (_, conv) in enumerate(sb.conv_layers_in_order(m)):
                k = quotas[tier][li]
                if k < conv.out_channels:
                    conv.weight[k:] = 0.0
        return m

    print("\n" + "=" * 74)
    print(f"  MASKED-EXTRACTION 3-WAY (BN-symmetric)  {os.path.basename(ckpt)}")
    print("=" * 74)
    for tier, wm in (("low", 0.25), ("mid", 0.50)):
        cids = [c for c, t in tier_map.items() if t == tier]
        mA = zero_masked(tier); mA.eval()
        accA = pt.accuracy(mA, test_loader, DEVICE)
        accB, accC = [], []
        for c in cids:
            loc = DataLoader(client_ds[c], batch_size=16, shuffle=True)
            mB = zero_masked(tier)
            pt.bn_recal(mB, loc, DEVICE, method="cumulative")
            accB.append(pt.accuracy(mB, test_loader, DEVICE))
            mC = pt.extract_tier(gvals, wm, DEVICE)
            pt.bn_recal(mC, loc, DEVICE, method="cumulative")
            accC.append(pt.accuracy(mC, test_loader, DEVICE))
        print(f"  [{tier}] A zeromask_norecal (old protocol) -> {accA*100:6.2f}%")
        print(f"  [{tier}] B zeromask_recal                  -> "
              f"{np.mean(accB)*100:6.2f}%  (min {np.min(accB)*100:.2f} / "
              f"max {np.max(accB)*100:.2f})")
        print(f"  [{tier}] C slice_recal (study protocol)    -> "
              f"{np.mean(accC)*100:6.2f}%  (min {np.min(accC)*100:.2f} / "
              f"max {np.max(accC)*100:.2f})")
    print("=" * 74)


if __name__ == "__main__":
    if "--eval-only" in sys.argv:
        masked_eval(sys.argv[-1])
        sys.exit(0)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 42
    rd = run_masked(seed)
    evald = [e for e in rd if "accuracy" in e]
    if evald:
        print("final:", {k: evald[-1].get(k) for k in ("accuracy", "tier_acc")})
    masked_eval(lf.ckpt_path("Masked", seed, 42))
