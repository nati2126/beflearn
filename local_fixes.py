import os
import sys
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import flwr as fl
from flwr.common import ndarrays_to_parameters

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb
import local_beflearn as lb

DEVICE   = lb.DEVICE
CKPT_DIR = os.path.abspath("./results/ckpt")

SNIP_FULL_PROXY = True
BN_RECAL_BATCHES = 50


def recalibrate_bn_fixed(model: nn.Module, loader, device,
                         max_batches: int = BN_RECAL_BATCHES) -> None:
    """Static-BN re-estimation with momentum=None (cumulative average):
    unbiased for ANY number of batches, unlike the EMA default which needs
    ~50 batches to forget the reset values. Original momenta are restored."""
    saved = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            saved[name] = m.momentum
            m.momentum = None
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for bi, (images, _) in enumerate(loader):
            model(images.to(device))
            if bi + 1 >= max_batches:
                break
    model.eval()
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = saved[name]


class FixedRecalClient(sb.StructuralClient):
    """RecalStructuralClient with the cumulative-average BN fix."""

    def evaluate(self, parameters, config):
        full = het.HeteroVGG(1.0).to(self.device)
        sd = OrderedDict({k: torch.tensor(v).to(self.device)
                          for k, v in zip(full.state_dict().keys(), parameters)})
        full.load_state_dict(sd, strict=True)
        full.eval()
        criterion = nn.CrossEntropyLoss()
        tl = 0.0; correct = 0; total = 0
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                out = full(images)
                tl += criterion(out, labels).item() * labels.size(0)
                correct += (out.argmax(1) == labels).sum().item()
                total += labels.size(0)
        acc_full = correct / total

        if self.width_mult >= 1.0:
            acc_tier = acc_full
        else:
            sub_params = self._extract_sub_params(parameters)
            sub = self._build_sub_model()
            sd2 = OrderedDict({k: torch.tensor(v).to(self.device)
                               for k, v in zip(sub.state_dict().keys(),
                                               sub_params)})
            sub.load_state_dict(sd2, strict=True)
            recalibrate_bn_fixed(sub, self.train_loader, self.device)
            c2 = 0; t2 = 0
            with torch.no_grad():
                for images, labels in self.test_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    c2 += (sub(images).argmax(1) == labels).sum().item()
                    t2 += labels.size(0)
            acc_tier = c2 / t2

        return tl / total, total, {"accuracy": acc_full, "acc_tier": acc_tier,
                                   "tier": self.tier, "cid": self.cid}


def make_fixed_client_fn(client_datasets, test_dataset, global_model, tier_map):
    def client_fn(cid: str):
        c = int(cid)
        return FixedRecalClient(
            cid=c, train_dataset=client_datasets[c],
            test_dataset=test_dataset, global_model=global_model,
            tier=tier_map[c]).to_client()
    return client_fn


def build_datasets_v2(partition_seed: int = 42):
    """lb.build_datasets_with_proxy but with the Dirichlet partition seed
    passed EXPLICITLY (the het default is frozen at 42 by default-arg binding;
    setting het.SEED does not change it). Proxy holdout stays fixed at
    PROXY_SEED=42 so Assumption A1 is identical across all partitions."""
    lb.ensure_cifar10_local()
    td, tl, ed, el = het.load_cifar10_raw()

    rng = np.random.RandomState(lb.PROXY_SEED)
    per_class = lb.PROXY_SIZE // 10
    proxy_idx: List[int] = []
    for c in range(10):
        idx = np.where(tl == c)[0]
        proxy_idx.extend(rng.choice(idx, per_class, replace=False).tolist())
    proxy_idx = np.array(sorted(proxy_idx))
    mask = np.ones(len(tl), dtype=bool); mask[proxy_idx] = False

    ft = het.NumpyCIFAR10(td[mask], tl[mask])
    fe = het.NumpyCIFAR10(ed, el)
    parts = het.dirichlet_partition(tl[mask], het.NUM_CLIENTS,
                                    het.DIRICHLET_ALPHA, seed=partition_seed)
    cds = {i: Subset(ft, p) for i, p in enumerate(parts)}
    proxy_ds = het.NumpyCIFAR10(td[proxy_idx], tl[proxy_idx])
    proxy_loader = DataLoader(proxy_ds, batch_size=64, shuffle=True,
                              num_workers=0, pin_memory=False)
    sizes = [len(cds[i]) for i in range(het.NUM_CLIENTS)]
    print(f"[Data] partition_seed={partition_seed} sizes={sizes} "
          f"(max share {max(sizes)/sum(sizes)*100:.1f}%) proxy={len(proxy_ds)}")
    return cds, fe, proxy_loader


def snip_scores_full_proxy(model, proxy_loader, device):
    """BN-safe SNIP over ALL proxy batches (2,000 samples), not just the
    first 8 (512). Uses the same accumulated-gradient formulation as the
    existing code: S(F) = sum_{w in F} |w * dL/dw| with the gradient of the
    total proxy loss."""
    bn_state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            bn_state[name] = (mod.running_mean.detach().clone(),
                              mod.running_var.detach().clone(),
                              mod.num_batches_tracked.detach().clone())
    model = model.to(device); model.train(); model.zero_grad()
    criterion = nn.CrossEntropyLoss()
    for images, labels in proxy_loader:
        loss = criterion(model(images.to(device)), labels.to(device))
        loss.backward()
    scores = []
    for _, conv in sb.conv_layers_in_order(model):
        g, w = conv.weight.grad, conv.weight
        s = (np.ones(conv.out_channels) if g is None else
             (g * w).abs().sum(dim=(1, 2, 3)).detach().cpu().numpy())
        scores.append(s)
    model.zero_grad()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            rm, rv, nbt = bn_state[name]
            mod.running_mean.data.copy_(rm)
            mod.running_var.data.copy_(rv)
            mod.num_batches_tracked.data.copy_(nbt)
    print(f"[SNIP] full-proxy scoring done ({lb.PROXY_SIZE} samples), BN restored.")
    return scores


def build_permutations_v2(model, experiment, proxy_loader=None, seed=42):
    convs = sb.conv_layers_in_order(model)
    if experiment in lb.SNIP_CONDS:
        fn = snip_scores_full_proxy if SNIP_FULL_PROXY else lb.snip_scores_bn_safe
        return [np.argsort(-s) for s in fn(model, proxy_loader, DEVICE)]
    if experiment == "Random":
        rng = np.random.RandomState(seed)
        return [rng.permutation(m.out_channels) for _, m in convs]
    return [np.arange(m.out_channels) for _, m in convs]


def ckpt_path(cond, seed, partition_seed):
    return os.path.join(CKPT_DIR, f"ckpt_{cond}_seed{seed}_part{partition_seed}.pt")


def run_experiment_v2(experiment: str, seed: int,
                      num_rounds: Optional[int] = None,
                      partition_seed: int = 42,
                      client_resources: Optional[dict] = None,
                      ray_init_args: Optional[dict] = None) -> List[dict]:
    assert experiment in lb.CONDITIONS, f"unknown condition {experiment}"
    nr = num_rounds or het.NUM_ROUNDS
    print("\n" + "#" * 78)
    print(f"#  FIXED STRUCTURAL VGG-11-BN  cond={experiment} seed={seed} "
          f"rounds={nr} partition={partition_seed}")
    print("#" * 78)

    het.SEED = seed
    het.set_seed(seed)
    client_ds, test_ds, proxy_loader = build_datasets_v2(partition_seed)

    tier_map = ({c: "high" for c in range(het.NUM_CLIENTS)}
                if experiment == "FedAvg"
                else {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)})

    global_model = het.HeteroVGG(1.0).to(DEVICE)
    perms = build_permutations_v2(
        global_model, experiment,
        proxy_loader=proxy_loader if experiment in lb.SNIP_CONDS else None,
        seed=seed)
    sb.apply_channel_permutation(global_model, perms)
    use_gamma = experiment in lb.GAMMA_CONDS
    print(f"[Perm] applied | [CAA] gamma {'ON' if use_gamma else 'OFF'}")

    round_data: List[dict] = []
    strategy = lb.CAAStrategy(
        global_model=global_model, client_tier_map=tier_map,
        global_round_tracker=round_data, use_gamma=use_gamma,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=het.NUM_CLIENTS, min_evaluate_clients=het.NUM_CLIENTS,
        min_available_clients=het.NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            [v.cpu().numpy() for v in global_model.state_dict().values()]))

    fl.simulation.start_simulation(
        client_fn=make_fixed_client_fn(client_ds, test_ds, global_model, tier_map),
        num_clients=het.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=nr),
        strategy=strategy,
        client_resources=client_resources or lb.LOCAL_CLIENT_RESOURCES,
        ray_init_args=ray_init_args or lb.LOCAL_RAY_INIT)

    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"condition": experiment, "seed": seed,
                "partition_seed": partition_seed,
                "state_dict": {k: v.cpu()
                               for k, v in strategy.global_model.state_dict().items()},
                "perms": [p.tolist() for p in perms],
                "tier_map": tier_map,
                "rounds": nr},
               ckpt_path(experiment, seed, partition_seed))
    print(f"[ckpt] saved -> {ckpt_path(experiment, seed, partition_seed)}")
    return round_data


if __name__ == "__main__":
    cond = sys.argv[1] if len(sys.argv) > 1 else "BEFLearn"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    nr = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else None
    ps = (int(sys.argv[sys.argv.index("--partition-seed") + 1])
          if "--partition-seed" in sys.argv else 42)
    rd = run_experiment_v2(cond, seed, num_rounds=nr, partition_seed=ps)
    evald = [e for e in rd if "accuracy" in e]
    if evald:
        last = evald[-1]
        print("\nfinal:", {k: last.get(k) for k in ("accuracy", "tier_acc", "jfi")})
