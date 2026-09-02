from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset, Subset

import flwr as fl
from flwr.common import NDArrays, ndarrays_to_parameters, parameters_to_ndarrays

import heterofl_vgg11bn_kaggle as het

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_proxy_loader(client_datasets, per_client: int = 100,
                       batch_size: int = 64) -> DataLoader:
    """Server-side proxy dataset: a small stratified sample (approximated by
    sampling `per_client` examples from each client's shard). Deterministic
    under the global seed."""
    subsets = []
    for ds in client_datasets:
        n = min(per_client, len(ds))
        subsets.append(Subset(ds, list(range(n))))
    proxy = ConcatDataset(subsets)
    return DataLoader(proxy, batch_size=batch_size, shuffle=True,
                      num_workers=0, pin_memory=False)


def conv_layers_in_order(model: nn.Module) -> List[Tuple[str, nn.Conv2d]]:
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Conv2d)]


def compute_snip_channel_scores(model: nn.Module,
                                proxy_loader: DataLoader,
                                device) -> List[np.ndarray]:
    """Filter-level SNIP: |g ⊙ w| summed over each conv OUTPUT channel.
    Returns one score vector per conv layer, in layer order."""
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    model.zero_grad()

    n_batches = 0
    for images, labels in proxy_loader:
        images, labels = images.to(device), labels.to(device)
        loss = criterion(model(images), labels)
        loss.backward()
        n_batches += 1
        if n_batches >= 8:
            break

    scores = []
    for name, conv in conv_layers_in_order(model):
        g = conv.weight.grad
        w = conv.weight
        if g is None:
            s = np.ones(conv.out_channels)
        else:
            s = (g * w).abs().sum(dim=(1, 2, 3)).detach().cpu().numpy()
        scores.append(s)
    model.zero_grad()
    print("[SNIP] per-layer channel scores:")
    for (name, conv), s in zip(conv_layers_in_order(model), scores):
        print(f"       {name:<24} ch={conv.out_channels:4d} "
              f"min={s.min():.4f} max={s.max():.4f} mean={s.mean():.4f}")
    return scores


def build_permutations(model: nn.Module, experiment: str,
                       proxy_loader=None, seed: int = 42) -> List[np.ndarray]:
    """One permutation per conv layer. BEFLearn: descending SNIP order.
    Random: seeded random order. HeteroFL/FedAvg: identity."""
    convs = conv_layers_in_order(model)
    if experiment == "BEFLearn":
        scores = compute_snip_channel_scores(model, proxy_loader, DEVICE)
        perms = [np.argsort(-s) for s in scores]
    elif experiment == "Random":
        rng = np.random.RandomState(seed)
        perms = [rng.permutation(m.out_channels) for _, m in convs]
    else:
        perms = [np.arange(m.out_channels) for _, m in convs]
    return perms


def apply_channel_permutation(model: nn.Module,
                              perms: List[np.ndarray]) -> None:
    """Reorder conv output channels (and everything that depends on them) so
    prefix slicing == top-K selection. For each conv i with permutation p:
      * conv.weight rows, conv.bias                       -> p
      * its BatchNorm weight/bias/running_mean/var        -> p
      * the NEXT conv's weight input-channel dim          -> p
      * for the LAST conv: the first Linear's in-features -> p
    A permutation of the FULL model is a pure relabeling (function-preserving);
    only the sub-model extraction changes."""
    convs = conv_layers_in_order(model)
    named = list(model.named_modules())
    name_to_idx = {n: i for i, (n, _) in enumerate(named)}
    first_linear = next(m for _, m in named if isinstance(m, nn.Linear))

    with torch.no_grad():
        for li, (cname, conv) in enumerate(convs):
            p = torch.as_tensor(perms[li].copy(), dtype=torch.long)

            conv.weight.data = conv.weight.data[p].clone()
            if conv.bias is not None:
                conv.bias.data = conv.bias.data[p].clone()

            for j in range(name_to_idx[cname] + 1, len(named)):
                mod = named[j][1]
                if isinstance(mod, nn.BatchNorm2d):
                    mod.weight.data       = mod.weight.data[p].clone()
                    mod.bias.data         = mod.bias.data[p].clone()
                    mod.running_mean.data = mod.running_mean.data[p].clone()
                    mod.running_var.data  = mod.running_var.data[p].clone()
                    break
                if isinstance(mod, nn.Conv2d):
                    break

            if li + 1 < len(convs):
                nxt = convs[li + 1][1]
                nxt.weight.data = nxt.weight.data[:, p].clone()
            else:
                first_linear.weight.data = first_linear.weight.data[:, p].clone()


class StructuralStrategy(het.HeteroFLStrategy):
    """HeteroFLStrategy with (1) per-element containment denominators and
    (2) fairness metrics computed from tier sub-model accuracy."""

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        round_comm_mb  = sum(r.metrics.get("comm_mb",  0.0) for _, r in results)
        round_sim_time = max(r.metrics.get("sim_time", 0.0) for _, r in results)
        tier_grad: Dict[str, List[float]] = {"low": [], "mid": [], "high": []}
        for _, r in results:
            tier_grad[r.metrics.get("tier", "high")].append(
                r.metrics.get("mean_grad_norm", 0.0))
        entry = {
            "round":           server_round,
            "comm_mb":         round_comm_mb,
            "sim_time":        round_sim_time,
            "tier_grad_norms": {t: float(np.mean(v)) if v else 0.0
                                for t, v in tier_grad.items()},
        }
        self.round_tracker.append(entry)

        global_sd = {k: v.cpu().float()
                     for k, v in self.global_model.state_dict().items()}
        gkeys = list(global_sd.keys())

        num = {k: torch.zeros_like(v) for k, v in global_sd.items()}
        den = {k: torch.zeros_like(v) for k, v in global_sd.items()}

        for _, fit_res in results:
            params = parameters_to_ndarrays(fit_res.parameters)
            n = float(fit_res.num_examples)
            for gi, gkey in enumerate(gkeys):
                if gi >= len(params):
                    continue
                sub = torch.tensor(params[gi]).float()
                gval = global_sd[gkey]
                slc = tuple(slice(0, min(sub.shape[d], gval.shape[d]))
                            if d < sub.ndim else slice(None)
                            for d in range(gval.ndim))
                num[gkey][slc] += n * sub
                den[gkey][slc] += n

        new_sd = {}
        for k, gval in global_sd.items():
            d = den[k]
            new_sd[k] = torch.where(d > 0, num[k] / d.clamp(min=1e-12), gval)

        self.global_model.load_state_dict(
            {k: v.to(self.device) for k, v in new_sd.items()}, strict=True)
        return ndarrays_to_parameters(
            [v.cpu().numpy() for v in self.global_model.state_dict().values()]
        ), {}

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:
            return None, {}
        total_n = sum(r.num_examples for _, r in results)
        weighted_loss = sum(r.loss * r.num_examples for _, r in results) / total_n
        weighted_acc  = sum(r.metrics.get("accuracy", 0.0) * r.num_examples
                            for _, r in results) / total_n

        tier_sum = {"low": 0.0, "mid": 0.0, "high": 0.0}
        tier_n   = {"low": 0,   "mid": 0,   "high": 0}
        client_accs = []
        for _, r in results:
            t = r.metrics.get("tier", "high")
            a = r.metrics.get("acc_tier", r.metrics.get("accuracy", 0.0))
            tier_sum[t] += a * r.num_examples
            tier_n[t]   += r.num_examples
            client_accs.append(a)
        tier_acc = {t: tier_sum[t] / tier_n[t] if tier_n[t] > 0 else 0.0
                    for t in tier_sum}
        s1 = sum(client_accs); s2 = sum(a * a for a in client_accs)
        nC = len(client_accs)
        jfi = (s1 ** 2) / (nC * s2) if s2 > 0 else 1.0

        for e in self.round_tracker:
            if e["round"] == server_round:
                e["accuracy"]  = weighted_acc
                e["tier_acc"]  = tier_acc
                e["jfi"]       = jfi
                e["loss"]      = weighted_loss
        print(f"[Eval r{server_round:02d}] "
              f"full={weighted_acc:.4f} loss={weighted_loss:.4f} | "
              f"sub Low:{tier_acc['low']:.4f} Mid:{tier_acc['mid']:.4f} "
              f"High:{tier_acc['high']:.4f} | JFI:{jfi:.4f}")
        return weighted_loss, {"accuracy": weighted_acc}


class StructuralClient(het.HeteroFLClient):
    """HeteroFLClient with (1) an explicit tier override (for the FedAvg
    condition) and (2) dual evaluation: full model + own tier sub-model."""

    def __init__(self, cid, train_dataset, test_dataset, global_model,
                 tier: str):
        super().__init__(cid, train_dataset, test_dataset, global_model)
        self.tier       = tier
        self.width_mult = het.WIDTH_MULTIPLIER[tier]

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
                total   += labels.size(0)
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
            sub.eval()
            c2 = 0; t2 = 0
            with torch.no_grad():
                for images, labels in self.test_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    c2 += (sub(images).argmax(1) == labels).sum().item()
                    t2 += labels.size(0)
            acc_tier = c2 / t2

        return tl / total, total, {
            "accuracy": acc_full,
            "acc_tier": acc_tier,
            "tier":     self.tier,
            "cid":      self.cid,
        }


def make_structural_client_fn(client_datasets, test_dataset, global_model,
                              tier_map: Dict[int, str]):
    def client_fn(cid: str) -> fl.client.Client:
        c = int(cid)
        return StructuralClient(
            cid=c, train_dataset=client_datasets[c],
            test_dataset=test_dataset, global_model=global_model,
            tier=tier_map[c],
        ).to_client()
    return client_fn


CONDITIONS = ["BEFLearn", "Random", "HeteroFL", "FedAvg"]

def run_experiment(experiment: str, seed: int,
                   client_resources=None, ray_init_args=None) -> List[dict]:
    assert experiment in CONDITIONS, f"unknown condition {experiment}"
    print("\n" + "#" * 78)
    print(f"#  STRUCTURAL VGG-11-BN  condition={experiment}  seed={seed}")
    print("#" * 78)

    het.SEED = seed
    het.set_seed(seed)

    client_ds, test_ds = het.build_datasets()

    if experiment == "FedAvg":
        tier_map = {c: "high" for c in range(het.NUM_CLIENTS)}
    else:
        tier_map = {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)}

    global_model = het.HeteroVGG(1.0).to(DEVICE)
    proxy_loader = (build_proxy_loader(client_ds)
                    if experiment == "BEFLearn" else None)
    perms = build_permutations(global_model, experiment,
                               proxy_loader=proxy_loader, seed=seed)
    apply_channel_permutation(global_model, perms)
    print(f"[Perm] {experiment}: channel permutation applied "
          f"({'SNIP-ranked' if experiment=='BEFLearn' else 'random' if experiment=='Random' else 'identity'}).")

    round_data: List[dict] = []
    strategy = StructuralStrategy(
        global_model         = global_model,
        client_tier_map      = tier_map,
        global_round_tracker = round_data,
        fraction_fit         = 1.0,
        fraction_evaluate    = 1.0,
        min_fit_clients      = het.NUM_CLIENTS,
        min_evaluate_clients = het.NUM_CLIENTS,
        min_available_clients= het.NUM_CLIENTS,
        initial_parameters   = ndarrays_to_parameters(
            [v.cpu().numpy() for v in global_model.state_dict().values()]),
    )

    fl.simulation.start_simulation(
        client_fn        = make_structural_client_fn(
            client_ds, test_ds, global_model, tier_map),
        num_clients      = het.NUM_CLIENTS,
        config           = fl.server.ServerConfig(num_rounds=het.NUM_ROUNDS),
        strategy         = strategy,
        client_resources = client_resources or {"num_cpus": 1, "num_gpus": 0.2},
        ray_init_args    = ray_init_args or {"ignore_reinit_error": True,
                                             "log_to_driver": False},
    )
    return round_data


if __name__ == "__main__":
    rd = run_experiment("BEFLearn", 42)
    last = rd[-1]
    print("\nfinal:", {k: last.get(k) for k in
                       ("accuracy", "tier_acc", "jfi")})
