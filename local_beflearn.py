import os
import sys
import tarfile
import urllib.request
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb

import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOCAL_DATA_DIR = os.path.abspath("./data")
PROXY_SIZE     = 2000
PROXY_SEED     = 42
GAMMA_MAX      = 1.5
CONDITIONS     = ["BEFLearn", "BEFLearn-noCAA", "Random", "HeteroFL", "FedAvg"]
SNIP_CONDS     = {"BEFLearn", "BEFLearn-noCAA"}
GAMMA_CONDS    = {"BEFLearn", "Random"}

LOCAL_CLIENT_RESOURCES = {"num_cpus": 2, "num_gpus": 0.25}
LOCAL_RAY_INIT = {"ignore_reinit_error": True, "log_to_driver": False,
                  "include_dashboard": False, "num_gpus": 1, "num_cpus": 8}


def ensure_cifar10_local() -> None:
    """Download+extract CIFAR-10 into ./data and point het at it."""
    ext = os.path.join(LOCAL_DATA_DIR, "cifar-10-batches-py")
    if not os.path.exists(os.path.join(ext, "data_batch_1")):
        os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
        tar = os.path.join(LOCAL_DATA_DIR, "cifar-10-python.tar.gz")
        if not os.path.exists(tar):
            print(f"[Data] downloading CIFAR-10 to {tar} ...")
            urllib.request.urlretrieve(het.CIFAR10_URL, tar)
        print("[Data] extracting ...")
        with tarfile.open(tar) as t:
            t.extractall(LOCAL_DATA_DIR)
    het.CIFAR10_DATA_DIR = LOCAL_DATA_DIR
    print(f"[Data] CIFAR-10 ready at {ext}")


def build_datasets_with_proxy():
    """Returns (client_datasets, test_dataset, proxy_loader).
    Proxy = 200 samples/class removed from CIFAR-train under PROXY_SEED,
    identical for every condition and seed; remaining 48,000 samples are
    Dirichlet-partitioned exactly as before (partition seed fixed at 42
    inside het.dirichlet_partition, per proposal §3.7.3)."""
    ensure_cifar10_local()
    td, tl, ed, el = het.load_cifar10_raw()

    rng = np.random.RandomState(PROXY_SEED)
    per_class = PROXY_SIZE // 10
    proxy_idx: List[int] = []
    for c in range(10):
        idx = np.where(tl == c)[0]
        proxy_idx.extend(rng.choice(idx, per_class, replace=False).tolist())
    proxy_idx = np.array(sorted(proxy_idx))
    mask = np.ones(len(tl), dtype=bool)
    mask[proxy_idx] = False

    td_rem, tl_rem = td[mask], tl[mask]
    td_px,  tl_px  = td[proxy_idx], tl[proxy_idx]

    ft = het.NumpyCIFAR10(td_rem, tl_rem)
    fe = het.NumpyCIFAR10(ed, el)
    parts = het.dirichlet_partition(tl_rem, het.NUM_CLIENTS,
                                    het.DIRICHLET_ALPHA)
    cds = {i: Subset(ft, p) for i, p in enumerate(parts)}

    proxy_ds = het.NumpyCIFAR10(td_px, tl_px)
    proxy_loader = DataLoader(proxy_ds, batch_size=64, shuffle=True,
                              num_workers=0, pin_memory=False)

    print(f"[Data] proxy={len(proxy_ds)} (held out pre-partition), "
          f"clients={[len(cds[i]) for i in range(het.NUM_CLIENTS)]}, "
          f"test={len(fe)}")
    return cds, fe, proxy_loader


def snip_scores_bn_safe(model: nn.Module, proxy_loader,
                        device) -> List[np.ndarray]:
    """sb.compute_snip_channel_scores with BatchNorm buffers snapshotted and
    restored, so the SNIP forward pass leaves the model's BN state exactly
    as initialised (controls a cross-condition confound)."""
    bn_state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            bn_state[name] = (mod.running_mean.detach().clone(),
                              mod.running_var.detach().clone(),
                              mod.num_batches_tracked.detach().clone())
    scores = sb.compute_snip_channel_scores(model, proxy_loader, device)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            rm, rv, nbt = bn_state[name]
            mod.running_mean.data.copy_(rm)
            mod.running_var.data.copy_(rv)
            mod.num_batches_tracked.data.copy_(nbt)
    print("[SNIP] BN running statistics restored after scoring pass.")
    return scores


def build_permutations_local(model: nn.Module, experiment: str,
                             proxy_loader=None,
                             seed: int = 42) -> List[np.ndarray]:
    convs = sb.conv_layers_in_order(model)
    if experiment in SNIP_CONDS:
        scores = snip_scores_bn_safe(model, proxy_loader, DEVICE)
        return [np.argsort(-s) for s in scores]
    if experiment == "Random":
        rng = np.random.RandomState(seed)
        return [rng.permutation(m.out_channels) for _, m in convs]
    return [np.arange(m.out_channels) for _, m in convs]


def containment_caa_aggregate(
        global_sd: "OrderedDict[str, torch.Tensor]",
        client_params: List[Tuple[List[np.ndarray], float]],
        use_gamma: bool,
        gamma_max: float = GAMMA_MAX,
):
    """Per-element containment average, optionally followed by coverage-aware
    delta scaling  w = w_prev + γ·(ŵ − w_prev),  γ = min(n_clients/count, γmax).

    global_sd     : previous-round global state dict (float CPU tensors)
    client_params : list of (ndarray-list in state-dict order, n_examples)
    returns (new_sd, stats) — stats has γ activation evidence for the thesis.
    """
    gkeys = list(global_sd.keys())
    num = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    den = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    cnt = {k: torch.zeros_like(v) for k, v in global_sd.items()}
    n_clients = float(len(client_params))

    for params, n in client_params:
        for gi, gkey in enumerate(gkeys):
            if gi >= len(params):
                continue
            sub  = torch.as_tensor(np.asarray(params[gi])).float()
            gval = global_sd[gkey]
            slc = tuple(slice(0, min(sub.shape[d], gval.shape[d]))
                        if d < sub.ndim else slice(None)
                        for d in range(gval.ndim))
            num[gkey][slc] += float(n) * sub
            den[gkey][slc] += float(n)
            cnt[gkey][slc] += 1.0

    new_sd, tot, cov, act = {}, 0, 0, 0
    gsum, gmax_seen = 0.0, 1.0
    for k, prev in global_sd.items():
        d = den[k]
        wbar = torch.where(d > 0, num[k] / d.clamp(min=1e-12), prev)
        is_buffer = ("running_mean" in k or "running_var" in k
                     or "num_batches_tracked" in k)
        if use_gamma and not is_buffer:
            gamma = torch.where(
                cnt[k] > 0,
                torch.clamp(n_clients / cnt[k].clamp(min=1.0), max=gamma_max),
                torch.ones_like(cnt[k]))
            new_sd[k] = prev + gamma * (wbar - prev)
        else:
            gamma = torch.ones_like(cnt[k])
            new_sd[k] = wbar
        covered = cnt[k] > 0
        tot += prev.numel()
        if not is_buffer:
            cov += int(covered.sum().item())
            act += int(((gamma > 1.0001) & covered).sum().item())
        if covered.any() and not is_buffer:
            gsum += float(gamma[covered].sum().item())
            gmax_seen = max(gmax_seen, float(gamma[covered].max().item()))

    stats = {
        "gamma_on":       float(use_gamma),
        "gamma_frac_gt1": act / max(cov, 1),
        "gamma_mean":     gsum / max(cov, 1),
        "gamma_max":      gmax_seen,
        "coverage_frac":  cov / max(tot, 1),
    }
    return new_sd, stats


class CAAStrategy(sb.StructuralStrategy):
    """StructuralStrategy whose aggregate_fit uses the pure CAA function."""

    def __init__(self, *args, use_gamma: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_gamma = use_gamma

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        round_comm_mb  = sum(r.metrics.get("comm_mb",  0.0) for _, r in results)
        round_sim_time = max(r.metrics.get("sim_time", 0.0) for _, r in results)
        tier_grad: Dict[str, List[float]] = {"low": [], "mid": [], "high": []}
        for _, r in results:
            tier_grad[r.metrics.get("tier", "high")].append(
                r.metrics.get("mean_grad_norm", 0.0))

        global_sd = OrderedDict(
            (k, v.cpu().float())
            for k, v in self.global_model.state_dict().items())
        client_params = [(parameters_to_ndarrays(fr.parameters),
                          float(fr.num_examples)) for _, fr in results]

        for (params, n), (_, fr) in zip(client_params, results):
            bad = [i for i, a in enumerate(params)
                   if not np.isfinite(np.asarray(a)).all()]
            if bad:
                print(f"[NaN!] CLIENT upload poisoned: tier={fr.metrics.get('tier')} "
                      f"n={int(n)} grad_norm={fr.metrics.get('mean_grad_norm'):.3f} "
                      f"-> {len(bad)} bad tensors (first indices {bad[:5]})")

        new_sd, gstats = containment_caa_aggregate(
            global_sd, client_params, use_gamma=self.use_gamma)

        nan_keys = [k for k, v in new_sd.items() if not torch.isfinite(v).all()]
        if nan_keys:
            print(f"[NaN!] AGGREGATION produced non-finite values in "
                  f"{len(nan_keys)} keys, e.g. {nan_keys[:3]} "
                  f"(inputs were {'clean' if True else '?'} per detector above)")

        entry = {
            "round":           server_round,
            "comm_mb":         round_comm_mb,
            "sim_time":        round_sim_time,
            "tier_grad_norms": {t: float(np.mean(v)) if v else 0.0
                                for t, v in tier_grad.items()},
            **gstats,
        }
        self.round_tracker.append(entry)
        if self.use_gamma:
            print(f"[CAA r{server_round:02d}] γ>1 on "
                  f"{gstats['gamma_frac_gt1']*100:.1f}% of covered params "
                  f"(mean γ={gstats['gamma_mean']:.3f}, "
                  f"max γ={gstats['gamma_max']:.2f})")
        gn = entry["tier_grad_norms"]
        print(f"[Grad r{server_round:02d}] pre-clip L2 by tier  "
              f"low={gn['low']:.3f}  mid={gn['mid']:.3f}  high={gn['high']:.3f}")

        self.global_model.load_state_dict(
            {k: v.to(self.device) for k, v in new_sd.items()}, strict=True)
        return ndarrays_to_parameters(
            [v.cpu().numpy()
             for v in self.global_model.state_dict().values()]), {}


BN_RECAL_BATCHES = 50


def recalibrate_bn(model: nn.Module, loader, device,
                   max_batches: int = BN_RECAL_BATCHES) -> None:
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for bi, (images, _) in enumerate(loader):
            model(images.to(device))
            if bi + 1 >= max_batches:
                break
    model.eval()


class RecalStructuralClient(sb.StructuralClient):
    """StructuralClient whose tier sub-model evaluation recalibrates BN first."""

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
            recalibrate_bn(sub, self.train_loader, self.device)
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


def make_recal_client_fn(client_datasets, test_dataset, global_model, tier_map):
    def client_fn(cid: str):
        c = int(cid)
        return RecalStructuralClient(
            cid=c, train_dataset=client_datasets[c],
            test_dataset=test_dataset, global_model=global_model,
            tier=tier_map[c]).to_client()
    return client_fn


def run_experiment_local(experiment: str, seed: int,
                         num_rounds: Optional[int] = None,
                         client_resources: Optional[dict] = None,
                         ray_init_args: Optional[dict] = None) -> List[dict]:
    assert experiment in CONDITIONS, f"unknown condition {experiment}"
    nr = num_rounds or het.NUM_ROUNDS
    print("\n" + "#" * 78)
    print(f"#  LOCAL STRUCTURAL VGG-11-BN  condition={experiment}  "
          f"seed={seed}  rounds={nr}")
    print("#" * 78)

    het.SEED = seed
    het.set_seed(seed)

    client_ds, test_ds, proxy_loader = build_datasets_with_proxy()

    if experiment == "FedAvg":
        tier_map = {c: "high" for c in range(het.NUM_CLIENTS)}
    else:
        tier_map = {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)}

    global_model = het.HeteroVGG(1.0).to(DEVICE)
    perms = build_permutations_local(
        global_model, experiment,
        proxy_loader=proxy_loader if experiment in SNIP_CONDS else None,
        seed=seed)
    sb.apply_channel_permutation(global_model, perms)
    kind = ("SNIP-ranked" if experiment in SNIP_CONDS
            else "random" if experiment == "Random" else "identity")
    print(f"[Perm] {experiment}: {kind} channel permutation applied.")

    use_gamma = experiment in GAMMA_CONDS
    print(f"[CAA ] gamma {'ON (clamp %.1f)' % GAMMA_MAX if use_gamma else 'OFF'}")

    round_data: List[dict] = []
    strategy = CAAStrategy(
        global_model         = global_model,
        client_tier_map      = tier_map,
        global_round_tracker = round_data,
        use_gamma            = use_gamma,
        fraction_fit         = 1.0,
        fraction_evaluate    = 1.0,
        min_fit_clients      = het.NUM_CLIENTS,
        min_evaluate_clients = het.NUM_CLIENTS,
        min_available_clients= het.NUM_CLIENTS,
        initial_parameters   = ndarrays_to_parameters(
            [v.cpu().numpy() for v in global_model.state_dict().values()]),
    )

    fl.simulation.start_simulation(
        client_fn        = make_recal_client_fn(
            client_ds, test_ds, global_model, tier_map),
        num_clients      = het.NUM_CLIENTS,
        config           = fl.server.ServerConfig(num_rounds=nr),
        strategy         = strategy,
        client_resources = client_resources or LOCAL_CLIENT_RESOURCES,
        ray_init_args    = ray_init_args or LOCAL_RAY_INIT,
    )
    return round_data


if __name__ == "__main__":
    cond  = sys.argv[1] if len(sys.argv) > 1 else "BEFLearn"
    seed  = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    nr    = None
    if "--rounds" in sys.argv:
        nr = int(sys.argv[sys.argv.index("--rounds") + 1])
    rd = run_experiment_local(cond, seed, num_rounds=nr)
    evald = [e for e in rd if "accuracy" in e]
    if evald:
        last = evald[-1]
        print("\nfinal:", {k: last.get(k) for k in
                           ("accuracy", "tier_acc", "jfi",
                            "gamma_frac_gt1", "gamma_mean")})
