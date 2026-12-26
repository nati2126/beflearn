import os
import math
import time
import random
import pickle
import warnings
import subprocess
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

import flwr as fl
from flwr.common import (
    NDArrays, parameters_to_ndarrays, ndarrays_to_parameters,
    FitRes, EvaluateRes,
)
from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy

warnings.filterwarnings("ignore")


NUM_CLIENTS     = 10
NUM_ROUNDS      = 20
LOCAL_EPOCHS    = 3
BATCH_SIZE      = 16
LEARNING_RATE   = 0.001
GRAD_CLIP       = 0.5
DIRICHLET_ALPHA = 0.5
SEED            = 42

TIER_LOW_IDS  = list(range(0, 5))
TIER_MID_IDS  = list(range(5, 8))
TIER_HIGH_IDS = list(range(8, 10))

# Data-placement study: optional tier reassignment, read once at import so
# every process (driver and Ray actors, which inherit the environment) agrees.
#   BEF_TIER_MAP="low:9,1,2,3,4|mid:5,6,7|high:0,8"
# Unset = the protocol assignment above. Runs made with it MUST be saved under
# their own tag (run_queue does this for tier-4 jobs).
TIER_MAP_ENV = os.environ.get("BEF_TIER_MAP", "").strip()
if TIER_MAP_ENV:
    _ids = {k.strip(): sorted(int(c) for c in v.split(","))
            for k, v in (part.split(":") for part in TIER_MAP_ENV.split("|"))}
    assert set(_ids) == {"low", "mid", "high"}, f"BEF_TIER_MAP tiers: {set(_ids)}"
    assert sorted(sum(_ids.values(), [])) == list(range(NUM_CLIENTS)), \
        f"BEF_TIER_MAP must assign each of the {NUM_CLIENTS} clients exactly once"
    TIER_LOW_IDS, TIER_MID_IDS, TIER_HIGH_IDS = _ids["low"], _ids["mid"], _ids["high"]
    print(f"[tiers] BEF_TIER_MAP override: low={TIER_LOW_IDS} "
          f"mid={TIER_MID_IDS} high={TIER_HIGH_IDS}", flush=True)

TIER_SPEEDS_MBPS = {"low": 0.1, "mid": 2.0, "high": 10.0}

WIDTH_MULTIPLIER = {"low": 0.25, "mid": 0.50, "high": 1.00}

CIFAR10_DATA_DIR = "/kaggle/input/datasets/pankrzysiu/cifar10-python"
CIFAR10_URL      = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
ACC_MILESTONES   = [0.55, 0.60, 0.65, 0.70]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed()


def download_cifar10_wget():
    ext = os.path.join(CIFAR10_DATA_DIR, "cifar-10-batches-py")
    if os.path.exists(ext):
        print(f"[Data] Using CIFAR-10 at {ext}")
        return
    raise FileNotFoundError(
        f"CIFAR-10 not found at {ext}. Attach the Kaggle CIFAR-10 dataset "
        f"and set CIFAR10_DATA_DIR to its path."
    )

def load_cifar10_raw():
    base = os.path.join(CIFAR10_DATA_DIR, "cifar-10-batches-py")
    def unpickle(f):
        with open(f, "rb") as fo: return pickle.load(fo, encoding="bytes")
    td, tl = [], []
    for i in range(1, 6):
        b = unpickle(os.path.join(base, f"data_batch_{i}"))
        td.append(b[b"data"]); tl.extend(b[b"labels"])
    td = np.concatenate(td).reshape(-1,3,32,32).astype(np.float32)/255.0
    tl = np.array(tl)
    tb = unpickle(os.path.join(base,"test_batch"))
    ed = tb[b"data"].reshape(-1,3,32,32).astype(np.float32)/255.0
    el = np.array(tb[b"labels"])
    mean = np.array([0.4914,0.4822,0.4465],dtype=np.float32)
    std  = np.array([0.2023,0.1994,0.2010],dtype=np.float32)
    td = (td-mean[:,None,None])/std[:,None,None]
    ed = (ed-mean[:,None,None])/std[:,None,None]
    return td,tl,ed,el


class NumpyCIFAR10(Dataset):
    def __init__(self,d,l):
        self.d=torch.tensor(d,dtype=torch.float32)
        self.l=torch.tensor(l,dtype=torch.long)
    def __len__(self):       return len(self.l)
    def __getitem__(self,i): return self.d[i],self.l[i]


# Partition rule, read once at import (driver and Ray actors agree).
#   unset          the original rule below (kept so earlier runs reproduce).
#                  Its per-client cap is 1 + len(class)//N, not total/N, so by
#                  the 4th class every client is "full" and all later classes
#                  go to the last client (64.8% of the data at seed 42).
#   BEF_PARTITION=niid   NIID-Bench label-Dirichlet (Li et al., ICDE 2022):
#                  cap total/N, resample until every client has >= 10 samples.
# Runs made with it MUST be saved under their own tag (run_queue: "-niid").
PARTITION_ENV = os.environ.get("BEF_PARTITION", "").strip()
assert PARTITION_ENV in ("", "niid"), f"unknown BEF_PARTITION={PARTITION_ENV!r}"
if PARTITION_ENV:
    print(f"[data] BEF_PARTITION={PARTITION_ENV}", flush=True)


def _dirichlet_partition_niid(labels, num_clients, alpha, seed, min_size=10):
    np.random.seed(seed)
    n, nc = len(labels), int(labels.max()) + 1
    while True:
        ci = [[] for _ in range(num_clients)]
        for c in range(nc):
            idx = np.where(labels == c)[0]
            np.random.shuffle(idx)
            p = np.random.dirichlet([alpha] * num_clients)
            p = np.array([v * (len(ci[j]) < n / num_clients) for j, v in enumerate(p)])
            p /= p.sum()
            sp = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for j, ch in enumerate(np.split(idx, sp)):
                ci[j].extend(ch.tolist())
        if min(len(x) for x in ci) >= min_size:
            return ci


def dirichlet_partition(labels,num_clients,alpha,seed=SEED):
    if PARTITION_ENV == "niid":
        return _dirichlet_partition_niid(labels, num_clients, alpha, seed)
    np.random.seed(seed)
    nc = int(labels.max())+1
    li = [np.where(labels==c)[0].tolist() for c in range(nc)]
    for x in li: np.random.shuffle(x)
    ci = [[] for _ in range(num_clients)]
    for cx in li:
        p = np.random.dirichlet([alpha]*num_clients)
        p = np.array([v*(len(ci[j])<1+len(cx)//num_clients)
                      for j,v in enumerate(p)])
        p /= p.sum()
        sp = (np.cumsum(p)*len(cx)).astype(int)[:-1]
        for j,ch in enumerate(np.split(cx,sp)):
            ci[j].extend(ch.tolist())
    return ci


def build_datasets():
    download_cifar10_wget()
    td,tl,ed,el = load_cifar10_raw()
    ft = NumpyCIFAR10(td,tl); fe = NumpyCIFAR10(ed,el)
    parts = dirichlet_partition(tl,NUM_CLIENTS,DIRICHLET_ALPHA)
    cds   = {i:Subset(ft,p) for i,p in enumerate(parts)}
    print(f"[Data] Sizes: {[len(cds[i]) for i in range(NUM_CLIENTS)]}")
    return cds, fe


def get_client_tier(cid):
    if cid in TIER_LOW_IDS:  return "low"
    if cid in TIER_MID_IDS:  return "mid"
    return "high"


VGG11_BASE_CHANNELS = [64, 128, 256, 256, 512, 512, 512, 512]


def make_vgg11bn_heterofl(width_mult: float, num_classes: int = 10) -> nn.Module:
    """
    Build a VGG-11-BN sub-model with static width multiplier.
    This is the HeteroFL approach: predetermined channel scaling,
    no sensitivity analysis, no data-aware pruning.
    """
    channels = [max(1, int(c * width_mult)) for c in VGG11_BASE_CHANNELS]

    layers: List[nn.Module] = []
    in_ch = 3
    block_sizes = [1, 1, 2, 2, 2]
    ch_idx = 0
    for n_convs in block_sizes:
        for _ in range(n_convs):
            out_ch = channels[ch_idx]
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch   = out_ch
            ch_idx += 1
        layers.append(nn.MaxPool2d(2, 2))

    features   = nn.Sequential(*layers)
    avgpool    = nn.AdaptiveAvgPool2d((1, 1))
    last_ch    = channels[-1]
    classifier = nn.Sequential(
        nn.Linear(last_ch, max(64, int(512 * width_mult))),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(max(64, int(512 * width_mult)),
                  max(32, int(256 * width_mult))),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(max(32, int(256 * width_mult)), num_classes),
    )

    for m in list(features.modules()) + list(classifier.modules()):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                    nonlinearity="relu")
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias,   0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    model = nn.Module()
    model.features   = features
    model.avgpool    = avgpool
    model.classifier = classifier

    def forward(x):
        x = model.features(x)
        x = model.avgpool(x)
        x = x.view(x.size(0), -1)
        return model.classifier(x)

    model.forward = forward
    return model


class HeteroVGG(nn.Module):
    """VGG-11-BN with static width multiplier for HeteroFL."""
    def __init__(self, width_mult: float, num_classes: int = 10):
        super().__init__()
        self.width_mult = width_mult
        channels = [max(1, int(c * width_mult)) for c in VGG11_BASE_CHANNELS]

        layers: List[nn.Module] = []
        in_ch = 3
        block_sizes = [1, 1, 2, 2, 2]
        ch_idx = 0
        for n_convs in block_sizes:
            for _ in range(n_convs):
                out_ch = channels[ch_idx]
                layers += [
                    nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
                in_ch   = out_ch
                ch_idx += 1
            layers.append(nn.MaxPool2d(2, 2))

        self.features   = nn.Sequential(*layers)
        self.avgpool    = nn.AdaptiveAvgPool2d((1, 1))
        last_ch         = channels[-1]
        fc1_out         = max(64,  int(512 * width_mult))
        fc2_out         = max(32,  int(256 * width_mult))
        self.classifier = nn.Sequential(
            nn.Linear(last_ch, fc1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(fc1_out, fc2_out),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(fc2_out, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def get_model_size_mb(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) * 4 / (1024**2)


class HeteroFLStrategy(FedAvg):
    """
    Custom aggregation for HeteroFL.
    Maintains a full global model. Sends tier-appropriate sub-models
    to each client. Aggregates updates back into the global model by
    aligning sub-model channels with the prefix of global channels.
    """

    def __init__(self, global_model: nn.Module, client_tier_map: Dict[int, str],
                 global_round_tracker: List, **kwargs):
        super().__init__(**kwargs)
        self.global_model    = global_model
        self.client_tier_map = client_tier_map
        self.round_tracker   = global_round_tracker
        self.device          = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

    def aggregate_fit(self, server_round, results, failures):
        """
        Custom HeteroFL aggregation:
        1. For each parameter in the global model, collect updates only from
           clients whose sub-model covers that parameter.
        2. Weight by number of training samples.
        3. Write aggregated values back into the global model.
        """
        if not results:
            return None, {}

        round_comm_mb  = sum(r.metrics.get("comm_mb",  0.0) for _, r in results)
        round_sim_time = max(r.metrics.get("sim_time", 0.0) for _, r in results)
        tier_grad: Dict[str,List[float]] = {"low":[],"mid":[],"high":[]}
        for _, r in results:
            tier_grad[r.metrics.get("tier","high")].append(
                r.metrics.get("mean_grad_norm", 0.0))
        tier_grad_mean = {t: float(np.mean(v)) if v else 0.0
                         for t,v in tier_grad.items()}

        entry = {
            "round":           server_round,
            "comm_mb":         round_comm_mb,
            "sim_time":        round_sim_time,
            "tier_grad_norms": tier_grad_mean,
        }
        self.round_tracker.append(entry)

        tier_results: Dict[str, List[Tuple[NDArrays, int]]] = {
            "low": [], "mid": [], "high": []}
        for _, fit_res in results:
            tier = fit_res.metrics.get("tier", "high")
            params = parameters_to_ndarrays(fit_res.parameters)
            tier_results[tier].append((params, fit_res.num_examples))

        global_sd   = {k: v.cpu().float()
                       for k, v in self.global_model.state_dict().items()}
        global_keys = list(global_sd.keys())

        tier_models = {t: HeteroVGG(WIDTH_MULTIPLIER[t])
                       for t in ["low", "mid", "high"]}
        tier_keys   = {t: list(m.state_dict().keys())
                       for t, m in tier_models.items()}

        new_global_sd = {k: v.clone() for k, v in global_sd.items()}

        for gi, gkey in enumerate(global_keys):
            gval        = global_sd[gkey]
            numerator   = torch.zeros_like(gval)
            denominator = 0.0

            for tier in ["low", "mid", "high"]:
                if gi >= len(tier_keys[tier]):
                    continue

                for params_list, n_samples in tier_results[tier]:
                    if gi >= len(params_list):
                        continue
                    sub_val = torch.tensor(params_list[gi]).float()

                    slices = tuple(
                        slice(0, min(sub_val.shape[d], gval.shape[d]))
                        if d < sub_val.ndim else slice(None)
                        for d in range(gval.ndim)
                    )
                    numerator[slices] += sub_val * n_samples
                    denominator       += n_samples

            if denominator > 0:
                max_sub = None
                for tier in ["high", "mid", "low"]:
                    if tier_results[tier] and gi < len(tier_keys[tier]):
                        params_list, _ = tier_results[tier][-1]
                        if gi < len(params_list):
                            max_sub = torch.tensor(params_list[gi]).float()
                            break
                if max_sub is not None:
                    slices = tuple(
                        slice(0, min(max_sub.shape[d], gval.shape[d]))
                        if d < max_sub.ndim else slice(None)
                        for d in range(gval.ndim)
                    )
                    new_global_sd[gkey][slices] = (
                        numerator[slices] / denominator)

        new_global_sd_device = {k: v.to(self.device)
                                for k, v in new_global_sd.items()}
        self.global_model.load_state_dict(new_global_sd_device, strict=True)

        high_params = [v.cpu().numpy()
                       for v in self.global_model.state_dict().values()]
        return ndarrays_to_parameters(high_params), {}

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:
            return None, {}

        total_n      = sum(r.num_examples for _, r in results)
        weighted_acc = sum(r.metrics.get("accuracy", 0.0) * r.num_examples
                          for _, r in results) / total_n
        weighted_loss = sum(r.loss * r.num_examples
                           for _, r in results) / total_n

        tier_sum: Dict[str,float] = {"low":0.0,"mid":0.0,"high":0.0}
        tier_n:   Dict[str,int]   = {"low":0,"mid":0,"high":0}
        client_accs: List[float]  = []
        for _, r in results:
            t   = r.metrics.get("tier", "high")
            acc = r.metrics.get("accuracy", 0.0)
            n   = r.num_examples
            tier_sum[t] += acc * n
            tier_n[t]   += n
            client_accs.append(acc)

        tier_acc = {t: tier_sum[t]/tier_n[t] if tier_n[t]>0 else 0.0
                   for t in ["low","mid","high"]}
        n   = len(client_accs)
        s1  = sum(client_accs)
        s2  = sum(a**2 for a in client_accs)
        jfi = (s1**2)/(n*s2) if s2>0 else 1.0

        for e in reversed(self.round_tracker):
            if e["round"] == server_round:
                e["accuracy"]  = weighted_acc
                e["tier_acc"]  = tier_acc
                e["jfi"]       = jfi
                break

        print(
            f"[Round {server_round:02d}] "
            f"Acc:{weighted_acc:.4f}  Loss:{weighted_loss:.4f}  "
            f"| Low:{tier_acc['low']:.4f}  "
            f"Mid:{tier_acc['mid']:.4f}  "
            f"High:{tier_acc['high']:.4f}  "
            f"| JFI:{jfi:.4f}"
        )
        return weighted_loss, {"accuracy": weighted_acc, "jfi": jfi}


class HeteroFLClient(fl.client.NumPyClient):
    """
    HeteroFL client: receives the global model parameters, extracts the
    sub-model for its tier (first K channels), trains locally, returns
    the sub-model update.
    """

    def __init__(self, cid, train_dataset, test_dataset, global_model):
        self.cid         = cid
        self.tier        = get_client_tier(cid)
        self.width_mult  = WIDTH_MULTIPLIER[self.tier]
        self.global_model = global_model
        self.device      = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        self.train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE,
            shuffle=True, num_workers=0, pin_memory=False)
        self.test_loader = DataLoader(
            test_dataset, batch_size=BATCH_SIZE,
            shuffle=False, num_workers=0, pin_memory=False)

    def _build_sub_model(self) -> nn.Module:
        return HeteroVGG(self.width_mult).to(self.device)

    def _extract_sub_params(self, global_params: NDArrays) -> NDArrays:
        """
        Extract the sub-model parameters from global model parameters.
        For each parameter tensor, take the first K channels (prefix).
        This implements the HeteroFL 'channel prefix' extraction.
        """
        sub_model  = self._build_sub_model()
        sub_keys   = list(sub_model.state_dict().keys())
        global_keys = list(self.global_model.state_dict().keys())

        sub_params = []
        for i, skey in enumerate(sub_keys):
            if i >= len(global_params):
                sub_params.append(
                    sub_model.state_dict()[skey].cpu().numpy())
                continue

            gval   = global_params[i]
            sshape = sub_model.state_dict()[skey].shape

            slices = tuple(slice(0, min(sshape[d], gval.shape[d]))
                          if d < len(sshape) else slice(None)
                          for d in range(len(sshape)))
            sub_params.append(gval[slices])

        return sub_params

    def get_parameters(self, config):
        return [v.cpu().numpy()
                for v in self.global_model.state_dict().values()]

    def fit(self, parameters, config):
        sub_params = self._extract_sub_params(parameters)
        sub_model  = self._build_sub_model()

        sd = OrderedDict(
            {k: torch.tensor(v).to(self.device)
             for k, v in zip(sub_model.state_dict().keys(), sub_params)})
        sub_model.load_state_dict(sd, strict=True)
        sub_model.train()

        optimizer  = torch.optim.Adam(sub_model.parameters(), lr=LEARNING_RATE)
        criterion  = nn.CrossEntropyLoss()
        grad_norms: List[float] = []

        for _ in range(LOCAL_EPOCHS):
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                loss = criterion(sub_model(images), labels)
                loss.backward()

                norm = sum(
                    p.grad.detach().norm(2).item()**2
                    for p in sub_model.parameters() if p.grad is not None
                )**0.5
                grad_norms.append(norm)

                torch.nn.utils.clip_grad_norm_(
                    sub_model.parameters(), max_norm=GRAD_CLIP)
                optimizer.step()

        comm_mb  = get_model_size_mb(sub_model)
        sim_time = (comm_mb * 8) / TIER_SPEEDS_MBPS[self.tier]
        mean_gn  = float(np.mean(grad_norms)) if grad_norms else 0.0

        return (
            [v.cpu().numpy() for v in sub_model.state_dict().values()],
            len(self.train_loader.dataset),
            {
                "comm_mb":        comm_mb,
                "sim_time":       sim_time,
                "tier":           self.tier,
                "cid":            self.cid,
                "mean_grad_norm": mean_gn,
            },
        )

    def evaluate(self, parameters, config):
        """
        Evaluate the GLOBAL model (full High-tier model) on local test set.
        This is standard in HeteroFL — evaluation uses the global model
        so results are comparable across tiers.
        """
        full_model  = HeteroVGG(1.0).to(self.device)
        global_keys = list(full_model.state_dict().keys())
        sd = OrderedDict(
            {k: torch.tensor(v).to(self.device)
             for k, v in zip(global_keys, parameters)})
        try:
            full_model.load_state_dict(sd, strict=True)
        except RuntimeError:
            sub_params = self._extract_sub_params(parameters)
            full_model = self._build_sub_model()
            sd2 = OrderedDict(
                {k: torch.tensor(v).to(self.device)
                 for k, v in zip(full_model.state_dict().keys(), sub_params)})
            full_model.load_state_dict(sd2, strict=True)

        full_model.eval()
        criterion  = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct    = 0
        total      = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                out         = full_model(images)
                total_loss += criterion(out, labels).item() * labels.size(0)
                correct    += (out.argmax(1)==labels).sum().item()
                total      += labels.size(0)

        accuracy = correct / total
        return total_loss/total, total, {
            "accuracy": accuracy,
            "tier":     self.tier,
            "cid":      self.cid,
        }


def make_client_fn(client_datasets, test_dataset, global_model):
    def client_fn(cid: str) -> fl.client.Client:
        c = int(cid)
        return HeteroFLClient(
            cid           = c,
            train_dataset = client_datasets[c],
            test_dataset  = test_dataset,
            global_model  = global_model,
        ).to_client()
    return client_fn


def print_all_results(round_data: List[dict]):
    try:
        from tabulate import tabulate
        TAB = True
    except ImportError:
        TAB = False

    sep  = "=" * 80
    sep2 = "-" * 80
    name = "HeteroFL"

    print(f"\n{sep}")
    print(f"  TABLE 1 — Round-by-Round Results  |  VGG-11-BN  |  {name}")
    print(sep)
    headers = ["Rnd","Acc(%)","Comm(MB)","Cum(MB)","Time(s)",
               "CumTime(s)","JFI","Acc/MB"]
    rows = []
    cum_mb = cum_sec = 0.0
    for e in round_data:
        acc     = e.get("accuracy", float("nan"))
        comm_mb = e.get("comm_mb",  0.0)
        st      = e.get("sim_time", 0.0)
        cum_mb += comm_mb; cum_sec += st
        jfi     = e.get("jfi", float("nan"))
        apmb    = (acc*100)/cum_mb if cum_mb>0 else 0.0
        rows.append([e.get("round","–"), f"{acc*100:.2f}", f"{comm_mb:.2f}",
                     f"{cum_mb:.2f}", f"{st:.1f}", f"{cum_sec:.1f}",
                     f"{jfi:.4f}", f"{apmb:.4f}"])
    print(tabulate(rows, headers=headers, tablefmt="grid") if TAB
          else "\n".join(str(r) for r in rows))

    print(f"\n{sep}")
    print(f"  TABLE 2 — Per-Tier Accuracy  |  VGG-11-BN  |  {name}")
    print(sep)
    th2 = ["Rnd","Global(%)","Low(%)","Mid(%)","High(%)","Low-High Gap(pp)"]
    r2  = []
    for e in round_data:
        if "tier_acc" not in e: continue
        ta  = e["tier_acc"]
        lo  = ta.get("low",  0.0)*100
        mi  = ta.get("mid",  0.0)*100
        hi  = ta.get("high", 0.0)*100
        r2.append([e["round"], f"{e.get('accuracy',0)*100:.2f}",
                   f"{lo:.2f}", f"{mi:.2f}", f"{hi:.2f}", f"{hi-lo:.2f}"])
    print(tabulate(r2, headers=th2, tablefmt="grid") if TAB
          else "\n".join(str(r) for r in r2))

    print(f"\n{sep}")
    print(f"  TABLE 3 — Gradient Norm Stability  |  VGG-11-BN  |  {name}")
    print(sep)
    th3 = ["Rnd","Low tier","Mid tier","High tier","Exploding?"]
    r3  = []
    for e in round_data:
        if "tier_grad_norms" not in e: continue
        gn  = e["tier_grad_norms"]
        lo  = gn.get("low",0.0); mi = gn.get("mid",0.0); hi = gn.get("high",0.0)
        r3.append([e["round"], f"{lo:.4f}", f"{mi:.4f}", f"{hi:.4f}",
                   "YES!" if max(lo,mi,hi)>5.0 else "ok"])
    print(tabulate(r3, headers=th3, tablefmt="grid") if TAB
          else "\n".join(str(r) for r in r3))

    print(f"\n{sep}")
    print(f"  TABLE 4 — Convergence Milestones  |  VGG-11-BN  |  {name}")
    print(sep)
    reached: Dict[float, Optional[dict]] = {m: None for m in ACC_MILESTONES}
    for e in round_data:
        acc = e.get("accuracy", 0.0)
        for m in ACC_MILESTONES:
            if reached[m] is None and acc >= m:
                cum = sum(d.get("comm_mb",0.0)
                          for d in round_data[:round_data.index(e)+1])
                reached[m] = {"round": e["round"], "cum_mb": cum}
    print(f"  {'Milestone':<12} {'Round':<10} {'Comm. used (MB)'}")
    print(sep2)
    for m, info in reached.items():
        if info:
            print(f"  {m*100:.0f}%         {info['round']:<10} "
                  f"{info['cum_mb']:.2f} MB")
        else:
            print(f"  {m*100:.0f}%         —          Not reached")

    print(f"\n{sep}")
    print(f"  TABLE 5 — Per-Tier Upload Time  |  VGG-11-BN  |  {name}")
    print(sep)
    print(f"  {'Tier':<8} {'Network':<16} {'Model(MB)':<12} "
          f"{'Upload(s)':<12} {'20-round(min)':<15} {'vs FedAvg'}")
    print(sep2)

    full_model = HeteroVGG(1.0)
    full_mb    = get_model_size_mb(full_model)
    tier_info  = [("low","2G (0.1 Mbps)"),
                  ("mid","3G (2.0 Mbps)"),
                  ("high","4G (10.0 Mbps)")]
    fedavg_low_mb = full_mb

    for tier, label in tier_info:
        m   = HeteroVGG(WIDTH_MULTIPLIER[tier])
        mb  = get_model_size_mb(m)
        spd = TIER_SPEEDS_MBPS[tier]
        t_s = (mb*8)/spd
        t_m = t_s*NUM_ROUNDS/60
        sav = f"-{(1-mb/full_mb)*100:.0f}%" if tier != "high" else "baseline"
        print(f"  {tier:<8} {label:<16} {mb:<12.2f} {t_s:<12.1f} {t_m:<15.1f} {sav}")

    final     = round_data[-1] if round_data else {}
    cum_mb_t  = sum(e.get("comm_mb",  0.0) for e in round_data)
    cum_sec_t = sum(e.get("sim_time", 0.0) for e in round_data)
    all_jfi   = [e["jfi"] for e in round_data if "jfi" in e]
    ft        = final.get("tier_acc", {})

    print(f"\n{sep}")
    print(f"  SUMMARY  |  VGG-11-BN  |  {name}")
    print(sep)
    print(f"  Final global accuracy    : {final.get('accuracy',0)*100:.2f}%")
    print(f"  Final Low-tier accuracy  : {ft.get('low', 0)*100:.2f}%")
    print(f"  Final Mid-tier accuracy  : {ft.get('mid', 0)*100:.2f}%")
    print(f"  Final High-tier accuracy : {ft.get('high',0)*100:.2f}%")
    print(f"  Mean Jain Fairness Index : "
          f"{np.mean(all_jfi):.4f}  (final: {all_jfi[-1]:.4f})")
    print(f"  Total comm. volume       : {cum_mb_t:.2f} MB")
    print(f"  Total simulated time     : {cum_sec_t:.1f} s  "
          f"({cum_sec_t/60:.1f} min)")

    beflearn_comm = 3649.32
    fedavg_comm   = 7341.41
    print(f"\n  --- Comparison context ---")
    print(f"  BEFLearn total comm : {beflearn_comm:.2f} MB")
    print(f"  HeteroFL total comm : {cum_mb_t:.2f} MB")
    print(f"  FedAvg   total comm : {fedavg_comm:.2f} MB")
    pct = (cum_mb_t - beflearn_comm) / beflearn_comm * 100
    print(f"  HeteroFL vs BEFLearn: {pct:+.1f}%")
    print(sep)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"  HeteroFL Baseline — VGG-11-BN")
    print(f"  Device      : {device}")
    print(f"  Rounds      : {NUM_ROUNDS}  |  Clients: {NUM_CLIENTS}")
    print(f"  Width mults : Low=0.25×  Mid=0.50×  High=1.00×")
    print(f"  Grad clip   : {GRAD_CLIP}")
    print(f"  Note: Static width multipliers, NO data-aware pruning")
    print(f"        This is the key difference vs BEFLearn (SNIP-guided)")
    print(f"{'='*64}\n")

    for tier in ["low", "mid", "high"]:
        m  = HeteroVGG(WIDTH_MULTIPLIER[tier])
        mb = get_model_size_mb(m)
        np_ = sum(p.numel() for p in m.parameters())
        print(f"[Model] {tier:4s} tier ({WIDTH_MULTIPLIER[tier]:.2f}×): "
              f"{np_:>8,} params  {mb:.2f} MB")

    client_datasets, test_dataset = build_datasets()

    global_model = HeteroVGG(1.0).to(device)
    print(f"\n[Model] Global (High-tier): "
          f"{sum(p.numel() for p in global_model.parameters()):,} params  "
          f"{get_model_size_mb(global_model):.2f} MB")

    client_tier_map  = {i: get_client_tier(i) for i in range(NUM_CLIENTS)}
    round_data: List[dict] = []

    init_params = ndarrays_to_parameters(
        [v.cpu().numpy() for v in global_model.state_dict().values()])

    strategy = HeteroFLStrategy(
        global_model         = global_model,
        client_tier_map      = client_tier_map,
        global_round_tracker = round_data,
        fraction_fit         = 1.0,
        fraction_evaluate    = 1.0,
        min_fit_clients      = NUM_CLIENTS,
        min_evaluate_clients = NUM_CLIENTS,
        min_available_clients= NUM_CLIENTS,
        initial_parameters   = init_params,
    )

    client_fn = make_client_fn(client_datasets, test_dataset, global_model)

    print(f"\n[Flower] Starting HeteroFL simulation …")
    print(f"         Expected runtime: ~3–4 hours on Colab T4\n")
    t_start = time.time()

    fl.simulation.start_simulation(
        client_fn         = client_fn,
        num_clients       = NUM_CLIENTS,
        config            = fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy          = strategy,
        client_resources  = {"num_cpus": 1, "num_gpus": 0.05},
        ray_init_args     = {"ignore_reinit_error": True,
                             "log_to_driver":       False},
    )

    print(f"\n[Done] Wall-clock time: {time.time()-t_start:.1f}s")
    print_all_results(round_data)


if __name__ == "__main__":
    main()
