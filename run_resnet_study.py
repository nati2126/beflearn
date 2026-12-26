from __future__ import annotations

import json
import os
import sys
import time
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import heterofl_vgg11bn_kaggle as het
import local_beflearn as lb
import local_fixes as lf
import resnet_beflearn as rb
import resnet_sandwich as rs
from resnet_beflearn import (HeteroResNet, dependency_groups, param_count,
                             uniform_vector, widths_from_vector)

DEVICE = lf.DEVICE
TIERS = ["low", "mid", "high"]
SEEDS = [42, 123, 2024]

CORE = ["FedAvg", "BEFLearn", "HeteroFL", "Random", "BEFLearn-gamma",
        "Sandwich"]
SNIP_CONDS = {"BEFLearn", "BEFLearn-gamma", "Sandwich", "Tri", "Tri-noexit"}
TRI_CONDS = {"Tri": True, "Tri-noexit": False}   # value: prefix exits on?
GAMMA_CONDS = {"BEFLearn-gamma"}


def tier_widths(alloc: str, scores=None, caps=None,
                kappa_low: float = 0.25) -> Dict[str, List[int]]:
    """kappa_low sets the Low budget (fixed widths: uniform_vector(kappa_low));
    Mid stays 0.5. The default 0.25 is the protocol."""
    if alloc == "uniform":
        return {t: uniform_vector(m) for t, m in
                (("low", kappa_low), ("mid", 0.50), ("high", 1.0))}

    B = {"low": param_count(uniform_vector(kappa_low)),
         "mid": param_count(uniform_vector(0.50))}
    if alloc == "path":
        from lagrangian_solver import primal_path
        q = primal_path(scores, B, caps=caps)["quotas"]
    elif alloc.startswith("file:"):      # a pinned structure, e.g. a random control
        q = json.load(open(alloc[len("file:"):]))
    elif alloc in ("admm", "learned"):
        path = f"structure_{alloc}.json"
        if not os.path.exists(path):
            raise SystemExit(
                f"[alloc] {path} not found. Run the solver first and save:\n"
                f"  json.dump({{'low': k_low, 'mid': k_mid}}, open('{path}','w'))")
        q = json.load(open(path))
    else:
        raise ValueError(alloc)
    if "budget_low" in q:   # a structure solved for another kappa_low must not load silently
        assert q["budget_low"] == B["low"], \
            f"structure budget_low {q['budget_low']:,} != kappa_low={kappa_low} budget {B['low']:,}"

    w = {"low": list(q["low"]), "mid": list(q["mid"]),
         "high": uniform_vector(1.0)}
    for a, b in (("low", "mid"), ("mid", "high")):
        assert all(x <= y for x, y in zip(w[a], w[b])), \
            f"allocator returned a non-nested family at {a}->{b}"
    return w


class ResNetClient(lf.FixedRecalClient):
    """FixedRecalClient with a ResNet sub-model. Inherits the cumulative-average
    BatchNorm re-estimation, which matters more here than on VGG: a sliced
    ResNet mis-normalises badly if the statistics are stale."""

    def __init__(self, cid, train_dataset, test_dataset, global_model,
                 tier: str, widths: Dict[str, List[int]]):
        super().__init__(cid, train_dataset, test_dataset, global_model, tier)
        self.widths = widths

    def _build_sub_model(self) -> nn.Module:
        return HeteroResNet(
            1.0, widths=widths_from_vector(self.widths[self.tier])
        ).to(self.device)

    def _full_model(self, parameters) -> nn.Module:
        m = HeteroResNet(1.0).to(self.device)
        m.load_state_dict(OrderedDict(
            {k: torch.tensor(v).to(self.device)
             for k, v in zip(m.state_dict().keys(), parameters)}), strict=True)
        return m

    def _local_train(self, sub) -> float:
        sub.train()
        opt = torch.optim.Adam(sub.parameters(), lr=het.LEARNING_RATE)
        crit = nn.CrossEntropyLoss()
        gn = []
        for _ in range(het.LOCAL_EPOCHS):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                crit(sub(x), y).backward()
                gn.append(sum(p.grad.detach().norm(2).item() ** 2
                              for p in sub.parameters()
                              if p.grad is not None) ** 0.5)
                torch.nn.utils.clip_grad_norm_(sub.parameters(), het.GRAD_CLIP)
                opt.step()
        return float(np.mean(gn)) if gn else 0.0

    def fit(self, parameters, config):
        sub = self._build_sub_model()
        sub.load_state_dict(OrderedDict(
            {k: torch.tensor(v).to(self.device)
             for k, v in zip(sub.state_dict().keys(),
                             self._extract_sub_params(parameters))}), strict=True)
        g = self._local_train(sub)
        n = (sum(p.numel() for p in sub.parameters())
             + sum(b.numel() for b in sub.buffers()))
        comm = n * 4 / 1024 ** 2
        return ([v.cpu().numpy() for v in sub.state_dict().values()],
                len(self.train_loader.dataset),
                {"comm_mb": comm,
                 "sim_time": comm * 8 / het.TIER_SPEEDS_MBPS[self.tier],
                 "tier": self.tier, "cid": self.cid, "grad_norm": g})

    def evaluate(self, parameters, config):
        full = self._full_model(parameters)
        full.eval()
        crit = nn.CrossEntropyLoss()
        tl = c = t = 0.0
        with torch.no_grad():
            for x, y in self.test_loader:
                x, y = x.to(self.device), y.to(self.device)
                o = full(x)
                tl += crit(o, y).item() * y.size(0)
                c += (o.argmax(1) == y).sum().item(); t += y.size(0)
        acc_full = c / t

        if self.tier == "high":
            acc_tier = acc_full
        else:
            sub = self._build_sub_model()
            sub.load_state_dict(OrderedDict(
                {k: torch.tensor(v).to(self.device)
                 for k, v in zip(sub.state_dict().keys(),
                                 self._extract_sub_params(parameters))}),
                strict=True)
            lf.recalibrate_bn_fixed(sub, self.train_loader, self.device)
            c2 = t2 = 0
            with torch.no_grad():
                for x, y in self.test_loader:
                    x, y = x.to(self.device), y.to(self.device)
                    c2 += (sub(x).argmax(1) == y).sum().item(); t2 += y.size(0)
            acc_tier = c2 / t2
        return tl / t, int(t), {"accuracy": acc_full, "acc_tier": acc_tier,
                                "tier": self.tier, "cid": self.cid}


class ResNetSandwichClient(ResNetClient):
    """Nested supervision. Communication is unchanged: every narrow width is a
    prefix of tensors the client already returns. Low-tier clients have no
    width below them and are untouched."""

    LAMBDA_KD = 1.0
    KD_T = 2.0
    SUB_FRACTION = 0.34

    def _local_train(self, sub) -> float:
        below = [self.widths[t] for t in rs.nested_below(self.tier)]
        below = [rs.clip_to_own(k, self.widths[self.tier]) for k in below]
        if not below:
            return super()._local_train(sub)
        sub.train()
        opt = torch.optim.Adam(sub.parameters(), lr=het.LEARNING_RATE)
        every = max(1, int(round(1 / self.SUB_FRACTION)))
        gn = []
        for _ in range(het.LOCAL_EPOCHS):
            for bi, (x, y) in enumerate(self.train_loader):
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss, out = rs.sandwich_loss(
                    sub, x, y, below if bi % every == 0 else [],
                    self.LAMBDA_KD, self.KD_T)
                loss.backward()
                gn.append(sum(p.grad.detach().norm(2).item() ** 2
                              for p in sub.parameters()
                              if p.grad is not None) ** 0.5)
                torch.nn.utils.clip_grad_norm_(sub.parameters(), het.GRAD_CLIP)
                opt.step()
        return float(np.mean(gn)) if gn else 0.0


def run(condition: str, seed: int, alloc: str = "uniform",
        num_rounds: Optional[int] = None, partition_seed: int = 42,
        tag: Optional[str] = None, kappa_low: float = 0.25) -> List[dict]:
    import flwr as fl
    from flwr.common import ndarrays_to_parameters

    nr = num_rounds or het.NUM_ROUNDS
    print("#" * 78)
    print(f"#  RESNET-18  cond={condition} seed={seed} alloc={alloc} "
          f"rounds={nr} partition={partition_seed} kappa_low={kappa_low}")
    print("#" * 78)
    het.SEED = seed
    het.set_seed(seed)
    client_ds, test_ds, proxy = lf.build_datasets_v2(partition_seed)

    tier_map = ({c: "high" for c in range(het.NUM_CLIENTS)}
                if condition == "FedAvg"
                else {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)})

    gm = HeteroResNet(1.0).to(DEVICE)
    groups = dependency_groups(gm)
    caps = [g.width for g in groups]

    scores = None
    if condition in SNIP_CONDS or alloc == "path":
        scores = rb.group_snip_scores(gm, proxy, DEVICE,
                                      neutralise_residual_gamma=True)

    if condition in SNIP_CONDS:
        perms = [np.argsort(-s) for s in scores]
    elif condition == "Random":
        rng = np.random.RandomState(seed)
        perms = [rng.permutation(c) for c in caps]
    else:
        perms = [np.arange(c) for c in caps]
    rb.apply_group_permutation(gm, perms)

    W = tier_widths(alloc, scores=scores, caps=caps, kappa_low=kappa_low)
    if condition == "FedAvg":
        W = {t: uniform_vector(1.0) for t in TIERS}
    print(f"[widths] low={W['low']}  ({param_count(W['low'])*4/1024**2:.2f} MB)")
    print(f"[widths] mid={W['mid']}  ({param_count(W['mid'])*4/1024**2:.2f} MB)")

    if condition in TRI_CONDS:   # zero the cross-tier entries before round 1
        import triangular as tri
        tri.apply_masks(gm, tri.tri_masks(W["high"], W))
        for r in tri.mask_report(W):
            print(f"[tri] {r['tier']}: dense {r['dense']:,}  nonzero {r['nonzero']:,}")

    use_gamma = condition in GAMMA_CONDS
    rd: List[dict] = []
    strategy = lb.CAAStrategy(
        global_model=gm, client_tier_map=tier_map, global_round_tracker=rd,
        use_gamma=use_gamma, fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=het.NUM_CLIENTS, min_evaluate_clients=het.NUM_CLIENTS,
        min_available_clients=het.NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            [v.cpu().numpy() for v in gm.state_dict().values()]))

    cls = ResNetSandwichClient if condition == "Sandwich" else ResNetClient
    kw = {}
    if condition in TRI_CONDS:
        import triangular as tri
        cls = tri.make_tri_client_class()
        kw = {"exits": TRI_CONDS[condition]}

    def client_fn(cid: str):
        c = int(cid)
        return cls(cid=c, train_dataset=client_ds[c], test_dataset=test_ds,
                   global_model=gm, tier=tier_map[c], widths=W, **kw).to_client()

    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=het.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=nr), strategy=strategy,
        client_resources=lb.LOCAL_CLIENT_RESOURCES,
        ray_init_args=lb.LOCAL_RAY_INIT)

    os.makedirs(lf.CKPT_DIR, exist_ok=True)
    name = tag or f"RN-{condition}" + ("" if alloc == "uniform" else f"-{alloc}")
    torch.save({"condition": name, "seed": seed,
                "partition_seed": partition_seed, "arch": "resnet18",
                "widths": W, "perms": [p.tolist() for p in perms],
                "state_dict": {k: v.cpu() for k, v
                               in strategy.global_model.state_dict().items()},
                "tier_map": tier_map, "rounds": nr},
               lf.ckpt_path(name, seed, partition_seed))
    return rd


def _save(tag, seed, rd):
    import run_local_study as rls
    rls.save_run(tag, seed, rd); rls.merge_all()


def cmd_floor():
    """Measure the ResNet repeatability floor BEFORE anything else. 0.91 pp is
    a VGG number on a VGG scheduling pattern; every ResNet claim has to be
    read against a ResNet floor."""
    import run_local_study as rls
    for rep in ("A", "B"):
        tag = f"RN-floor{rep}"
        if os.path.exists(rls.run_csv_path(tag, 42)):
            print(f"[skip] {tag}"); continue
        rd = run("BEFLearn", 42, tag=tag)
        _save(tag, 42, rd)
    print("[floor] compare final accuracy and tier accuracy between A and B")


def cmd_core():
    for cond in CORE:
        for seed in SEEDS:
            tag = f"RN-{cond}"
            import run_local_study as rls
            if os.path.exists(rls.run_csv_path(tag, seed)):
                print(f"[skip] {tag}/{seed}"); continue
            t0 = time.time()
            try:
                _save(tag, seed, run(cond, seed))
                print(f"[done] {tag}/{seed} {(time.time()-t0)/60:.1f} min")
            except Exception:
                import traceback; traceback.print_exc()


def cmd_alloc(alloc: str, seed: int = 42):
    _save(f"RN-BEFLearn-{alloc}", seed, run("BEFLearn", seed, alloc=alloc))


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "floor"
    if c == "floor":
        cmd_floor()
    elif c == "core":
        cmd_core()
    elif c == "one":
        _save(f"RN-{sys.argv[2]}", int(sys.argv[3]),
              run(sys.argv[2], int(sys.argv[3])))
    elif c == "alloc":
        cmd_alloc(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 42)
    else:
        print(__doc__)
