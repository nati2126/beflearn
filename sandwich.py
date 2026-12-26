import sys
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import flwr as fl
from flwr.common import ndarrays_to_parameters

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb
import local_beflearn as lb
import local_fixes as lf

DEVICE = lf.DEVICE
TIER_ORDER = ["low", "mid", "high"]
WIDTH = {"low": 0.25, "mid": 0.50, "high": 1.00}
BASE_CH = [64, 128, 256, 256, 512, 512, 512, 512]
CLS_FLOOR = (64, 32)


def _plan(model: nn.Module):
    plan = []
    for m in model.features:
        if isinstance(m, nn.Conv2d):
            plan.append(("conv", m))
        elif isinstance(m, nn.BatchNorm2d):
            plan.append(("bn", m))
        elif isinstance(m, nn.ReLU):
            plan.append(("relu", m))
        elif isinstance(m, nn.MaxPool2d):
            plan.append(("pool", m))
    return plan, [m for m in model.classifier if isinstance(m, nn.Linear)]


def slim_forward(model, x, conv_k: List[int], fc_k: List[int]):
    """Forward `model` restricted to the first conv_k[l] channels of conv l and
    the first fc_k[i] units of hidden classifier layer i. Gradients flow into
    the sliced regions of the model's own parameters.

    USE FOR NARROW SUB-WIDTHS ONLY. Batch statistics are used and the running
    statistics are NOT written (passing None with training=True), because a
    narrower width has different activation statistics. The client's own width
    must therefore be forwarded natively (model(x)) so that the running
    statistics - which are aggregated and shipped to the server - are trained.
    Dropout is also skipped here, which is standard for distillation passes but
    is another reason not to use this for the supervised own-width pass."""
    plan, lins = _plan(model)
    h, li, in_c = x, 0, x.shape[1]
    for kind, m in plan:
        if kind == "conv":
            k = conv_k[li]
            h = F.conv2d(h, m.weight[:k, :in_c], None, m.stride, m.padding,
                         m.dilation, m.groups)
            in_c = k
        elif kind == "bn":
            k = conv_k[li]
            h = F.batch_norm(h, None, None, m.weight[:k], m.bias[:k],
                             True, 0.0, m.eps)
            li += 1
        elif kind == "relu":
            h = F.relu(h, inplace=False)
        else:
            h = F.max_pool2d(h, m.kernel_size, m.stride)
    h = model.avgpool(h).flatten(1)[:, :in_c]
    prev = in_c
    for i, lin in enumerate(lins):
        if i < len(lins) - 1:
            u = fc_k[i]
            h = F.relu(F.linear(h, lin.weight[:u, :prev], lin.bias[:u]),
                       inplace=False)
            prev = u
        else:
            h = F.linear(h, lin.weight[:, :prev], lin.bias)
    return h


def tier_widths(tier: str) -> Dict[str, List[int]]:
    w = WIDTH[tier]
    return {"conv": [max(1, int(c * w)) for c in BASE_CH],
            "fc": [max(CLS_FLOOR[0], int(512 * w)),
                   max(CLS_FLOOR[1], int(256 * w))]}


def nested_below(tier: str) -> List[str]:
    return TIER_ORDER[:TIER_ORDER.index(tier)]


class SandwichClient(lf.FixedRecalClient):
    """FixedRecalClient whose fit() adds nested sub-width steps with inplace
    distillation. evaluate() is inherited unchanged."""

    LAMBDA_KD = 1.0
    KD_T = 2.0
    SUB_FRACTION = 0.34

    def _sub_widths(self, tier: str) -> Dict[str, List[int]]:
        """Conv and hidden-fc widths of a nested lower tier. Fixed widths here;
        the solved-width client in nonuniform_budget overrides this."""
        return tier_widths(tier)

    def fit(self, parameters, config):
        sub = self._build_sub_model()
        sd = OrderedDict({k: torch.tensor(v).to(self.device)
                          for k, v in zip(sub.state_dict().keys(),
                                          self._extract_sub_params(parameters))})
        sub.load_state_dict(sd, strict=True)
        sub.train()
        opt = torch.optim.Adam(sub.parameters(), lr=het.LEARNING_RATE)
        crit = nn.CrossEntropyLoss()
        kl = nn.KLDivLoss(reduction="batchmean")

        my_conv = [c.out_channels for _, c in sb.conv_layers_in_order(sub)]
        lins = [m for m in sub.classifier if isinstance(m, nn.Linear)]
        my_fc = [lins[0].out_features, lins[1].out_features]

        subs = []
        for t in nested_below(self.tier):
            tw = self._sub_widths(t)
            subs.append((t,
                         [min(a, b) for a, b in zip(tw["conv"], my_conv)],
                         [min(tw["fc"][0], my_fc[0]),
                          min(tw["fc"][1], my_fc[1])]))

        gnorms, kd_seen = [], 0
        every = max(1, int(round(1 / self.SUB_FRACTION))) if subs else 10 ** 9

        for _ in range(het.LOCAL_EPOCHS):
            for bi, (x, y) in enumerate(self.train_loader):
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                out = sub(x)
                loss = crit(out, y)
                if subs and (bi % every == 0):
                    teacher = F.softmax(out.detach() / self.KD_T, dim=1)
                    for _t, ck, fk in subs:
                        o = slim_forward(sub, x, ck, fk)
                        loss = loss + self.LAMBDA_KD * (self.KD_T ** 2) * kl(
                            F.log_softmax(o / self.KD_T, dim=1), teacher)
                    kd_seen += 1
                loss.backward()
                gnorms.append(sum(p.grad.detach().norm(2).item() ** 2
                                  for p in sub.parameters()
                                  if p.grad is not None) ** 0.5)
                torch.nn.utils.clip_grad_norm_(sub.parameters(), het.GRAD_CLIP)
                opt.step()

        n_par = (sum(p.numel() for p in sub.parameters())
                 + sum(b.numel() for b in sub.buffers()))
        comm = n_par * 4 / 1024 ** 2
        return ([v.cpu().numpy() for v in sub.state_dict().values()],
                len(self.train_loader.dataset),
                {"comm_mb": comm,
                 "sim_time": comm * 8 / het.TIER_SPEEDS_MBPS[self.tier],
                 "tier": self.tier, "cid": self.cid,
                 "grad_norm": float(np.mean(gnorms)) if gnorms else 0.0,
                 # the key CAAStrategy logs as grad_low/mid/high. Before
                 # 2026-11-24 it was missing, so sandwich CSVs logged 0 there.
                 # Pre-clip norm of the FULL loss (CE + distillation terms).
                 "mean_grad_norm": float(np.mean(gnorms)) if gnorms else 0.0})


def run_sandwich(seed: int, num_rounds: Optional[int] = None,
                 partition_seed: int = 42, lambda_kd: float = 1.0,
                 sub_fraction: float = 0.34, tag: str = "Sandwich"):
    SandwichClient.LAMBDA_KD = lambda_kd
    SandwichClient.SUB_FRACTION = sub_fraction
    nr = num_rounds or het.NUM_ROUNDS
    print("#" * 78)
    print(f"#  SANDWICH  seed={seed} rounds={nr} lambda_kd={lambda_kd} "
          f"sub_fraction={sub_fraction}")
    print("#" * 78)
    het.SEED = seed
    het.set_seed(seed)
    client_ds, test_ds, proxy = lf.build_datasets_v2(partition_seed)
    tier_map = {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)}
    gm = het.HeteroVGG(1.0).to(DEVICE)
    perms = lf.build_permutations_v2(gm, "BEFLearn-noCAA",
                                     proxy_loader=proxy, seed=seed)
    sb.apply_channel_permutation(gm, perms)

    rd: List[dict] = []
    strategy = lb.CAAStrategy(
        global_model=gm, client_tier_map=tier_map, global_round_tracker=rd,
        use_gamma=False, fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=het.NUM_CLIENTS, min_evaluate_clients=het.NUM_CLIENTS,
        min_available_clients=het.NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            [v.cpu().numpy() for v in gm.state_dict().values()]))

    def client_fn(cid: str):
        c = int(cid)
        return SandwichClient(cid=c, train_dataset=client_ds[c],
                              test_dataset=test_ds, global_model=gm,
                              tier=tier_map[c]).to_client()

    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=het.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=nr), strategy=strategy,
        client_resources=lb.LOCAL_CLIENT_RESOURCES,
        ray_init_args=lb.LOCAL_RAY_INIT)

    import os
    os.makedirs(lf.CKPT_DIR, exist_ok=True)
    torch.save({"condition": tag, "seed": seed, "partition_seed": partition_seed,
                "state_dict": {k: v.cpu() for k, v
                               in strategy.global_model.state_dict().items()},
                "perms": [p.tolist() for p in perms], "tier_map": tier_map,
                "rounds": nr, "lambda_kd": lambda_kd},
               lf.ckpt_path(tag, seed, partition_seed))
    return rd


BASELINE = {1: (15.88, 33.91), 2: (10.92, 41.28), 3: (15.70, 39.01),
            4: (8.96, 37.99), 5: (10.04, 29.58), 6: (10.07, 32.85),
            7: (10.95, 30.24), 8: (13.22, 31.60), 9: (13.11, 29.31),
            10: (13.27, 30.26)}


def preview(rounds: int = 10, seed: int = 42, lambda_kd: float = 1.0,
            sub_fraction: float = 0.34):
    """Short run with a side-by-side against the recorded baseline.

    Question answered: does the Mid tier still decay after its early peak?
    Baseline Mid peaks ~41% at round 2 and is down to ~30% by round 10.
    If sandwich holds Mid at or above its peak, a full study is justified.
    """
    rd = run_sandwich(seed, num_rounds=rounds, lambda_kd=lambda_kd,
                      sub_fraction=sub_fraction, tag="Sandwich-preview")
    ev = [e for e in rd if "tier_acc" in e]
    print("\n" + "=" * 74)
    print("  PREVIEW: sandwich vs recorded baseline (BEFLearn, seed 42)")
    print("=" * 74)
    print(f"  {'rd':>3} | {'Low sand':>9}{'Low base':>10} | "
          f"{'Mid sand':>9}{'Mid base':>10} | {'global':>8}")
    for e in ev:
        r = e["round"]; ta = e["tier_acc"]
        bl, bm = BASELINE.get(r, (float("nan"), float("nan")))
        print(f"  {r:>3} | {ta['low']*100:>9.2f}{bl:>10.2f} | "
              f"{ta['mid']*100:>9.2f}{bm:>10.2f} | {e['accuracy']*100:>8.2f}")
    if len(ev) >= 4:
        mids = [e["tier_acc"]["mid"] * 100 for e in ev]
        peak, last = max(mids), mids[-1]
        bpeak = max(v[1] for k, v in BASELINE.items() if k <= len(ev))
        blast = BASELINE.get(len(ev), (0, 30.26))[1]
        print("-" * 74)
        print(f"  sandwich Mid: peak {peak:5.2f} -> final {last:5.2f}"
              f"   decay {last-peak:+6.2f} pp")
        print(f"  baseline Mid: peak {bpeak:5.2f} -> final {blast:5.2f}"
              f"   decay {blast-bpeak:+6.2f} pp")
        print(f"  VERDICT: {'PROMISING - decay reduced' if (last-peak) > (blast-bpeak)+2 else 'NO CLEAR EFFECT at this budget'}")
    print("=" * 74)
    return rd


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "preview"
    def arg(f, d, c=str):
        return c(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
    if cmd == "preview":
        preview(rounds=arg("--rounds", 10, int), seed=arg("--seed", 42, int),
                lambda_kd=arg("--lambda-kd", 1.0, float),
                sub_fraction=arg("--sub-fraction", 0.34, float))
    elif cmd == "full":
        import run_local_study as rls
        for s in [42, 123, 2024]:
            rd = run_sandwich(s, lambda_kd=arg("--lambda-kd", 1.0, float))
            rls.save_run("Sandwich", s, rd)
            rls.merge_all()
    else:
        print(__doc__)
