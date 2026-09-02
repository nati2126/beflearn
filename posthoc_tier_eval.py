import csv
import glob
import os
import sys
from collections import OrderedDict
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb
import local_beflearn as lb
import local_fixes as lf

DEVICE = lf.DEVICE
FT_EPOCHS = [0, 1, 2]


def bn_recal(model, loader, device, method="cumulative", max_batches=50):
    saved = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            saved[name] = m.momentum
            m.momentum = None if method == "cumulative" else 0.1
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


def accuracy(model, loader, device):
    model.eval(); c = t = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            c += (model(images).argmax(1) == labels).sum().item()
            t += labels.size(0)
    return c / t


def extract_tier(global_sd_values: List[np.ndarray], width_mult: float,
                 device) -> nn.Module:
    sub = het.HeteroVGG(width_mult).to(device)
    sub_keys = list(sub.state_dict().keys())
    sub_params = []
    for i, skey in enumerate(sub_keys):
        gval = global_sd_values[i]
        sshape = sub.state_dict()[skey].shape
        slices = tuple(slice(0, min(sshape[d], gval.shape[d]))
                       if d < len(sshape) else slice(None)
                       for d in range(len(sshape)))
        sub_params.append(gval[slices])
    sd = OrderedDict({k: torch.tensor(v).to(device)
                      for k, v in zip(sub_keys, sub_params)})
    sub.load_state_dict(sd, strict=True)
    return sub


def finetune(model, loader, device, epochs, lr):
    """Plain local fine-tuning. WARNING (measured): at lr 1e-3 on skewed
    shards this collapses to majority-class prediction (exactly 10%)."""
    if epochs == 0:
        return model
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            crit(model(images), labels).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), het.GRAD_CLIP)
            opt.step()
    model.eval()
    return model


def distill(student, teacher, loader, device, epochs, lr=1e-4, T=2.0):
    """Knowledge distillation from the High tier (= full global model) on
    UNLABELED local data. The teacher supplies all-class signal, so this
    cannot collapse to the local majority class the way plain FT does.
    Zero communication cost (the client already holds its data; the teacher
    is the global model it just received)."""
    teacher.eval()
    student.train()
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    kl = nn.KLDivLoss(reduction="batchmean")
    for _ in range(epochs):
        for images, _ in loader:
            images = images.to(device)
            with torch.no_grad():
                t = torch.log_softmax(teacher(images) / T, dim=1).exp()
            opt.zero_grad()
            s = torch.log_softmax(student(images) / T, dim=1)
            loss = kl(s, t) * (T * T)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), het.GRAD_CLIP)
            opt.step()
    student.eval()
    return student


def eval_checkpoint(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cond, seed, pseed = ck["condition"], ck["seed"], ck["partition_seed"]
    print("\n" + "=" * 76)
    print(f"  POST-HOC  {os.path.basename(path)}  ({cond}, seed {seed}, "
          f"partition {pseed})")
    print("=" * 76)

    het.SEED = seed; het.set_seed(seed)
    client_ds, test_ds, proxy_loader = lf.build_datasets_v2(pseed)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    gvals = [v.numpy() for v in ck["state_dict"].values()]
    tier_map: Dict[int, str] = {int(k): v for k, v in ck["tier_map"].items()}

    rows = []
    for tier, wm in (("low", 0.25), ("mid", 0.50)):
        cids = [c for c, t in tier_map.items() if t == tier]
        if not cids:
            continue

        for source in ("local", "proxy"):
            for method in ("ema", "cumulative"):
                accs = []
                for c in cids:
                    sub = extract_tier(gvals, wm, DEVICE)
                    loader = (DataLoader(client_ds[c], batch_size=16, shuffle=True)
                              if source == "local" else proxy_loader)
                    bn_recal(sub, loader, DEVICE, method=method)
                    accs.append(accuracy(sub, test_loader, DEVICE))
                rows.append({"tier": tier, "exp": f"recal_{source}_{method}",
                             "acc_mean": float(np.mean(accs)),
                             "acc_min": float(np.min(accs)),
                             "acc_max": float(np.max(accs))})
                print(f"  [{tier}] recal source={source:<5} method={method:<10} "
                      f"-> {np.mean(accs)*100:5.2f}%  "
                      f"(min {np.min(accs)*100:.2f} / max {np.max(accs)*100:.2f})")

        teacher = het.HeteroVGG(1.0).to(DEVICE)
        tk = list(teacher.state_dict().keys())
        teacher.load_state_dict(OrderedDict(
            {k: torch.tensor(v).to(DEVICE) for k, v in zip(tk, gvals)}),
            strict=True)
        teacher.eval()
        recov = [("baseline_0ep",   lambda s, l: s),
                 ("ft_lr1e-3_1ep",  lambda s, l: finetune(s, l, DEVICE, 1, 1e-3)),
                 ("ft_lr1e-4_1ep",  lambda s, l: finetune(s, l, DEVICE, 1, 1e-4)),
                 ("ft_lr1e-4_2ep",  lambda s, l: finetune(s, l, DEVICE, 2, 1e-4)),
                 ("kd_1ep",         lambda s, l: distill(s, teacher, l, DEVICE, 1)),
                 ("kd_2ep",         lambda s, l: distill(s, teacher, l, DEVICE, 2)),
                 ("kd_proxy_2ep",   lambda s, l: distill(s, teacher, proxy_loader,
                                                         DEVICE, 2))]
        for name, fn in recov:
            accs = []
            for c in cids:
                sub = extract_tier(gvals, wm, DEVICE)
                loc = DataLoader(client_ds[c], batch_size=16, shuffle=True)
                bn_recal(sub, loc, DEVICE, method="cumulative")
                fn(sub, loc)
                if name != "baseline_0ep":
                    bn_recal(sub, loc, DEVICE, method="cumulative")
                accs.append(accuracy(sub, test_loader, DEVICE))
            rows.append({"tier": tier, "exp": name,
                         "acc_mean": float(np.mean(accs)),
                         "acc_min": float(np.min(accs)),
                         "acc_max": float(np.max(accs))})
            print(f"  [{tier}] {name:<15}            "
                  f"-> {np.mean(accs)*100:5.2f}%  "
                  f"(min {np.min(accs)*100:.2f} / max {np.max(accs)*100:.2f})")

    out = os.path.join("results",
                       "posthoc_" + os.path.basename(path).replace(".pt", ".csv"))
    os.makedirs("results", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tier", "exp",
                                          "acc_mean", "acc_min", "acc_max"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  [saved] {out}")


def main():
    paths = sys.argv[1:] or sorted(glob.glob("results/ckpt/ckpt_*.pt"))
    if not paths:
        print("No checkpoints found. Run local_fixes.run_experiment_v2 first.")
        return
    for p in paths:
        eval_checkpoint(p)


if __name__ == "__main__":
    main()
