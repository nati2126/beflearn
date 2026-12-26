#!/usr/bin/env python3
"""
admm_diagnostics.py
===================
Solve-only diagnostics (queue tier 0): no federated training, minutes each.
Each experiment writes diagnostics/<name>.json; the queue counts it done once
that file exists.

No diagnostic writes the live structure_admm*.json: every solve goes to
diagnostics/ via solve(..., out_path=...).

    python admm_diagnostics.py <name>     run one
    python admm_diagnostics.py list       names and descriptions
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "diagnostics"
PINNED = {"vgg": HERE / "queue_state" / "pinned" / "structure_admm_vgg.json",
          "resnet": HERE / "queue_state" / "pinned" / "structure_admm.json"}
SWAP_9L = {"low": [9, 1, 2, 3, 4], "mid": [5, 6, 7], "high": [0, 8]}
PROTOCOL = {"low": [0, 1, 2, 3, 4], "mid": [5, 6, 7], "high": [8, 9]}

# VGG widths from re-solves that are not on disk as structure files.
# seed 7: logs/overnight.log lines 1682-1683 (the JSON was overwritten by seed 99).
SEED7_VGG = {"low": [26, 56, 81, 102, 122, 158, 45, 180],
             "mid": [26, 57, 87, 126, 204, 259, 279, 300]}

EXPERIMENTS = [
    ("vgg_resolve_seed42", "VGG ADMM re-solve at seed 42 vs the pinned structure (reproducibility)"),
    ("vgg_solve_seed_spread", "VGG ADMM widths at solve seeds 123, 2024 (+ recorded 7, 99) vs seed 42"),
    ("vgg_dataweighted", "VGG ADMM with tier_weights ∝ tier data share, protocol tier map"),
    ("vgg_dataweighted_swap", "VGG ADMM with tier_weights ∝ tier data share, swap9L tier map"),
    ("rn_init_trap", "ResNet: exact-zero SNIP scores and ADMM gate gradients at gamma=0 vs 1 (real proxy)"),
    ("rn_solve_trap", "ResNet ADMM solved with the zero-init trap left in vs the pinned structure"),
]


def output_path(name: str) -> Path:
    return OUT_DIR / f"{name}.json"


def _save(name: str, obj: dict) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    p = output_path(name)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, p)
    print(f"[diag] saved {p}")


def _width_shift(a: dict, b: dict) -> dict:
    """How far family a is from family b: per tier, the relative L1 distance
    sum|a-b| / sum(b), and the per-layer differences."""
    out = {}
    for t in ("low", "mid"):
        x, y = np.asarray(a[t], float), np.asarray(b[t], float)
        out[t] = {"rel_l1": float(np.abs(x - y).sum() / y.sum()),
                  "per_layer": (x - y).astype(int).tolist()}
    return out


def _solve(arch: str, name: str, seed: int = 42, **kw) -> dict:
    import solve_and_run_v2 as svr
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"{name}_structure.json"
    svr.solve("admm", arch, seed, out_path=str(path), **kw)
    return json.loads(path.read_text())


def _pinned(arch: str) -> dict:
    q = json.loads(PINNED[arch].read_text())
    assert q["seed"] == 42, f"pinned {arch} structure is seed {q['seed']}"
    return q


def _tier_shares(tier_ids: dict) -> dict:
    import local_fixes as lf
    import heterofl_vgg11bn_kaggle as het
    cds, _, _ = lf.build_datasets_v2(42)
    sizes = [len(cds[i]) for i in range(het.NUM_CLIENTS)]
    tot = sum(sizes)
    return {t: sum(sizes[c] for c in ids) / tot for t, ids in tier_ids.items()}


# ── experiments ────────────────────────────────────────────────────────────

def vgg_resolve_seed42():
    r = _solve("vgg", "vgg_resolve_seed42", seed=42)
    pin = _pinned("vgg")
    _save("vgg_resolve_seed42", {"resolved": {t: r[t] for t in ("low", "mid")},
                                 "pinned": {t: pin[t] for t in ("low", "mid")},
                                 "identical": all(r[t] == pin[t] for t in ("low", "mid")),
                                 "shift": _width_shift(r, pin)})


def vgg_solve_seed_spread():
    pin = _pinned("vgg")
    fams = {42: {t: pin[t] for t in ("low", "mid")}, 7: SEED7_VGG}
    s99 = HERE / "structure_admm_vgg_seed99.json"
    if s99.exists():
        q = json.loads(s99.read_text())
        assert q["seed"] == 99
        fams[99] = {t: q[t] for t in ("low", "mid")}
    for s in (123, 2024):
        r = _solve("vgg", f"vgg_solve_seed{s}", seed=s)
        fams[s] = {t: r[t] for t in ("low", "mid")}
    _save("vgg_solve_seed_spread",
          {"families": {str(k): v for k, v in fams.items()},
           "shift_vs_seed42": {str(k): _width_shift(v, fams[42])
                               for k, v in fams.items() if k != 42},
           "note": "seed 7 widths recovered from logs/overnight.log 1682-1683"})


def _dataweighted(name: str, tier_ids: dict):
    sh = _tier_shares(tier_ids)
    # The tier-aware terms cover Low and Mid only (High is the full model,
    # already in the plain CE term). Weights are normalised like the default 0.5/0.5.
    z = sh["low"] + sh["mid"]
    tw = {"low": sh["low"] / z, "mid": sh["mid"] / z}
    r = _solve("vgg", name, seed=42, tier_weights=tw)
    pin = _pinned("vgg")
    _save(name, {"tier_ids": tier_ids, "data_share": sh, "tier_weights": tw,
                 "solved": {t: r[t] for t in ("low", "mid")},
                 "pinned_equal_weights": {t: pin[t] for t in ("low", "mid")},
                 "shift_vs_pinned": _width_shift(r, pin)})


def vgg_dataweighted():
    _dataweighted("vgg_dataweighted", PROTOCOL)


def vgg_dataweighted_swap():
    _dataweighted("vgg_dataweighted_swap", SWAP_9L)


def rn_init_trap():
    import torch
    import torch.nn.functional as F
    import heterofl_vgg11bn_kaggle as het
    import local_fixes as lf
    import resnet_beflearn as rb
    import admm_solver as ad

    het.SEED = 42
    het.set_seed(42)
    _, _, proxy = lf.build_datasets_v2(42)
    dev = lf.DEVICE
    out = {}
    for label, neutral in (("gamma0_default_init", False), ("gamma1_score_ctx", True)):
        m = rb.HeteroResNet(1.0).to(dev)
        groups = rb.dependency_groups(m)
        sc = rb.group_snip_scores(m, proxy, dev, neutralise_residual_gamma=neutral)
        rep = rb.degeneracy_report(sc, groups)

        # ADMM gate gradients at the solver's starting point (gates = 0.5).
        m = rb.HeteroResNet(1.0).to(dev)
        a = [torch.full((g.width,), 0.5, device=dev, requires_grad=True) for g in groups]
        with rb.score_ctx(m, neutralise_residual_gamma=neutral):
            m.train()
            for x, y in proxy:
                F.cross_entropy(ad.gated_forward(m, x.to(dev), a), y.to(dev)).backward()
        gz = [float((t.grad == 0).float().mean()) for t in a]

        out[label] = {
            "groups": [{"name": g.name, "kind": g.kind, "width": g.width,
                        "snip_frac_zero": float(r["frac_zero"]),
                        "snip_cv": float(r["cv"]), "gate_grad_frac_zero": z}
                       for g, r, z in zip(groups, rep, gz)],
            "free_snip_frac_zero": float(np.mean([r["frac_zero"] for r in rep if r["kind"] == "free"])),
            "free_gate_frac_zero": float(np.mean([z for g, z in zip(groups, gz) if g.kind == "free"])),
            "coupled_gate_frac_zero": float(np.mean([z for g, z in zip(groups, gz) if g.kind == "coupled"])),
        }
        print(f"[diag] {label}: free groups SNIP zero {out[label]['free_snip_frac_zero']:.1%}, "
              f"gate-grad zero {out[label]['free_gate_frac_zero']:.1%}; coupled gate-grad "
              f"zero {out[label]['coupled_gate_frac_zero']:.1%}")
    _save("rn_init_trap", out)


def rn_solve_trap():
    r = _solve("resnet", "rn_solve_trap", seed=42, neutralise_residual_gamma=False)
    pin = _pinned("resnet")
    _save("rn_solve_trap", {"trap_left_in": {t: r[t] for t in ("low", "mid")},
                            "pinned_score_ctx": {t: pin[t] for t in ("low", "mid")},
                            "shift": _width_shift(r, pin),
                            "residual_last": r.get("residual_last"),
                            "grey_frac": r.get("grey_frac")})


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "list":
        for n, d in EXPERIMENTS:
            print(f"  {n:24s} {d}")
        sys.exit(0)
    names = dict(EXPERIMENTS)
    assert sys.argv[1] in names, f"unknown diagnostic {sys.argv[1]}"
    globals()[sys.argv[1]]()
