"""Matched-budget random width structures (the allocation control).

Each structure satisfies exactly the constraints the solved structures do:
the same Low/Mid parameter budgets (those of uniform kappa 0.25 / 0.50), the
same per-group floor and caps, nesting Low <= Mid <= High, and the
architecture's ratio rule (VGG: no layer wider than r = 4 times either
neighbour; ResNet: block-internal group <= 2x its stream). Only the scores
are missing: each structure draws a random group weighting w ~ Dirichlet(1),
then adds channels one at a time to a group drawn with probability
proportional to w among those that are admissible and still fit the budget,
until none fits. (Drawing groups uniformly instead gives every group about
the same channel count: one flat shape plus noise, not a random allocation.)
Mid continues from Low with the same w, so nesting holds by construction.

    python random_structures.py            # writes queue_state/pinned/structure_random_{arch}_seed{s}.json

Draw seed = 1000 + training seed. Files are written once and never
overwritten (like the pinned ADMM structures).
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "queue_state" / "pinned"
SEEDS = [42, 123, 2024, 314, 2718]


def _backend(arch):
    if arch == "resnet":
        import resnet_beflearn as rb
        caps = [g.width for g in rb.dependency_groups(rb.HeteroResNet(1.0))]

        def ok(k, g):
            return rb._admissible(k, g, caps)
        return rb.param_count, rb.uniform_vector, caps, rb.GROUP_FLOOR, ok
    import vgg_groups as vg
    caps = list(vg.VGG11_BASE)
    r = 4.0

    def ok(k, g):
        n = k[g] + 1
        if n > caps[g]:
            return False
        if g > 0 and n > r * k[g - 1]:
            return False
        if g + 1 < len(k) and n > r * k[g + 1]:
            return False
        return True
    return vg.param_count, vg.uniform_vector, caps, vg.GROUP_FLOOR, ok


def random_structure(arch: str, draw_seed: int) -> dict:
    pc, uv, caps, floor, ok = _backend(arch)
    rng = np.random.RandomState(draw_seed)
    B = {"low": pc(uv(0.25)), "mid": pc(uv(0.50))}
    k = [min(floor, c) for c in caps]
    w = rng.dirichlet(np.ones(len(caps)))
    out = {}
    for tier in ("low", "mid"):
        while True:
            cand = [g for g in range(len(k)) if ok(k, g)
                    and pc(k[:g] + [k[g] + 1] + k[g + 1:]) <= B[tier]]
            if not cand:
                break
            k[rng.choice(cand, p=w[cand] / w[cand].sum())] += 1
        out[tier] = list(k)
    assert all(a <= b <= c for a, b, c in zip(out["low"], out["mid"], caps))
    return {"solver": "random", "seed": draw_seed, "arch": arch,
            "group_weights": [round(float(x), 4) for x in w],
            "low": out["low"], "mid": out["mid"],
            "cost_low": pc(out["low"]), "cost_mid": pc(out["mid"]),
            "budget_low": B["low"], "budget_mid": B["mid"]}


def path(arch: str, seed: int) -> Path:
    return OUT / f"structure_random_{arch}_seed{seed}.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for arch in ("vgg", "resnet"):
        for s in SEEDS:
            p = path(arch, s)
            if p.exists():
                print(f"[keep] {p.name}")
                continue
            q = random_structure(arch, 1000 + s)
            p.write_text(json.dumps(q, indent=1))
            print(f"[new]  {p.name}  low={q['low']} ({100*q['cost_low']/q['budget_low']:.2f}%)"
                  f"  mid={q['mid']} ({100*q['cost_mid']/q['budget_mid']:.2f}%)")


if __name__ == "__main__":
    sys.exit(main())
