#!/usr/bin/env python3
"""
analyze_results.py
==================
Paired comparisons for the TAI paper, from results/all_results.csv.

For every pair (A, B) and metric (global / Low / Mid, final round) it prints
the per-seed differences A - B, mean +- sd, a paired t-test, a Wilcoxon
signed-rank test (n >= 5), and the mean difference as a multiple of that
architecture's standalone repeatability floor (CLAUDE.md).

Rules applied (see CLAUDE.md):
  * protocol seeds only: 42, 123, 2024, 314, 2718 (--extra-seeds adds 7, 99
    for conditions where those runs are valid)
  * VG-BEFLearn-admm seeds 7 and 99 re-solved their own widths -> always
    excluded, even with --extra-seeds
  * the seed-42 value of a fixed-width condition with repeats is the MEAN of
    all its seed-42 repeats (REPEATS), never one of them
  * floors = mean |pairwise gap| between those seed-42 repeats, per metric,
    computed from the CSV (--legacy-floors: the old pair-based constants and
    RN-BEFLearn/42 = mean(RN-floorA, RN-floorB), for reproducing old numbers)
  * --partition niid: every condition gets the "-niid" suffix (the corrected
    partition, CLAUDE.md 2026-11-25), with its own repeats and floors

Note: with n = 5 the smallest possible two-sided exact Wilcoxon p is 0.0625,
so Wilcoxon cannot reach p < 0.05 until n >= 6. Report it, but do not expect
it to "resolve".

    python analyze_results.py                 all comparisons
    python analyze_results.py --extra-seeds   include seeds 7, 99 where valid
    python analyze_results.py --csv out.csv   also write the table
    python analyze_results.py --partition niid
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

CSV = "results/all_results.csv"
PROTOCOL_SEEDS = [42, 123, 2024, 314, 2718]
EXTRA_SEEDS = [7, 99]
EXCLUDE = {"VG-BEFLearn-admm": {7, 99}}          # re-solved widths: other condition
RN_SEED42_FIXED = ("RN-floorA", "RN-floorB")     # --legacy-floors only

LEGACY_FLOOR = {"vgg":    {"accuracy": 0.91, "tier_low": 0.54, "tier_mid": 1.24},
                "resnet": {"accuracy": 0.47, "tier_low": 1.81, "tier_mid": 1.00}}
FLOOR = {k: dict(v) for k, v in LEGACY_FLOOR.items()}                       # replaced in main() unless --legacy-floors

# seed-42 repeats of each architecture's fixed-width condition, per partition
# (the condition's own seed-42 run, if any, is included automatically)
REPEATS = {
    "": {"RN-BEFLearn": [f"RN-floor{x}" for x in "ABCDEF"] + ["RN-hwfloorA", "RN-hwfloorB"],
         "BEFLearn-noCAA": [f"BEFLearn-noCAA-rep0{i}" for i in range(1, 5)]
                           + ["BEFLearn-noCAA-repeat"]},
    "niid": {"RN-BEFLearn-niid": ["RN-BEFLearn-rep1-niid", "RN-BEFLearn-rep2-niid"],
             "BEFLearn-noCAA-niid": ["BEFLearn-noCAA-rep1-niid", "BEFLearn-noCAA-rep2-niid"]},
}
FIXED = {"resnet": "RN-BEFLearn", "vgg": "BEFLearn-noCAA"}
ACTIVE_REPEATS = {}                              # set in main()
METRICS = [("accuracy", "global"), ("tier_low", "Low"), ("tier_mid", "Mid")]

PAIRS = [  # (A, B, arch)
    ("VG-BEFLearn-admm", "BEFLearn-noCAA",   "vgg"),
    ("BEFLearn-noCAA",   "FedAvg",           "vgg"),
    ("VG-BEFLearn-admm", "FedAvg",           "vgg"),
    ("BEFLearn-noCAA",   "HeteroFL",         "vgg"),
    ("Sandwich",         "BEFLearn-noCAA",   "vgg"),
    ("VG-Sandwich-admm", "VG-BEFLearn-admm", "vgg"),
    ("VG-Sandwich-admm", "Sandwich",         "vgg"),
    ("BEFLearn-NU",      "BEFLearn-noCAA",   "vgg"),
    ("VG-BEFLearn-admm", "BEFLearn-NU",      "vgg"),
    ("RN-BEFLearn-admm", "RN-BEFLearn",      "resnet"),
    ("RN-BEFLearn",      "RN-FedAvg",        "resnet"),
    ("RN-BEFLearn-admm", "RN-FedAvg",        "resnet"),
    ("RN-Sandwich",      "RN-BEFLearn",      "resnet"),
    ("RN-Sandwich-admm", "RN-BEFLearn-admm", "resnet"),
    ("RN-Sandwich-admm", "RN-Sandwich",      "resnet"),
    ("BEFLearn-noCAA-swap9L",   "BEFLearn-noCAA",        "vgg"),
    ("VG-BEFLearn-admm-swap9L", "BEFLearn-noCAA-swap9L", "vgg"),
    ("VG-BEFLearn-admm-swap9L", "BEFLearn-NU-swap9L",    "vgg"),
    ("RN-BEFLearn-path", "RN-BEFLearn",      "resnet"),
    ("RN-BEFLearn-admm", "RN-BEFLearn-path", "resnet"),
    # matched-budget random widths and the initialisation trap (-niid runs)
    ("VG-BEFLearn-admm",   "VG-BEFLearn-random", "vgg"),
    ("VG-BEFLearn-random", "BEFLearn-noCAA",     "vgg"),
    ("RN-BEFLearn-admm",   "RN-BEFLearn-random", "resnet"),
    ("RN-BEFLearn-random", "RN-BEFLearn",        "resnet"),
    ("RN-BEFLearn-admmtrap", "RN-BEFLearn-admm", "resnet"),
]


# Exp 2 (2026-12-17): kappa_L = 0.125 under sandwich. Corrected split only.
NIID_ONLY_PAIRS = [
    ("RN-Sandwich-admm-k0125", "RN-Sandwich-k0125", "resnet"),
    ("RN-Sandwich-k0125",      "RN-Sandwich",       "resnet"),
    ("RN-Sandwich-admm-k0125", "RN-Sandwich-admm",  "resnet"),
]
EXP2_THRESHOLD_LOW = 1.81      # the author's registered threshold (P11a), as written
OLD_SPLIT_RN_LOW_FLOOR = 0.74  # ResNet Low floor, 8 seed-42 repeats, old split

# Exp 1 (2026-12-17): triangular nesting pilot, seed 42 only -> n = 1, so
# floor multiples only, no test. (Tri tag, references) per split.
EXP1 = {
    "": ("-tcskew", ["RN-Sandwich", "RN-BEFLearn", "RN-FedAvg"]),
    "-niid": ("-niid", ["RN-Sandwich-niid", "RN-BEFLearn-niid", "RN-FedAvg-niid"]),
}

# Interactions: (A1 − B1) − (A2 − B2) per seed. Does a gap change with the tier map?
INTERACTIONS = [  # (label, (A1, B1), (A2, B2), arch)
    ("solved−fixed: swap minus protocol",
     ("VG-BEFLearn-admm-swap9L", "BEFLearn-noCAA-swap9L"),
     ("VG-BEFLearn-admm", "BEFLearn-noCAA"), "vgg"),
    ("solved−greedy: swap minus protocol",
     ("VG-BEFLearn-admm-swap9L", "BEFLearn-NU-swap9L"),
     ("VG-BEFLearn-admm", "BEFLearn-NU"), "vgg"),
]


def final_rows(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    last = d.groupby(["condition", "seed"])["round"].transform("max")
    return d[d["round"] == last]


def per_seed(f: pd.DataFrame, cond: str, metric: str, seeds) -> pd.Series:
    """Final-round metric (in %) per seed for one condition."""
    s = f[f.condition == cond].set_index("seed")[metric] * 100
    if cond in ACTIVE_REPEATS:
        v = seed42_runs(f, cond, metric)
        if len(v):
            s.loc[42] = float(np.mean(v))
    elif cond == "RN-BEFLearn" and 42 not in s.index:     # --legacy-floors
        pair = [f[(f.condition == c) & (f.seed == 42)][metric] * 100
                for c in RN_SEED42_FIXED]
        if all(len(p) for p in pair):
            s.loc[42] = float(np.mean([p.iloc[0] for p in pair]))
    s = s[[i for i in s.index if i in seeds and i not in EXCLUDE.get(cond, ())]]
    return s.sort_index()


def seed42_runs(f, cond, metric):
    """All seed-42 final values (in %) of cond and its repeats."""
    cs = [cond] + ACTIVE_REPEATS.get(cond, [])
    return [float(v) * 100 for c in cs
            for v in f[(f.condition == c) & (f.seed == 42)][metric]]


def repeat_floor(f, cond, metric):
    v = seed42_runs(f, cond, metric)
    if len(v) < 2:
        return None, len(v)
    return float(np.mean([abs(x - y) for i, x in enumerate(v) for y in v[i + 1:]])), len(v)


def compare(f, a, b, arch, metric, seeds):
    A, B = per_seed(f, a, metric, seeds), per_seed(f, b, metric, seeds)
    k = A.index.intersection(B.index)
    if len(k) < 2:
        return None
    x = (A[k] - B[k]).astype(float)
    n, m = len(x), x.mean()
    sd = x.std(ddof=1)
    p_t = stats.ttest_rel(A[k], B[k]).pvalue if sd > 0 else float("nan")
    p_w = stats.wilcoxon(x).pvalue if n >= 5 and np.any(x != 0) else float("nan")
    return dict(A=a, B=b, arch=arch, metric=metric, n=n, seeds=list(k),
                diffs=list(x.round(2)), mean=m, sd=sd, p_t=p_t, p_w=p_w,
                floor_x=m / FLOOR[arch][metric])


def interaction(f, label, p1, p2, arch, metric, seeds):
    s = [per_seed(f, c, metric, seeds) for c in (*p1, *p2)]
    k = s[0].index
    for x in s[1:]:
        k = k.intersection(x.index)
    if len(k) < 2:
        return None
    x = ((s[0][k] - s[1][k]) - (s[2][k] - s[3][k])).astype(float)
    n, m, sd = len(x), x.mean(), x.std(ddof=1)
    p_t = stats.ttest_1samp(x, 0.0).pvalue if sd > 0 else float("nan")
    p_w = stats.wilcoxon(x).pvalue if n >= 5 and np.any(x != 0) else float("nan")
    return dict(A=label, B="", arch=arch, metric=metric, n=n, seeds=list(k),
                diffs=list(x.round(2)), mean=m, sd=sd, p_t=p_t, p_w=p_w,
                floor_x=m / FLOOR[arch][metric])


def _print(r, label):
    pw = "  -  " if np.isnan(r["p_w"]) else f"{r['p_w']:.3f}"
    print(f"   {label:6s} n={r['n']} {r['mean']:+6.2f} ± {r['sd']:4.2f}  "
          f"t p={r['p_t']:.3f}  W p={pw}  {r['floor_x']:+5.1f}× floor  "
          f"per-seed {dict(zip(r['seeds'], r['diffs']))}")


def exp1(f, suf):
    """Exp 1 at seed 42: Tri / Tri-noexit vs each reference, in pp and floor multiples."""
    tsuf, refs = EXP1[suf]
    tri = [c for c in (f"RN-Tri{tsuf}", f"RN-Tri-noexit{tsuf}")
           if len(per_seed(f, c, "accuracy", [42]))]
    if not tri:
        print(f"── EXP 1 (triangular nesting, seed 42): no RN-Tri{tsuf} run yet\n")
        return
    print(f"── EXP 1 (triangular nesting, seed 42, n = 1: floor multiples only, no test)")
    val = {}
    for c in tri + refs:
        v = {m: per_seed(f, c, m, [42]) for m, _ in METRICS}
        if len(v["accuracy"]):
            val[c] = {m: float(x.iloc[0]) for m, x in v.items()}
            print(f"   {c:26s} " + "  ".join(
                f"{l} {'     -' if 'FedAvg' in c and m != 'accuracy' else format(val[c][m], '6.2f')}"
                for m, l in METRICS))
    if not suf:   # the author's reference: mean of RN-floorA/B only
        ab = {m: np.mean([float(f[(f.condition == c) & (f.seed == 42)][m].iloc[0]) * 100
                          for c in RN_SEED42_FIXED]) for m, _ in METRICS}
        print(f"   {'(RN-floorA/B mean)':26s} " + "  ".join(f"{l} {ab[m]:6.2f}" for m, l in METRICS))
    for t in tri:
        for r in refs:
            if r not in val:
                continue
            ms = [(m, l) for m, l in METRICS if m == "accuracy" or "FedAvg" not in r]
            print(f"   {t} − {r}: " + "  ".join(
                f"{l} {val[t][m] - val[r][m]:+6.2f} ({(val[t][m] - val[r][m]) / FLOOR['resnet'][m]:+.1f}× floor)"
                for m, l in ms))
    print()


def exp2_low(f, seeds):
    r = compare(f, "RN-Sandwich-admm-k0125-niid", "RN-Sandwich-k0125-niid", "resnet",
                "tier_low", seeds)
    if r is None:
        print("── EXP 2 Low check: n<2, SKIP\n")
        return
    print(f"── EXP 2 Low (solved − fixed, kappa_L 0.125, sandwich): {r['mean']:+.2f} pp, n={r['n']}, "
          f"t p={r['p_t']:.3f}\n"
          f"   vs registered threshold {EXP2_THRESHOLD_LOW} pp: "
          f"{'ABOVE' if r['mean'] > EXP2_THRESHOLD_LOW else 'NOT above'};  "
          f"{r['mean'] / OLD_SPLIT_RN_LOW_FLOOR:+.1f}× old-split Low floor ({OLD_SPLIT_RN_LOW_FLOOR});  "
          f"{r['floor_x']:+.1f}× corrected-split Low floor ({FLOOR['resnet']['tier_low']:.2f})\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-seeds", action="store_true")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--partition", choices=["original", "tcskew", "niid"], default="original",
                    help="original = tcskew = tier-correlated label skew (old split)")
    ap.add_argument("--legacy-floors", action="store_true")
    a = ap.parse_args()
    seeds = PROTOCOL_SEEDS + (EXTRA_SEEDS if a.extra_seeds else [])
    f = final_rows(CSV)
    suf = "-niid" if a.partition == "niid" else ""
    pairs = [(A + suf, B + suf, arch) for A, B, arch in PAIRS
             if not (suf and "swap9L" in A + B)]
    if suf:
        pairs += [(A + suf, B + suf, arch) for A, B, arch in NIID_ONLY_PAIRS]
    interactions = [] if suf else INTERACTIONS

    rows = []
    split = ("corrected partition (-niid)" if suf
             else "tier-correlated label skew (old split)")
    print(f"partition: {split}   seeds: {seeds}   excluded: {EXCLUDE}")
    if a.legacy_floors:
        print(f"floors: legacy constants; RN-BEFLearn/42 = mean{RN_SEED42_FIXED}\n")
    else:
        ACTIVE_REPEATS.update(REPEATS["niid" if suf else ""])
        for arch, base in FIXED.items():
            for metric, label in METRICS:
                fl, n = repeat_floor(f, base + suf, metric)
                if fl is None:
                    print(f"floor {arch} {label}: only {n} seed-42 run(s) of {base + suf}; "
                          f"using legacy {LEGACY_FLOOR[arch][metric]}")
                    fl = LEGACY_FLOOR[arch][metric]
                FLOOR[arch][metric] = fl
            print(f"floor {arch} ({base + suf}, {len(seed42_runs(f, base + suf, 'accuracy'))} "
                  f"seed-42 runs, mean |pairwise gap|): "
                  + "  ".join(f"{l} {FLOOR[arch][m]:.2f}" for m, l in METRICS))
        print("seed-42 value of each fixed condition = mean of those runs\n")
    for A, B, arch in pairs:
        print(f"── {A} − {B}  [{arch}]")
        for metric, label in METRICS:
            if metric != "accuracy" and "FedAvg" in A + B:
                continue          # FedAvg has no tiers: its tier columns are 0
            r = compare(f, A, B, arch, metric, seeds)
            if r is None:
                print(f"   {label:6s} n<2 SKIP")
                continue
            rows.append(r)
            _print(r, label)
        print()

    for name, p1, p2, arch in interactions:
        print(f"── INTERACTION {name}  [{arch}]")
        for metric, label in METRICS:
            r = interaction(f, name, p1, p2, arch, metric, seeds)
            if r is None:
                print(f"   {label:6s} n<2 SKIP")
                continue
            rows.append(r)
            _print(r, label)
        print()

    exp1(f, suf)
    if suf:
        exp2_low(f, seeds)

    if a.csv:
        pd.DataFrame(rows).to_csv(a.csv, index=False)
        print(f"[saved] {a.csv}")


if __name__ == "__main__":
    main()
