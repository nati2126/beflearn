import sys
import numpy as np
import torch

import heterofl_vgg11bn_kaggle as het
import structural_beflearn_kaggle as sb
import local_beflearn as lb

SEED            = 42
ALIVE_THRESHOLD = 0.15


def verify_nesting(model, perms, verbose=True) -> bool:
    convs = sb.conv_layers_in_order(model)
    ok_all = True
    rows = []
    for li, (name, conv) in enumerate(convs):
        C  = conv.out_channels
        kL = max(1, int(C * het.WIDTH_MULTIPLIER["low"]))
        kM = max(1, int(C * het.WIDTH_MULTIPLIER["mid"]))
        kH = max(1, int(C * het.WIDTH_MULTIPLIER["high"]))
        o  = perms[li]
        low, mid, high = set(o[:kL]), set(o[:kM]), set(o[:kH])
        ok = low.issubset(mid) and mid.issubset(high)
        ok_all &= ok
        rows.append((name, C, kL, kM, kH, ok))
    if verbose:
        print(f"  {'layer':<16}{'C':>5}{'kL':>5}{'kM':>5}{'kH':>5}   nested")
        for name, C, kL, kM, kH, ok in rows:
            print(f"  {name:<16}{C:>5}{kL:>5}{kM:>5}{kH:>5}   "
                  f"{'OK' if ok else 'FAIL'}")
    return ok_all


def check_nesting_all():
    print("=" * 72)
    print("  CHECK 1 — NESTING (Low ⊆ Mid ⊆ High), all five conditions")
    print("=" * 72)
    het.set_seed(SEED)
    _, _, proxy = lb.build_datasets_with_proxy()
    ok_all = True
    for cond in lb.CONDITIONS:
        model = het.HeteroVGG(1.0).to(lb.DEVICE)
        perms = lb.build_permutations_local(
            model, cond,
            proxy_loader=proxy if cond in lb.SNIP_CONDS else None,
            seed=SEED)
        ok = verify_nesting(model, perms, verbose=(cond == "BEFLearn"))
        ok_all &= ok
        print(f"  [{cond:<15}] nesting: {'PASS' if ok else 'FAIL'}")
    return ok_all


def _nan_in(rd) -> bool:
    for e in rd:
        for k in ("accuracy", "jfi", "loss"):
            v = e.get(k)
            if isinstance(v, float) and np.isnan(v):
                return True
        if any(isinstance(v, float) and np.isnan(v)
               for v in e.get("tier_acc", {}).values()):
            return True
    return False


def liveness(cond="BEFLearn") -> bool:
    print("\n" + "=" * 72)
    print(f"  CHECK 2 — LIVENESS ({cond}, 2 rounds, seed {SEED})")
    print("=" * 72)
    rd = lb.run_experiment_local(cond, SEED, num_rounds=2)
    evald = [e for e in rd if "tier_acc" in e]
    if not evald:
        print("  FAIL: no evaluation data returned.")
        return False
    last = evald[-1]
    ta = last["tier_acc"]
    lo, mi, hi = ta.get("low", 0.0), ta.get("mid", 0.0), ta.get("high", 0.0)

    nan_ok   = not _nan_in(rd)
    alive_ok = min(lo, mi, hi) > ALIVE_THRESHOLD
    order_ok = (hi + 0.05 >= lo) and (hi + 0.05 >= mi)
    gamma_ok = True
    if cond in lb.GAMMA_CONDS:
        gamma_ok = any(e.get("gamma_frac_gt1", 0.0) > 0.0 for e in rd)

    print(f"  full-model acc            : {last.get('accuracy', 0)*100:5.2f}%")
    print(f"  sub-model  Low/Mid/High   : {lo*100:5.2f}% / {mi*100:5.2f}% / "
          f"{hi*100:5.2f}%")
    print(f"  no NaN                    : {'PASS' if nan_ok else 'FAIL'}")
    print(f"  tiers alive (>{ALIVE_THRESHOLD*100:.0f}%)       : "
          f"{'PASS' if alive_ok else 'FAIL'}   <- the 0.10-collapse gate")
    print(f"  ordering sane             : {'PASS' if order_ok else 'FAIL'}")
    if cond in lb.GAMMA_CONDS:
        fr = max(e.get('gamma_frac_gt1', 0.0) for e in rd)
        print(f"  gamma active (γ>1 seen)   : "
              f"{'PASS' if gamma_ok else 'FAIL'}   "
              f"(up to {fr*100:.1f}% of covered params)")
    return nan_ok and alive_ok and order_ok and gamma_ok


def main():
    run_all = "--all" in sys.argv
    nesting_pass = check_nesting_all()
    conds = lb.CONDITIONS if run_all else ["BEFLearn"]
    live = {c: liveness(c) for c in conds}

    print("\n" + "#" * 72)
    print("#  SANITY VERDICT")
    print("#" * 72)
    print(f"  nesting (all conditions): {'PASS' if nesting_pass else 'FAIL'}")
    for c, ok in live.items():
        print(f"  liveness [{c:<15}]  : {'PASS' if ok else 'FAIL'}")
    overall = nesting_pass and all(live.values())
    print("-" * 72)
    print("  OVERALL:",
          "READY — start run_local_study.py" if overall
          else "DO NOT PROCEED — investigate the FAIL lines above")
    return overall


if __name__ == "__main__":
    main()
