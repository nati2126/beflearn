import glob
import os
import shutil
import sys
import time
import traceback

SEEDS       = [42, 123, 2024]
NIGHT1      = ["BEFLearn-noCAA", "BEFLearn", "Random"]
NIGHT2_STD  = ["HeteroFL", "FedAvg"]
NIGHT2_NU   = ["BEFLearn-NU", "Random-NU"]
NIGHT3_PART = [7, 2026]
GAMMA_MODES = ["uniform", "relative"]
LONG_CONDS  = ["FedAvg", "BEFLearn-noCAA"]
NIGHT3_COND = ["BEFLearn-noCAA", "BEFLearn", "Random", "HeteroFL", "FedAvg"]


def _lazy():
    import local_fixes as lf
    import run_local_study as rls
    return lf, rls


def csv_done(cond_tag: str, seed: int) -> bool:
    import run_local_study as rls
    return os.path.exists(rls.run_csv_path(cond_tag, seed))


def do_run(cond: str, seed: int, partition_seed: int = 42,
           nu: bool = False) -> None:
    """Run one experiment, save CSV + checkpoint, skip if already done."""
    lf, rls = _lazy()
    cond_tag = cond if partition_seed == 42 else f"{cond}-part{partition_seed}"
    if csv_done(cond_tag, seed):
        print(f"[skip] {cond_tag}/seed{seed} already on disk")
        return
    t0 = time.time()
    try:
        if nu:
            import nonuniform_budget as nub
            rd = nub.run_experiment_nu(cond, seed,
                                       partition_seed=partition_seed)
        else:
            rd = lf.run_experiment_v2(cond, seed,
                                      partition_seed=partition_seed)
        rls.save_run(cond_tag, seed, rd)
        rls.merge_all()
        print(f"[done] {cond_tag}/seed{seed} in {(time.time()-t0)/60:.1f} min")
    except Exception:
        print(f"[FAIL] {cond_tag}/seed{seed} — study continues; "
              f"re-run this night command later to retry")
        traceback.print_exc()


def cmd_archive():
    ts = time.strftime("%Y%m%d_%H%M")
    dst = f"archive_bnbug/{ts}"
    os.makedirs(dst, exist_ok=True)
    moved = []
    if os.path.isdir("results"):
        shutil.move("results", os.path.join(dst, "results"))
        moved.append("results/")
    for lg in glob.glob("night*.log"):
        shutil.move(lg, os.path.join(dst, lg))
        moved.append(lg)
    os.makedirs("results", exist_ok=True)
    print(f"[archive] moved {moved or 'nothing (already clean)'} -> {dst}")
    print("[archive] fresh ./results created. Old data preserved, not deleted.")


def cmd_gate():
    lf, _ = _lazy()
    rd = lf.run_experiment_v2("BEFLearn-noCAA", 42, num_rounds=2)
    evald = [e for e in rd if "tier_acc" in e]
    if not evald:
        print("GATE FAIL: no evaluation data — copy this output and stop.")
        return
    ta = evald[-1]["tier_acc"]
    lo, mi, hi = ta.get("low", 0), ta.get("mid", 0), ta.get("high", 0)
    print("\n" + "=" * 60)
    print(f"  GATE (round 2): Low {lo*100:.2f}%  Mid {mi*100:.2f}%  "
          f"High {hi*100:.2f}%")
    if min(lo, mi, hi) <= 0.101:
        print("  VERDICT: FAIL — a tier is at chance. Stop; save output.")
    else:
        print("  VERDICT: PASS — tiers alive. Compare Low/Mid against your")
        print("  OLD round-2 values to see how much the BN fix recovered,")
        print("  then launch night1.")
    print("=" * 60)


def cmd_night1():
    for cond in NIGHT1:
        for seed in SEEDS:
            do_run(cond, seed)
    print("[night1] complete")


def cmd_quotas():
    import local_fixes as lf
    import heterofl_vgg11bn_kaggle as het
    import nonuniform_budget as nub
    het.SEED = 42; het.set_seed(42)
    _, _, proxy = lf.build_datasets_v2(42)
    m = het.HeteroVGG(1.0).to(lf.DEVICE)
    scores = lf.snip_scores_full_proxy(m, proxy, lf.DEVICE)
    q = nub.nested_nonuniform_quotas(scores)
    print("\nREAL-SCORE NU QUOTAS  (uniform reference in parentheses)")
    bad = False
    for li in range(8):
        uL, uM = int(nub.VGG11_BASE[li] * .25), int(nub.VGG11_BASE[li] * .5)
        flag = "  <-- AT FLOOR" if q["low"][li] <= nub.LAYER_FLOOR else ""
        bad |= bool(flag)
        print(f"  conv{li+1}: Low {q['low'][li]:>3} ({uL:>3})   "
              f"Mid {q['mid'][li]:>3} ({uM:>3}){flag}")
    print(f"  params Low {q['achieved']['low']:,} / budget "
          f"{q['budgets']['low']:,} | Mid {q['achieved']['mid']:,} / "
          f"{q['budgets']['mid']:,}")
    print("\nVERDICT:", "REVIEW — a Low layer sits at the floor; consider "
          "LAYER_FLOOR=16 in nonuniform_budget.py, rerun this, then night2."
          if bad else "OK — launch night2.")


def cmd_night2():
    for cond in NIGHT2_STD:
        for seed in SEEDS:
            do_run(cond, seed)
    for cond in NIGHT2_NU:
        for seed in SEEDS:
            do_run(cond, seed, nu=True)
    print("[night2] complete")


def cmd_night3():
    for ps in NIGHT3_PART:
        for cond in NIGHT3_COND:
            do_run(cond, 42, partition_seed=ps)
    print("[night3] complete")


def cmd_night4():
    """Gamma deconfound controls: uniform-LR x3 seeds, relative-gamma x3."""
    import gamma_controls as gc
    _, rls = _lazy()
    for mode in GAMMA_MODES:
        for seed in SEEDS:
            tag = f"BEFLearn-{mode}"
            if csv_done(tag, seed):
                print(f"[skip] {tag}/seed{seed}")
                continue
            try:
                rd = gc.run_gamma_control(mode, seed)
                rls.save_run(tag, seed, rd)
                rls.merge_all()
            except Exception:
                import traceback; traceback.print_exc()
    print("[night4] complete")


def cmd_long():
    """50-round convergence check (reviewer point 1): does the 0.4pp gap
    survive past the early regime? FedAvg + BEFLearn-noCAA, seed 42."""
    lf, rls = _lazy()
    for cond in LONG_CONDS:
        tag = f"{cond}-r50"
        if csv_done(tag, 42):
            print(f"[skip] {tag}")
            continue
        try:
            rd = lf.run_experiment_v2(cond, 42, num_rounds=50)
            rls.save_run(tag, 42, rd)
            rls.merge_all()
        except Exception:
            import traceback; traceback.print_exc()
    print("[long] complete")


def cmd_masked():
    """Controlled gradient-masking run + BN-symmetric 3-way extraction eval
    (reviewer point 4). One seed suffices; rerun with more if time allows."""
    import masked_condition as mc
    _, rls = _lazy()
    for seed in [42]:
        if csv_done("Masked", seed):
            print(f"[skip] Masked/seed{seed}")
        else:
            try:
                rd = mc.run_masked(seed)
                rls.save_run("Masked", seed, rd)
                rls.merge_all()
            except Exception:
                import traceback; traceback.print_exc()
                continue
        import local_fixes as lf2
        mc.masked_eval(lf2.ckpt_path("Masked", seed, 42))
    print("[masked] complete")


def cmd_extra():
    """New positive-result experiments (pre-registered in positive_variants):
    A tempered aggregation weights (alpha 0.5, 0.0), B NU at halved Low
    budget. One seed each first; add seeds if a variant looks promising."""
    import positive_variants as pv
    _, rls = _lazy()
    jobs = [("BEFLearn-noCAA-temp05", lambda s: pv.run_tempered(0.5, s)),
            ("BEFLearn-noCAA-temp00", lambda s: pv.run_tempered(0.0, s)),
            ("BEFLearn-NU-low0125",   lambda s: pv.run_nu_lowbudget(0.125, s))]
    for tag, fn in jobs:
        for seed in [42]:
            if csv_done(tag, seed):
                print(f"[skip] {tag}/seed{seed}")
                continue
            try:
                rd = fn(seed)
                rls.save_run(tag, seed, rd)
                rls.merge_all()
            except Exception:
                import traceback; traceback.print_exc()
    print("[extra] complete")


def cmd_posthoc():
    import posthoc_tier_eval as pt
    paths = sorted(glob.glob("results/ckpt/ckpt_*.pt"))
    if not paths:
        print("No checkpoints yet — run night1 first.")
        return
    for p in paths:
        pt.eval_checkpoint(p)
    print(f"[posthoc] done over {len(paths)} checkpoints "
          f"-> results/posthoc_*.csv")


def cmd_status():
    plan = ([("night1", c, s, 42) for c in NIGHT1 for s in SEEDS]
            + [("night2", c, s, 42) for c in NIGHT2_STD for s in SEEDS]
            + [("night2", c, s, 42) for c in NIGHT2_NU for s in SEEDS]
            + [("night3", c, 42, p) for p in NIGHT3_PART for c in NIGHT3_COND]
            + [("night4", f"BEFLearn-{m}", s, 42) for m in GAMMA_MODES for s in SEEDS]
            + [("long", f"{c}-r50", 42, 42) for c in LONG_CONDS]
            + [("masked", "Masked", 42, 42)])
    done = 0
    for night, cond, seed, ps in plan:
        tag = cond if ps == 42 else f"{cond}-part{ps}"
        ok = csv_done(tag, seed)
        done += ok
        print(f"  [{'x' if ok else ' '}] {night:<7} {tag:<22} seed {seed}")
    print(f"\n{done}/{len(plan)} runs complete")
    ck = glob.glob("results/ckpt/ckpt_*.pt")
    ph = glob.glob("results/posthoc_*.csv")
    print(f"checkpoints: {len(ck)} | posthoc tables: {len(ph)}")


CMDS = {"archive": cmd_archive, "gate": cmd_gate, "night1": cmd_night1,
        "quotas": cmd_quotas, "night2": cmd_night2, "night3": cmd_night3,
        "night4": cmd_night4, "long": cmd_long, "masked": cmd_masked, "extra": cmd_extra,
        "posthoc": cmd_posthoc, "status": cmd_status}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd not in CMDS:
        print(__doc__)
        sys.exit(1)
    CMDS[cmd]()
