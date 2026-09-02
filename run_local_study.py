import csv
import glob
import os
import sys
import time

import local_beflearn as lb

SEEDS       = [42, 123, 2024]
ALL_CONDS   = ["BEFLearn", "Random", "HeteroFL", "FedAvg", "BEFLearn-noCAA"]
RESULTS_DIR = os.path.abspath("./results")

FIELDS = ["condition", "seed", "round", "accuracy", "loss",
          "tier_low", "tier_mid", "tier_high", "jfi",
          "comm_mb", "sim_time",
          "gamma_on", "gamma_frac_gt1", "gamma_mean", "gamma_max",
          "coverage_frac",
          "grad_low", "grad_mid", "grad_high"]


def run_csv_path(cond: str, seed: int) -> str:
    return os.path.join(RESULTS_DIR, f"run_{cond}_seed{seed}.csv")


def run_done(cond: str, seed: int) -> bool:
    return os.path.exists(run_csv_path(cond, seed))


def save_run(cond: str, seed: int, round_data) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = run_csv_path(cond, seed)
    tmp  = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for e in round_data:
            ta = e.get("tier_acc", {})
            tg = e.get("tier_grad_norms", {})
            w.writerow({
                "condition": cond, "seed": seed,
                "round":     e.get("round"),
                "accuracy":  e.get("accuracy"),
                "loss":      e.get("loss"),
                "tier_low":  ta.get("low"),
                "tier_mid":  ta.get("mid"),
                "tier_high": ta.get("high"),
                "jfi":       e.get("jfi"),
                "comm_mb":   e.get("comm_mb"),
                "sim_time":  e.get("sim_time"),
                "gamma_on":       e.get("gamma_on"),
                "gamma_frac_gt1": e.get("gamma_frac_gt1"),
                "gamma_mean":     e.get("gamma_mean"),
                "gamma_max":      e.get("gamma_max"),
                "coverage_frac":  e.get("coverage_frac"),
                "grad_low":  tg.get("low"),
                "grad_mid":  tg.get("mid"),
                "grad_high": tg.get("high"),
            })
    os.replace(tmp, path)
    print(f"[saved] {path}")


def merge_all() -> None:
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "run_*.csv")))
    if not files:
        return
    out = os.path.join(RESULTS_DIR, "all_results.csv")
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS)
        w.writeheader()
        for fp in files:
            with open(fp) as fi:
                for row in csv.DictReader(fi):
                    w.writerow(row)
    print(f"[merged] {len(files)} runs -> {out}")


def main():
    conds = sys.argv[1:] or ALL_CONDS
    for c in conds:
        assert c in ALL_CONDS, f"unknown condition {c}"

    todo = [(c, s) for c in conds for s in SEEDS if not run_done(c, s)]
    done = [(c, s) for c in conds for s in SEEDS if run_done(c, s)]
    print(f"[study] on disk : {done}")
    print(f"[study] to run  : {todo}")

    for cond, seed in todo:
        t0 = time.time()
        try:
            rd = lb.run_experiment_local(cond, seed)
            save_run(cond, seed, rd)
            merge_all()
            print(f"[study] {cond}/seed{seed} finished in "
                  f"{(time.time()-t0)/60:.1f} min")
        except Exception as ex:
            print(f"[study] !! {cond}/seed{seed} FAILED: {ex}")
            import traceback; traceback.print_exc()

    merge_all()
    print("[study] complete.")


if __name__ == "__main__":
    main()
