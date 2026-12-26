import time, traceback
import local_beflearn as lb
import run_local_study as rls

CONDS = ["BEFLearn-noCAA", "FedAvg", "HeteroFL"]
NEW_SEEDS = [7, 99]

# seed-major order: if it stops early you still have complete sets
for seed in NEW_SEEDS:
    for cond in CONDS:
        if rls.run_done(cond, seed):
            print(f"[skip] {cond}/{seed}", flush=True); continue
        t0 = time.time()
        try:
            rd = lb.run_experiment_local(cond, seed)
            rls.save_run(cond, seed, rd); rls.merge_all()
            print(f"[done] {cond}/{seed} {(time.time()-t0)/60:.1f} min", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"[fail] {cond}/{seed}", flush=True)
