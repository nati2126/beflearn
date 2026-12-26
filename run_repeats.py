import sys, time
import local_beflearn as lb
import run_local_study as rls

COND, SEED, N = "BEFLearn-noCAA", 42, 4

for i in range(1, N + 1):
    tag = f"BEFLearn-noCAA-rep{i:02d}"
    if rls.run_done(tag, SEED):
        print(f"[skip] {tag}", flush=True); continue
    t0 = time.time()
    try:
        rd = lb.run_experiment_local(COND, SEED)
        rls.save_run(tag, SEED, rd); rls.merge_all()
        print(f"[done] {tag} {(time.time()-t0)/60:.1f} min", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
        print(f"[fail] {tag}", flush=True)
