import os, time, traceback
import run_local_study as rls
import run_resnet_study as R

for tag in ["RN-floorC", "RN-floorD", "RN-floorE", "RN-floorF"]:
    if os.path.exists(rls.run_csv_path(tag, 42)):
        print(f"[skip] {tag}", flush=True); continue
    t0 = time.time()
    try:
        rd = R.run("BEFLearn", 42, tag=tag)
        rls.save_run(tag, 42, rd); rls.merge_all()
        print(f"[done] {tag} {(time.time()-t0)/60:.1f} min", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"[fail] {tag}", flush=True)
