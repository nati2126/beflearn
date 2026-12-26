import pandas as pd, numpy as np
d = pd.read_csv('results/all_results.csv')
l = d.groupby(['condition','seed'])['round'].transform('max'); f = d[d['round']==l]
T = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571}

def s(c): return f[f.condition==c].set_index('seed').accuracy*100

print("=== ALL CONDITIONS ===")
for c in sorted(f.condition.unique()):
    v = s(c)
    sd = f"{v.std(ddof=1):.2f}" if len(v) > 1 else "  - "
    print(f"{c:34s} n={len(v)}  {v.mean():6.2f} +- {sd}  seeds={sorted(v.index)}")

print("\n=== PAIRED COMPARISONS ===")
pairs = [('BEFLearn-noCAA','FedAvg'), ('BEFLearn-noCAA','HeteroFL'),
         ('BEFLearn-noCAA','Random'), ('VG-BEFLearn-admm','FedAvg'),
         ('VG-BEFLearn-admm','BEFLearn-noCAA'), ('Sandwich','BEFLearn-noCAA'),
         ('RN-BEFLearn-admm','RN-FedAvg'), ('RN-Sandwich-admm','RN-BEFLearn-admm')]
for a,b in pairs:
    A,B = s(a), s(b); k = A.index.intersection(B.index)
    if len(k) < 2: print(f"{a} - {b}: n={len(k)} SKIP"); continue
    x = A[k]-B[k]; n=len(x); m,sd = x.mean(), x.std(ddof=1); h = T[n-1]*sd/np.sqrt(n)
    print(f"{a:22s}-{b:18s} n={n} {m:+.2f} +-{sd:.2f} CI[{m-h:+.2f},{m+h:+.2f}] "
          f"{'RESOLVED' if (m-h)*(m+h)>0 else 'spans 0'}")

print("\n=== TIER ACCURACY (final round) ===")
for c in ['BEFLearn-noCAA','Sandwich','HeteroFL','VG-BEFLearn-admm',
          'RN-BEFLearn-admm','RN-Sandwich-admm']:
    r = f[f.condition==c]
    if len(r): print(f"{c:22s} low={r.tier_low.mean()*100:5.2f} "
                     f"mid={r.tier_mid.mean()*100:5.2f} high={r.tier_high.mean()*100:5.2f}")

print("\n=== COMMUNICATION (cumulative MB, mean over seeds) ===")
cm = d.groupby(['condition','seed']).comm_mb.sum().groupby('condition').mean()
for c in ['FedAvg','BEFLearn-noCAA','HeteroFL','Sandwich','VG-BEFLearn-admm',
          'RN-FedAvg','RN-BEFLearn-admm']:
    if c in cm: print(f"{c:22s} {cm[c]:8.1f}")
