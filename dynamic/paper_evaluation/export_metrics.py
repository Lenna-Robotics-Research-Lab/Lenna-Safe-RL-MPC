"""Export raw episodes, per-training-seed summaries, and travel/failure counts."""
import csv,json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);report=root/'report'
rows=[json.loads(f.read_text())['metrics'] for f in sorted((root/'episodes').glob('*.json'))]
def save(name,items):
    with (report/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
save('all_episodes.csv',rows)
summary=[]
for method,seed in sorted({(r['method'],r['training_seed']) for r in rows}):
    for scenario in ['ALL']+sorted({r['scenario'] for r in rows}):
        a=[r for r in rows if r['method']==method and r['training_seed']==seed and (scenario=='ALL' or r['scenario']==scenario)]
        success=[r for r in a if r['success']];solves=sum(r['qp_solves'] for r in a);failures=sum(r['qp_failures'] for r in a)
        summary.append(dict(method=method,training_seed=seed,scenario=scenario,n=len(a),success_pct=100*np.mean([r['success'] for r in a]),collisions=sum(r['collision'] for r in a),timeouts=sum(r['outcome']=='timeout' for r in a),boundary_exits=sum(r['outcome']=='boundary' for r in a),qp_failures=failures,qp_solves=solves,qp_failure_pct=100*failures/solves,mean_controller_ms=1000*sum(r['controller_seconds'] for r in a)/solves,successful_travel_mean_s=float(np.mean([r['duration_s'] for r in success])) if success else None))
save('per_seed_summary.csv',summary)
# Paired travel time uses only episodes where both methods succeed.
index={(r['method'],r['training_seed'],r['scenario'],r['episode']):r for r in rows};paired=[]
for seed in sorted({r['training_seed'] for r in rows}):
    common=[]
    for r in rows:
        if r['method']!='OASIS' or r['training_seed']!=seed:continue
        other=index.get(('A0',seed,r['scenario'],r['episode']))
        if other and r['success'] and other['success']:common.append((r,other))
    if common:paired.append(dict(training_seed=seed,common_success_n=len(common),OASIS_travel_mean_s=np.mean([a['duration_s'] for a,b in common]),A0_travel_mean_s=np.mean([b['duration_s'] for a,b in common]),difference_s=np.mean([a['duration_s']-b['duration_s'] for a,b in common])))
if paired:save('paired_successful_travel.csv',paired)
