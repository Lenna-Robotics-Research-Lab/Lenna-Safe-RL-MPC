#!/usr/bin/env python3
"""Create measured tables and four plots; bootstrap paired training runs/scenes."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/oasis-paper-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument('results',type=Path); p.add_argument('--bootstrap',type=int,default=2000); a=p.parse_args()
    if a.bootstrap < 1: p.error('--bootstrap must be positive')
    root=a.results; protocol=json.loads((root/'protocol.json').read_text())
    methods=protocol['methods']; scenarios=protocol['scenarios']; runs=[r['training_seed'] for r in protocol['manifest']['replicates']]; n=protocol['episodes']
    records=[json.loads(f.read_text()) for f in sorted((root/'episodes').glob('*.json'))]
    index={(r['metrics']['training_seed'],r['metrics']['scenario'],r['metrics']['episode'],r['metrics']['method']):r for r in records}
    expected=[(seed,s,e,m) for seed in runs for s in scenarios for e in range(n) for m in methods]
    missing=[k for k in expected if k not in index]
    if missing: raise ValueError(f'{len(missing)} episodes missing; first: {missing[0]}. Resume evaluation before reporting.')
    rows=[index[k]['metrics'] for k in expected]
    report=root/'report'; report.mkdir(exist_ok=True)
    def aggregate(part):
        calls=np.concatenate([np.load(root/'episodes'/f"{r['training_seed']}_{r['scenario']}_{r['episode']:04d}_{r['method']}.npz")['controller_times_s'] for r in part])
        return dict(n=len(part),success_pct=100*np.mean([r['success'] for r in part]),collision_pct=100*np.mean([r['collision'] for r in part]),timeout_pct=100*np.mean([r['outcome']=='timeout' for r in part]),boundary_pct=100*np.mean([r['outcome']=='boundary' for r in part]),goal_collision_overlap=sum(r['goal_collision_overlap'] for r in part),mean_controller_ms=float(calls.mean()*1000),pooled_p95_controller_ms=float(np.percentile(calls,95)*1000),mean_episode_p95_ms=float(np.mean([r['p95_controller_ms'] for r in part])),qp_failure_pct=100*sum(r['qp_failures'] for r in part)/len(calls),deadline_miss_pct=100*sum(r['deadline_misses'] for r in part)/len(calls),minimum_physical_clearance_m=min(r['minimum_physical_clearance_m'] for r in part),emergency_stops=sum(r['emergency_stops'] for r in part),recovery_steps=sum(r['recovery_steps'] for r in part),slack_steps=sum(r['slack_steps'] for r in part),longest_failure_streak=max(r['longest_failure_streak'] for r in part))
    overall={m:aggregate([r for r in rows if r['method']==m]) for m in methods}
    per_scenario={s:{m:aggregate([r for r in rows if r['method']==m and r['scenario']==s]) for m in methods} for s in scenarios}
    paired={}
    if 'OASIS' in methods and 'A0' in methods:
        # Shape: training replicate, scenario, episode, method, statistic.
        data=np.array([[[[[index[seed,s,e,m]['metrics'][k] for k in ('success','controller_seconds','qp_solves','collision')] for m in ('OASIS','A0')] for e in range(n)] for s in scenarios] for seed in runs])
        rng=np.random.default_rng(93844); draws=[]
        for _ in range(a.bootstrap):
            rr=rng.integers(len(runs),size=len(runs))
            # Shared episode resampling preserves pairing, including shared test sets across training seeds.
            sampled=np.stack([data[rr,si][:,rng.integers(n,size=n)] for si in range(len(scenarios))],axis=1)
            totals=sampled.sum(axis=(0,1,2)); means=totals[:,1]/totals[:,2]
            draws.append([100*(sampled[...,0,0].mean()-sampled[...,1,0].mean()),100*(1-means[0]/means[1]),100*(sampled[...,0,3].mean()-sampled[...,1,3].mean())])
        ci=np.percentile(draws,[2.5,97.5],axis=0)
        common=[(index[seed,s,e,'OASIS']['metrics'],index[seed,s,e,'A0']['metrics']) for seed in runs for s in scenarios for e in range(n) if index[seed,s,e,'OASIS']['metrics']['success'] and index[seed,s,e,'A0']['metrics']['success']]
        paired=dict(success_difference_pp=overall['OASIS']['success_pct']-overall['A0']['success_pct'],success_difference_ci95=ci[:,0].tolist(),pooled_mean_time_reduction_pct=100*(1-overall['OASIS']['mean_controller_ms']/overall['A0']['mean_controller_ms']),time_reduction_ci95=ci[:,1].tolist(),collision_difference_ci95=ci[:,2].tolist(),common_success_n=len(common),common_success_time_difference_s=float(np.mean([x['duration_s']-y['duration_s'] for x,y in common])) if common else None,training_replicates=len(runs),uncertainty_note='Single-training-run conditional uncertainty only' if len(runs)==1 else 'Resampled training pairs and paired scenes; fixed scenario strata')
    status='Exploratory' if len(runs)<5 or n<100 else 'Measured evaluation'
    result=dict(analysis_note=protocol.get('analysis_note',''),bootstrap_draws=a.bootstrap,bootstrap_seed=93844,status=status,overall=overall,per_scenario=per_scenario,paired=paired,missing_studies=['Independent published-method baselines','Constant-status matched training','Pre/post cloning and heuristic ablations unless separately run','QP setup/solver phase profiling and iteration telemetry','Hardware/full-cycle latency'],note='C/D repeat the same scenes across training labels; these are timing repeats, not independent learned policies.')
    (report/'tables.json').write_text(json.dumps(result,indent=2))
    tex=['% Measured data only. '+status,'\\begin{tabular}{lrrrrrr}','Method & Success (\\%) & Collision (\\%) & Timeout (\\%) & Mean ms & Pooled p95 ms & QP fail (\\%) \\\\','\\hline']
    for m,v in overall.items(): tex.append(m+' & '+' & '.join(f'{v[k]:.2f}' for k in ('success_pct','collision_pct','timeout_pct','mean_controller_ms','pooled_p95_controller_ms','qp_failure_pct'))+' \\\\')
    tex+=['\\end{tabular}']; (report/'results_table.tex').write_text('\n'.join(tex)+'\n')
    def latex_table(filename, header, lines):
        text=['% Measured results only: '+status, '\\begin{tabular}{'+'l'+'r'*(len(header)-1)+'}', ' & '.join(header)+' \\\\', '\\hline']
        text += [' & '.join(line)+' \\\\' for line in lines]
        text += ['\\end{tabular}']
        (report/filename).write_text('\n'.join(text)+'\n')
    latex_table('navigation_by_environment.tex', ['Scenario/method','Success (\\%)','Collision (\\%)','Timeout (\\%)','Boundary (\\%)'],
                [[s.replace('_','\\_')+'/'+m]+[f'{v[k]:.2f}' for k in ('success_pct','collision_pct','timeout_pct','boundary_pct')] for s,methods_table in per_scenario.items() for m,v in methods_table.items()])
    if 'OASIS' in overall and 'A0' in overall:
        reference=overall['A0']['mean_controller_ms']
        latex_table('feedback_timing.tex',['Method','Mean ms','Normalized mean','Reduction (\\%)'],
                    [[m,f"{overall[m]['mean_controller_ms']:.3f}",f"{overall[m]['mean_controller_ms']/reference:.3f}",f"{100*(1-overall[m]['mean_controller_ms']/reference):.2f}"] for m in ('A0','OASIS')])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        title=f'{status}: {len(runs)} training seed(s), {n} scenes/environment'
        if 'Bplus' in methods:
            title+='\nUnequal budgets: B 5,000; B+ 3,000 episodes'
        if 'Unequal training budgets' in protocol.get('analysis_note',''):
            title+='\nUnequal training budgets: B 5,000 episodes; OASIS/A0/B+ 1,600'
        fig.suptitle(title,fontsize=11)
        fig.tight_layout()
        fig.savefig(report/f'{name}.png',dpi=200); fig.savefig(report/f'{name}.svg'); plt.close(fig)
    x=np.arange(len(scenarios)); width=.8/len(methods)
    fig,ax=plt.subplots(figsize=(11,5))
    for i,m in enumerate(methods): ax.bar(x+(i-(len(methods)-1)/2)*width,[per_scenario[s][m]['success_pct'] for s in scenarios],width,label=m)
    ax.set(xticks=x,xticklabels=[s.replace('_','\n') for s in scenarios],ylabel='Collision-free success (%)',ylim=(0,100)); ax.legend(ncol=len(methods)); save(fig,'01_success_by_environment')
    fig,ax=plt.subplots(figsize=(9,5)); bottom=np.zeros(len(methods))
    for k,label in [('success_pct','Success'),('collision_pct','Collision'),('timeout_pct','Timeout'),('boundary_pct','Boundary')]:
        v=np.array([overall[m][k] for m in methods]); ax.bar(methods,v,bottom=bottom,label=label); bottom+=v
    ax.set(ylabel='Episodes (%)',ylim=(0,100)); ax.legend(ncol=4,loc='lower center'); save(fig,'02_outcomes')
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(methods))
    for i,(k,label) in enumerate([('mean_controller_ms','Pooled mean'),('pooled_p95_controller_ms','Pooled p95'),('mean_episode_p95_ms','Mean episode p95')]): ax.bar(x+(i-1)*.25,[overall[m][k] for m in methods],.25,label=label)
    periods={r['dt'] for r in rows}
    if len(periods)==1: ax.axhline(next(iter(periods))*1000,color='red',ls='--',label='Control period')
    ax.set(xticks=x,xticklabels=methods,ylabel='Controller call (ms), excluding inference'); ax.legend(); save(fig,'03_controller_latency')
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x-.2,[overall[m]['qp_failure_pct'] for m in methods],.4,label='Failed controller calls')
    ax.bar(x+.2,[overall[m]['deadline_miss_pct'] for m in methods],.4,label='Controller calls above dt')
    ax.set(xticks=x,xticklabels=methods,ylabel='Calls (%)'); ax.legend(); save(fig,'04_failures_and_deadlines')
    # Preserve raw exception/status strings; do not label all rejected solves infeasible.
    statuses={}
    for rec in records:
        m=rec['metrics']['method']; counts=statuses.setdefault(m,{})
        for d in rec['diagnostics']:
            if not d['solver_success']:
                key=d.get('message','unknown'); counts[key]=counts.get(key,0)+1
    (report/'failure_messages.json').write_text(json.dumps(statuses,indent=2))
    print(json.dumps(paired,indent=2)); print('Reports:',report)

if __name__=='__main__': main()
