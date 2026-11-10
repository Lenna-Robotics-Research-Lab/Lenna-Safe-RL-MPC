#!/usr/bin/env python3
"""Matched paper evaluation; no target results embedded. See README.md."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse, copy, hashlib, json, platform, shutil, subprocess, sys, time
from pathlib import Path

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)); tmp.replace(path)
def finite(value):
    import numpy as np
    if isinstance(value,dict): return {k:finite(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [finite(v) for v in value]
    if isinstance(value,(np.floating,float)): return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer): return int(value)
    if isinstance(value,np.bool_): return bool(value)
    return value

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True,help='dynamic directory containing safe_rl_mpc')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=100,help='per scenario per training replicate')
    p.add_argument('--seed-base',type=int,default=4200000)
    p.add_argument('--methods',nargs='+',default=['OASIS','A0','B','Bplus','C','D'])
    p.add_argument('--scenarios',nargs='+',default=['nominal_mixed','static_slalom','dense_mixed','fast_crossing','noisy_uncertain'])
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    if args.episodes<1: p.error('episodes must be positive')
    manifest=json.loads(args.manifest.read_text()); root=args.manifest.resolve().parent
    resolve=lambda s: (root/s).resolve()
    mode={'OASIS':('E',True,True),'A0':('E',False,True),'B':('B',False,False),'Bplus':('B',True,False),'C':('C',False,True),'D':('D',False,False)}
    if any(m not in mode for m in args.methods): p.error('unknown method')
    project=args.project.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source_hash={str(f.relative_to(project)):digest(f) for f in sorted((project/'safe_rl_mpc').rglob('*.py'))}
    if not source_hash: raise ValueError('Project package not found')
    config_path=resolve(manifest['config']); suite_path=resolve(manifest['suite'])
    checkpoints={}
    for replicate in manifest['replicates']:
        label=str(replicate['training_seed'])
        for name in args.methods:
            if name in ('C','D'): continue
            spec=replicate['policies'][name]
            path=resolve(spec['path'])
            if spec['trained_with_cbf'] != mode[name][2] or spec['trained_with_feedback'] != mode[name][1]:
                raise ValueError(f'{name} must be trained for its condition, not transferred at test time')
            checkpoints[label+'/'+name]={'path':str(path),'sha256':digest(path),'declaration':spec}
    if len({str(r['training_seed']) for r in manifest['replicates']}) != len(manifest['replicates']): raise ValueError('Duplicate training seed')
    protocol=dict(evaluator_sha256=digest(__file__),manifest=manifest,source_hash=source_hash,checkpoints=checkpoints,config_sha256=digest(config_path),suite_sha256=digest(suite_path),episodes=args.episodes,seed_base=args.seed_base,methods=args.methods,scenarios=args.scenarios,policy='deterministic SAC actor only; no heuristic blending',timing='pooled mean controller call, includes failed calls; excludes sensing/actuation/inference',threads=1)
    saved=out/'protocol.json'
    if saved.exists():
        if json.loads(saved.read_text())!=protocol: raise ValueError('Output belongs to a different protocol; use a new directory')
    else:
        write(saved,protocol)
        shutil.copytree(project/'safe_rl_mpc',out/'source/safe_rl_mpc',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(config_path,out/'base_config.yaml'); shutil.copy2(suite_path,out/'scenario_suite.yaml')
    sys.path.insert(0,str(out/'source'))
    import numpy as np, torch, osqp, scipy
    torch.set_num_threads(1)
    from safe_rl_mpc.config import load_config
    from safe_rl_mpc.scenarios import load_scenario_suite,apply_scenario
    from safe_rl_mpc.hierarchy import HierarchicalNavigationEnv,ABLATION_MODES
    from safe_rl_mpc.rl.sac import SACAgent
    base=load_config(out/'base_config.yaml')
    scenarios={s.identifier:s for s in load_scenario_suite(out/'scenario_suite.yaml')}
    selected=[scenarios[s] for s in args.scenarios]
    write(out/'effective_scenarios.json',{s.identifier:apply_scenario(base,s).to_dict() for s in selected})
    if not (out/'machine.json').exists():
        def git(*cmd):
            r=subprocess.run(['git','-C',str(project),*cmd],capture_output=True,text=True)
            return r.stdout.strip()
        write(out/'machine.json',dict(platform=platform.platform(),cpu=platform.processor(),cpuinfo=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else '',python=sys.version,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,osqp=osqp.__version__,git_commit=git('rev-parse','HEAD'),git_branch=git('branch','--show-current'),git_status=git('status','--short'),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    models={}; training_signatures={}; stages={}
    for r in manifest['replicates']:
        label=str(r['training_seed'])
        for name in args.methods:
            if name in ('C','D'): continue
            entry=checkpoints[label+'/'+name]
            payload=torch.load(entry['path'],map_location='cpu',weights_only=False)
            signature=json.loads(payload['signature']) if 'signature' in payload else None
            fmt=signature.get('observation_format') if signature else payload.get('observation_format')
            expected=4+7*base.environment.policy_obstacle_capacity+int(mode[name][1])
            if fmt!='padded_obstacles_v1' or payload['observation_size']!=expected: raise ValueError(f'{name}: checkpoint format/capacity/feedback mismatch')
            if signature:
                if signature['with_cbf']!=mode[name][2] or signature['config']['environment']['optimization_feedback']!=mode[name][1]: raise ValueError('Checkpoint training condition disagrees with manifest')
                if signature['seed']!=r['training_seed']: raise ValueError('Training seed disagrees with checkpoint')
                training=signature['config']; stage=dict(next_episode=payload['progress']['next_episode'])
            else:
                training=payload.get('metadata',{}); stage=payload.get('metadata',{})
            training_signatures[label,name]=signature
            stages[label,name]=stage
            agent=SACAgent(expected,2,base.sac,'cpu')
            agent.actor.load_state_dict(payload['models']['actor'] if 'models' in payload else payload['actor']); agent.actor.eval()
            models[label,name]=agent
            write(out/f'checkpoint_{label}_{name}.json',finite(dict(metadata=training,stage=stage,hash=entry['sha256'])))
    if 'OASIS' in args.methods and 'A0' in args.methods:
        for r in manifest['replicates']:
            label=str(r['training_seed'])
            pair=[copy.deepcopy(training_signatures[label,m]) for m in ('OASIS','A0')]
            if all(x is not None for x in pair):
                for x in pair: x['config']['environment'].pop('optimization_feedback',None)
                if pair[0]!=pair[1] or stages[label,'OASIS']!=stages[label,'A0']:
                    raise ValueError('OASIS/A0 training settings or checkpoint episode counts differ; not a matched feedback ablation')
            else:
                print('WARNING: final-checkpoint metadata lacks training signatures; verify matched training provenance manually',flush=True)
    print('Validated',len(models),'policies;',len(selected),'scenarios;',args.episodes,'episodes/scenario',flush=True)
    if args.check_only: return
    episode_dir=out/'episodes'; episode_dir.mkdir(exist_ok=True)
    # Sequential timing runs. Rotate method order to balance order effects.
    for ri,replicate in enumerate(manifest['replicates']):
        label=str(replicate['training_seed'])
        for si,scenario in enumerate(selected):
            for ep in range(args.episodes):
                seed=int(np.random.SeedSequence([args.seed_base,scenario.seed_offset,ep]).generate_state(1)[0])
                shift=(ri+si+ep)%len(args.methods); order=args.methods[shift:]+args.methods[:shift]
                for name in order:
                    target=episode_dir/f'{label}_{scenario.identifier}_{ep:04d}_{name}.json'
                    if target.exists(): continue
                    cfg=apply_scenario(base,scenario); cfg.environment.optimization_feedback=mode[name][1]
                    if name == 'C': cfg.mpc.cbf_failure_mpc_recovery = False
                    env=HierarchicalNavigationEnv(cfg,ABLATION_MODES[mode[name][0]])
                    np.random.seed(seed); torch.manual_seed(seed)
                    agent=models.get((label,name)); obs,info=env.reset(seed=seed,randomize=True)
                    if agent: agent.act(obs,deterministic=True) # untimed actor warmup; no environment step
                    inference=[]; margins=[float(env.plant.minimum_safety_margin())]
                    try:
                        done=False
                        while not done:
                            start=time.perf_counter(); action=agent.act(obs,deterministic=True) if agent else None
                            inference.append(time.perf_counter()-start)
                            obs,reward,terminated,truncated,info=env.step(action)
                            done=bool(terminated or truncated)
                        calls=np.asarray(env.mpc_times,dtype=float)
                        if not len(calls): raise ValueError('No control timings recorded')
                        diagnostics=env.control_diagnostics
                        failed=[not d['solver_success'] for d in diagnostics]
                        longest=current=0
                        for f in failed: current=current+1 if f else 0; longest=max(longest,current)
                        collision=bool(info.get('collision')); bounds=bool(info.get('out_of_bounds')); reached=bool(info.get('success'))
                        success=reached and not collision and not bounds
                        outcome='collision' if collision else 'boundary' if bounds else 'success' if success else 'timeout'
                        margins=np.asarray(env.plant.safety_margins)
                        row=dict(training_seed=replicate['training_seed'],scenario=scenario.identifier,episode=ep,scene_seed=seed,method=name,success=int(success),goal_reached=int(reached),collision=int(collision),out_of_bounds=int(bounds),outcome=outcome,goal_collision_overlap=int(reached and collision),duration_s=env.plant.control_steps*cfg.robot.dt,path_length_m=env.plant.path_length(),minimum_physical_clearance_m=float(margins.min()+cfg.cbf.safety_margin),minimum_buffered_margin_m=float(margins.min()),buffer_violation_steps=int(env.plant.safety_violation_steps),max_hocbf_slack=float(max(env.hocbf_slacks,default=0)),slack_steps=int(np.sum(np.asarray(env.hocbf_slacks)>cfg.mpc.slack_tolerance)),qp_solves=len(calls),qp_failures=int(sum(failed)),longest_failure_streak=longest,emergency_stops=sum(d['backend']=='emergency_stop' for d in diagnostics),recovery_steps=sum(d['backend'].startswith('mpc_recovery_') for d in diagnostics),controller_seconds=float(calls.sum()),mean_controller_ms=float(calls.mean()*1000),p95_controller_ms=float(np.percentile(calls,95)*1000),deadline_misses=int(sum(calls>cfg.robot.dt)),mean_inference_ms=float(np.mean(inference)*1000),dt=cfg.robot.dt)
                        np.savez_compressed(target.with_suffix('.npz'),trajectory=env.plant.trajectory,obstacle_history=env.plant.obstacle_history,subgoals=env.subgoals,controls=env.applied_controls,controller_times_s=calls,inference_times_s=inference,hocbf_slacks=env.hocbf_slacks,buffered_margins=margins)
                        write(target,finite(dict(metrics=row,config=cfg.to_dict(),diagnostics=diagnostics)))
                        print(label,scenario.identifier,ep,name,outcome,flush=True)
                    except Exception as e:
                        write(out/'last_error.json',dict(method=name,seed=seed,scenario=scenario.identifier,error=repr(e)))
                        raise # do not silently turn implementation errors into timeouts
    print('Evaluation complete. Run report.py on',out)

if __name__=='__main__': main()
