#!/usr/bin/env python3
"""Replay the locally saved predictive benchmark using integrated main code.
No training. Checkpoints, scene seeds/configs, and controller sources are pinned.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse,fcntl,hashlib,json
from pathlib import Path
import numpy as np
import torch
from safe_rl_mpc.config import SystemConfig,_merge
from safe_rl_mpc.hierarchy import HierarchicalNavigationEnv,ABLATION_MODES
from safe_rl_mpc.scenarios import adapt_policy_observation
from safe_rl_mpc.rl.sac import SACAgent
ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'configs/predictive_best/manifest.json'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def verify():
    manifest=read(MANIFEST)
    for group in ('code_hashes','checkpoint_hashes','scene_hashes'):
        for path,expected in manifest[group].items():
            if sha(ROOT/path)!=expected:raise ValueError(f'Pinned {group} mismatch: {path}')
    return manifest

def setup(method,record,manifest):
    definition=manifest['methods'][method]
    c=_merge(SystemConfig(),record['config'])
    assert c.mpc.controller_variant=='predictive' and c.mpc.horizon==19
    assert c.robot.dt==.1 and c.environment.max_control_steps==300 and not c.mpc.cbf_failure_mpc_recovery
    seed=record['seed'];np.random.seed(seed%(2**32));torch.manual_seed(seed);torch.set_num_threads(1)
    if definition['kind']=='ppo':
        from safe_rl_mpc.rl.go_mpc_network import ExactGOMPCNetwork
        from safe_rl_mpc.rl.go_mpc_environment import Environment
        from safe_rl_mpc.envs.dynamic_navigation import DynamicNavigationEnv
        from safe_rl_mpc.controllers.predictive_barrier import PredictiveBarrierMPC
        c.environment.optimization_feedback=False
        c.environment.qp_failure_penalty=c.environment.emergency_stop_penalty=0.
        e=Environment.__new__(Environment);e.cfg=c;e.scene=record
        e.plant=DynamicNavigationEnv(c.robot,c.environment,c.dynamic_obstacles,c.cbf.safety_margin,seed=c.seed)
        e.mpc=PredictiveBarrierMPC(c.robot,c.mpc,c.cbf,e.plant.obstacle_count,use_hocbf=False)
        e.mpc.configure(.1);e.mpc.set_workspace_bounds(c.environment.world_bounds)
        e.mpc.refinement_iterations=3;e.mpc.hocbf_obstacle_limit=None
        e.plant.reset(seed=seed,randomize=True);e.mpc.reset();e.times=[];e.failures=0;e.observation=e.observe()
        np.testing.assert_allclose(e.plant.state,record['expected_initial_state'],rtol=0,atol=1e-12)
        agent=ExactGOMPCNetwork();ck=torch.load(ROOT/definition['checkpoint'],map_location='cpu',weights_only=False)
        agent.load_state_dict(ck['model']);agent.eval()
        return e,agent,None
    spec=definition['profiles'][record['profile']]
    assert c.environment.optimization_feedback==spec['feedback']
    for key in ('qp_failure_penalty','emergency_stop_penalty'):assert getattr(c.environment,key)==spec[key]
    agent=None
    if definition['kind']=='sac':
        agent=SACAgent(spec['observation_size'],2,c.sac,'cpu')
        ck=torch.load(ROOT/spec['checkpoint'],map_location='cpu',weights_only=False)
        agent.actor.trunk_relu2.last_relu=torch.nn.ReLU() if spec['actor_final_relu'] else torch.nn.Identity()
        agent.actor.load_state_dict({k.replace('trunk.','trunk_relu2.',1):v for k,v in ck['actor'].items()});agent.actor.eval()
    mode='E' if agent and spec['cbf'] else 'B' if agent else 'C' if spec['cbf'] else 'D'
    e=HierarchicalNavigationEnv(c,ABLATION_MODES[mode]);obs,_=e.reset(seed=seed,randomize=True)
    if agent:adapt_policy_observation(obs,agent.observation_size)
    return e,agent,obs

def rollout(method,record,manifest,max_decisions=None):
    e,agent,obs=setup(method,record,manifest);ppo=manifest['methods'][method]['kind']=='ppo'
    state=torch.zeros(1,512);mask=torch.ones(1);done=False;count=0
    while not done and (max_decisions is None or count<max_decisions):
        if ppo:
            o,n=e.observation
            with torch.no_grad():action,_,state=agent(torch.tensor(o[None]),state,mask,torch.tensor([n]))
            _,_,done,info=e.step(action[0].numpy());mask=torch.zeros(1)
        else:
            action=agent.act(adapt_policy_observation(obs,agent.observation_size),deterministic=True) if agent else None
            obs,_,terminated,truncated,info=e.step(action);done=bool(terminated or truncated)
        count+=1
    outcome=('collision' if info.get('collision') else 'boundary' if info.get('out_of_bounds') else 'success' if info.get('success') else 'timeout') if done else 'partial'
    times=e.times if ppo else [d['solve_time_s'] for d in e.control_diagnostics]
    failed=e.failures if ppo else sum(not d['solver_success'] for d in e.control_diagnostics)
    row=dict(method=method,scene=record['scene'],episode=record['episode'],seed=record['seed'],outcome=outcome,reference_outcome=record['reference_outcome'],failed=failed,times=times,path_length=float(e.plant.path_length()),duration_s=e.plant.control_steps*.1,execution_mode='sequential_one_blas_thread')
    return row,np.asarray(e.plant.trajectory)

def summarize(rows):
    n=len(rows);count=lambda name:sum(r['outcome']==name for r in rows)
    times=[x for r in rows for x in r['times']];success=[r for r in rows if r['outcome']=='success']
    return dict(n=n,goal_success_pct=100*count('success')/n,timeout_pct=100*count('timeout')/n,success_plus_timeout_pct=100*(count('success')+count('timeout'))/n,collision_boundary_pct=100*(count('collision')+count('boundary'))/n,qp_failure_pct=100*sum(r['failed'] for r in rows)/len(times),successful_path_m=float(np.mean([r['path_length'] for r in success])) if success else None,successful_travel_s=float(np.mean([r['duration_s'] for r in success])) if success else None,mean_controller_ms=float(np.mean(times)*1000),p95_controller_ms=float(np.percentile(times,95)*1000),scenario_goal_success_pct={sc:100*sum(r['scene']==sc and r['outcome']=='success' for r in rows)/sum(r['scene']==sc for r in rows) for sc in dict.fromkeys(r['scene'] for r in rows)})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',default='OASIS',choices=read(MANIFEST)['methods'])
    p.add_argument('--scenarios',nargs='+',default=['nominal_mixed','static_slalom','dense8','noisy_uncertain'],choices=['nominal_mixed','static_slalom','dense8','noisy_uncertain'])
    p.add_argument('--episodes-per-scenario',type=int,default=250)
    p.add_argument('--output',type=Path)
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args();manifest=verify()
    if args.verify_only:print('PASS: pinned code, checkpoints and scene manifests');return
    if not 1<=args.episodes_per_scenario<=250:p.error('episodes-per-scenario must be between 1 and 250')
    out=args.output or ROOT/'results/predictive_best'/args.method;out.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol={'method':args.method,'scenarios':args.scenarios,'episodes_per_scenario':args.episodes_per_scenario,'manifest_sha256':sha(MANIFEST)}
        if (out/'protocol.json').exists() and read(out/'protocol.json')!=protocol:raise ValueError('Output belongs to a different protocol; select a new output directory')
        save(out/'protocol.json',protocol);(out/'episodes').mkdir(exist_ok=True)
        records=read(ROOT/manifest['methods'][args.method]['scenes']);rows=[]
        for record in records:
            if record['scene'] not in args.scenarios or record['episode']>=args.episodes_per_scenario:continue
            target=out/'episodes'/f'{record["scene"]}_{record["episode"]:04d}.json'
            if target.exists():row=read(target)
            else:
                row,trajectory=rollout(args.method,record,manifest)
                np.savez_compressed(target.with_suffix('.npz'),trajectory=trajectory);save(target,row)
            rows.append(row);save(out/'summary.json',summarize(rows));save(out/'results.json',rows)
            print(f'{args.method} {len(rows)} {row["scene"]}/{row["episode"]} {row["outcome"]}',flush=True)
        (out/'status.txt').write_text('COMPLETE\n')
if __name__=='__main__':main()
