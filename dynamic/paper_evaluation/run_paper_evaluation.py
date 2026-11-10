#!/usr/bin/env python3
"""Frozen-checkpoint, resumable paper evaluation. No training is launched."""
import argparse, copy, fcntl, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENARIOS = ['nominal_mixed','static_slalom','dense_mixed','dense_mixed_8','noisy_uncertain']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=['all','paired','baselines'],default='all')
    p.add_argument('--output',type=Path,default=ROOT/'paper_results/three_seed_study')
    p.add_argument('--episodes',type=int,default=100,help='per scenario, per policy')
    p.add_argument('--seed-base',type=int,default=7300000)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.episodes<1: p.error('episodes must be positive')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/oasis-paper-mpl')
    import torch, yaml
    entries=[]
    for seed in [42,123,456]:
        for method,name in [('OASIS','feedback'),('A0','no_feedback')]:
            path=ROOT/'checkpoints'/((name+'_training.pt') if seed==42 else f'matched_replication/{name}_seed{seed}_training.pt')
            entries.append(('paired',seed,method,path,True,method=='OASIS',1600))
    entries += [('baselines',42,'B',ROOT/'checkpoints/rl_mpc_baseline/rl_mpc_seed42_training.pt',False,False,5000),('baselines',42,'Bplus',ROOT/'checkpoints/rl_mpc_optimization_aware/rl_mpc_feedback_seed42_continued3000_training.pt',False,True,3000)]
    selected=[e for e in entries if a.group=='all' or e[0]==a.group]
    validated={};errors=[];reference=None
    for group,seed,method,path,cbf,feedback,episode in selected:
        if not path.exists():errors.append(f'Missing: {path}');continue
        payload=torch.load(path,map_location='cpu',weights_only=False)
        sig=json.loads(payload['signature']);stage=payload['progress']['next_episode']
        if stage!=episode:errors.append(f'{method} seed {seed}: {stage} episodes; requires exactly {episode}')
        if sig['seed']!=seed or sig['with_cbf']!=cbf or sig['config']['environment']['optimization_feedback']!=feedback:errors.append(f'Training condition mismatch: {path}')
        if sig['observation_format']!='padded_obstacles_v1':errors.append(f'Observation format mismatch: {path}')
        if group=='paired':
            if sig['episodes']!=5000 or not sig['random_scenes'] or sig['scene_root']!=10000+seed:errors.append(f'Training schedule/scene seed mismatch: {path}')
            normalized=copy.deepcopy(sig)
            normalized.pop('seed');normalized.pop('scene_root');normalized['config'].pop('seed');normalized['config']['environment'].pop('optimization_feedback')
            if reference is None:reference=normalized
            elif reference!=normalized:errors.append(f'Unmatched paired training settings: {path}')
        validated[group,seed,method]=(path,sig,hashlib.sha256(path.read_bytes()).hexdigest())
        print(f'{method} seed={seed}: {stage} episodes',flush=True)
        del payload
    if errors:raise SystemExit('\n'.join(errors)+'\nWait for training to finish; no evaluation was launched.')
    print('Checkpoint preflight passed.',flush=True)
    if a.check_only:return
    snapshots=out/'checkpoints';snapshots.mkdir(exist_ok=True)
    for key,(path,sig,digest) in list(validated.items()):
        group,seed,method=key;dest=snapshots/f'{method}_{seed}.pt'
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:raise RuntimeError(f'Checkpoint changed since this study began: {path}. Use a new output directory.')
        else:
            tmp=dest.with_suffix('.tmp');shutil.copy2(path,tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:raise RuntimeError('Checkpoint changed during copy; stop training before evaluation.')
            tmp.replace(dest)
        validated[key]=(dest,sig,digest)
    def stable(path,text):
        if path.exists() and path.read_text()!=text:raise RuntimeError(f'Protocol changed: {path}; use a new output directory')
        path.write_text(text)
    groups=['paired','baselines'] if a.group=='all' else [a.group]
    for group in groups:
        seeds=[42,123,456] if group=='paired' else [42]
        methods=['OASIS','A0'] if group=='paired' else ['B','Bplus','C','D']
        reps=[]
        for seed in seeds:
            policies={}
            for method in methods:
                if method in ['C','D']:continue
                path,sig,digest=validated[group,seed,method]
                policies[method]={'path':str(path),'trained_with_cbf':sig['with_cbf'],'trained_with_feedback':sig['config']['environment']['optimization_feedback']}
            reps.append({'training_seed':seed,'policies':policies})
        config=next(sig['config'] for (g,seed,m),(path,sig,h) in validated.items() if g==group)
        cfg=out/f'{group}_config.yaml';stable(cfg,yaml.safe_dump(config,sort_keys=True))
        manifest=out/f'{group}_manifest.json';stable(manifest,json.dumps({'config':str(cfg),'suite':str(HERE/'scenarios.yaml'),'replicates':reps},indent=2))
        cmd=[sys.executable,'-u',str(HERE/'evaluate.py'),'--project',str(ROOT),'--manifest',str(manifest),'--output',str(out/group),'--methods',*methods,'--episodes',str(a.episodes),'--seed-base',str(a.seed_base),'--scenarios',*SCENARIOS]
        print('Evaluating '+group,flush=True)
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,str(HERE/'report.py'),str(out/group)],check=True)
        subprocess.run([sys.executable,str(HERE/'export_metrics.py'),str(out/group)],check=True)
    print('COMPLETE. Reports are in '+str(out)+'/{paired,baselines}/report',flush=True)

if __name__=='__main__':main()
