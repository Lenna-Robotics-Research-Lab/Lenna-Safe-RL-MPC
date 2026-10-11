"""Train a matched no-feedback control and evaluate both frozen actors.

No policy/controller modifications are promoted by this experiment.
Run with the same arguments to resume after interruption.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback-snapshot', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--validation-root', type=int, default=910042)
    parser.add_argument('--validation-episodes', type=int, default=100)
    args = parser.parse_args()
    if args.validation_episodes < 5 or args.validation_episodes % 5:
        parser.error('Use a positive multiple of five validation episodes.')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = Path(__file__).resolve().parent
    frozen = out / 'source'
    protocol_path = out / 'protocol.json'
    import torch
    import yaml
    if not protocol_path.exists():
        frozen.mkdir(exist_ok=True)
        shutil.copytree(source / 'safe_rl_mpc', frozen / 'safe_rl_mpc',
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(source / 'train_policy.py', frozen / 'train_policy.py')
        shutil.copyfile(args.feedback_snapshot, out / 'feedback_training.pt')
        payload = torch.load(out / 'feedback_training.pt', map_location='cpu', weights_only=False)
        signature = json.loads(payload['signature'])
        assert signature['config']['environment']['optimization_feedback'] is True
        assert signature['random_scenes'] and signature['with_cbf']
        assert payload['device_type'] == 'cpu', 'This local comparison is configured for CPU.'
        config = signature['config']
        config['environment']['optimization_feedback'] = False
        (out / 'no_feedback.yaml').write_text(yaml.safe_dump(config))
        protocol = dict(feedback_sha256=digest(out / 'feedback_training.pt'),
                        original_snapshot=str(Path(args.feedback_snapshot).resolve()),
                        completed_episodes=int(payload['progress']['next_episode']),
                        signature=json.loads(payload['signature']),
                        validation_root=args.validation_root,
                        validation_episodes=args.validation_episodes,
                        source_hashes={str(p.relative_to(frozen)): digest(p)
                                       for p in frozen.rglob('*.py')},
                        interpretation='Single-training-seed pilot; no automatic promotion. '
                        'Equal episode budgets, not equal updates. Reward/controller fixed. '
                        'Input width differs by one. No final post-training cloning.')
        temporary = protocol_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(protocol, indent=2)); temporary.replace(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    assert protocol['validation_root'] == args.validation_root
    assert protocol['validation_episodes'] == args.validation_episodes
    assert protocol['feedback_sha256'] == digest(out / 'feedback_training.pt')
    for name, checksum in protocol['source_hashes'].items():
        assert digest(frozen / name) == checksum, f'Frozen code changed: {name}'
    target = protocol['completed_episodes']; signature = protocol['signature']
    training_checkpoint = out / 'no_feedback_training.pt'
    current = 0
    if training_checkpoint.exists():
        current = torch.load(training_checkpoint, map_location='cpu', weights_only=False)['progress']['next_episode']
    if current < target:
        command = [sys.executable, '-B', '-u', str(frozen / 'train_policy.py'),
                   '--config', str(out / 'no_feedback.yaml'), '--random-scenes',
                   '--seed', str(signature['seed']), '--scene-seed', str(signature['scene_root']),
                   '--episodes', str(signature['episodes']), '--stop-after', str(target),
                   '--demo-episodes', str(signature['config']['sac']['demonstration_episodes']),
                   '--with-cbf', '--no-optimization-feedback', '--device', 'cpu',
                   '--checkpoint-every', '25', '--output', str(out / 'no_feedback.pt')]
        if training_checkpoint.exists(): command.append('--resume')
        print(f'Training matched no-feedback baseline to {target} episodes.', flush=True)
        with (out / 'training.log').open('a') as log:
            subprocess.run(command, cwd=frozen, stdout=log, stderr=subprocess.STDOUT, check=True)
    sys.path.insert(0, str(frozen))
    from safe_rl_mpc.config import SystemConfig, _merge
    from safe_rl_mpc.episode_generation import scheduled_episode_config
    from safe_rl_mpc.hierarchy import HierarchicalNavigationEnv, ABLATION_MODES
    from safe_rl_mpc.rl.sac import SACAgent
    from safe_rl_mpc.experiments import run_episode
    import numpy as np
    models = {}
    for variant in ('feedback', 'no_feedback'):
        checkpoint = torch.load(out / f'{variant}_training.pt', map_location='cpu', weights_only=False)
        assert checkpoint['progress']['next_episode'] == target
        sig = json.loads(checkpoint['signature'])
        expected = json.loads(json.dumps(signature))
        expected['config']['environment']['optimization_feedback'] = variant == 'feedback'
        assert sig == expected, 'Settings differ beyond the feedback switch.'
        cfg = _merge(SystemConfig(), sig['config'])
        agent = SACAgent(checkpoint['observation_size'], checkpoint['action_size'], cfg.sac, 'cpu')
        agent.actor.load_state_dict(checkpoint['models']['actor']); agent.actor.eval()
        models[variant] = (cfg, agent)
    results = {k: [] for k in models}
    for episode in range(args.validation_episodes):
        for variant, (base, agent) in models.items():
            folder = out / variant; folder.mkdir(exist_ok=True)
            record_path = folder / f'episode_{episode:03d}.json'
            if record_path.exists():
                results[variant].append(json.loads(record_path.read_text())['metrics']); continue
            cfg, scene = scheduled_episode_config(base, args.validation_root, 'validation', episode)
            env = HierarchicalNavigationEnv(cfg, ABLATION_MODES['E'])
            rec = run_episode(env, agent, scene['scene_seed'], deterministic=True)
            metrics = dict(episode=episode, family=scene['family'], **rec.metrics, qp_solves=len(env.mpc_times))
            metrics['timeout'] = int(not (metrics['success'] or metrics['collision'] or metrics['out_of_bounds']))
            record = dict(scene=scene, metrics=metrics, diagnostics=rec.control_diagnostics)
            np.savez_compressed(folder / f'episode_{episode:03d}.npz', trajectory=rec.trajectory,
                                subgoals=rec.subgoals, obstacle_history=rec.obstacle_history)
            tmp = record_path.with_suffix('.tmp'); tmp.write_text(json.dumps(record)); tmp.replace(record_path)
            results[variant].append(metrics)
            print(variant, episode, scene['family'], 'success', metrics['success'], flush=True)
    from scipy.stats import binomtest
    win = sum(a['success'] > b['success'] for a, b in zip(results['feedback'], results['no_feedback']))
    loss = sum(a['success'] < b['success'] for a, b in zip(results['feedback'], results['no_feedback']))
    totals = {}
    for variant, rows in results.items():
        with (out / f'{variant}_metrics.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        totals[variant] = {k: sum(r[k] for r in rows) for k in
                          ('success','collision','timeout','out_of_bounds','mpc_failures','qp_solves','emergency_stop_steps')}
    report = dict(totals=totals, feedback_only_success=win, no_feedback_only_success=loss,
                  paired_success_pvalue=binomtest(win, win+loss).pvalue if win+loss else 1.,
                  conclusion='Pilot evidence only. Multiple training seeds and untouched tests required. '
                  'No code changes automatically accepted; solve timing is not a benchmark under concurrent training.')
    (out / 'comparison.json').write_text(json.dumps(report, indent=2))
    print('COMPARISON COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
