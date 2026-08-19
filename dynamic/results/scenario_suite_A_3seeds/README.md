# Mode-A scenario-suite validation

Command:

```bash
python simulate_scenarios.py \
  --mode A \
  --policy checkpoints/sac_unfiltered.pt \
  --episodes 3 \
  --seed-base 9400 \
  --gif none \
  --output-dir results/scenario_suite_A_3seeds \
  --device cpu
```

Results are means over three deterministic policy rollouts with different
environment seeds per scenario.

| Scenario | Obstacles | Success | Collision | Mean minimum h | Mean duration | Mean episode p95 QP time |
|---|---:|---:|---:|---:|---:|---:|
| nominal mixed | 6 | 66.7% | 0.0% | 0.076 m | 11.47 s | 37.2 ms |
| static slalom | 6 | 100.0% | 0.0% | 0.225 m | 10.03 s | 80.3 ms |
| dense mixed | 10 | 66.7% | 33.3% | 0.135 m | 7.37 s | 104.3 ms |
| fast crossing | 8 | 66.7% | 33.3% | 0.085 m | 7.27 s | 46.6 ms |
| noisy uncertain | 7 | 66.7% | 33.3% | 0.069 m | 11.50 s | 71.1 ms |

The nominal failure was a timeout rather than a collision. Dense, fast, and
noisy conditions each contained one collision. A positive mean margin does
not imply every episode was safe; consult `episode_metrics.csv` for individual
minimum margins. This small sweep is a functional stress test, not a safety
guarantee or statistically powered evaluation.
