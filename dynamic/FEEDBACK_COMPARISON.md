# Does optimization-outcome feedback help?

The first experiment holds the current MPC–CBF controller and optimization reward fixed and compares the binary-feedback actor with a freshly trained no-feedback actor. It does not test richer feedback yet. The no-feedback run retains the failure/emergency reward penalties, because removing both the input and penalty would confound the question.

The local pilot uses the saved 1600-episode feedback snapshot and trains its control to 1600 episodes. The configured target remains 5000 for both so teacher scheduling matches. It uses seed42, scene root10042, 50 demonstrations, identical hyperparameters, and no final post-training cloning. As in the existing design, input widths are 89/88; initial network weights are not identical merely because the seed matches. Multiple independent training seeds are required before a general claim.

`run_feedback_comparison.py` freezes source code, hashes it, copies the feedback snapshot, trains/resumes the control, checks configuration signatures, then deterministically evaluates both actors on 100 paired validation scenes (20/family, root910042). The validation set has already been inspected; it is not a final untouched publication test set. Timings under concurrent laptop training are not evidence of speed superiority.

Pilot artifacts are outside Git at:
`/home/arian/Documents/Codex/2026-09-16/ok-x20/matched_feedback_pilot`

To resume the full pipeline from this project directory:

```bash
/home/arian/miniforge3/envs/safe-rl-mpc/bin/python -B -u run_feedback_comparison.py --feedback-snapshot /home/arian/Documents/Codex/2026-09-16/ok-x20/live_snapshot_validation/snapshot_training.pt --output-dir /home/arian/Documents/Codex/2026-09-16/ok-x20/matched_feedback_pilot
```

The pipeline locks against duplicate launches. Training writes `training.log` and `no_feedback_training.pt`; completed evaluation writes `comparison.json` and per-episode diagnostics. Restarting the command resumes training/evaluation. The laptop must remain running; checkpointing does not prevent suspend or shutdown.

No controller or policy behavior changes are automatically promoted. Candidate fixes must improve paired held-out success without a collision/boundary regression; a decrease in QP failures alone is insufficient. Check whether improvements repeat across training seeds before keeping a claimed solution. Richer feedback requires fresh matched training; evaluate it separately and revert behavior changes if results fail this criterion. Preserve negative experimental results.

Known reference-initialization and boundary issues remain deliberately unchanged in this experiment. Fixing them simultaneously would prevent attribution of improvement to feedback. A documented controller bug correction, if pursued later, must be applied to both arms and tested separately.

The orchestration was smoke-tested end to end with tiny one-episode training and five four-step validation episodes, including restart. Those deliberately short tests verify plumbing only, not policy performance.
