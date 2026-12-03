# Agent C: 20-seed checkpoint learning curve (validation-only)

**Goal:** Determine whether Recurrent PPO tends to improve then deteriorate during training across all 20 frozen Agent C training seeds.

**No new training is performed.** Calls the **unchanged** `agent_c.evaluate_agent_c` evaluator on saved checkpoints. No models or existing evaluations are overwritten. The reserved test set is not used.

## Install

1. Place `AgentC_20Seed_LearningCurve_Queue.zip` in Downloads.
2. In PowerShell:

```powershell
cd C:\Projects\MetaDriveRL
Expand-Archive "$HOME\Downloads\AgentC_20Seed_LearningCurve_Queue.zip" -DestinationPath . -ErrorAction Stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\agent_c_learning_curve\Start_LearningCurve.ps1
```

**Do not launch a duplicate queue.** Verify actual progress with:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\agent_c_learning_curve\Status_LearningCurve.ps1
```

Estimated run time: several hours, potentially 4–12+ depending on CPU and evaluation throughput. Each validation is 50 episodes; the default concurrency is five CPU processes. Runtime is uncertain. No model weights are updated.

## Milestones

20,480; 204,800; 409,600; 614,400; 819,200; 1,024,000; 1,228,800; 1,433,600; 1,638,400; 1,843,200; 2,007,040 steps.

11 checkpoints × 20 seeds × 50 validation scenarios = **11,000 validation episodes**. It may reuse compatible completed evaluations; preflight reports the count. No step-zero snapshot exists. Training reward logs cannot substitute for frozen validation success.

## Safety and provenance

- Read-only preflight verifies all 20 completed runs and each requested checkpoint, and tests the existing evaluator's CLI import before launching workers.
- Validation uses MetaDrive scenario seeds **1000–1049**, same fixed 30% lane-state dropout on indices 1/2, three-decision bursts, `mask_value=0.5`, same dropout seed base `2000033`.
- Frozen RecurrentPPO weights are loaded using the installed original code. Memory is reset at the beginning of each episode, preserved between decisions.
- Each original evaluator run writes its own uniquely timestamped folder under `results/agent_c/<run>/evaluation_lane_state`, not overwriting existing results.
- The controller verifies output `evaluation.json` status complete, scenario seeds, 50-row episodes.csv, checkpoint SHA, and summary before crediting a job.
- It reuses existing completed compatible checkpoint validations. Partial/incomplete runs are ignored; re-running the queue is resumable after failures.
- Controller records: `results/c20_checkpoint_learning_curve/events.jsonl`, `state.json`, worker `.stdout.log` and `.stderr.log` files.

## Outputs

- `results/c20_checkpoint_learning_curve/C20_Checkpoint_Validation_Results.csv` — each seed × checkpoint's success, route, offroad, collision, source path.
- `results/c20_checkpoint_learning_curve/C20_Mean_LearningCurve.csv` — mean, standard deviation, 20-seed count at each milestone.
- `results/c20_checkpoint_learning_curve/C20_LearningCurve_AllSeeds.svg` — guaranteed vector chart, no extra packages required, with all 20 individual trajectories, mean, and ±1 seed SD.
- `results/c20_checkpoint_learning_curve/C20_LearningCurve_AllSeeds.png` — optional high-resolution PNG if `matplotlib` is installed.

If necessary, after completing evaluations, re-run chart generation only:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\agent_c_learning_curve\Plot_LearningCurve.ps1
```

**Scientific caution:** Training checkpoint versus step is a learning trajectory, but the fixed validation set has been repeatedly inspected; do not treat these evaluations as performance estimates on the untouched test set. Inferences about widespread late collapse require comparing the individual seed curves, not just the average.
