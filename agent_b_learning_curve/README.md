# Agent B: 20-seed checkpoint learning curve and B-versus-C comparison

## Why this exists

The earlier Agent C queue evaluates 11 saved checkpoints from each of 20 recurrent policies. To compare learning trajectories fairly, this companion queue applies the **existing, unchanged Agent B refined lane-state evaluator** to the **same 11 training-step milestones and same validation scenarios**. Both agents use 30% paired dropout of indices 1/2, mask value 0.5, 3-decision bursts, and dropout-seed base 2000033.

Nothing here trains models. There is no actual step-zero checkpoint. Never use the reserved test scenarios 2000–2099.

## IMPORTANT: Run AFTER Agent C queue finishes

The C queue is currently using five parallel CPU workers. Running this B queue simultaneously would cause avoidable resource contention. `Start_B_LearningCurve.ps1` **refuses to launch while the C queue's active lock exists**.

To check C completion:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Projects\MetaDriveRL\agent_c_learning_curve\Status_LearningCurve.ps1
```

Expect 220/220 and a verified `ALL-DONE` event, not merely a missing lock.

## Install when ready

Download `AgentB_20Seed_LearningCurve_Queue.zip` into Downloads. From Windows PowerShell:

```powershell
cd C:\Projects\MetaDriveRL
Expand-Archive "$HOME\Downloads\AgentB_20Seed_LearningCurve_Queue.zip" -DestinationPath . -ErrorAction Stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\agent_b_learning_curve\Start_B_LearningCurve.ps1
```

The script performs a read-only preflight confirming 20 finished B runs, all 220 checkpoints, and the original evaluator's command-line interface. A second preflight runs inside the detached process. It starts up to five evaluation workers after both pass. Do not disable preflight or duplicate-launch.

Status:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\agent_b_learning_curve\Status_B_LearningCurve.ps1
```

The queue resumes from verified complete evaluations after a failure. Failed/interrupted evaluations are not counted as complete, and no old evaluation results or model files are overwritten. All worker errors are stored under `results\b20_checkpoint_learning_curve\logs`.

## When BOTH queues show 220/220

Generate the combined B-versus-C visualization and tables:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\agent_b_learning_curve\Combine_BC_LearningCurves.ps1
```

This checks that **both** CSVs contain exactly 20 seeds × 11 checkpoints × 50 episodes before plotting. No simulated or interpolated results are used. The output is `results\bc20_checkpoint_learning_curve\BC20_MatchedCheckpoint_LearningCurves.svg` and corresponding CSVs. The SVG shows 20 faint individual trajectories per agent, mean curves, and ±1 seed-standard-deviation ribbons.

## Inputs and outputs

Inputs: frozen `results\agent_b\b_lane12_burst3_p30_2m_s0` ... `s19` checkpoint ZIPs, metadata, and the existing `agent_b\evaluate_agent_b_lane_state.py`. The B evaluator runs in `agent_b` working directory as in the successful 20-seed training/validation queue.

B output folder: `results\b20_checkpoint_learning_curve`. Files: `B20_Checkpoint_Validation_Results.csv`, `B20_Mean_LearningCurve.csv`, `B20_LearningCurve_AllSeeds.svg`, optionally `.png`, and controller/event/worker logs. Original evaluator also saves unique timestamped files inside each run's `evaluation_lane_state` directory.

Combined output: `results\bc20_checkpoint_learning_curve\BC20_MatchedCheckpoint_LearningCurves.svg`, `BC20_Success_BySeed_And_Checkpoint.csv`, `BC20_Mean_Comparison.csv`.

11 milestones: 20,480; 204,800; 409,600; 614,400; 819,200; 1,024,000; 1,228,800; 1,433,600; 1,638,400; 1,843,200; 2,007,040 steps.

There are 220 B checkpoint validations (11,000 simulator episodes) in total, minus verified existing compatible results. Depending on driving episode lengths and CPU load, this could take several hours or longer; estimate using observed C queue throughput, not training speed. Although both agents use matching scenario and dropout seeds, different policy trajectories mean they need not encounter the exact same masked events after their behavior diverges.

## Methodological caution

A learning curve under repeated validation on the same 50 scenarios is an exploratory training-history analysis; it is not an unbiased held-out test estimate. We can compare B/C learning speed, peak, and late-stage behavior, but not infer a specific LSTM internal causal mechanism solely from those curves. Mean ±1 SD reflects between-training-seed dispersion, not a 95% confidence interval.

## Verification performed during packaging

Package Python syntax compiled, and a synthetic 20-seed / 11-checkpoint complete run was used to exercise B output verification, CSV aggregation, standalone SVG/PNG plotting, combined B/C CSV validation and SVG generation, and rejection of incomplete C data. The actual MetaDrive evaluator smoke test must pass on the user's Windows environment before any workers launch.
