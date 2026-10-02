# Agent B Observation 0:19 Split Diagnostic

## Question

Why do B10 and B20 remain successful as raw-LiDAR dropout increases, and why
do they remain successful even when all observation features `19:275` are
removed?

The current hypothesis is that information inside `0:19` is carrying the task.

## Conditions

### `ego_only`

Preserve only:

`0:9`

This includes road-boundary distance, lane heading error, speed, steering,
previous action, yaw rate, and lateral lane position.

Zero:

`9:275`

### `nav_only`

Preserve only:

`9:19`

This is the two-checkpoint navigation block.

Zero:

`0:9` and `19:275`

### `zero_all`

Zero the complete policy observation:

`0:275`

This is an important control. With a deterministic feed-forward PPO policy,
a constant all-zero observation should produce the policy's same default
action for the same observation each decision. If this condition performs
well, the interpretation must be reconsidered.

## Smoke test

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive `
  "$HOME\Downloads\AgentB_Obs019_Split_Diagnostic.zip" `
  "." `
  -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_obs019_split_smoke.ps1
```

Smoke:
- 3 masking conditions
- B10 seed 0 + B20 seed 0
- 5 validation scenarios each
- 6 evaluations / 30 episodes
- exact mask assertions on every policy input

Expected runtime: about 2–5 minutes.

## Full batch

If all six smoke runs pass:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_obs019_split_full.ps1
```

Full batch:
- B10 seeds 0–4
- B20 seeds 0–4
- all 3 conditions
- 50 validation scenarios/model
- 30 evaluations / 1,500 episodes
- 4 parallel workers
- evaluation only
- reserved final-test scenarios are untouched

Based on the recent ablation batches, a reasonable estimate is about 20–30
minutes, but runtime can vary substantially with episode length and CPU load.
