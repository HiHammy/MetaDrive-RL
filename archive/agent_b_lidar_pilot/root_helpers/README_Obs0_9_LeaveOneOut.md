# Agent B 0:9 Leave-One-Out Diagnostic

This diagnostic asks which features inside `0:9` are necessary for the
dropout-trained Agent B policies to maintain the approximately 50% success
observed when only `0:9` is available.

Each condition:

- keeps 8 of the 9 features in `0:9`
- sets exactly one selected feature to zero
- zeros all of `9:275`

Reference result with all `0:9` features present:

- B10 destination success: 50.4%
- B20 destination success: 50.0%

## Features

| Index | Feature |
|---:|---|
| 0 | left road-boundary distance |
| 1 | right road-boundary distance |
| 2 | heading error to reference lane |
| 3 | normalized speed |
| 4 | current steering |
| 5 | previous action 0 |
| 6 | previous action 1 |
| 7 | yaw rate |
| 8 | lateral lane position |

## Smoke test

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive `
  "$HOME\Downloads\AgentB_Obs0_9_LeaveOneOut.zip" `
  "." `
  -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_obs0_9_leave_one_out_smoke.ps1
```

Smoke test:
- 9 leave-one-out conditions
- B10 seed 0 + B20 seed 0
- 3 validation scenarios per condition
- 18 evaluations / 54 episodes
- exact mask assertions

Expected runtime: roughly 5–10 minutes, depending on episode length.

## Full batch

If all smoke tests pass:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_obs0_9_leave_one_out_full.ps1
```

Full batch:
- 9 leave-one-out conditions
- B10 seeds 0–4
- B20 seeds 0–4
- 50 validation scenarios each
- 90 evaluations / 4,500 episodes
- 4 parallel workers
- no training
- no final-test scenarios

Budget roughly 1–3 hours. If many leave-one-out policies preserve long
episodes, runtime may be toward the high end.
