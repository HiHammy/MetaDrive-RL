# Agent B 0:9 Individual-Feature Diagnostic

This diagnostic follows the result that B10/B20 remain near 50% successful
when only observation indices `0:9` are retained.

## What this tests

Each condition keeps exactly ONE of the nine `0:9` features and sets every
other policy input to zero.

| Index | Feature |
|---:|---|
| 0 | left road-boundary distance |
| 1 | right road-boundary distance |
| 2 | heading error to current reference lane |
| 3 | normalized speed |
| 4 | current steering |
| 5 | previous action value 0 |
| 6 | previous action value 1 |
| 7 | yaw rate |
| 8 | lateral position in current lane |

This is a **sufficiency diagnostic**: can any single feature by itself support
meaningful driving?

If no single feature is sufficient, the next step would be a smaller
leave-one-out analysis of the important combination rather than immediately
training more models.

## Smoke test

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive `
  "$HOME\Downloads\AgentB_Obs0_9_Individual_Diagnostic.zip" `
  "." `
  -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_obs0_9_individual_smoke.ps1
```

Smoke:
- 9 individual features
- B10 seed 0 and B20 seed 0
- 3 validation scenarios each
- 18 evaluations / 54 episodes
- exact mask audit for every policy input

Expected runtime: approximately 3–8 minutes, depending heavily on how quickly
the single-feature policies terminate.

## Full batch

If the smoke mask checks all pass:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_obs0_9_individual_full.ps1
```

Full batch:
- 9 single-feature conditions
- B10 seeds 0–4
- B20 seeds 0–4
- 50 validation scenarios per model
- 90 evaluations / 4,500 episodes
- 4 parallel workers
- evaluation only
- no final-test scenarios

Runtime could vary widely. If most single-feature conditions fail almost
immediately it may finish relatively quickly; if several features sustain long
episodes, budget roughly 1–3 hours.
