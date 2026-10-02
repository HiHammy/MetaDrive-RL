# Agent B Minimal Lane-Feature Diagnostic

Conditions:
- `keep_1_2`: preserve only right road-boundary distance + heading error.
- `keep_1_2_8`: add lateral lane position.
- `keep_0_1_2_8`: add left road-boundary distance.

Every other observation value is zero. Evaluation only; validation seeds only.

Smoke test:
```powershell
Expand-Archive `
  "$HOME\Downloads\AgentB_Minimal_Lane_Feature_Diagnostic.zip" `
  "." `
  -Force
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_minimal_lane_features_smoke.ps1
```

Full batch after smoke passes:
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_minimal_lane_features_full.ps1
```
