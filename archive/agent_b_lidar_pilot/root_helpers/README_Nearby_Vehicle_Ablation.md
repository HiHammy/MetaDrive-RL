# Nearby-Vehicle Block Ablation

Mask only `19:35 = 0`.

Preserve:
- `0:19` ego/navigation
- `35:275` raw LiDAR

No training. No checkpoint edits. Validation scenarios only.

## 1. Smoke test

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive `
  "$HOME\Downloads\Nearby_Vehicle_Ablation.zip" `
  "." `
  -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_nearby_vehicle_ablation_smoke.ps1
```

Runs B10 seed 0 and B20 seed 0 on scenarios 1000-1004 and directly asserts:
- `0:19` unchanged
- `19:35` all zero
- `35:275` unchanged

Expected runtime: about 1-3 minutes.

## 2. Full batch

If both smoke tests pass:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_nearby_vehicle_ablation_full.ps1
```

Runs B10/B20 seeds 0-4, 50 validation scenarios each: 10 runs / 500 episodes.

Expected runtime with 4 workers: about 10-20 minutes, depending on CPU load and episode lengths.
