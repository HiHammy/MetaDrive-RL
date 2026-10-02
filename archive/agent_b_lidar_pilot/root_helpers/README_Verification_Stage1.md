# Stage 1: Agent B LiDAR Dropout Pipeline Verification

Purpose: independently audit the existing evaluation path before doing any
new sensor-ablation experiment.

This stage uses:
- B10 training seed 0
- B20 training seed 0
- evaluation dropout = 0% and 100%
- first five validation scenarios (1000-1004)
- the existing `LidarBurstDropout` implementation
- the existing validation split only

It verifies:
1. The policy observation is 275 values.
2. At 0% dropout, the exact policy input equals the raw environment observation.
3. At 100% dropout, indices `0:35` are unchanged.
4. At 100% dropout, indices `35:275` are exactly zero for every policy decision.
5. The wrapper's policy-decision counter matches the number of calls into PPO.
6. At 100%, every policy decision is counted as masked.
7. It measures how much PPO's deterministic action changes when the same raw
   observation is compared against its LiDAR-zeroed version.

No training occurs. No checkpoint is modified. No reserved final-test scenario
(2000-2099) is used.

## Run

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive "$HOME\Downloads\Dropout_Verification_Stage1.zip" "." -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_dropout_verification_stage1.ps1
```

Expected runtime: roughly 2-6 minutes total on the existing machine, but MetaDrive
startup and episode length can vary.

If any invariant is violated, the script raises an error and stops instead of
silently continuing.
