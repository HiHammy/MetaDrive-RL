# All-Perception Ablation

This is the final diagnostic sanity check before deciding what new dropout
conditions are worth training.

## What is removed

`19:275 = 0`

That removes both:

- nearby-vehicle features `19:35`
- raw LiDAR `35:275`

Only the ego/navigation block remains:

- `0:19`

This is **evaluation only**. No PPO training occurs and no checkpoint is edited.

## Smoke test

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive `
  "$HOME\Downloads\All_Perception_Ablation.zip" `
  "." `
  -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_all_perception_ablation_smoke.ps1
```

Smoke test:
- B10 seed 0
- B20 seed 0
- validation scenarios 1000–1004
- asserts `0:19` is exactly preserved
- asserts every value in `19:275` is zero

Expected runtime: roughly 1–3 minutes.

## Full batch

If smoke test passes:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_all_perception_ablation_full.ps1
```

Full batch:
- B10 seeds 0–4
- B20 seeds 0–4
- 50 validation scenarios each
- 10 runs / 500 episodes
- 4 parallel workers

Expected runtime: roughly 45–60 minutes, but can vary substantially depending
on episode length. If the policies fail quickly with perception removed, it may
finish much faster.

Reserved final-test scenarios are not used.
