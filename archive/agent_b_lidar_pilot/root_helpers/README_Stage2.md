# Stage 2 — Endpoint Reproduction

This independently reruns the surprising Agent B endpoint result using the
existing evaluator and all five training seeds.

Fresh evaluations:
- B10 seeds 0–4 at 0% raw-LiDAR dropout
- B10 seeds 0–4 at 100% raw-LiDAR dropout
- B20 seeds 0–4 at 0% raw-LiDAR dropout
- B20 seeds 0–4 at 100% raw-LiDAR dropout
- 50 validation scenarios (1000–1049) each

Total = 20 evaluations = 1,000 episodes.

The package includes `stage2_reference_original.csv`, extracted from the
already-completed 165-row master sweep, so the script can compare the fresh
endpoint results against the original endpoint rows.

It does **not** train, edit checkpoints, use test scenarios 2000–2099, change
the dropout implementation, or change the evaluator.

## Run

From `C:\Projects\MetaDriveRL`:

```powershell
Expand-Archive `
  "$HOME\Downloads\Dropout_Verification_Stage2.zip" `
  "." `
  -Force

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_dropout_verification_stage2.ps1
```

Estimated runtime with 4 workers: roughly **20–35 minutes** on the same PC.
Serial execution would likely take around **60–90 minutes**. Actual time varies
with CPU load and episode length.

Outputs are written to:
`parallel_logs\stage2_endpoint_reproduction_<timestamp>\`
