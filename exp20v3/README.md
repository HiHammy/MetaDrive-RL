# Exploratory 20-seed expansion — v3 (startup collision repaired)

This is a separate exploratory experiment. It DOES NOT retrain seeds 0-4 or change the primary five-seed report.

## What v3 fixes

- v1 failed because B's original trainer only accepted seeds 0-4.
- v2 changed the seed range but the file `exp20v2/queue.py` shadowed Python's standard-library `queue` when the B training script launched. PyTorch crashed importing `Queue`.
- v3 runs `exp20v3/controller.py`, never `queue.py`; worker commands and run provenance point to `exp20v3`.
- The preflight now invokes both B and C trainer entrypoints with `--help` under their actual subprocess working directories, catching missing imports/shadowing BEFORE starting a batch. It performs no training or writes into model run folders.
- v1/v2 logs are preserved, and v3 controller events are logged separately at `results/exp20_queue_v3/`. Original models/training source files remain untouched.

## Run on Windows (PowerShell, from project root)

```powershell
cd C:\Projects\MetaDriveRL
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20v2\Status_20Seed.ps1
# Check v2 says STOPPED-ERROR and active lock False before launching v3.
Expand-Archive "$HOME\Downloads\MetaDrive_BC_20Seed_Queue_FIXED_v3.zip" -DestinationPath "."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20v3\Start_20Seed.ps1
Start-Sleep -Seconds 10
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20v3\Status_20Seed.ps1
```

## Verify real training progress

The controller is detached (no extra console windows by design). Wait 3–5 minutes and check all five first-batch workers.

```powershell
cd C:\Projects\MetaDriveRL
foreach ($seed in 5..9) {
    Write-Host "\n== Agent B seed $seed =="
    $dir = ".\results\exp20_queue_v3\train_b_s$seed"
    if (Test-Path "$dir\stdout.log") { Get-Content "$dir\stdout.log" -Tail 8 }
    if (Test-Path "$dir\stderr.log") { Get-Content "$dir\stderr.log" -Tail 8 }
}
```

Need increasing training-step milestones in **each** worker, not just `started` events. Confirm memory/CPU usage is acceptable. If `STOPPED-ERROR` appears, stop and diagnose; do not rerun blindly.

## Protocol and safeguards

- Original frozen fixed 0.5 masking of indices 1 and 2, 30% of policy decisions, 3-step bursts.
- B and C seeds 5–19 (15 per agent), 2,007,040 training steps per model; five simultaneous train processes, then per-seed validation.
- B then C within groups 5–9, 10–14, 15–19.
- Run-specific independent RNG seeding; separate log directories, source snapshots, checkpoints and final run metadata.
- Fail-closed source checks, no overwrite of existing runs, no forced resume of incomplete runs.
- Validation only uses scenarios 1000–1049. Reserved test 2000–2099 remains untouched.
- Wait for actual environment steps before believing training is healthy; Windows machine must remain powered and awake.

**Limit:** Offline package checks cannot substitute for a real Windows+MetaDrive training rollout.
