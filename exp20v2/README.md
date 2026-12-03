# MetaDrive exploratory expansion — corrected queue v2

**Correction to the initial queue:** Its original Agent B trainer rejects seeds >4. Consequently, the five B processes launched by v1 all failed at argument parsing; v1 did not train seeds 5–9. This v2 package includes an *explicit Agent B expansion clone* with allowed seeds **5–19**. Both original Agent B and C files, previous results, and their hashes are preserved. Original 5-seed comparisons remain the report primary results.

## Safeguards

- Original B source is verified against the frozen copy, and the B expansion trainer is proven in preflight to be exactly the original B trainer with the extra `agent_b` import path and seed-range/error-text replacement only. Its **executing source is snapshotted** with each model's training artifacts.
- Same originally frozen B PPO/MetaDrive/dropout settings (`0.5`, indices 1–2, bursts 3, 30%, 2,007,040 effective steps), and matched original C setup. C uses a separate seed-extended script with frozen B reference checks. No tuning changes.
- Six groups of five parallel model trainings: B5–9, C5–9, B10–14, C10–14, B15–19, C15–19. A is excluded.
- Evaluates 50 validation scenarios per completed model. Reserved 2000–2099 test scenarios excluded.
- Refuses to overwrite any model run directory, and refuses to proceed if the previous v1 controller lock still exists. New controller logs under `results/exp20_queue_v2/`; v1 failure logs stay intact in `results/exp20_queue/`.
- This package has been checked for Python syntax, integrity, diff limits and queue command construction offline. The actual Windows MetaDrive training must still be confirmed from stdout/metadata after launch.

## First, check v1 has stopped

From project root, run:

```powershell
cd C:\Projects\MetaDriveRL
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20\Status_20Seed.ps1
```

The final event should be `STOPPED-ERROR` and `Queue active lock: False`. If the lock is still active or any training processes are alive, **stop and investigate rather than launching v2**. Do not delete the lock without checking the process.

## Install corrected package and launch

Download the *new* ZIP into Downloads (distinct filename from v1). From the project root:

```powershell
cd C:\Projects\MetaDriveRL
Expand-Archive "$HOME\Downloads\MetaDrive_BC_20Seed_Queue_FIXED_v2.zip" -DestinationPath "."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20v2\Start_20Seed.ps1
Start-Sleep -Seconds 10
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20v2\Status_20Seed.ps1
```

**Check before leaving unattended:** wait for first milestone in each of `results\exp20_queue_v2\train_b_s{5..9}\stdout.log`; ensure stderr logs are empty or contain no traceback. If the worker emits STOPPED-ERROR do not rerun blindly.

## Short single-line status checks (avoid large multiline PSReadLine input)

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\exp20v2\Status_20Seed.ps1
Get-Content .\results\exp20_queue_v2\train_b_s5\stdout.log -Tail 10
Get-Content .\results\exp20_queue_v2\train_b_s5\stderr.log -Tail 10
```

The launcher intentionally detaches all workers **without opening visible consoles**. The presence of `started` alone does *not* mean training is underway; inspect actual collected-step milestones. Use the other four seed logs analogously.

Keep Windows awake and powered. Actual five-way throughput may be slower than expected; do not assume a two-day finish. Preserve all failures and completed seeds; do not cherry-pick models based on validation results.
