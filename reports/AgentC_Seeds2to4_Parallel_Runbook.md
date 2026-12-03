# Agent C seeds 2–4 — PARALLEL training runbook

**Schedule:** All three original 2,007,040-step Agent C training jobs launch concurrently (seeds 2, 3, and 4). This is **not** the previous sequential queue. All use original `RecurrentPPO` / 10 PPO epochs, `n_steps=20480`, `batch_size=256`, 30% burst-3 dropout. Models, checkpoints, and logs are independent. Reserved test scenarios 2000–2099 remain untouched.

**Runtime:** Previously seeds 0 and 1 ran concurrently and each took about 8 hours. With three concurrent CPU-heavy jobs, runtime could be similar or longer; available CPU and memory determine whether all finish overnight. Keep Windows powered on and awake. Do not launch if a prior sequential queue is already running.

## Install this revised package

```powershell
cd C:\Projects\MetaDriveRL
Expand-Archive "$HOME\Downloads\AgentC_Seeds2to4_Parallel_Package.zip" -DestinationPath . -Force
Test-Path ".\agent_c\train_c_seeds2to4_parallel.ps1"
```

This ZIP contains only the new parallel launcher and reference documentation, not training source or trained models.

## Start the concurrent queue

```powershell
$script = (Resolve-Path ".\agent_c\train_c_seeds2to4_parallel.ps1").Path
$argsLine = '-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $script
$p = Start-Process powershell.exe -ArgumentList $argsLine -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru
Write-Host "Parallel launcher PID=$($p.Id)"
```

## Confirm all three started

```powershell
Get-Content ".\results\agent_c\seed2to4_queue\queue.log" -Tail 20
```

You should see `PREFLIGHT PASS` followed by **three `START` lines** for seeds 2, 3, 4. If it reports `QUEUE STOPPED`, do not relaunch without inspection. You can track one model with `Get-Content ".\results\agent_c\seed2to4_queue\seed2.stdout.log" -Tail 8` (substitute seed3 or seed4). You can also check the three run directories.

## Guards and recovery

Preflight refuses existing run directories, checks all three frozen Agent B reference runs, compares Agent C source files against saved snapshots from original seeds 0 and 1, and locks hashes. Launcher shares the same lock and queue log directory as the older sequential script, which prevents overlapping queues. Per-seed training runs use distinct run names. If one child fails, the other started children are allowed to finish; the queue reports the failure at the end. **Training is not resumable from partial run directories** using this launcher; do not rerun blindly. A detached launcher won't survive system restart, sleep, shutdown or guaranteed logout.

After complete, validate seed 2–4 final checkpoints on 50 validation scenarios each with the same 30% original mask. Keep the held-out final test split untouched until a locked final protocol.
