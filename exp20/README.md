# MetaDriveRL — Optional exploratory 20-seed B/C extension

**This package does not alter the official five-seed report, trained models, or original Agent B/C source files.** It prepares *15 additional training seeds per agent*, each under the original constant-0.5 lane-state dropout protocol. The separate random-per-outage pilot is not included.

## What launches

- Existing original B/C: seeds 0–4, retained unchanged.
- New batches: B5–9 (five concurrent) → validation B5–9 → C5–9 (five concurrent) → validation C5–9; then the same pattern for 10–14 and 15–19.
- Total: **six new batches of five training processes each**, 30 new models, plus 50-validation-scenario evaluation per model, on scenarios 1000–1049 only.
- Final checkpoints remain the primary model; earlier checkpoints saved by the original trainers. Reserved test seeds 2000–2099 are never evaluated.
- Run naming: `results/agent_b/b_lane12_burst3_p30_2m_s5` ... `s19`, and `results/agent_c/c_lane12_lstm64_burst3_p30_2m_s5` ... `s19`.

## Important original-code restriction resolved

The original Agent C trainer accepts only seeds 0–4 and requires frozen B references with matching numbers. The separate `exp20.train_c_extension` is an explicitly labeled exploratory clone of the original C training code. Its only substantive changes are allowing seeds 5–19; referencing and verifying the corresponding *new, completed* B run; and adding provenance/source-snapshot information. Agent C network architecture, PPO settings, environment and dropout are unchanged.

The controller runs **original Agent B training** from the `agent_b` folder (its script uses local imports). It invokes **the extension Agent C trainer** as a module from the project root. In both cases it uses the existing `.venv`.

## Installation and launch (on your Windows desktop)

1. Save ZIP file into `Downloads`.
2. In PowerShell, from `C:\Projects\MetaDriveRL`, run:

```powershell
cd C:\Projects\MetaDriveRL
Expand-Archive "$HOME\Downloads\MetaDrive_BC_20Seed_Exploratory_Queue.zip" -DestinationPath "."
.\exp20\Start_20Seed.ps1
```

Do **not** use `-Force` to overwrite any files from a previous installation. The ZIP contains only new files under `exp20/`, not any original Agent B/C files. If this is a repeat attempt, inspect and avoid re-extracting into an existing package until you know which version it is.

The launcher runs strict preflight and starts an independent local background controller. **A successful launcher message is not proof that training started.** Immediately inspect status (below) for `preflight-pass` and `started`. The controller keeps running locally if the launching PowerShell session closes, so long as Windows remains powered, awake, and does not terminate the process.

## Monitor progress

```powershell
cd C:\Projects\MetaDriveRL
.\exp20\Status_20Seed.ps1
```

Queue events are appended to `results/exp20_queue/events.jsonl`. Each seed has separate immutable stdout, stderr, and invocation metadata in `results/exp20_queue/train_b_s5/`, etc. Validation logs similarly go into `validate_b_s5/`, etc. Completed evaluation artifacts remain under the model's timestamped `evaluation_lane_state/` directory. Worker controller stdout/stderr are also saved in `results/exp20_queue/worker_*.log`.

To see detailed progress on the current B/C seed 5:

```powershell
Get-Content .\results\exp20_queue\train_b_s5\stdout.log -Tail 12
```

## Safeguards

- **Fail-closed preflight**: original B training/config/environment/dropout/evaluation source hashes must match the frozen reference; original C trainer/config/env must match seed-0 and seed-1 saved snapshots; baseline B and C metadata/configuration and installed package versions must match. If any check fails, no training starts. *Do not bypass a source mismatch simply to make the queue run.*
- **No overwrite**: a run directory cannot be reused unless status is complete, full step count and metadata/configuration check out, and `final.zip` exists. Incomplete/failed/unknown runs trigger a stop. Existing logs also cannot be overwritten.
- **Recoverability**: rerunning the launcher after a completed/stopped queue skips **verified completed** model trainings and valid 50-scenario validations; it does not resume partial training. A stale `queue.running.lock` is not removed automatically—first verify no worker or trainer is active. If a process is killed, preserve its partial directory and logs before deciding how to proceed.
- **Capacity**: the intended concurrency is five *training* processes per batch, not ten. CPU and RAM contention can cause paging or very poor throughput. The controller sets OMP/MKL/OpenBLAS/NumExpr threads to one per worker. It does not impose a RAM budget. Stop/review manually if the machine thrashes.
- **Power**: disable automatic sleep while the queue is active, keep the machine plugged in, and check status daily. The controller is not a cloud automation and cannot continue during a shutdown or sleep.
- **No silent model selection**: all complete/failed seeds remain visible; do not select a lucky subset. Do not replace the five-seed primary-report comparisons with this exploratory extension.

## Estimated duration

Original C seed-0/1 full runs took about 8.1 hours each while two ran concurrently; original B seed-0 about 3.0 hours, but five-way throughput is unmeasured. For six batches of five, plus validations, **allow multiple days**, potentially longer if CPU/RAM becomes saturated. Do not extrapolate a reliable two-day duration from one- or two-process training logs.

## Agent A scope

The 20-seed queue includes **B and C only**, matching the six-new-batch discussion. Agent A's original five seeds remain untouched. Extending A to twenty would be another three batches, and needs a separately reviewed launch plan.
