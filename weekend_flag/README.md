# Weekend optional experiment: explicit missing-lane flag (276 features)

**Exploratory only.** This does NOT supersede the original 5-seed paper or 20-seed comparison. No reserved test scenarios are used. Original trainer/config/model code is never edited.

## Hypothesis and what changes

Original 275 policy features: every time lane indices 1 and 2 disappear in a three-decision burst, both were replaced by 0.5, indistinguishable from legitimate 0.5 measurements. This package uses the **same frozen dropout implementation** and adds feature index **275** (the 276th input): 0 = both lane features available, 1 = both masked. It **does not reveal the missing true measurements to the policy**.

We train five *new* B PPO and five *new* C RecurrentPPO agents, using training seeds 0–4 and the same 2,007,040 effective steps, configuration, 30% dropout, 3-decision bursts, scenario sampling, deterministic validation (1000–1049), and frozen original code. No tuning or test scenarios. B/C training uses five parallel processes then five sequential validation jobs for each architecture.

**Important interpretation:** The flag makes the observation space 276D instead of 275D. That changes model input size and possibly learning dynamics. A benefit would show the flag treatment matters, **not** that the original recurrent implementation was faulty or that we identified the unique root cause. The per-seed baseline from original training remains separate.

## Install and run (Windows PowerShell)

1. Ensure `C:\Projects\MetaDriveRL` still contains your completed original runs and `.venv`. Keep the PC plugged in and awake throughout training. Do not run the old v3 queue again.
2. Copy `MetaDrive_Flag276_Weekend_Experiment.zip` into `Downloads` and execute the following single PowerShell block:

```powershell
cd C:\Projects\MetaDriveRL
Expand-Archive "$HOME\Downloads\MetaDrive_Flag276_Weekend_Experiment.zip" -DestinationPath . -ErrorAction Stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\weekend_flag\Start_FlagExperiment.ps1
```

3. **Read the preflight output.** `PREFLIGHT PASS` means original code/config/package/imports match the reference. If it fails, do not bypass it or launch training manually. It explicitly tests all four entrypoints with `--help` before starting any long jobs.
4. After 5–10 minutes, check statuses and checkpoint progress:

```powershell
cd C:\Projects\MetaDriveRL
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\weekend_flag\Status_FlagExperiment.ps1
```

5. Logs: `results\exp_flag276_weekend_v1\controller_stdout.log`, `controller_stderr.log`, `train_b_s0\stdout.log`, and analogous worker logs.
6. When all 10 validations finish, `ALL-DONE` will appear. An automatic combined CSV is saved at `results\exp_flag276_weekend_v1\Flag276_10Run_Summary.csv`.

### Expected runtime

Approximately **12–20 hours** on the same Windows desktop (five B concurrently, then five C concurrently, validations sequential), *based on earlier B/C throughput*. It may take longer due to CPU load, RAM contention, disk activity or changed model input size. Actual runtime is not guaranteed. The new flag models take 276 inputs and cannot reuse original checkpoints. Nothing is running on ChatGPT's side; only the user-started local Windows queue performs training.

### Diagnostic figures and logs

Each validation generates `true_vs_inserted_sample.csv` capped at 1,800 **policy decisions** rather than millions, along with aggregate statistics over all 50 validation episodes: policy dropout rate, mean absolute discrepancy between true and inserted lane values during masking, and fraction of true lane observations within ±0.02 of 0.5. After completion, optional PNG diagnostic plots for B0 and C0 are generated automatically if Matplotlib is installed in the same `.venv`. **True readings are diagnostics only and never fed into the policy during dropout.**

### Data integrity / failure handling

- `weekend_flag/controller.py` runs a fail-closed SHA256 package integrity and original trainer audit and checks versions and the frozen environment before training.
- Original completed runs are untouched; new run names are `b_flag276_lane12_burst3_p30_2m_sN` and `c_flag276_lstm64_lane12_burst3_p30_2m_sN` in their separate agent result directories.
- A run folder is created with `exist_ok=False`; the controller refuses overwriting incomplete runs or worker-log folders. If interrupted, diagnose and recover manually rather than restarting blindly.
- Validation is always on scenario IDs 1000–1049; test IDs 2000–2099 are never accessed.
- If a status reads `STOPPED-ERROR`, inspect `controller_stderr.log` and the most recent worker `stderr.log`, and do not restart automatically.
- This package is a code-level build and syntax-checked. **It has not been executed in the user's Windows MetaDrive environment.** The preflight/import test is mandatory and the first short rollout needs verification in the local logs.
