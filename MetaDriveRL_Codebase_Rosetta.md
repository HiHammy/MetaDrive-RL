# MetaDriveRL Codebase Rosetta

> **Audience:** future ChatGPT / AI collaborators working on Michael Arrant's CSCE 642 MetaDrive deep-reinforcement-learning project.
> **Primary purpose:** explain what the repository files are for, which files are canonical versus historical, what must not be changed, and how the code corresponds to the Agent A / Agent B experiments. This is a codebase map, not a replacement for the project logs.

## 0. Snapshot identity and how to use this document

- Built from `MetaDriveRL_CodeSnapshot.zip` supplied on 2026-09-30 / 2026-10-01 after the LiDAR-pilot cleanup.
- Snapshot contains **142 files** with **100 unique byte contents**. Large training-result directories, `.venv`, `parallel_logs`, `results`, Git internals, `__pycache__`, and most frozen run binaries were intentionally excluded by the snapshot command.
- For code semantics, this Rosetta prefers direct source inspection. Historical interpretations and experiment status are cross-checked against `agent_a/AgentA_ProjectLog.md`, `agent_b/AgentB_ProjectLog.md`, freeze metadata, and the current conversation.
- **Authority order when facts conflict:** (1) immutable frozen run metadata/checkpoint hashes for a completed experiment; (2) source snapshot saved with that run; (3) current project logs; (4) current active development files; (5) historical archive helpers. Current `agent_a_config.py` is a development config and does **not** by itself define the frozen Agent A experiment.
- Status vocabulary used below: **ACTIVE** = current working source; **CANONICAL-FROZEN** = immutable experimental evidence; **HISTORICAL** = retained for provenance, debugging, or old experiments; **DIAGNOSTIC** = evaluation/analysis only; **UTILITY** = general helper; **REFERENCE-DATA** = data/metadata, not executable code.

## 1. Current project state that the next AI must know first

### 1.1 Agent A is frozen

- Agent A is the clean feed-forward PPO baseline. Do **not** retrain, overwrite, or modify the frozen baseline as part of normal Agent B/C development.
- Final clean baseline: five training seeds `0..4`, 500 training scenarios `0..499`, validation `1000..1049`, reserved final test `2000..2099`, 30 km/h cap, map 3, traffic density 0.10, horizon 1000, decision repeat 5.
- PPO baseline: learning rate `3e-4`, `n_steps=20480`, batch 256, 10 epochs, gamma .99, GAE .95, clip .2, actor/critic `[64,64]`, no gSDE, no VecNormalize, optional CPA/TTC/smooth shaping disabled.
- Requested 2,000,000 steps; actual final PPO budget 2,007,040 steps because training ends at a rollout boundary.
- Five-seed validation mean recorded in the Agent A log: **59.2% destination success, 34.4% vehicle collision, 38.8% any collision, 6.4% off-road, 85.20% mean route completion, 300.07 mean reward**.
- Representative demo checkpoint is original seed 4, but the research baseline is the five-seed population.
- Corrected termination logic allows continuous-white-line contact by itself; genuine lane departure, sidewalk collision, and yellow continuous-line contact remain terminal.

### 1.2 Completed Agent B LiDAR pilot is frozen historical evidence

- B10 and B20 were independently initialized feed-forward PPO agents trained with **raw LiDAR slice `35:275`** intermittently zeroed in 3-decision bursts at nominal 10% and 20% decision fractions.
- Five seeds per condition, 2,007,040 actual training steps each. The ten final checkpoints and diagnostics are frozen under `frozen/agent_b_lidar_pilot/`.
- Full validation sweep showed clean Agent A collapsing as LiDAR dropout increased, while B10/B20 stayed roughly flat. At 100% raw-LiDAR dropout, B10 mean success was 56.0% and B20 60.8%.
- Stage-1 audit proved the mask reached PPO exactly: `0:35` unchanged, `35:275` zero at 100%, and LiDAR removal changed actions on every audited decision. Therefore the trained B policies did **not** simply ignore LiDAR.
- Mechanism diagnostics traced much of B's fallback behavior to simulator-derived lane state in `0:9`, especially **index 1 (right road-boundary distance)** and **index 2 (heading error to current reference lane)**. With only indices 1+2 retained and all other observation values zero, B10 averaged 54.0% success and B20 53.2%. This is an artificial OOD ablation, so it establishes a strong diagnostic dependency/sufficiency pattern, not that normal driving uses only those two inputs.
- Entire observation `0:275 = 0` failed: 0% success and essentially immediate off-road behavior. The B policies still require live feedback.

### 1.3 Current design decision made after the snapshot's project log

> **Important: this is the latest conversation decision and may not yet be appended to `AgentB_ProjectLog.md` or implemented in `agent_b/`.**

- The raw-LiDAR pilot will remain frozen as a completed pilot/finding.
- The proposed refined main experiment will change the intermittent missing-information channel from raw LiDAR to **lane-state observation indices 1 and 2 together** so that the dropout actually disrupts information known to be important for lane control.
- Before any new training, frozen Agent A should be evaluated under the new `1+2` masking regime to verify that increasing intermittent dropout creates the intended degradation curve.
- A quick frozen-Agent-A diagnostic with **only indices 1+2 available** is also useful to test whether clean training learned the same fallback that B learned.
- If the refined condition is validated, new Agent B should be **freshly initialized from random weights** using the Agent A recipe plus the new intermittent `1+2` dropout. Do **not** continue training from B10/B20 and do **not** initialize from the trained Agent A checkpoint.
- Agent C should then be a fresh recurrent PPO/LSTM trained under the **same finalized refined dropout** as new B, so B-vs-C isolates recurrence/memory rather than a different corruption process.
- The active `agent_b/` source in this snapshot is still the **LiDAR-pilot implementation**. It must be revised/copied deliberately for the refined experiment; do not silently reinterpret `sensor_dropout.py` as already implementing indices 1+2.

## 2. Observation layout and experimental invariants

| Slice/index | Meaning under the current MetaDrive 0.4.3 setup | Notes |
|---|---|---|
| `0` | left road-boundary distance | simulator-derived state |
| `1` | right road-boundary distance | key dependency in B ablations |
| `2` | heading difference/error to current reference lane | key dependency in B ablations; navigation-conditioned |
| `3` | normalized speed | ego state |
| `4` | current steering | ego/control state |
| `5` | previous action component 0 | action history |
| `6` | previous action component 1 | action history |
| `7` | yaw rate | ego dynamics |
| `8` | lateral position in current lane | simulator-derived lane state |
| `9:14` | navigation checkpoint 1 (5 values) | explicit navigation |
| `14:19` | navigation checkpoint 2 (5 values) | explicit navigation |
| `19:35` | 4 nearby-vehicle slots × 4 values | relative position/velocity style features |
| `35:275` | 240 raw LiDAR values | original Agent B pilot dropout target |

Core space invariant: observation shape `(275,)`, continuous action shape `(2,)`. Final-test seeds `2000..2099` remain reserved and should not be touched during continued development.

## 3. Repository layout after cleanup

```text
MetaDriveRL/
├── agent_a/                         # active Agent A source + archived A debugging history
├── agent_b/                         # active source still implementing completed LiDAR-pilot B
├── archive/agent_b_lidar_pilot/     # old B diagnostics, launchers, helper bundles moved out of active folders
├── baselines/                       # built-in MetaDrive expert baseline scripts/data
├── frozen/                          # immutable Agent A baseline and Agent B LiDAR pilot provenance
├── smoke_tests/                     # early/general integration smoke tests
├── tools/                           # exploratory MetaDrive inspection/demo utilities
├── results/                         # omitted from this snapshot; actual run outputs/checkpoints live here
└── parallel_logs/                   # omitted from this snapshot; batch logs/aggregate CSVs live here
```

## 4. Agent A — active source

### `agent_a\AgentA_ProjectLog.md`
- **Status:** ACTIVE DOCUMENTATION / HISTORICAL RECORD
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `dd428ec70bbd0af30013d6e814e88629505447eb2dea3577e90a724d065c2089` (2,664 lines; 102,907 bytes)
- **Purpose:** Long-form chronological development log for Agent A, including early PPO tuning, diagnostics, environment correction, final freeze, and reproducibility work.
- **Key behavior:**
  - Use this as the main narrative source for why Agent A ended up with the final configuration.
  - Contains the final five-seed metrics, frozen-package description, and the later seed-2 reproducibility divergence investigation.
  - Preserves historical experiments rather than only the final state.
- **Caution:** The file contains repeated/iterative sections from development. For final experimental facts, prefer the late “Final Clean PPO Configuration”, “Final Five-Seed Validation Results”, and freeze/reproducibility sections.

### `agent_a\agent_a_config.py`
- **Status:** ACTIVE DEVELOPMENT CONFIG
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `5fe43332ddaa33f758e4291111e581373d925a2236277d6e86809f08aa71ce15` (183 lines; 5,764 bytes)
- **Purpose:** Central Agent A environment/PPO defaults plus shared path, version, validation, episode, and summary helpers.
- **Key behavior:**
  - `RESULTS` points to `results/agent_a`.
  - Current split definition is train `[0,500]`, validation `[1000,50]`, reserved test `[2000,100]`.
  - `ENV_CONFIG` defines map 3, traffic density .10, horizon 1000, decision repeat 5, 240 LiDAR rays, 4 nearby vehicles, side/lane-line detector rays disabled, reward defaults, and `on_continuous_line_done=False`.
  - `PPO_CONFIG` defines the standard PPO hyperparameters.
  - `episode()` runs a deterministic/evaluator controller and accumulates terminal flags; `summarize()` computes standard aggregate metrics.
  - `validate_spaces()` hard-fails unless observation `(275,)` and action `(2,)`.
- **Cautions:**
  - Module docstring explicitly calls this a development configuration, not the frozen research experiment.
  - Current default `max_speed_km_h` is 40, while the final frozen Agent A runs explicitly used **30 km/h** via training override. Read saved run metadata for frozen truth.
- **Module docstring:** Development configuration, not the frozen research experiment.
- **Top-level functions:** `environment_config`, `run_path`, `versions`, `write_json`, `validate_spaces`, `episode`, `summarize`

### `agent_a\agent_a_env.py`
- **Status:** ACTIVE / EXPERIMENT-CRITICAL
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `ae9b5e99c71c927b0f1ca3a88a77d782097965e47b330b851d3de8bbaf1c3d68` (36 lines; 1,283 bytes)
- **Purpose:** Defines `AgentAMetaDriveEnv`, the project-specific MetaDrive environment with corrected out-of-road termination semantics.
- **Key behavior:**
  - Overrides `_is_out_of_road()`.
  - Always treats `not on_lane`, sidewalk collision, and yellow continuous-line contact as road departure conditions.
  - Honors `out_of_route_done` and `on_broken_line_done` when enabled.
  - Continuous white line is terminal only if `on_continuous_line_done=True`; project config keeps it false because generated perpendicular white markings can cross valid drivable pavement.
- **Caution:** Do not replace final Agent A evaluation with plain `MetaDriveEnv` unless intentionally reproducing an old historical diagnostic.
- **Module docstring:** Project-specific MetaDrive environment behavior.
- **Classes:** `AgentAMetaDriveEnv` methods=_is_out_of_road

### `agent_a\train_agent_a.py`
- **Status:** ACTIVE GENERAL-PURPOSE AGENT A TRAINER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `b18889ff5aabf0324cda1b766168ccfff79f0b40fff681a3f5c2d3ef5092d8c5` (1,311 lines; 39,831 bytes)
- **Purpose:** Reproducible clean PPO trainer used for controlled Agent A development/reproducibility, with optional experiment knobs and source/provenance snapshotting.
- **Key behavior:**
  - Defines `ReproducibleMetaDriveEnv` to isolate training-scenario sampling and optionally add reward-only CPA, TTC, lane-centering, and heading shaping.
  - Supports learning-rate, rollout length, network-size, actor/critic-size, action-log-std, gSDE, speed-cap, split, and training-budget overrides.
  - Creates a new run directory; snapshots executing training/config/env/evaluation/reward source; records Git/software/config metadata; saves initial and periodic checkpoints; writes final metadata.
  - Final clean baseline settings have all optional traffic-risk/TTC/smooth weights at zero.
  - Uses CPU in the controlled runs described by the logs.
- **Cautions:**
  - The file contains optional shaping code that was **disabled** for the frozen clean baseline. Presence of the code does not mean the final Agent A used it.
  - Do not use this to overwrite frozen Agent A. New refined Agent B should copy the recipe conceptually but start from independent random initialization.
- **Related:** `agent_a\agent_a_config.py`; `agent_a\agent_a_env.py`; `agent_a\smooth_reward.py`
- **Module docstring:** Clean PPO training. New run folders prevent accidental checkpoint overwrites.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset,_traffic_risk_from_observation,_ttc_risk_from_observation,step
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--learning-rate`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--smooth-heading-scale-deg`, `--smooth-heading-weight`, `--smooth-lane-weight`, `--steps`, `--test-split`, `--traffic-risk-distance-m`, `--traffic-risk-horizon-s`, `--traffic-risk-weight`, `--train-split`, `--ttc-collision-radius-m`, `--ttc-risk-horizon-s`, `--ttc-risk-weight`, `--use-sde`, `--validation-split`

### `agent_a\evaluate_agent.py`
- **Status:** ACTIVE OFFICIAL-STYLE VALIDATION EVALUATOR
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `c6466a986cb5d2e9674074b64fe3f2fc36c5c50eebbb5c3d0f7d9fa3679cb323` (83 lines; 4,258 bytes)
- **Purpose:** Evaluates a saved Agent A checkpoint on the run’s reserved validation split and writes auditable per-episode and summary outputs.
- **Key behavior:**
  - Loads `run.json`, verifies package-version compatibility, builds the saved validation environment, uses deterministic PPO actions on CPU, and records checkpoint SHA-256.
  - Writes a timestamped evaluation folder containing copied evaluator/config/env source, `evaluation.json`, `episodes.csv`, and `summary.json`.
  - CLI intentionally exposes only validation episodes; docstring says final-test scenarios are inaccessible.
- **Related:** `agent_a\agent_a_config.py`; `agent_a\agent_a_env.py`
- **Module docstring:** Frozen-checkpoint validation. Final test scenarios are intentionally inaccessible here.
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`

### `agent_a\smooth_reward.py`
- **Status:** ACTIVE HELPER / OPTIONAL REWARD SHAPING
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` (268 lines; 6,666 bytes)
- **Purpose:** Computes lane-position and heading-alignment reward-shaping components without changing observations, actions, termination behavior, or PPO.
- **Key behavior:**
  - Contains geometry helpers for reference lanes and wrapped heading error.
  - Final clean Agent A and controlled LiDAR Agent B runs have these optional shaping weights disabled.
- **Caution:** Byte-identical copies exist in Agent A archive and Agent B. Treat the code as a reusable helper, not evidence that shaping was enabled.
- **Byte-identical copies in this snapshot:** `agent_a\archive_debug_helpers\smooth_reward.py`; `agent_b\smooth_reward.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\smooth_reward.py`
- **Module docstring:** Lane-position and heading reward shaping for Agent A. This module contains only the smooth-driving reward calculation. It does not modify observations, actions, termination behavior, or PPO. The reference-lane selection intentionally mirrors the validated geometry logic used by failure_analysis.py.
- **Top-level functions:** `wrap_to_pi`, `reference_lanes`, `selected_reference_lane`, `smooth_reward_components`

### `agent_a\watch_agent.py`
- **Status:** ACTIVE VISUALIZATION UTILITY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `b9b5377ed33e8d1abbf3cd2a5dbd6c7babca186a8442e614db4ffaa736606e34` (243 lines; 6,540 bytes)
- **Purpose:** Renders one saved Agent A checkpoint on a chosen validation seed.
- **Key behavior:**
  - Uses `AgentAMetaDriveEnv` and deterministic PPO actions.
  - Can replay prior validation history before rendering the target seed, matching sequential evaluation history when needed.
  - Can toggle visual LiDAR and playback speed.
- **Module docstring:** Watch one saved Agent A checkpoint drive in a live MetaDrive window.
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--replay-validation-history`, `--run`, `--seed`, `--show-lidar`, `--speed`

### `agent_a\watch_agent_playlist.py`
- **Status:** HISTORICAL / DEMO UTILITY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `d6a372b3512e30d8f906b5260368c8a9f2fa2c2a3f0841263e73a955616b5e74` (139 lines; 3,488 bytes)
- **Purpose:** Hard-coded visual playlist for several historical risk-reward Agent A runs/seeds, intended for screen recording.
- **Key behavior:**
  - Uses plain `MetaDriveEnv`, not `AgentAMetaDriveEnv`.
  - Playlist names reference `a_risk4m_w05_2m_s0/s2`, not the final frozen clean five-seed baseline.
- **Caution:** Do not treat this as a canonical final-baseline evaluator.

### `agent_a\watch_expert.py`
- **Status:** UTILITY / VISUAL EXPERT COMPARISON
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `da2b648a73d58d0bf8c0efec80c551133ecf38d3af90f876c498935b7ea7a4c1` (103 lines; 2,615 bytes)
- **Purpose:** Renders MetaDrive’s built-in expert using the environment configuration saved with an Agent A run.
- **Key behavior:**
  - Uses plain `MetaDriveEnv`, calls `metadrive.examples.expert`, reports final success/collision/off-road/route/reward.
- **Caution:** Useful for visual reference; not the official Agent A scoreboard.
- **Top-level functions:** `main`
- **CLI flags:** `--playback-speed`, `--run`, `--seed`

## 5. Agent A — archived debug/development helpers

### `agent_a\archive_debug_helpers\9_18_Morning_Backuptrain_agent_a.py`
- **Status:** HISTORICAL TRAINER SNAPSHOT
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `0f58854811c2a28d02e3aed3a8e4b94f5963241aca09c311d22b5acee83fb1c7` (1,056 lines; 32,109 bytes)
- **Purpose:** September-era backup of the Agent A trainer after policy-visible CPA traffic-risk and smooth-driving support existed, but before the later TTC support present in the current trainer.
- **Key behavior:**
  - Implements `ReproducibleMetaDriveEnv` with traffic-risk reward logic.
  - CLI includes CPA risk and smooth lane/heading controls, but no TTC controls.
  - Retained to reproduce/debug historical training states.
- **Caution:** Do not use as the default trainer for new experiments unless deliberately reproducing that historical code state.
- **Module docstring:** Clean PPO training. New run folders prevent accidental checkpoint overwrites.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset,_traffic_risk_from_observation,step
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--learning-rate`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--smooth-heading-scale-deg`, `--smooth-heading-weight`, `--smooth-lane-weight`, `--steps`, `--test-split`, `--traffic-risk-distance-m`, `--traffic-risk-horizon-s`, `--traffic-risk-weight`, `--train-split`, `--use-sde`, `--validation-split`

### `agent_a\archive_debug_helpers\audit_continuous_lines.py`
- **Status:** HISTORICAL DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `29524e4eaeb843131eaf933cfbd2b6fa6e83b13cac1966f90ef595f07aedb2bd` (457 lines; 14,376 bytes)
- **Purpose:** Audits continuous white/yellow line contacts under the corrected environment to verify that on-lane line contact no longer creates false `out_of_road` termination while genuine departures still terminate.
- **Key behavior:**
  - Runs a frozen checkpoint on train or validation scenarios using `AgentAMetaDriveEnv`.
  - Counts line-contact steps/events, false-outroad cases, and genuine out-of-road episodes.
  - Writes a timestamped diagnostic folder with manifest, CSV rows, summary JSON, and source/config snapshots.
- **Module docstring:** Audit continuous-line contacts using a frozen Agent A checkpoint. This is diagnostic-only. It does not modify the policy, reward, or official evaluation results. Purpose: - Replay training or validation scenarios using the corrected environment (`on_continuous_line_done=False`). - Count cases where the vehicle touches a continuous white/yellow line while still `on_lane=True`. - Verify those contacts do NOT incorrectly produce `out_of_road`. - Verify genuine `on_lane=False` departures can still produce `out_of_road`.
- **Top-level functions:** `get_bool`, `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`, `--split`

### `agent_a\archive_debug_helpers\collision_identity_probe.py`
- **Status:** HISTORICAL DIAGNOSTIC / COLLISION FORENSICS
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `e9f83c7ec1c7e971653b6831b23b8e2748c347eed7387701b8370bb06cbcb25d` (706 lines; 21,914 bytes)
- **Purpose:** Tracks the actual vehicle involved in each Agent A vehicle collision and reconstructs a continuous pre-impact window to compare simulator ground truth against the policy-visible nearby-vehicle slots and LiDAR sectors.
- **Key behavior:**
  - Uses simulator object identity only for diagnostics, not as a policy feature.
  - Verifies slot encoding by comparing expected normalized relative position/velocity against the observation values.
  - Records ego speed, steering, throttle/brake, front/front-left/front-right LiDAR minima, target relative state, slot coverage, and pre-impact summaries.
  - Writes continuous trace/summary CSV/JSON files into the run.
- **Caution:** Privileged simulator object identity here is diagnostic-only and must not be confused with policy-visible input.
- **Top-level functions:** `relative_state`, `collision_vehicles`, `expected_slot_values`, `make_snapshot`, `write_csv`, `main`
- **CLI flags:** `--checkpoint`, `--run`

### `agent_a\archive_debug_helpers\compare_smooth_v1.py`
- **Status:** HISTORICAL OFFLINE COMPARISON
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `c46f2cd6b4e5346972204c5aa330f3d92e644106a6a5f0fd34ee044d3469ba78` (203 lines; 5,014 bytes)
- **Purpose:** Compares existing failure-analysis telemetry from one clean Agent A run and one smooth-reward-v1 run.
- **Key behavior:**
  - Hard-coded runs: `a_whitefix_clean_500k_s4` and `a_whitefix_smooth_v1_500k_s4`.
  - Summarizes lateral error, heading error, off-road timing relative to reference-lane changes, and related geometry metrics.
  - Does not run MetaDrive or train.
- **Top-level functions:** `latest_analysis`, `read_csv`, `f`, `b`, `summarize_steps`

### `agent_a\archive_debug_helpers\diagnose_seed.py`
- **Status:** HISTORICAL/UTILITY SINGLE-SEED MICROSCOPE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `712b82b0c8916a397d3bb6bb8ef3d50481f762c0b2f6ea4fb74780ad78d54b93` (434 lines; 13,367 bytes)
- **Purpose:** Step-by-step diagnostic comparing a saved Agent A policy with MetaDrive’s built-in expert on one validation seed.
- **Key behavior:**
  - Records steering/throttle, speed, lateral position, lane/reference-lane identities, 10 navigation values, reward/termination data, and checks whether observation navigation equals MetaDrive internal navigation.
  - Optional `--replay-validation-history` replays earlier validation seeds with Agent A before the target episode to reproduce sequential environment history.
  - For the expert comparison in replay mode, prior episodes are also driven by Agent A so only the target controller changes.
- **Module docstring:** Step-by-step navigation diagnostic for Agent A versus MetaDrive's expert. Use --replay-validation-history to reproduce the same sequential validation history used by evaluate_agent.py / failure_analysis.py before recording the target seed.
- **Top-level functions:** `safe_lane_index`, `reference_lane_indices`, `get_lateral_position`, `termination_reason`, `replay_validation_history`, `run_controller`, `main`
- **CLI flags:** `--checkpoint`, `--replay-validation-history`, `--run`, `--seed`

### `agent_a\archive_debug_helpers\evaluate_confirmation.py`
- **Status:** HISTORICAL EXTRA-SEED CONFIRMATION EVALUATOR
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `204fe80165462c2dea9128777e890dcb84c16528481df8a8a6d9cbf57890bdbb` (152 lines; 4,839 bytes)
- **Purpose:** Evaluates a checkpoint on “fresh confirmation” seeds starting at 1050 while explicitly staying below reserved final-test seed 2000.
- **Key behavior:**
  - Default confirmation range starts at 1050 for 200 episodes.
  - Copies evaluator/config source and records standard episode/summary files.
- **Cautions:**
  - Uses plain `MetaDriveEnv`, not the later custom `AgentAMetaDriveEnv`.
  - Historical development helper; do not mix its fresh-confirmation population with official validation metrics without stating the population.
- **Module docstring:** Fresh confirmation evaluation. Does not access reserved final-test seeds.
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`, `--start-seed`

### `agent_a\archive_debug_helpers\evaluate_speed_cap.py`
- **Status:** HISTORICAL EVALUATION-ONLY SPEED-CAP DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `d0ac59003c63c22998e113119ea72bc38c7c5fd352d5be39dfae59e8dfed7039` (237 lines; 6,416 bytes)
- **Purpose:** Loads a frozen checkpoint and changes only the evaluation maximum speed to test speed-cap effects.
- **Key behavior:**
  - Explicitly expects the saved historical baseline max speed to be 40 km/h before applying the requested cap.
  - Keeps the official evaluator untouched and writes separate `speed_cap_evaluation` output.
- **Caution:** Predates the final frozen 30 km/h Agent A baseline; its baseline guard makes it inappropriate as-is for the final frozen runs.
- **Module docstring:** Frozen-checkpoint speed-cap diagnostic. Final test scenarios are intentionally inaccessible here.
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--max-speed-kmh`, `--run`

### `agent_a\archive_debug_helpers\failure_analysis.py`
- **Status:** HISTORICAL BUT HIGH-VALUE DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `e3c070e1d570ef83a112b349f7245c27b29bd93c5c3e411fb5fb00ff967b1c1a` (1,805 lines; 48,965 bytes)
- **Purpose:** Population-level “autopsy” for a frozen Agent A checkpoint with detailed policy-visible traffic, LiDAR, lane/reference geometry, actions, and termination telemetry.
- **Key behavior:**
  - Observation layout explicitly documented as `0:19` ego/navigation, `19:35` four nearby-vehicle slots, `35:275` LiDAR.
  - Preserves all 240 pre-action LiDAR values plus sector summaries and decoded nearby-vehicle values.
  - Produces step telemetry, episode summaries, analysis metadata, and a `failure_review.csv` with human interpretation columns intentionally blank.
  - Separates raw/derived evidence from human failure labels.
  - Current archived copy uses `AgentAMetaDriveEnv`.
- **Module docstring:** Population-level failure analysis for a frozen Agent A checkpoint. This tool complements, but does not replace: - evaluate_agent.py -> official scoreboard - diagnose_seed.py -> single-scenario microscope - failure_analysis.py -> validation-set autopsy report Failure Analysis v2 Stage 1 expands policy-visible traffic telemetry while preserving the separation between raw/derived evidence and human failure classification. It does not alter the policy, simulator physics, rewards, actions, or official validation metrics. The generated failure_review.csv leaves failure_category and review_notes blank for manual review.
- **Top-level functions:** `safe_float`, `safe_lane_index`, `safe_lane_type`, `wrap_to_pi`, `reference_lanes`, `reference_lane_indices`, `reference_signature`, `selected_reference_lane`, `current_road_string`, `lane_lateral_position`, `reference_geometry`, `decode_nearby_vehicle_entries`, `lidar_metrics_from_observation`, `with_suffix`, `termination_reason`, `collision_types`, `write_csv`, `analyze_episode`, `make_failure_review_row`, `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`

### `agent_a\archive_debug_helpers\failure_analysis_stage1_validated.py`
- **Status:** HISTORICAL DIAGNOSTIC SNAPSHOT
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `47ea596078f90c1bf06611d785664aebc133462f507bb51228715a6c834036b9` (1,803 lines; 48,880 bytes)
- **Purpose:** Near-identical Stage-1 failure-analysis implementation retained from before switching the diagnostic to the project-specific environment.
- **Key behavior:**
  - Diff against `failure_analysis.py` is essentially the environment construction: this file uses plain `MetaDriveEnv`; current archived `failure_analysis.py` uses `AgentAMetaDriveEnv`.
- **Caution:** Use only to reproduce that historical stage.
- **Module docstring:** Population-level failure analysis for a frozen Agent A checkpoint. This tool complements, but does not replace: - evaluate_agent.py -> official scoreboard - diagnose_seed.py -> single-scenario microscope - failure_analysis.py -> validation-set autopsy report Failure Analysis v2 Stage 1 expands policy-visible traffic telemetry while preserving the separation between raw/derived evidence and human failure classification. It does not alter the policy, simulator physics, rewards, actions, or official validation metrics. The generated failure_review.csv leaves failure_category and review_notes blank for manual review.
- **Top-level functions:** `safe_float`, `safe_lane_index`, `safe_lane_type`, `wrap_to_pi`, `reference_lanes`, `reference_lane_indices`, `reference_signature`, `selected_reference_lane`, `current_road_string`, `lane_lateral_position`, `reference_geometry`, `decode_nearby_vehicle_entries`, `lidar_metrics_from_observation`, `with_suffix`, `termination_reason`, `collision_types`, `write_csv`, `analyze_episode`, `make_failure_review_row`, `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`

### `agent_a\archive_debug_helpers\failure_analysis_v1_backup.py`
- **Status:** HISTORICAL OLDER FAILURE-ANALYSIS BACKUP
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `03e3f1293c5b1ca6b64190545071a9c4e65fc819bb1d3dd65c383a50e5c13412` (1,493 lines; 39,317 bytes)
- **Purpose:** Earlier v1 population failure-analysis implementation with less-expanded nearby-vehicle/LiDAR telemetry than the later Stage-1/v2 code.
- **Key behavior:**
  - Byte-identical to `failure_analysis_v2_working.py` in this snapshot.
- **Byte-identical copies in this snapshot:** `agent_a\archive_debug_helpers\failure_analysis_v2_working.py`
- **Module docstring:** Population-level failure analysis for a frozen Agent A checkpoint. This tool complements, but does not replace: - evaluate_agent.py -> official scoreboard - diagnose_seed.py -> single-scenario microscope - failure_analysis.py -> validation-set autopsy report Failure Analysis v1 intentionally separates raw/derived evidence from human failure classification. The generated failure_review.csv leaves failure_category and review_notes blank for manual review.
- **Top-level functions:** `safe_float`, `safe_lane_index`, `safe_lane_type`, `wrap_to_pi`, `reference_lanes`, `reference_lane_indices`, `reference_signature`, `selected_reference_lane`, `current_road_string`, `lane_lateral_position`, `reference_geometry`, `nearby_vehicle_metrics_from_observation`, `termination_reason`, `collision_types`, `write_csv`, `analyze_episode`, `make_failure_review_row`, `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`

### `agent_a\archive_debug_helpers\failure_analysis_v2_working.py`
- **Status:** HISTORICAL OLDER FAILURE-ANALYSIS WORKING COPY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `03e3f1293c5b1ca6b64190545071a9c4e65fc819bb1d3dd65c383a50e5c13412` (1,493 lines; 39,317 bytes)
- **Purpose:** Working-copy name for the older v1 failure-analysis content.
- **Key behavior:**
  - Byte-identical to `failure_analysis_v1_backup.py`; retained only as historical provenance.
- **Byte-identical copies in this snapshot:** `agent_a\archive_debug_helpers\failure_analysis_v1_backup.py`
- **Module docstring:** Population-level failure analysis for a frozen Agent A checkpoint. This tool complements, but does not replace: - evaluate_agent.py -> official scoreboard - diagnose_seed.py -> single-scenario microscope - failure_analysis.py -> validation-set autopsy report Failure Analysis v1 intentionally separates raw/derived evidence from human failure classification. The generated failure_review.csv leaves failure_category and review_notes blank for manual review.
- **Top-level functions:** `safe_float`, `safe_lane_index`, `safe_lane_type`, `wrap_to_pi`, `reference_lanes`, `reference_lane_indices`, `reference_signature`, `selected_reference_lane`, `current_road_string`, `lane_lateral_position`, `reference_geometry`, `nearby_vehicle_metrics_from_observation`, `termination_reason`, `collision_types`, `write_csv`, `analyze_episode`, `make_failure_review_row`, `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`

### `agent_a\archive_debug_helpers\screen_expert_validation.py`
- **Status:** HISTORICAL EXPERT POPULATION SCREEN
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `85726ae1b5f98c2908c98121b27b9710627e17af780f22ba8cb4e9c94c6ab34f` (296 lines; 8,135 bytes)
- **Purpose:** Runs MetaDrive’s built-in expert across the full validation split associated with an Agent A run and writes a CSV of outcomes and terminal geometry.
- **Key behavior:**
  - Records success, collision/off-road flags, route completion, reward, speed, lane/reference lanes, lateral position, world position, and termination reason.
  - Prints failed expert seeds for follow-up with `diagnose_seed.py`.
- **Caution:** Uses plain `MetaDriveEnv`; comments explicitly frame it as a screen, not the final anomaly diagnosis.
- **Top-level functions:** `termination_reason`, `safe_lane_index`, `reference_lane_indices`, `lateral_position`, `main`
- **CLI flags:** `--run`

### `agent_a\archive_debug_helpers\smoothness_audit.py`
- **Status:** HISTORICAL OFFLINE TELEMETRY ANALYSIS
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `705cceb14590aa5de42427519b56196f5f2fab91c6913c9bccc6c690b8f2335d` (544 lines; 12,375 bytes)
- **Purpose:** Reads existing Agent A failure-analysis telemetry and quantifies lane/heading error and steering smoothness without running MetaDrive or retraining.
- **Key behavior:**
  - Measures lateral/heading behavior, steering magnitude/change, and hard left-right reversals.
  - Diagnostic thresholds are explicitly not training reward definitions.
- **Module docstring:** Quantify steering/lane smoothness from existing Agent A telemetry. This script DOES NOT run MetaDrive and DOES NOT retrain anything. It reads the latest completed failure-analysis telemetry for the final white-fix Agent A models and measures driving quality. Primary questions: - How far from the reference-lane center does Agent A drive? - How misaligned is it with the reference lane? - How large are its steering commands? - How abruptly does steering change? - How often does it make large left/right reversals?
- **Top-level functions:** `read_csv`, `as_float`, `as_bool`, `latest_failure_analysis`, `percentile`, `mean`, `fraction`, `analyze_episode`, `write_csv`, `aggregate`, `main`

### `agent_a\archive_debug_helpers\smooth_reward.py`
- **Status:** HISTORICAL DUPLICATE HELPER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` (268 lines; 6,666 bytes)
- **Purpose:** Archived copy of the lane/heading smooth-reward helper.
- **Key behavior:**
  - Byte-identical to active `agent_a/smooth_reward.py` and `agent_b/smooth_reward.py`.
- **Caution:** Redundant copy retained for historical reproducibility.
- **Byte-identical copies in this snapshot:** `agent_a\smooth_reward.py`; `agent_b\smooth_reward.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\smooth_reward.py`
- **Module docstring:** Lane-position and heading reward shaping for Agent A. This module contains only the smooth-driving reward calculation. It does not modify observations, actions, termination behavior, or PPO. The reference-lane selection intentionally mirrors the validated geometry logic used by failure_analysis.py.
- **Top-level functions:** `wrap_to_pi`, `reference_lanes`, `selected_reference_lane`, `smooth_reward_components`

### `agent_a\archive_debug_helpers\smooth_reward_probe.py`
- **Status:** HISTORICAL OFFLINE REWARD-CALIBRATION PROBE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `68c561ad8329355f0fb7d99504dee42453947b9fb6abe04c79a9ce2e712e26c5` (673 lines; 15,094 bytes)
- **Purpose:** Uses existing telemetry to estimate magnitudes of candidate lane-centering and heading-alignment penalties before training with them.
- **Key behavior:**
  - Does not run MetaDrive and does not train.
  - Tests candidate weights/scales and summarizes resulting component magnitudes.
- **Module docstring:** Offline calibration probe for proposed Agent A smooth-driving rewards. This script DOES NOT run MetaDrive and DOES NOT train anything. It reads the existing failure-analysis telemetry from the four final white-fix Agent A models and estimates the magnitude of candidate: 1. lane-centering penalty 2. heading-alignment penalty The goal is to calibrate sensible reward weights before modifying training.
- **Top-level functions:** `read_csv`, `as_float`, `as_bool`, `mean`, `percentile`, `latest_failure_analysis`, `reward_components`, `write_csv`, `summarize_candidate`, `main`

### `agent_a\archive_debug_helpers\throttle_probe.py`
- **Status:** HISTORICAL ACTION-DISTRIBUTION DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `1110acf485ff3e66474e745cdf19423d278cae5c1bbdb4ee9f15cc5ad14abf48` (151 lines; 3,500 bytes)
- **Purpose:** Runs a frozen Agent A policy across validation episodes and measures the longitudinal action distribution.
- **Key behavior:**
  - Counts full-throttle actions (`>=0.99`), reduced positive actions, braking actions, mean action, and minimum action.
  - Uses `AgentAMetaDriveEnv` and deterministic PPO actions.
- **Top-level functions:** `parse_args`, `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`

### `agent_a\archive_debug_helpers\train_agent_a Backup_AfterCPAFaillure.py`
- **Status:** HISTORICAL TRAINER SNAPSHOT
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `bb267d9f2aa9e901f7b44a3871a077bc1a4e3b2c48f9525a2f913f766ff138b9` (927 lines; 27,727 bytes)
- **Purpose:** Trainer snapshot containing policy-visible CPA traffic-risk reward support but predating later smooth/TTC additions.
- **Key behavior:**
  - Byte-identical to `train_agent_a_original_s2_repro.py` in this snapshot.
- **Caution:** Historical only; use exact source only for reproduction of old runs.
- **Byte-identical copies in this snapshot:** `agent_a\archive_debug_helpers\train_agent_a_original_s2_repro.py`
- **Module docstring:** Clean PPO training. New run folders prevent accidental checkpoint overwrites.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset,_traffic_risk_from_observation,step
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--learning-rate`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--steps`, `--test-split`, `--traffic-risk-distance-m`, `--traffic-risk-horizon-s`, `--traffic-risk-weight`, `--train-split`, `--use-sde`, `--validation-split`

### `agent_a\archive_debug_helpers\train_agent_a_before_risk_reward.py`
- **Status:** HISTORICAL EARLY TRAINER SNAPSHOT
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `9494a98928e140a8938a00602d1974cfd4907bea020f63e9e2eff16dc292f425` (607 lines; 17,922 bytes)
- **Purpose:** Earlier reproducible Agent A trainer before traffic-risk reward logic was added.
- **Key behavior:**
  - Supports common PPO/split/network/gSDE/speed options but has no CPA/TTC/smooth reward controls.
  - Useful for reproducing original early/frozen training provenance.
- **Module docstring:** Clean PPO training. New run folders prevent accidental checkpoint overwrites.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--learning-rate`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--steps`, `--test-split`, `--train-split`, `--use-sde`, `--validation-split`

### `agent_a\archive_debug_helpers\train_agent_a_original_s2_repro.py`
- **Status:** HISTORICAL REPRODUCTION TRAINER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `bb267d9f2aa9e901f7b44a3871a077bc1a4e3b2c48f9525a2f913f766ff138b9` (927 lines; 27,727 bytes)
- **Purpose:** Exact archived trainer used for the seed-2 reproduction investigation described in the Agent A project log.
- **Key behavior:**
  - Byte-identical to `train_agent_a Backup_AfterCPAFaillure.py`.
- **Caution:** Do not substitute for the current trainer unless intentionally reproducing the historical seed-2 investigation.
- **Byte-identical copies in this snapshot:** `agent_a\archive_debug_helpers\train_agent_a Backup_AfterCPAFaillure.py`
- **Module docstring:** Clean PPO training. New run folders prevent accidental checkpoint overwrites.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset,_traffic_risk_from_observation,step
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--learning-rate`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--steps`, `--test-split`, `--traffic-risk-distance-m`, `--traffic-risk-horizon-s`, `--traffic-risk-weight`, `--train-split`, `--use-sde`, `--validation-split`

## 6. Agent B — active source (still the completed raw-LiDAR pilot implementation)

### `agent_b\AgentB_ProjectLog.md`
- **Status:** ACTIVE DOCUMENTATION / HISTORICAL RECORD
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `3cdc1173383fdf73fba1b48cbce29ca62136ee8829dad2a0eaf01350ecf45c2f` (1,013 lines; 31,481 bytes)
- **Purpose:** Chronological Agent B LiDAR-pilot log covering implementation, B10/B20 training, full dropout sweeps, verification, observation ablations, and the lane-state mechanism investigation.
- **Key behavior:**
  - Contains exact five-seed sweep means and mechanism-diagnostic results.
  - Latest source-snapshot log ends with the proposed final mechanism confirmation; the subsequent freeze/cleanup and decision to refine the main dropout to indices 1+2 occurred in the conversation after that content.
- **Caution:** Future AI should append new refined-experiment work rather than rewrite the historical LiDAR findings.

### `agent_b\agent_b_config.py`
- **Status:** ACTIVE LI-DAR-PILOT CONFIG / SHARED HELPERS
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77` (183 lines; 5,807 bytes)
- **Purpose:** Agent B version of the central config/helper module.
- **Key behavior:**
  - Almost identical to Agent A config, but writes to `results/agent_b` and defaults the vehicle speed cap to **30 km/h** to match frozen Agent A effective training speed.
  - Defines the same split, environment, PPO, episode, version, and summary helpers.
- **Caution:** This config belongs to the completed LiDAR-pilot code state. It can seed the refined implementation, but the new experiment should be versioned clearly rather than silently mutating the meaning of old run metadata.
- **Byte-identical copies in this snapshot:** `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_config.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_config.py`
- **Module docstring:** Development configuration, not the frozen research experiment.
- **Top-level functions:** `environment_config`, `run_path`, `versions`, `write_json`, `validate_spaces`, `episode`, `summarize`

### `agent_b\agent_b_env.py`
- **Status:** ACTIVE / EXPERIMENT-CRITICAL
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b` (36 lines; 1,248 bytes)
- **Purpose:** Agent B copy of the corrected project-specific MetaDrive environment.
- **Key behavior:**
  - Same `_is_out_of_road()` semantics as Agent A custom environment; only class name differs.
- **Byte-identical copies in this snapshot:** `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_env.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_env.py`
- **Module docstring:** Project-specific MetaDrive environment behavior.
- **Classes:** `AgentBMetaDriveEnv` methods=_is_out_of_road

### `agent_b\sensor_dropout.py`
- **Status:** ACTIVE LI-DAR-PILOT WRAPPER / HISTORICAL EXPERIMENT DEFINITION
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8` (88 lines; 3,804 bytes)
- **Purpose:** Defines `LidarBurstDropout`, a Gymnasium wrapper that zeroes raw LiDAR observation slice `35:275` during short full-frame outages.
- **Key behavior:**
  - Leaves `0:35` exactly unchanged.
  - Uses a separate NumPy RNG independent of PPO/scenario RNG.
  - Target fraction is the approximate fraction of **policy decisions masked**, not per-step burst-start probability; wrapper analytically converts target fraction to start probability for a specified burst length.
  - Reset ends an active burst but does not reseed the corruption RNG.
  - Terminal observations are not counted/masked because the policy will not act on them.
  - Tracks policy decisions, masked decisions, bursts, and realized masked fraction.
- **Caution:** This is **not** the proposed new lane-state `1+2` dropout. New refined code must implement a different wrapper/name or explicitly revised semantics.
- **Byte-identical copies in this snapshot:** `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\sensor_dropout.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\sensor_dropout.py`
- **Module docstring:** Observation-only full-frame LiDAR outages for the controlled Agent B pilot. The policy sees all non-LiDAR features unchanged. Separate RNG makes these outages independent of PPO initialization and scenario selection. A given seed generates repeatable masks, but simulator determinism is not guaranteed.
- **Classes:** `LidarBurstDropout` methods=__init__,_mask_policy_observation,reset,step,statistics

### `agent_b\test_sensor_dropout.py`
- **Status:** ACTIVE LI-DAR-PILOT PREFLIGHT
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947` (63 lines; 2,335 bytes)
- **Purpose:** No-MetaDrive unit/preflight test for `LidarBurstDropout` using a fake 275-value environment.
- **Key behavior:**
  - Checks zero dropout, full dropout, exact preservation of non-LiDAR `0:35`, full zeroing of `35:275`, dtype/shape, seeded repeatability, terminal/reset handling, and approximate 20% target over 10,000 decisions.
- **Byte-identical copies in this snapshot:** `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\test_sensor_dropout.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\test_sensor_dropout.py`
- **Module docstring:** Quick no-MetaDrive preflight for Agent B LiDAR burst masking.
- **Classes:** `FakeEnv` methods=__init__,reset,step
- **Top-level functions:** `observed_sequence`, `main`

### `agent_b\train_agent_b.py`
- **Status:** ACTIVE LI-DAR-PILOT TRAINER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106` (1,367 lines; 42,464 bytes)
- **Purpose:** Agent B feed-forward PPO trainer derived from Agent A, with independent observation-only raw-LiDAR outages added around the training environment.
- **Key behavior:**
  - Diff from Agent A is intentionally narrow: uses Agent B env/config, wraps the base env with `LidarBurstDropout`, adds dropout CLI/metadata, saves Agent B checkpoint names, and snapshots sensor-dropout source.
  - Controlled B experiment blocks nonzero traffic-risk, TTC, and smooth-driving shaping weights.
  - Default dropout is 20% in bursts of 3 decisions; default independent corruption RNG seed is `1_000_033 + PPO seed`.
  - Training metadata records target and realized dropout statistics.
  - Starts PPO from a fresh initialization; no code path here loads an Agent A/B checkpoint to continue training.
- **Cautions:**
  - This implements the **completed LiDAR pilot**. Do not use its old B10/B20 checkpoints as initialization for the refined lane-state Agent B.
  - For the revised experiment, preserve the rest of this controlled recipe while changing the corruption definition deliberately.
- **Related:** `agent_b\sensor_dropout.py`; `agent_b\agent_b_config.py`; `agent_b\agent_b_env.py`
- **Byte-identical copies in this snapshot:** `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\train_agent_b.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\train_agent_b.py`
- **Module docstring:** Agent B PPO: frozen A recipe with independent observation-only LiDAR outages.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset,_traffic_risk_from_observation,_ttc_risk_from_observation,step
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--dropout-seed`, `--learning-rate`, `--lidar-dropout-burst`, `--lidar-dropout-fraction`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--smooth-heading-scale-deg`, `--smooth-heading-weight`, `--smooth-lane-weight`, `--steps`, `--test-split`, `--traffic-risk-distance-m`, `--traffic-risk-horizon-s`, `--traffic-risk-weight`, `--train-split`, `--ttc-collision-radius-m`, `--ttc-risk-horizon-s`, `--ttc-risk-weight`, `--use-sde`, `--validation-split`

### `agent_b\evaluate_agent_b.py`
- **Status:** ACTIVE LI-DAR-PILOT VALIDATION EVALUATOR
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `737f0fbdb106166db7ec1bcd64fc085c360dc2e37b82fa1bce436abd0a55a6d3` (156 lines; 7,899 bytes)
- **Purpose:** Evaluates a saved Agent B PPO checkpoint on validation scenarios while applying the same raw-LiDAR burst mask at a requested evaluation severity.
- **Key behavior:**
  - Verifies the training run is complete and package versions match.
  - Uses deterministic CPU PPO actions.
  - Per scenario, sets dropout RNG seed to `dropout_seed_base + scenario_seed` so corruption schedules are independent of earlier episode length.
  - Snapshots evaluator/config/env/dropout source into each timestamped evaluation output.
  - Records checkpoint SHA-256, exact mask definition `35:275`, realized decision/mask counts, per-episode CSV, and summary JSON.
- **Caution:** Final-test split is intentionally unavailable. This evaluator is specifically tied to raw-LiDAR dropout semantics.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_agent_b.py`
- **Module docstring:** Evaluate a saved Agent B PPO policy on reserved validation scenarios. Applies the same LiDAR-only full-frame burst mask as training, with a distinct, per-scenario evaluation RNG seed so models see reproducible corruption schedules for as long as they follow the same decision timeline. Final test seeds are intentionally unavailable through this script.
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--dropout-burst`, `--dropout-fraction`, `--dropout-seed-base`, `--episodes`, `--run`

### `agent_b\smooth_reward.py`
- **Status:** ACTIVE SHARED HELPER / DISABLED IN CONTROLLED B
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` (268 lines; 6,666 bytes)
- **Purpose:** Byte-identical copy of Agent A lane/heading reward helper.
- **Key behavior:**
  - Present because the trainer supports the shared code path; controlled Agent B pilot explicitly rejects nonzero shaping weights.
- **Byte-identical copies in this snapshot:** `agent_a\smooth_reward.py`; `agent_a\archive_debug_helpers\smooth_reward.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\smooth_reward.py`
- **Module docstring:** Lane-position and heading reward shaping for Agent A. This module contains only the smooth-driving reward calculation. It does not modify observations, actions, termination behavior, or PPO. The reference-lane selection intentionally mirrors the validated geometry logic used by failure_analysis.py.
- **Top-level functions:** `wrap_to_pi`, `reference_lanes`, `selected_reference_lane`, `smooth_reward_components`

## 7. Archived Agent B LiDAR mechanism diagnostics

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\verify_dropout_pipeline.py`
- **Status:** ARCHIVED DIAGNOSTIC — STAGE 1
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `6f2185cc04828736bec2de60bc10dcfc16859fddd4a8db1e17a36a54a3e2fbdf` (503 lines; 16,706 bytes)
- **Purpose:** Independent audit of the existing Agent B LiDAR evaluation pipeline at 0% and 100% dropout.
- **Key behavior:**
  - Does not train or modify checkpoints.
  - Checks exact raw-versus-policy observation equality/masking, policy-call counters, and computes deterministic action differences when the same raw observation is queried with versus without LiDAR.
  - This is the source behind the conclusion that the mask was correct and LiDAR still influenced B actions.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\verify_dropout_pipeline.py`
- **Module docstring:** Stage-1 audit of the existing Agent B LiDAR-dropout evaluation pipeline. This script does NOT train, modify checkpoints, or touch reserved final-test scenarios. It verifies, using the project's existing LidarBurstDropout wrapper, that: * the policy observation has exactly 275 values; * at 0% dropout, the policy receives the raw observation unchanged; * at 100% dropout, indices 0:35 are unchanged and indices 35:275 are all 0; * the vector inspected by this audit is the exact vector passed to PPO.predict(); * the wrapper's masked-decision counters agree with the number of policy calls; * raw-vs-masked policy action sensitivity is measured on the same simulator state. Run this file from the repository root through: .\.venv\Scripts\python.exe .gent_b erify_dropout_pipeline.py ...
- **Top-level functions:** `sha256_file`, `sha256_array`, `max_abs`, `mean`, `main`
- **CLI flags:** `--checkpoint`, `--dropout-burst`, `--dropout-fraction`, `--dropout-seed-base`, `--episodes`, `--run`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\stage2_reproduce_endpoints.py`
- **Status:** ARCHIVED DIAGNOSTIC — STAGE 2
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `180ff388b3f16a4911387c306b95cfdb6eb62495e3e9ef4ac2088185d651c56f` (130 lines; 9,386 bytes)
- **Purpose:** Freshly reproduces B10/B20 endpoint results at 0% and 100% raw-LiDAR dropout across all five seeds and compares against an original reference CSV.
- **Key behavior:**
  - Runs 20 evaluations total when complete (B10/B20 × 5 seeds × 2 endpoints), each on 50 validation scenarios.
  - Checks checkpoint hashes/metadata and writes aggregate reproducibility outputs.
  - No training and no final-test seeds.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\stage2_reproduce_endpoints.py`
- **Module docstring:** Stage 2: reproduce Agent B endpoint results using the existing evaluator. Runs B10 and B20 training seeds 0..4 at 0% and 100% evaluation dropout, over all 50 validation scenarios. No training or final-test scenarios are used.
- **Top-level functions:** `sha256_file`, `read_json`, `write_json`, `write_csv`, `load_reference`, `preflight`, `run_one`, `main`
- **CLI flags:** `--reference`, `--workers`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_nearby_vehicle_ablation.py`
- **Status:** ARCHIVED DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `c07c1f3865369e47ea6b0a3e2758d8e6fbeddc325c4ca3d2d69dd87a1ede2b90` (96 lines; 5,458 bytes)
- **Purpose:** Evaluation wrapper that zeroes only nearby-vehicle slice `19:35` while preserving `0:19` and raw LiDAR `35:275`.
- **Key behavior:**
  - Optional smoke-audit asserts exact masking semantics at every policy input.
  - Used to test whether the nearby-vehicle block alone explained LiDAR robustness.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_nearby_vehicle_ablation.py`
- **Module docstring:** Evaluate frozen Agent B checkpoints with ONLY nearby-vehicle features removed. Mask: 19:35 = 0.0 Preserved: 0:19 ego/navigation, 35:275 raw LiDAR. Validation-only; no training or checkpoint changes.
- **Classes:** `NearbyVehicleAblation` methods=__init__,_mask,reset,step,audit
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`, `--smoke-audit`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_nearby_vehicle_ablation_batch.py`
- **Status:** ARCHIVED BATCH DRIVER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `d60912fa22c43f8cb59845df10f726726c1324e329c6fdec018fb6a5130cb15b` (55 lines; 4,640 bytes)
- **Purpose:** Runs the nearby-vehicle ablation across B10/B20 seeds 0..4, collecting full validation results in parallel.
- **Key behavior:**
  - Evaluation only; batch counterpart to `evaluate_nearby_vehicle_ablation.py`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_nearby_vehicle_ablation_batch.py`
- **Module docstring:** Full 10-run nearby-vehicle ablation batch.
- **Top-level functions:** `rj`, `wc`, `runone`, `main`
- **CLI flags:** `--workers`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_all_perception_ablation.py`
- **Status:** ARCHIVED DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `17466caf6954beafdc3f54afb9d2cbf10978ade425ddff6ca1e6f22cae6244e2` (241 lines; 7,490 bytes)
- **Purpose:** Zeroes `19:275` (nearby-vehicle slots + raw LiDAR) while retaining `0:19`.
- **Key behavior:**
  - Historical README called this “all perception,” but it **does not** remove simulator-derived ego/lane/navigation state in `0:19`.
  - This diagnostic revealed that B remained functional with only `0:19`, motivating the deeper split.
- **Caution:** Do not describe this condition as a completely blind agent.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_all_perception_ablation.py`
- **Module docstring:** Evaluate frozen Agent B checkpoints with ALL perception features removed. Diagnostic mask: 0:19 ego/navigation unchanged 19:35 nearby-vehicle block set to 0.0 35:275 raw LiDAR set to 0.0 Equivalent mask: 19:275 = 0.0 This is evaluation only. It does not train or modify checkpoints.
- **Classes:** `AllPerceptionAblation` methods=__init__,_mask,reset,step,audit_exactness
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--run`, `--smoke-audit`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_all_perception_ablation_batch.py`
- **Status:** ARCHIVED BATCH DRIVER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `4cc0a183cee95bbed5f12ace3534158ad1e82cf32526eb08f44953ba3a906d00` (191 lines; 6,888 bytes)
- **Purpose:** Runs the `19:275=0` ablation across B10/B20 seeds 0..4 and the full 50-seed validation population.
- **Key behavior:**
  - Evaluation only.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_all_perception_ablation_batch.py`
- **Module docstring:** Run all-perception ablation on frozen B10/B20 seeds 0..4.
- **Top-level functions:** `read_json`, `write_csv`, `run_one`, `main`
- **CLI flags:** `--workers`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs019_split.py`
- **Status:** ARCHIVED DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `cbbae04afc25581bced1d38cbb30602ddcf5104ce33b0c43c8cb0608f3775524` (272 lines; 8,301 bytes)
- **Purpose:** Splits the retained `0:19` block into three controlled masks: ego/lane state only, explicit navigation only, and full zero observation.
- **Key behavior:**
  - `ego_only`: preserve `0:9`, zero `9:275`.
  - `nav_only`: preserve `9:19`, zero `0:9` and `19:275`.
  - `zero_all`: zero `0:275`.
  - Smoke mode audits exact mask semantics.
  - Results showed `0:9` retained roughly 50% success, whereas nav-only and zero-all collapsed.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs019_split.py`
- **Module docstring:** Targeted Agent B diagnostic: determine what inside observation 0:19 keeps the policy functional. Conditions: ego_only: keep 0:9 zero 9:275 nav_only: zero 0:9 keep 9:19 zero 19:275 zero_all: zero 0:275 This is evaluation-only. No training and no checkpoint modification.
- **Classes:** `ObservationSplitAblation` methods=__init__,_mask,reset,step,audit_exactness
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--condition`, `--episodes`, `--run`, `--smoke-audit`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs019_split_batch.py`
- **Status:** ARCHIVED BATCH DRIVER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `6c7c071942822f0c80d4c2daa4c92bf042177ab7e106813b45f73ad5e1322732` (255 lines; 8,891 bytes)
- **Purpose:** Runs all three `0:19` split conditions across B10/B20 seeds 0..4 and full validation.
- **Key behavior:**
  - 30 model-condition evaluations / 1,500 episodes in the full batch.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs019_split_batch.py`
- **Module docstring:** Full Agent B 0:19 split diagnostic across B10/B20 seeds 0..4.
- **Top-level functions:** `read_json`, `write_csv`, `run_one`, `main`
- **CLI flags:** `--workers`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_single_feature.py`
- **Status:** ARCHIVED DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `bf4bba2c815e64d01a1a858853e8ca4de34cf8a0a738b9b813a74d4e6c54ac78` (254 lines; 7,901 bytes)
- **Purpose:** Single-feature sufficiency test for indices 0..8.
- **Key behavior:**
  - Preserves exactly one selected `0:9` feature and zeros every other observation element.
  - Maps the nine indices to semantic labels in source.
  - No individual feature completed a destination in the smoke test; this motivated leave-one-out analysis.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_single_feature.py`
- **Module docstring:** Agent B diagnostic: preserve ONE feature from observation indices 0..8. For condition index_i_only: preserve observation[i] zero every other observation element (0:275) This tests whether any single feature inside 0:9 is sufficient by itself to support the dropout-trained policy. Evaluation only: no training, no checkpoint edits, validation seeds only.
- **Classes:** `SingleFeatureAblation` methods=__init__,_mask,reset,step,audit_exactness
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--keep-index`, `--run`, `--smoke-audit`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_single_feature_batch.py`
- **Status:** ARCHIVED BATCH DRIVER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `7f198ffa9ed45eda8e3b7b3a7b37ea82efe79ffa3547f87c2bcd8d9eb2fefbbd` (246 lines; 8,315 bytes)
- **Purpose:** Full batch launcher for all nine single-feature conditions across B10/B20 and five training seeds.
- **Key behavior:**
  - The project stopped after the smoke sufficiency result rather than relying on this expensive full batch as the main mechanism proof; source remains for reproducibility.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_single_feature_batch.py`
- **Module docstring:** Run all nine single-feature Agent B diagnostics across B10/B20 seeds.
- **Top-level functions:** `read_json`, `write_csv`, `run_one`, `main`
- **CLI flags:** `--workers`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_leave_one_out.py`
- **Status:** ARCHIVED DIAGNOSTIC
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `a73e2f411e3e6fdfea01f5a0f20216c7a50e28bf13bf90b55bd975bab2bed79d` (256 lines; 8,065 bytes)
- **Purpose:** Leave-one-out necessity test inside `0:9`: preserve eight features, zero one selected index, and zero all of `9:275`.
- **Key behavior:**
  - Exact mask audit available in smoke mode.
  - Full results identified index 1 and index 2 as uniquely catastrophic removals under this artificial `0:9` regime.
- **Caution:** “Necessary” should be phrased as necessary **under this diagnostic/frozen-policy ablation**, not a universal claim about all policies or environments.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_leave_one_out.py`
- **Module docstring:** Agent B diagnostic: keep 0:9 except ONE feature, zero everything else. For each leave-out index i in 0..8: preserve 0:9 except i set obs[i] = 0 set 9:275 = 0 This is a necessity diagnostic for the nine ego/lane-state features. Evaluation only: no training, no checkpoint edits, validation seeds only.
- **Classes:** `LeaveOneOutAblation` methods=__init__,_mask,reset,step,audit_exactness
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--episodes`, `--leave-out-index`, `--run`, `--smoke-audit`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_leave_one_out_batch.py`
- **Status:** ARCHIVED BATCH DRIVER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `38ba58d2ca16ea5dc7cf6b2e9fe3ea444d785ff25ccd39f3b2480670c0b88e28` (251 lines; 8,615 bytes)
- **Purpose:** Runs all nine leave-one-out conditions across B10/B20 seeds 0..4 and full validation.
- **Key behavior:**
  - 90 evaluations / 4,500 episodes in the completed full batch.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_leave_one_out_batch.py`
- **Module docstring:** Run all nine 0:9 leave-one-out diagnostics across B10/B20 seeds.
- **Top-level functions:** `read_json`, `write_csv`, `run_one`, `main`
- **CLI flags:** `--workers`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_minimal_lane_features.py`
- **Status:** ARCHIVED DIAGNOSTIC — KEY MECHANISM TEST
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `ff90935e9bdac78a68afbaf41346de3690b2b78f70fdebe8a58c804f35ce2085` (71 lines; 4,741 bytes)
- **Purpose:** Tests compact combinations of lane-state features with every other observation value zero.
- **Key behavior:**
  - Conditions are `keep_1_2`, `keep_1_2_8`, and `keep_0_1_2_8`.
  - Only indices 1+2 reproduced roughly the full `0:9` destination-success behavior: B10 54.0%, B20 53.2% five-seed means.
  - Adding features in these artificial masks degraded performance substantially, illustrating that partial-mask combinations are out-of-distribution for the trained network and zero is not a neutral “feature deletion” in a neural network.
- **Caution:** Do not infer that index 0 or 8 is intrinsically harmful, or that B normally uses only 1+2.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_minimal_lane_features.py`
- **Classes:** `SelectedFeatureAblation` methods=__init__,_mask,reset,step,audit_exactness
- **Top-level functions:** `main`
- **CLI flags:** `--checkpoint`, `--condition`, `--episodes`, `--run`, `--smoke-audit`

### `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_minimal_lane_features_batch.py`
- **Status:** ARCHIVED BATCH DRIVER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `e8aeabf04a22afe0f1130a9c481a14983e8485ff6eaa9420bcf8acecb159104e` (55 lines; 4,851 bytes)
- **Purpose:** Runs the three minimal-lane feature conditions across B10/B20 seeds 0..4 and full validation.
- **Key behavior:**
  - Produced 30 evaluations / 1,500 episodes for the completed mechanism test.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_minimal_lane_features_batch.py`
- **Top-level functions:** `rj`, `wc`, `one`, `main`
- **CLI flags:** `--workers`

## 8. Archived LiDAR pilot helper bundles, PowerShell launchers, and READMEs

The following files were deliberately moved out of the active root/`agent_b` folder during cleanup. They are preserved so old results remain reproducible, but they should not be treated as active code for the revised experiment.

### `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\README_AGENT_B_PILOT.txt`
- **Status:** HISTORICAL INSTALLATION NOTES
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `9ded31fa3eecf2687bba23b9b42b730536e63a7fc299f13ce054d4873d4e7b23` (38 lines; 2,213 bytes)
- **Purpose:** Original instructions for installing/smoke-testing the Agent B full-frame LiDAR outage pilot bundle.
- **Key behavior:**
  - Documents the exact initial intended semantics: only `35:275` zeroed, first 35 untouched, 20% default decision fraction, 3-decision bursts, separate dropout RNG, 30 km/h B speed cap, optional shaping blocked.
  - Warns that the evaluator had not yet been adapted at the time this bundle was first created.

### `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_config.py`
- **Status:** HISTORICAL LEGACY-PACKAGE COPY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77` (183 lines; 5,807 bytes)
- **Purpose:** Original packaged copy of `agent_b_config.py` from the LiDAR-pilot installation bundle.
- **Key behavior:**
  - Byte-identical in this snapshot to active `agent_b\agent_b_config.py`.
- **Caution:** Prefer the active file for reading current LiDAR-pilot source and the frozen source snapshot for immutable provenance.
- **Byte-identical copies in this snapshot:** `agent_b\agent_b_config.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_config.py`
- **Module docstring:** Development configuration, not the frozen research experiment.
- **Top-level functions:** `environment_config`, `run_path`, `versions`, `write_json`, `validate_spaces`, `episode`, `summarize`

### `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_env.py`
- **Status:** HISTORICAL LEGACY-PACKAGE COPY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b` (36 lines; 1,248 bytes)
- **Purpose:** Original packaged copy of `agent_b_env.py` from the LiDAR-pilot installation bundle.
- **Key behavior:**
  - Byte-identical in this snapshot to active `agent_b\agent_b_env.py`.
- **Caution:** Prefer the active file for reading current LiDAR-pilot source and the frozen source snapshot for immutable provenance.
- **Byte-identical copies in this snapshot:** `agent_b\agent_b_env.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_env.py`
- **Module docstring:** Project-specific MetaDrive environment behavior.
- **Classes:** `AgentBMetaDriveEnv` methods=_is_out_of_road

### `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\sensor_dropout.py`
- **Status:** HISTORICAL LEGACY-PACKAGE COPY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8` (88 lines; 3,804 bytes)
- **Purpose:** Original packaged copy of `sensor_dropout.py` from the LiDAR-pilot installation bundle.
- **Key behavior:**
  - Byte-identical in this snapshot to active `agent_b\sensor_dropout.py`.
- **Caution:** Prefer the active file for reading current LiDAR-pilot source and the frozen source snapshot for immutable provenance.
- **Byte-identical copies in this snapshot:** `agent_b\sensor_dropout.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\sensor_dropout.py`
- **Module docstring:** Observation-only full-frame LiDAR outages for the controlled Agent B pilot. The policy sees all non-LiDAR features unchanged. Separate RNG makes these outages independent of PPO initialization and scenario selection. A given seed generates repeatable masks, but simulator determinism is not guaranteed.
- **Classes:** `LidarBurstDropout` methods=__init__,_mask_policy_observation,reset,step,statistics

### `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\test_sensor_dropout.py`
- **Status:** HISTORICAL LEGACY-PACKAGE COPY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947` (63 lines; 2,335 bytes)
- **Purpose:** Original packaged copy of `test_sensor_dropout.py` from the LiDAR-pilot installation bundle.
- **Key behavior:**
  - Byte-identical in this snapshot to active `agent_b\test_sensor_dropout.py`.
- **Caution:** Prefer the active file for reading current LiDAR-pilot source and the frozen source snapshot for immutable provenance.
- **Byte-identical copies in this snapshot:** `agent_b\test_sensor_dropout.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\test_sensor_dropout.py`
- **Module docstring:** Quick no-MetaDrive preflight for Agent B LiDAR burst masking.
- **Classes:** `FakeEnv` methods=__init__,reset,step
- **Top-level functions:** `observed_sequence`, `main`

### `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\train_agent_b.py`
- **Status:** HISTORICAL LEGACY-PACKAGE COPY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106` (1,367 lines; 42,464 bytes)
- **Purpose:** Original packaged copy of `train_agent_b.py` from the LiDAR-pilot installation bundle.
- **Key behavior:**
  - Byte-identical in this snapshot to active `agent_b\train_agent_b.py`.
- **Caution:** Prefer the active file for reading current LiDAR-pilot source and the frozen source snapshot for immutable provenance.
- **Byte-identical copies in this snapshot:** `agent_b\train_agent_b.py`; `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\train_agent_b.py`
- **Module docstring:** Agent B PPO: frozen A recipe with independent observation-only LiDAR outages.
- **Classes:** `ReproducibleMetaDriveEnv` methods=__init__,reset,_traffic_risk_from_observation,_ttc_risk_from_observation,step
- **Top-level functions:** `main`
- **CLI flags:** `--actor-size`, `--critic-size`, `--dropout-seed`, `--learning-rate`, `--lidar-dropout-burst`, `--lidar-dropout-fraction`, `--log-std-init`, `--max-speed-kmh`, `--n-steps`, `--net-size`, `--run`, `--sde-sample-freq`, `--seed`, `--smooth-heading-scale-deg`, `--smooth-heading-weight`, `--smooth-lane-weight`, `--steps`, `--test-split`, `--traffic-risk-distance-m`, `--traffic-risk-horizon-s`, `--traffic-risk-weight`, `--train-split`, `--ttc-collision-radius-m`, `--ttc-risk-horizon-s`, `--ttc-risk-weight`, `--use-sde`, `--validation-split`

### `archive\agent_b_lidar_pilot\legacy_packages\LiDAR_Full_Sweep_0_100\run_lidar_sweep_0_100.ps1`
- **Status:** HISTORICAL BATCH LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `dc4cdcdbdba1155a7c55404a672072e405d9983d8ef7e4ad05d50d415e663358` (209 lines; 8,413 bytes)
- **Purpose:** Runs a fresh **evaluation-only** 0–100% LiDAR-dropout sweep for frozen Agent A and trained Agent B seeds, then builds a combined CSV.
- **Key behavior:**
  - No training.
  - Uses dropout seed base 2000033 and burst length 3.
  - Original completed sweep ID was later recorded as `lidar_sweep_0_100_20260929_220502`.

### `archive\agent_b_lidar_pilot\legacy_packages\LiDAR_Sweep_B_Repair\resume_lidar_sweep_B_and_build_csv.ps1`
- **Status:** HISTORICAL REPAIR/RESUME LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `ef80820babedb2384e830b8be5c167dd0136dc29c29be60182806ead5a7af77a` (180 lines; 7,951 bytes)
- **Purpose:** Repair script for the original `lidar_sweep_0_100_20260929_220502` batch.
- **Key behavior:**
  - Waits for completed Agent A pointer files, reruns missing Agent B 0–100% evaluations with robust output-folder detection, and reconstructs the combined 110-row CSV.
  - No training.

### `archive\agent_b_lidar_pilot\legacy_packages\MetaDrive_AB_Full_Batch\AB_Batch_Instructions.txt`
- **Status:** HISTORICAL BATCH INSTRUCTIONS
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `4a9648a6e46e0c8365d8a9b5531905317afbf432d528d5dfc5d6695a08d0635b` (37 lines; 2,070 bytes)
- **Purpose:** Instructions for the earlier one-launch controlled A/B experiment at evaluation dropout 0/10/20/30%.
- **Key behavior:**
  - Describes preflight safety checks, B20 training seeds, frozen Agent A evaluations, concurrency, output locations, and reserved-test protections.

### `archive\agent_b_lidar_pilot\legacy_packages\MetaDrive_AB_Full_Batch\evaluate_frozen_agent_a_dropout.py`
- **Status:** HISTORICAL FROZEN-A EVALUATOR
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `177172ac3398e295658da6381a89b09c789681054872aac0032b585094607474` (220 lines; 11,232 bytes)
- **Purpose:** Older bundled evaluator for applying Agent B’s raw-LiDAR burst mask to immutable frozen Agent A checkpoints.
- **Key behavior:**
  - Validation seeds only; hashes frozen Agent A models; loads saved frozen metadata; applies identical raw-LiDAR corruption to Agent A at evaluation time.
  - This legacy copy predates a small UTF-16 hash-manifest compatibility fix present in the archived root-helper version.
- **Module docstring:** Evaluate immutable frozen Agent A PPO checkpoints with Agent B's LiDAR dropout. Run ONLY on validation seeds 1000-1049. Every output goes to a separate results folder; no files in frozen/, agent_a/, or existing results are modified.
- **Top-level functions:** `sha256`, `load_meta`, `preflight`, `main`
- **CLI flags:** `--batch-tag`, `--dropout-burst`, `--dropout-fraction`, `--dropout-seed-base`, `--episodes`, `--preflight-only`, `--seed`

### `archive\agent_b_lidar_pilot\legacy_packages\MetaDrive_AB_Full_Batch\launch_ab_complete_batch.ps1`
- **Status:** HISTORICAL TRAIN/EVAL ORCHESTRATOR
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `ec6eca94128374daed54f03c7dc6d21341def44a7d0e92c20fd48ca2e913ac2c` (250 lines; 12,738 bytes)
- **Purpose:** Earlier one-launch PowerShell workflow that trained missing B20 seeds and evaluated frozen Agent A and Agent B at 0/10/20/30% dropout.
- **Key behavior:**
  - Preflights frozen hashes/config/package versions before starting jobs.
  - At most two B trainers plus one A evaluator concurrently.
  - Reused existing B0 when available and did not modify frozen Agent A.

### `archive\agent_b_lidar_pilot\root_helpers\evaluate_frozen_agent_a_dropout.py`
- **Status:** ARCHIVED DIAGNOSTIC / FROZEN-A LI-DAR EVALUATOR
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `21dbdccfb29bc4d5be4cec3532ff0309854ce1e99983eb1de96b6de6cbb5b1ee` (222 lines; 11,373 bytes)
- **Purpose:** Root-helper version of the frozen-Agent-A raw-LiDAR dropout evaluator used for the Agent A curve in the LiDAR sweep.
- **Key behavior:**
  - Same experimental purpose as the legacy bundled copy, plus explicit support for UTF-16 `model_sha256.txt` manifests.
  - This is the historical file behind Agent A’s 59.2→45.2→11.2→1.2→0% collapse as LiDAR evaluation dropout increased.
- **Caution:** Archived because the next experiment should get a new evaluator specifically for the refined lane-state dropout instead of repurposing this LiDAR-specific name/semantics.
- **Module docstring:** Evaluate immutable frozen Agent A PPO checkpoints with Agent B's LiDAR dropout. Run ONLY on validation seeds 1000-1049. Every output goes to a separate results folder; no files in frozen/, agent_a/, or existing results are modified.
- **Top-level functions:** `sha256`, `load_meta`, `preflight`, `main`
- **CLI flags:** `--batch-tag`, `--dropout-burst`, `--dropout-fraction`, `--dropout-seed-base`, `--episodes`, `--preflight-only`, `--seed`

### `archive\agent_b_lidar_pilot\root_helpers\README_All_Perception_Ablation.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `328e9efd0ac552d8926cc2e4d0964621d7537af6b5fde53a8b7ee2009cf1beda` (65 lines; 1,331 bytes)
- **Purpose:** Instructions and semantics for the `19:275=0` evaluation-only ablation.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Minimal_Lane_Features.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `d71f3d77b79999121e690790775c681ffb716564aa90e7331888b6d84037c084` (25 lines; 678 bytes)
- **Purpose:** Instructions for the key minimal-feature conditions `1+2`, `1+2+8`, and `0+1+2+8`.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Nearby_Vehicle_Ablation.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `1e99ae22e793feb7f08dc6622a077af0212747b9b0c28a8fe7e2f9297ecace09` (44 lines; 943 bytes)
- **Purpose:** Instructions for the `19:35=0` nearby-vehicle ablation.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Obs019_Split_Diagnostic.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `073c846286f71954d54561f2ca1a26ca3dabd528868e906655b006b04d3634df` (93 lines; 1,923 bytes)
- **Purpose:** Detailed hypothesis/conditions for `ego_only`, `nav_only`, and `zero_all` split of `0:19`.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Obs0_9_Individual_Diagnostic.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `eaaaff808a90c57bbe8d6c6210ef9d6657e8b52324f94c5d82641757e70ce69a` (76 lines; 1,996 bytes)
- **Purpose:** Index map and instructions for one-feature-at-a-time sufficiency testing within `0:9`.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Obs0_9_LeaveOneOut.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `0cb97051d416158789cc54697913cc90b538c5a2e31f874e553be1a37c954572` (76 lines; 1,737 bytes)
- **Purpose:** Index map, reference values, and instructions for leave-one-out necessity testing within `0:9`.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Stage2.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `dd42f9a703b1fe4cf7fb9b33f6a01a7ef7598211b61a15ab2425e35699bd09c9` (42 lines; 1,301 bytes)
- **Purpose:** Instructions for independent 0%/100% endpoint reproduction across B10/B20 seeds.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\README_Verification_Stage1.md`
- **Status:** ARCHIVED DIAGNOSTIC README
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `134c074db61cc2aaa38435c954b74f2be287966750df2df527d755cde83775c9` (43 lines; 1,490 bytes)
- **Purpose:** Instructions and invariants for direct dropout-pipeline verification.
- **Key behavior:**
  - Preserved with the historical helper code; useful for understanding intended experiment semantics and runtime/batch scope.

### `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_full.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `a55cf3dcbb55c5f562ad275722211c628d748f7ad7084c16e115d20eb15c37ee` (20 lines; 564 bytes)
- **Purpose:** Launches the full B10/B20 `19:275=0` batch through the Python batch driver.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_full.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_smoke.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `1fdcd6075363b939faab30aad4aba8aea5dadaa906eaf226d41fa6d2383073ec` (36 lines; 845 bytes)
- **Purpose:** Runs a small smoke/audit of the `19:275=0` condition before the full batch.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_smoke.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_b10_full_experiment.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `e3fa9ffea95e7d5332f6fd5189b381c76f9648bc698acdc6a56e4d952768c07b` (424 lines; 16,021 bytes)
- **Purpose:** Trains five independent B10 (10% raw-LiDAR dropout) policies and evaluates them from 0 to 100% dropout, then combines with the existing A0/B20 sweep.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.

### `archive\agent_b_lidar_pilot\root_helpers\run_dropout_verification_stage1.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `bbc5c9a106b01bb38ab77533a929f1b104ff23ad089fcd4a377a9c92f1c78321` (52 lines; 1,538 bytes)
- **Purpose:** Launches Stage-1 exact-mask/action-sensitivity audits for B10/B20 seed 0 at 0% and 100% dropout.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.

### `archive\agent_b_lidar_pilot\root_helpers\run_dropout_verification_stage2.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `a5dcf783339f39d2bb6d9093f941fada3f9196d51022a96484105a35eaaed2b4` (29 lines; 1,050 bytes)
- **Purpose:** Launches Stage-2 endpoint reproduction across B10/B20 seeds with parallel workers.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.

### `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_full.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `4e2901d1e752803154bc8e04a756405c7be3bdda996a95afeb5f2ba457c2782b` (9 lines; 463 bytes)
- **Purpose:** Launches the full minimal-lane feature batch.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_full.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_smoke.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `d882ff6f3b6c7c98e97990823d5ec427da170415b2ecdb936bd54a5927d885c6` (20 lines; 807 bytes)
- **Purpose:** Runs smoke/audit evaluations for the three minimal-lane feature conditions.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_smoke.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_full.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `2b483e23c4881148b071e13da2291b66e8e19bc3227ee432a7f0028af89382bb` (11 lines; 478 bytes)
- **Purpose:** Launches full nearby-vehicle-block ablation across all B10/B20 seeds.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_full.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_smoke.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `71b8a420a723b975062e7f66b91eae50d18e78976da2efc3b5833cf10a1b6335` (17 lines; 755 bytes)
- **Purpose:** Runs small exact-mask smoke test for nearby-vehicle ablation.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_smoke.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_full.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `23a19a6018826b57061b1b048efbcef6bfbad2d55185287dd16dafd78cefff42` (21 lines; 605 bytes)
- **Purpose:** Launches the full `ego_only`/`nav_only`/`zero_all` split batch.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_full.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_smoke.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `dc7e90f1a07112c3c4c1718adb9da952a283aa46d3a5a40d01e16ab61abec2b1` (52 lines; 1,342 bytes)
- **Purpose:** Smoke/audits the `0:19` split conditions.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_smoke.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_full.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `edc883445ce805ab375acc6c09f4ab02eef17e398f616e364599ce813ff4d008` (21 lines; 639 bytes)
- **Purpose:** Launches the expensive full single-feature `0:9` batch.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_full.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_smoke.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `5096b0cbdccf31ea80bcb70ffd8edc29b5f7c792862105d28248c74dd85823c6` (42 lines; 1,164 bytes)
- **Purpose:** Runs the completed single-feature sufficiency smoke test.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_smoke.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_full.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `51a87a25c1186ad8da3cbe369ce3a46361504656c2788c8e028637096b63edc9` (21 lines; 629 bytes)
- **Purpose:** Launches the completed full leave-one-out batch.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_full.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_smoke.ps1`
- **Status:** ARCHIVED POWERSHELL LAUNCHER
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `3cee08f9fc4ecbc9e80494b1486a02fcf4421952684681d548dd2fe5d6f42431` (42 lines; 1,186 bytes)
- **Purpose:** Runs exact-mask leave-one-out smoke tests before full execution.
- **Key behavior:**
  - Historical orchestration only; corresponding Python diagnostic source is under `archive/agent_b_lidar_pilot/agent_b_diagnostics/`.
- **Byte-identical copies in this snapshot:** `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_smoke.ps1`

### `archive\agent_b_lidar_pilot\root_helpers\stage2_reference_original.csv`
- **Status:** ARCHIVED REFERENCE DATA
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `499f24659a35226ef0939cfa9f809b52fc8f6675cc52cdabdebfe92859bcefc3` (22 lines; 2,289 bytes)
- **Purpose:** Reference endpoint rows extracted from the original completed master sweep for Stage-2 reproduction comparison.
- **Key behavior:**
  - Used by `stage2_reproduce_endpoints.py` to compare fresh 0%/100% reruns to the original endpoint measurements.

## 9. Baselines, smoke tests, and general MetaDrive tools

### `baselines\eval_expert.py`
- **Status:** HISTORICAL BASELINE SCRIPT
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `0ec3ce9e0a1d52abe8f9fe40ab04b4e16efc8fba5e213d6980faafebafa9c55f` (109 lines; 3,097 bytes)
- **Purpose:** Runs MetaDrive’s built-in expert over 100 seeds and writes `expert_eval_map3_traffic010.csv`.
- **Key behavior:**
  - Uses map 3, traffic density .10, seeds 0..99, horizon 3000.
  - This is a generic expert baseline and does not inherit the complete final Agent A environment configuration.
- **Caution:** Do not use this script as-is for a tightly controlled same-environment Agent A/B comparison; it has a different horizon/config from final agents.

### `baselines\expert_eval_map3_traffic010.csv`
- **Status:** REFERENCE DATA
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `6a03a6afaf51320567da716d56229d824fb6df588f696f1cbe91094401b3eb5d` (102 lines; 5,538 bytes)
- **Purpose:** CSV produced by the generic built-in-expert baseline run.
- **Key behavior:**
  - Population corresponds to the baseline script’s seeds/config, not necessarily the final Agent A validation population.

### `smoke_tests\ppo_smoke.py`
- **Status:** UTILITY / EARLY INTEGRATION SMOKE TEST
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `2c11dc7091fd96f3c88cbd9701920a07a9dd1f12baa69328738db41d703a31f9` (42 lines; 774 bytes)
- **Purpose:** Minimal SB3 PPO-on-MetaDrive training smoke test.
- **Key behavior:**
  - Creates plain MetaDriveEnv, trains MlpPolicy PPO for 4096 timesteps on CPU, prints elapsed/FPS, and saves `ppo_smoke`.
  - Useful only for environment/library sanity, not research metrics.

### `tools\demo_live.py`
- **Status:** UTILITY / HISTORICAL PRESENTATION DEMO
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `6e6a2ffc9e527e4d96b963158b18741be8497c80990471fde5772cf4248e23f9` (108 lines; 3,379 bytes)
- **Purpose:** Renders the MetaDrive built-in expert on a hard-coded success/failure seed sequence and prints periodic speed/action/reward/route/LiDAR summaries.
- **Key behavior:**
  - Uses horizon 3000 and plain MetaDrive expert; presentation-oriented, not final Agent A/B evaluation.

### `tools\inspect_live.py`
- **Status:** UTILITY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `9ded5c8e564e205468e27254fb9111812c6115cb9e5139576d8b19ac8f97b08e` (61 lines; 1,633 bytes)
- **Purpose:** Renders one hard-coded MetaDrive expert seed (80) and periodically prints action/reward/route/min-LiDAR telemetry.
- **Key behavior:**
  - Exploratory live inspection only.

### `tools\inspect_metadrive_state.py`
- **Status:** UTILITY / OBSERVATION FORENSICS
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `4267b604d72fabf261fb096969273a3d7247e3323c85a9a1c5d8ff327d7fa50a` (68 lines; 2,241 bytes)
- **Purpose:** Compares the policy observation against simulator ground-truth ego and nearby traffic state after a few neutral actions.
- **Key behavior:**
  - Useful for understanding what MetaDrive exposes versus privileged simulator object state; not a training/evaluation script.

### `tools\inspect_observation_layout.py`
- **Status:** UTILITY / OBSERVATION-LAYOUT PROBE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `c76008e379ef1cdf39d32d81f9e508661ff38e003757617b808c614379c18a05` (51 lines; 1,316 bytes)
- **Purpose:** Prints the 275-value observation partition: `0:19` state/navigation, `19:35` four nearby-vehicle blocks, and `35:` LiDAR.
- **Key behavior:**
  - Early direct probe that informed later diagnostic code.

### `tools\play_metadrive.py`
- **Status:** UTILITY / MANUAL PLAY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `a62bb1f6e00a8e73c5ab3b65126961db990c997e53b7d09261268edfa8ce03d4` (20 lines; 420 bytes)
- **Purpose:** Minimal manual-control MetaDrive loop with rendering.
- **Key behavior:**
  - Resets episodes on termination; not tied to Agent A/B research protocol.

### `tools\replay_seed.py`
- **Status:** UTILITY / BUILT-IN EXPERT REPLAY
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `73f9a360ae54648b973ac3aa63c51e0e99867c60b32c7fbbea41594163b25662` (41 lines; 1,075 bytes)
- **Purpose:** Renders MetaDrive’s built-in expert on a requested seed and prints the terminal result.
- **Key behavior:**
  - Generic expert replay; horizon 3000, not the final controlled Agent A environment.

## 10. Frozen experimental evidence and provenance

### `frozen\agent_a_v1\model_sha256.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `8ddea986dbd7db17e973cfa074237f0f6cf473701e2c44e45f936683eda01485` (6 lines; 892 bytes)
- **Purpose:** SHA-256 manifest for the five original frozen Agent A final checkpoints.
- **Key behavior:**
  - File is UTF-16 in this snapshot; historical evaluator was patched to decode it correctly.
  - Use this to detect accidental model replacement.

### `frozen\agent_a_v1\repeat_verify_20260927_204422.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `be62db8a25d7efa0b30e212553aad182d0bfc1be2f0ef9f299fdd85d481318a0` (49 lines; 1,806 bytes)
- **Purpose:** PowerShell transcript from repeat evaluation of the original frozen Agent A checkpoints.
- **Key behavior:**
  - Documents repeat evaluation, not fresh retraining.

### `frozen\agent_a_v1\representative\run.json`
- **Status:** CANONICAL-FROZEN REPRESENTATIVE METADATA
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `ba4bd2427a96a0c876aaf14c908f6d29362783d5ebe44b0207547564cdd902b4` (142 lines; 4,477 bytes)
- **Purpose:** Run metadata for the representative frozen Agent A seed-4 checkpoint.
- **Key behavior:**
  - Records effective **30 km/h** speed cap, 500/50/100 split, exact PPO config, software versions, optional shaping disabled, actual 2,007,040 steps, and run Git state.
  - This metadata is stronger evidence for final Agent A effective configuration than the current development default in `agent_a_config.py`.

### `frozen\agent_b_lidar_pilot\README_FREEZE.txt`
- **Status:** CANONICAL-FROZEN DOCUMENTATION
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `28dbee5d08cd2714331397e9f6b73a732ae38daccf0735e2205ed1f7c3eabe77` (56 lines; 1,789 bytes)
- **Purpose:** Freeze manifest/readme declaring the completed B10/B20 raw-LiDAR pilot immutable and unsuitable as initialization for the refined lane-state experiment.
- **Key behavior:**
  - Lists all ten frozen training run names and copied diagnostic directories.
  - States raw LiDAR `35:275`, nominal 10%/20%, burst length 3.

### `frozen\agent_b_lidar_pilot\provenance\checkpoint_sha256.csv`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `bb00e539ae11e34b6495fbf34e4277348d10df98fc236a97dfcbee35dbe2a597` (12 lines; 1,521 bytes)
- **Purpose:** Full SHA-256 hashes and relative paths for all ten B10/B20 final checkpoints.
- **Key behavior:**
  - Authoritative integrity record for the completed LiDAR pilot.

### `frozen\agent_b_lidar_pilot\provenance\manifest_sha256.csv`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `95923c75faea171bcb7c62e4dc4e266d152d5a86a474dbb2bb0168d4e6e60f5e` (3,985 lines; 663,924 bytes)
- **Purpose:** SHA-256/size manifest for the frozen LiDAR-pilot file tree (excluding the manifest itself/checksum file by freeze design).
- **Key behavior:**
  - Use to verify archived experimental evidence has not changed.

### `frozen\agent_b_lidar_pilot\provenance\manifest_sha256.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `0c5bcea74b4769a35c1d6becf2b992bafcdf322b28f375a0c0f8896172645d9a` (2 lines; 66 bytes)
- **Purpose:** SHA-256 checksum of `manifest_sha256.csv` itself.
- **Key behavior:**
  - Lets a future audit verify the manifest before trusting its individual file hashes.

### `frozen\agent_b_lidar_pilot\provenance\git_head.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `960a4c4bf6b139dd5964f26e394db8154a79652c218610596402f6028f3814d8` (2 lines; 42 bytes)
- **Purpose:** Git HEAD captured when the LiDAR pilot was frozen.
- **Key behavior:**
  - Recorded commit: `d073ba9adad767b82e06e9fe624079e9c4b8c106`.

### `frozen\agent_b_lidar_pilot\provenance\git_last_commit.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `1a980371d82d2ea22e31339b07466d6305f01e39bc6a9f0a3f3171ac3daee194` (2 lines; 97 bytes)
- **Purpose:** Human-readable last-commit line captured at freeze time.
- **Key behavior:**
  - Use together with `git_head.txt`; does not prove the working tree was clean.

### `frozen\agent_b_lidar_pilot\provenance\git_status_short.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `8a67d7624ff27968ba308c0c08a1a0f78a82010e133d0c3fd4038f5b9f8b8b5d` (34 lines; 1,108 bytes)
- **Purpose:** Working-tree status at LiDAR-pilot freeze time.
- **Key behavior:**
  - Shows many Agent B/diagnostic files were untracked and `New_Ideas.md` deleted; this is expected historical provenance, not an instruction to recreate that state.

### `frozen\agent_b_lidar_pilot\provenance\pip_freeze.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `47e43f260b54529542eb8478a80de43cfa144b6345e3b3f96ae1e59ef3b3a1a6` (62 lines; 1,144 bytes)
- **Purpose:** Package-environment snapshot from the project virtual environment at freeze time.
- **Key behavior:**
  - Useful if package-level reproducibility is later questioned.

### `frozen\agent_b_lidar_pilot\provenance\python_version.txt`
- **Status:** CANONICAL-FROZEN PROVENANCE
- **Source confidence:** Verified from source snapshot
- **Snapshot fingerprint:** `54dd674e238db92ba815319c6f6e36428f1c98648acb882d888b2b5ad4ce9ac4` (2 lines; 15 bytes)
- **Purpose:** Python-version snapshot for the LiDAR pilot freeze.
- **Key behavior:**
  - Recorded `Python 3.11.2`.

### Frozen Agent B source snapshot

Everything under `frozen/agent_b_lidar_pilot/source_snapshot/` is an immutable copy of the LiDAR-pilot source/launch code as it existed at freeze time. Most files are byte-identical to the corresponding active or archived copy in this snapshot. **Do not edit frozen copies.** Use them when an exact historical implementation is required.

- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\AgentB_ProjectLog.md` — SHA `3fd8dc1bb961f4068ea9f5ad2b0c5560c3ce5630ced22b01dc9f46363903dcb2`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_config.py` — SHA `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77`; byte-identical to `agent_b\agent_b_config.py`, `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_config.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_env.py` — SHA `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b`; byte-identical to `agent_b\agent_b_env.py`, `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_env.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_agent_b.py` — SHA `737f0fbdb106166db7ec1bcd64fc085c360dc2e37b82fa1bce436abd0a55a6d3`; byte-identical to `agent_b\evaluate_agent_b.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_all_perception_ablation.py` — SHA `17466caf6954beafdc3f54afb9d2cbf10978ade425ddff6ca1e6f22cae6244e2`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_all_perception_ablation.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_minimal_lane_features.py` — SHA `ff90935e9bdac78a68afbaf41346de3690b2b78f70fdebe8a58c804f35ce2085`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_minimal_lane_features.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_nearby_vehicle_ablation.py` — SHA `c07c1f3865369e47ea6b0a3e2758d8e6fbeddc325c4ca3d2d69dd87a1ede2b90`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_nearby_vehicle_ablation.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs019_split.py` — SHA `cbbae04afc25581bced1d38cbb30602ddcf5104ce33b0c43c8cb0608f3775524`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs019_split.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_leave_one_out.py` — SHA `a73e2f411e3e6fdfea01f5a0f20216c7a50e28bf13bf90b55bd975bab2bed79d`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_leave_one_out.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_single_feature.py` — SHA `bf4bba2c815e64d01a1a858853e8ca4de34cf8a0a738b9b813a74d4e6c54ac78`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_single_feature.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_all_perception_ablation_batch.py` — SHA `4cc0a183cee95bbed5f12ace3534158ad1e82cf32526eb08f44953ba3a906d00`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_all_perception_ablation_batch.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_minimal_lane_features_batch.py` — SHA `e8aeabf04a22afe0f1130a9c481a14983e8485ff6eaa9420bcf8acecb159104e`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_minimal_lane_features_batch.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_nearby_vehicle_ablation_batch.py` — SHA `d60912fa22c43f8cb59845df10f726726c1324e329c6fdec018fb6a5130cb15b`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_nearby_vehicle_ablation_batch.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs019_split_batch.py` — SHA `6c7c071942822f0c80d4c2daa4c92bf042177ab7e106813b45f73ad5e1322732`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs019_split_batch.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_leave_one_out_batch.py` — SHA `38ba58d2ca16ea5dc7cf6b2e9fe3ea444d785ff25ccd39f3b2480670c0b88e28`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_leave_one_out_batch.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_single_feature_batch.py` — SHA `7f198ffa9ed45eda8e3b7b3a7b37ea82efe79ffa3547f87c2bcd8d9eb2fefbbd`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_single_feature_batch.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\sensor_dropout.py` — SHA `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8`; byte-identical to `agent_b\sensor_dropout.py`, `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\sensor_dropout.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\smooth_reward.py` — SHA `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06`; byte-identical to `agent_a\smooth_reward.py`, `agent_a\archive_debug_helpers\smooth_reward.py`, `agent_b\smooth_reward.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\stage2_reproduce_endpoints.py` — SHA `180ff388b3f16a4911387c306b95cfdb6eb62495e3e9ef4ac2088185d651c56f`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\stage2_reproduce_endpoints.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\test_sensor_dropout.py` — SHA `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947`; byte-identical to `agent_b\test_sensor_dropout.py`, `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\test_sensor_dropout.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\train_agent_b.py` — SHA `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106`; byte-identical to `agent_b\train_agent_b.py`, `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\train_agent_b.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\verify_dropout_pipeline.py` — SHA `6f2185cc04828736bec2de60bc10dcfc16859fddd4a8db1e17a36a54a3e2fbdf`; byte-identical to `archive\agent_b_lidar_pilot\agent_b_diagnostics\verify_dropout_pipeline.py`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_full.ps1` — SHA `a55cf3dcbb55c5f562ad275722211c628d748f7ad7084c16e115d20eb15c37ee`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_full.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_smoke.ps1` — SHA `1fdcd6075363b939faab30aad4aba8aea5dadaa906eaf226d41fa6d2383073ec`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_smoke.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_full.ps1` — SHA `4e2901d1e752803154bc8e04a756405c7be3bdda996a95afeb5f2ba457c2782b`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_full.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_smoke.ps1` — SHA `d882ff6f3b6c7c98e97990823d5ec427da170415b2ecdb936bd54a5927d885c6`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_smoke.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_full.ps1` — SHA `2b483e23c4881148b071e13da2291b66e8e19bc3227ee432a7f0028af89382bb`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_full.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_smoke.ps1` — SHA `71b8a420a723b975062e7f66b91eae50d18e78976da2efc3b5833cf10a1b6335`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_smoke.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_full.ps1` — SHA `23a19a6018826b57061b1b048efbcef6bfbad2d55185287dd16dafd78cefff42`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_full.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_smoke.ps1` — SHA `dc7e90f1a07112c3c4c1718adb9da952a283aa46d3a5a40d01e16ab61abec2b1`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_smoke.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_full.ps1` — SHA `edc883445ce805ab375acc6c09f4ab02eef17e398f616e364599ce813ff4d008`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_full.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_smoke.ps1` — SHA `5096b0cbdccf31ea80bcb70ffd8edc29b5f7c792862105d28248c74dd85823c6`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_smoke.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_full.ps1` — SHA `51a87a25c1186ad8da3cbe369ce3a46361504656c2788c8e028637096b63edc9`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_full.ps1`.
- `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_smoke.ps1` — SHA `3cee08f9fc4ecbc9e80494b1486a02fcf4421952684681d548dd2fe5d6f42431`; byte-identical to `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_smoke.ps1`.

## 11. Exact byte-duplicate groups

These groups are useful for future AI because they show where multiple filenames are literally the same content rather than merely similar.

- SHA `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06`
  - `agent_a\smooth_reward.py`
  - `agent_a\archive_debug_helpers\smooth_reward.py`
  - `agent_b\smooth_reward.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\smooth_reward.py`
- SHA `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77`
  - `agent_b\agent_b_config.py`
  - `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_config.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_config.py`
- SHA `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b`
  - `agent_b\agent_b_env.py`
  - `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_env.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_env.py`
- SHA `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8`
  - `agent_b\sensor_dropout.py`
  - `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\sensor_dropout.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\sensor_dropout.py`
- SHA `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947`
  - `agent_b\test_sensor_dropout.py`
  - `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\test_sensor_dropout.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\test_sensor_dropout.py`
- SHA `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106`
  - `agent_b\train_agent_b.py`
  - `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\train_agent_b.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\train_agent_b.py`
- SHA `03e3f1293c5b1ca6b64190545071a9c4e65fc819bb1d3dd65c383a50e5c13412`
  - `agent_a\archive_debug_helpers\failure_analysis_v1_backup.py`
  - `agent_a\archive_debug_helpers\failure_analysis_v2_working.py`
- SHA `bb267d9f2aa9e901f7b44a3871a077bc1a4e3b2c48f9525a2f913f766ff138b9`
  - `agent_a\archive_debug_helpers\train_agent_a Backup_AfterCPAFaillure.py`
  - `agent_a\archive_debug_helpers\train_agent_a_original_s2_repro.py`
- SHA `737f0fbdb106166db7ec1bcd64fc085c360dc2e37b82fa1bce436abd0a55a6d3`
  - `agent_b\evaluate_agent_b.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_agent_b.py`
- SHA `17466caf6954beafdc3f54afb9d2cbf10978ade425ddff6ca1e6f22cae6244e2`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_all_perception_ablation.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_all_perception_ablation.py`
- SHA `ff90935e9bdac78a68afbaf41346de3690b2b78f70fdebe8a58c804f35ce2085`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_minimal_lane_features.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_minimal_lane_features.py`
- SHA `c07c1f3865369e47ea6b0a3e2758d8e6fbeddc325c4ca3d2d69dd87a1ede2b90`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_nearby_vehicle_ablation.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_nearby_vehicle_ablation.py`
- SHA `cbbae04afc25581bced1d38cbb30602ddcf5104ce33b0c43c8cb0608f3775524`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs019_split.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs019_split.py`
- SHA `a73e2f411e3e6fdfea01f5a0f20216c7a50e28bf13bf90b55bd975bab2bed79d`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_leave_one_out.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_leave_one_out.py`
- SHA `bf4bba2c815e64d01a1a858853e8ca4de34cf8a0a738b9b813a74d4e6c54ac78`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_single_feature.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_single_feature.py`
- SHA `4cc0a183cee95bbed5f12ace3534158ad1e82cf32526eb08f44953ba3a906d00`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_all_perception_ablation_batch.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_all_perception_ablation_batch.py`
- SHA `e8aeabf04a22afe0f1130a9c481a14983e8485ff6eaa9420bcf8acecb159104e`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_minimal_lane_features_batch.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_minimal_lane_features_batch.py`
- SHA `d60912fa22c43f8cb59845df10f726726c1324e329c6fdec018fb6a5130cb15b`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_nearby_vehicle_ablation_batch.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_nearby_vehicle_ablation_batch.py`
- SHA `6c7c071942822f0c80d4c2daa4c92bf042177ab7e106813b45f73ad5e1322732`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs019_split_batch.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs019_split_batch.py`
- SHA `38ba58d2ca16ea5dc7cf6b2e9fe3ea444d785ff25ccd39f3b2480670c0b88e28`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_leave_one_out_batch.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_leave_one_out_batch.py`
- SHA `7f198ffa9ed45eda8e3b7b3a7b37ea82efe79ffa3547f87c2bcd8d9eb2fefbbd`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_single_feature_batch.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_single_feature_batch.py`
- SHA `180ff388b3f16a4911387c306b95cfdb6eb62495e3e9ef4ac2088185d651c56f`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\stage2_reproduce_endpoints.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\stage2_reproduce_endpoints.py`
- SHA `6f2185cc04828736bec2de60bc10dcfc16859fddd4a8db1e17a36a54a3e2fbdf`
  - `archive\agent_b_lidar_pilot\agent_b_diagnostics\verify_dropout_pipeline.py`
  - `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\verify_dropout_pipeline.py`
- SHA `a55cf3dcbb55c5f562ad275722211c628d748f7ad7084c16e115d20eb15c37ee`
  - `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_full.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_full.ps1`
- SHA `1fdcd6075363b939faab30aad4aba8aea5dadaa906eaf226d41fa6d2383073ec`
  - `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_smoke.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_smoke.ps1`
- SHA `4e2901d1e752803154bc8e04a756405c7be3bdda996a95afeb5f2ba457c2782b`
  - `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_full.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_full.ps1`
- SHA `d882ff6f3b6c7c98e97990823d5ec427da170415b2ecdb936bd54a5927d885c6`
  - `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_smoke.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_smoke.ps1`
- SHA `2b483e23c4881148b071e13da2291b66e8e19bc3227ee432a7f0028af89382bb`
  - `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_full.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_full.ps1`
- SHA `71b8a420a723b975062e7f66b91eae50d18e78976da2efc3b5833cf10a1b6335`
  - `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_smoke.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_smoke.ps1`
- SHA `23a19a6018826b57061b1b048efbcef6bfbad2d55185287dd16dafd78cefff42`
  - `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_full.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_full.ps1`
- SHA `dc7e90f1a07112c3c4c1718adb9da952a283aa46d3a5a40d01e16ab61abec2b1`
  - `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_smoke.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_smoke.ps1`
- SHA `edc883445ce805ab375acc6c09f4ab02eef17e398f616e364599ce813ff4d008`
  - `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_full.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_full.ps1`
- SHA `5096b0cbdccf31ea80bcb70ffd8edc29b5f7c792862105d28248c74dd85823c6`
  - `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_smoke.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_smoke.ps1`
- SHA `51a87a25c1186ad8da3cbe369ce3a46361504656c2788c8e028637096b63edc9`
  - `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_full.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_full.ps1`
- SHA `3cee08f9fc4ecbc9e80494b1486a02fcf4421952684681d548dd2fe5d6f42431`
  - `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_smoke.ps1`
  - `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_smoke.ps1`

## 12. AI operational guardrails

1. **Never use the final-test seeds `2000..2099` for development/tuning.** They remain reserved.
2. **Do not modify `frozen/agent_a_v1` or `frozen/agent_b_lidar_pilot`.** Treat hashes and frozen source as evidence.
3. **Do not continue new Agent B training from B10/B20.** Refined B is intended to start from fresh random initialization with the same clean baseline recipe.
4. **Do not initialize refined B from the trained Agent A checkpoint.** Agent A is a comparator, not a pretrained starting point.
5. **Do not call `19:275=0` “all observation removed.”** `0:19` remains and contains rich simulator-derived lane/navigation state.
6. **Do not call `0:19` sensor-free or navigation-free.** Index 2 depends on current reference-lane navigation, and indices 0/1/8 are simulator-derived road/lane state.
7. **Do not say B ignores LiDAR.** Stage-1 same-observation action queries showed LiDAR removal changed deterministic actions on every audited decision.
8. **Do not treat indices 1+2 as universally sufficient.** They were sufficient for roughly half-success under an artificial frozen-policy ablation of dropout-trained B. The result is strong mechanism evidence but OOD.
9. **Do not infer that adding indices 0 or 8 is inherently harmful.** Partial zero-mask combinations shift network activations and are OOD; those degraded combinations are diagnostic, not causal proof of harmful features.
10. **Current `agent_b` code is LiDAR-specific.** New lane-state dropout should get explicit names/metadata so historical B10/B20 results cannot be confused with refined B.
11. **Use saved run metadata for effective configuration.** Current development config files can differ from historical final-run settings; the 40-vs-30 km/h Agent A default is the clearest example.
12. **When comparing controllers, match environment configuration.** The generic `baselines/eval_expert.py` and several old tools use horizon 3000/plain MetaDriveEnv and are not valid substitutes for the controlled final environment.

## 13. Suggested next-file naming for the refined experiment

This section records the current plan without forcing an implementation. The goal is to prevent overwriting/reinterpreting the LiDAR pilot.

- Keep `agent_b/sensor_dropout.py` as historical LiDAR-pilot code until the new implementation is deliberately created.
- Prefer a new explicit wrapper/module such as `lane_state_dropout.py` with metadata declaring masked indices `[1, 2]`, mask value, burst length, target decision fraction, and independent RNG seed.
- Prefer new run names containing the mask identity, e.g. `b_lane12_burst3_pXX_2m_s0`, rather than reusing `b_lidar_*` names.
- Create a new frozen-Agent-A evaluator for lane-state dropout rather than modifying the archived LiDAR evaluator in place.
- Once the mask/severity is validated and frozen, Agent C should consume the exact same corruption process.

## 14. Complete snapshot inventory

The following inventory is exhaustive for files contained in the uploaded code snapshot. Directory-only ZIP entries are omitted. Hashes let a future AI detect whether a local file still matches this snapshot.

| Path | Type | Lines | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `agent_a\AgentA_ProjectLog.md` | `.md` | 2664 | 102907 | `dd428ec70bbd0af30013d6e814e88629505447eb2dea3577e90a724d065c2089` |
| `agent_a\ReadMeAgentA.md` | `.md` | 9 | 1027 | `b2602b03b3f113eb324da363c5f0398c51775a3268bdf422e1f6c1649ba3827c` |
| `agent_a\agent_a_config.py` | `.py` | 183 | 5764 | `5fe43332ddaa33f758e4291111e581373d925a2236277d6e86809f08aa71ce15` |
| `agent_a\agent_a_env.py` | `.py` | 36 | 1283 | `ae9b5e99c71c927b0f1ca3a88a77d782097965e47b330b851d3de8bbaf1c3d68` |
| `agent_a\archive_debug_helpers\9_18_Morning_Backuptrain_agent_a.py` | `.py` | 1056 | 32109 | `0f58854811c2a28d02e3aed3a8e4b94f5963241aca09c311d22b5acee83fb1c7` |
| `agent_a\archive_debug_helpers\audit_continuous_lines.py` | `.py` | 457 | 14376 | `29524e4eaeb843131eaf933cfbd2b6fa6e83b13cac1966f90ef595f07aedb2bd` |
| `agent_a\archive_debug_helpers\collision_identity_probe.py` | `.py` | 706 | 21914 | `e9f83c7ec1c7e971653b6831b23b8e2748c347eed7387701b8370bb06cbcb25d` |
| `agent_a\archive_debug_helpers\compare_smooth_v1.py` | `.py` | 203 | 5014 | `c46f2cd6b4e5346972204c5aa330f3d92e644106a6a5f0fd34ee044d3469ba78` |
| `agent_a\archive_debug_helpers\diagnose_seed.py` | `.py` | 434 | 13367 | `712b82b0c8916a397d3bb6bb8ef3d50481f762c0b2f6ea4fb74780ad78d54b93` |
| `agent_a\archive_debug_helpers\evaluate_confirmation.py` | `.py` | 152 | 4839 | `204fe80165462c2dea9128777e890dcb84c16528481df8a8a6d9cbf57890bdbb` |
| `agent_a\archive_debug_helpers\evaluate_speed_cap.py` | `.py` | 237 | 6416 | `d0ac59003c63c22998e113119ea72bc38c7c5fd352d5be39dfae59e8dfed7039` |
| `agent_a\archive_debug_helpers\failure_analysis.py` | `.py` | 1805 | 48965 | `e3c070e1d570ef83a112b349f7245c27b29bd93c5c3e411fb5fb00ff967b1c1a` |
| `agent_a\archive_debug_helpers\failure_analysis_stage1_validated.py` | `.py` | 1803 | 48880 | `47ea596078f90c1bf06611d785664aebc133462f507bb51228715a6c834036b9` |
| `agent_a\archive_debug_helpers\failure_analysis_v1_backup.py` | `.py` | 1493 | 39317 | `03e3f1293c5b1ca6b64190545071a9c4e65fc819bb1d3dd65c383a50e5c13412` |
| `agent_a\archive_debug_helpers\failure_analysis_v2_working.py` | `.py` | 1493 | 39317 | `03e3f1293c5b1ca6b64190545071a9c4e65fc819bb1d3dd65c383a50e5c13412` |
| `agent_a\archive_debug_helpers\screen_expert_validation.py` | `.py` | 296 | 8135 | `85726ae1b5f98c2908c98121b27b9710627e17af780f22ba8cb4e9c94c6ab34f` |
| `agent_a\archive_debug_helpers\smooth_reward.py` | `.py` | 268 | 6666 | `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` |
| `agent_a\archive_debug_helpers\smooth_reward_probe.py` | `.py` | 673 | 15094 | `68c561ad8329355f0fb7d99504dee42453947b9fb6abe04c79a9ce2e712e26c5` |
| `agent_a\archive_debug_helpers\smoothness_audit.py` | `.py` | 544 | 12375 | `705cceb14590aa5de42427519b56196f5f2fab91c6913c9bccc6c690b8f2335d` |
| `agent_a\archive_debug_helpers\throttle_probe.py` | `.py` | 151 | 3500 | `1110acf485ff3e66474e745cdf19423d278cae5c1bbdb4ee9f15cc5ad14abf48` |
| `agent_a\archive_debug_helpers\train_agent_a Backup_AfterCPAFaillure.py` | `.py` | 927 | 27727 | `bb267d9f2aa9e901f7b44a3871a077bc1a4e3b2c48f9525a2f913f766ff138b9` |
| `agent_a\archive_debug_helpers\train_agent_a_before_risk_reward.py` | `.py` | 607 | 17922 | `9494a98928e140a8938a00602d1974cfd4907bea020f63e9e2eff16dc292f425` |
| `agent_a\archive_debug_helpers\train_agent_a_original_s2_repro.py` | `.py` | 927 | 27727 | `bb267d9f2aa9e901f7b44a3871a077bc1a4e3b2c48f9525a2f913f766ff138b9` |
| `agent_a\evaluate_agent.py` | `.py` | 83 | 4258 | `c6466a986cb5d2e9674074b64fe3f2fc36c5c50eebbb5c3d0f7d9fa3679cb323` |
| `agent_a\smooth_reward.py` | `.py` | 268 | 6666 | `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` |
| `agent_a\train_agent_a.py` | `.py` | 1311 | 39831 | `b18889ff5aabf0324cda1b766168ccfff79f0b40fff681a3f5c2d3ef5092d8c5` |
| `agent_a\watch_agent.py` | `.py` | 243 | 6540 | `b9b5377ed33e8d1abbf3cd2a5dbd6c7babca186a8442e614db4ffaa736606e34` |
| `agent_a\watch_agent_playlist.py` | `.py` | 139 | 3488 | `d6a372b3512e30d8f906b5260368c8a9f2fa2c2a3f0841263e73a955616b5e74` |
| `agent_a\watch_expert.py` | `.py` | 103 | 2615 | `da2b648a73d58d0bf8c0efec80c551133ecf38d3af90f876c498935b7ea7a4c1` |
| `agent_b\AgentB_ProjectLog.md` | `.md` | 1013 | 31481 | `3cdc1173383fdf73fba1b48cbce29ca62136ee8829dad2a0eaf01350ecf45c2f` |
| `agent_b\agent_b_config.py` | `.py` | 183 | 5807 | `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77` |
| `agent_b\agent_b_env.py` | `.py` | 36 | 1248 | `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b` |
| `agent_b\evaluate_agent_b.py` | `.py` | 156 | 7899 | `737f0fbdb106166db7ec1bcd64fc085c360dc2e37b82fa1bce436abd0a55a6d3` |
| `agent_b\sensor_dropout.py` | `.py` | 88 | 3804 | `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8` |
| `agent_b\smooth_reward.py` | `.py` | 268 | 6666 | `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` |
| `agent_b\test_sensor_dropout.py` | `.py` | 63 | 2335 | `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947` |
| `agent_b\train_agent_b.py` | `.py` | 1367 | 42464 | `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_all_perception_ablation.py` | `.py` | 241 | 7490 | `17466caf6954beafdc3f54afb9d2cbf10978ade425ddff6ca1e6f22cae6244e2` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_minimal_lane_features.py` | `.py` | 71 | 4741 | `ff90935e9bdac78a68afbaf41346de3690b2b78f70fdebe8a58c804f35ce2085` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_nearby_vehicle_ablation.py` | `.py` | 96 | 5458 | `c07c1f3865369e47ea6b0a3e2758d8e6fbeddc325c4ca3d2d69dd87a1ede2b90` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs019_split.py` | `.py` | 272 | 8301 | `cbbae04afc25581bced1d38cbb30602ddcf5104ce33b0c43c8cb0608f3775524` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_leave_one_out.py` | `.py` | 256 | 8065 | `a73e2f411e3e6fdfea01f5a0f20216c7a50e28bf13bf90b55bd975bab2bed79d` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\evaluate_obs0_9_single_feature.py` | `.py` | 254 | 7901 | `bf4bba2c815e64d01a1a858853e8ca4de34cf8a0a738b9b813a74d4e6c54ac78` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_all_perception_ablation_batch.py` | `.py` | 191 | 6888 | `4cc0a183cee95bbed5f12ace3534158ad1e82cf32526eb08f44953ba3a906d00` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_minimal_lane_features_batch.py` | `.py` | 55 | 4851 | `e8aeabf04a22afe0f1130a9c481a14983e8485ff6eaa9420bcf8acecb159104e` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_nearby_vehicle_ablation_batch.py` | `.py` | 55 | 4640 | `d60912fa22c43f8cb59845df10f726726c1324e329c6fdec018fb6a5130cb15b` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs019_split_batch.py` | `.py` | 255 | 8891 | `6c7c071942822f0c80d4c2daa4c92bf042177ab7e106813b45f73ad5e1322732` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_leave_one_out_batch.py` | `.py` | 251 | 8615 | `38ba58d2ca16ea5dc7cf6b2e9fe3ea444d785ff25ccd39f3b2480670c0b88e28` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\run_obs0_9_single_feature_batch.py` | `.py` | 246 | 8315 | `7f198ffa9ed45eda8e3b7b3a7b37ea82efe79ffa3547f87c2bcd8d9eb2fefbbd` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\stage2_reproduce_endpoints.py` | `.py` | 130 | 9386 | `180ff388b3f16a4911387c306b95cfdb6eb62495e3e9ef4ac2088185d651c56f` |
| `archive\agent_b_lidar_pilot\agent_b_diagnostics\verify_dropout_pipeline.py` | `.py` | 503 | 16706 | `6f2185cc04828736bec2de60bc10dcfc16859fddd4a8db1e17a36a54a3e2fbdf` |
| `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\README_AGENT_B_PILOT.txt` | `.txt` | 38 | 2213 | `9ded31fa3eecf2687bba23b9b42b730536e63a7fc299f13ce054d4873d4e7b23` |
| `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_config.py` | `.py` | 183 | 5807 | `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77` |
| `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\agent_b_env.py` | `.py` | 36 | 1248 | `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b` |
| `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\sensor_dropout.py` | `.py` | 88 | 3804 | `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8` |
| `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\test_sensor_dropout.py` | `.py` | 63 | 2335 | `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947` |
| `archive\agent_b_lidar_pilot\legacy_packages\AgentB_LiDAR_Pilot\train_agent_b.py` | `.py` | 1367 | 42464 | `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106` |
| `archive\agent_b_lidar_pilot\legacy_packages\LiDAR_Full_Sweep_0_100\run_lidar_sweep_0_100.ps1` | `.ps1` | 209 | 8413 | `dc4cdcdbdba1155a7c55404a672072e405d9983d8ef7e4ad05d50d415e663358` |
| `archive\agent_b_lidar_pilot\legacy_packages\LiDAR_Sweep_B_Repair\resume_lidar_sweep_B_and_build_csv.ps1` | `.ps1` | 180 | 7951 | `ef80820babedb2384e830b8be5c167dd0136dc29c29be60182806ead5a7af77a` |
| `archive\agent_b_lidar_pilot\legacy_packages\MetaDrive_AB_Full_Batch\AB_Batch_Instructions.txt` | `.txt` | 37 | 2070 | `4a9648a6e46e0c8365d8a9b5531905317afbf432d528d5dfc5d6695a08d0635b` |
| `archive\agent_b_lidar_pilot\legacy_packages\MetaDrive_AB_Full_Batch\evaluate_frozen_agent_a_dropout.py` | `.py` | 220 | 11232 | `177172ac3398e295658da6381a89b09c789681054872aac0032b585094607474` |
| `archive\agent_b_lidar_pilot\legacy_packages\MetaDrive_AB_Full_Batch\launch_ab_complete_batch.ps1` | `.ps1` | 250 | 12738 | `ec6eca94128374daed54f03c7dc6d21341def44a7d0e92c20fd48ca2e913ac2c` |
| `archive\agent_b_lidar_pilot\root_helpers\README_All_Perception_Ablation.md` | `.md` | 65 | 1331 | `328e9efd0ac552d8926cc2e4d0964621d7537af6b5fde53a8b7ee2009cf1beda` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Minimal_Lane_Features.md` | `.md` | 25 | 678 | `d71f3d77b79999121e690790775c681ffb716564aa90e7331888b6d84037c084` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Nearby_Vehicle_Ablation.md` | `.md` | 44 | 943 | `1e99ae22e793feb7f08dc6622a077af0212747b9b0c28a8fe7e2f9297ecace09` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Obs019_Split_Diagnostic.md` | `.md` | 93 | 1923 | `073c846286f71954d54561f2ca1a26ca3dabd528868e906655b006b04d3634df` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Obs0_9_Individual_Diagnostic.md` | `.md` | 76 | 1996 | `eaaaff808a90c57bbe8d6c6210ef9d6657e8b52324f94c5d82641757e70ce69a` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Obs0_9_LeaveOneOut.md` | `.md` | 76 | 1737 | `0cb97051d416158789cc54697913cc90b538c5a2e31f874e553be1a37c954572` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Stage2.md` | `.md` | 42 | 1301 | `dd42f9a703b1fe4cf7fb9b33f6a01a7ef7598211b61a15ab2425e35699bd09c9` |
| `archive\agent_b_lidar_pilot\root_helpers\README_Verification_Stage1.md` | `.md` | 43 | 1490 | `134c074db61cc2aaa38435c954b74f2be287966750df2df527d755cde83775c9` |
| `archive\agent_b_lidar_pilot\root_helpers\evaluate_frozen_agent_a_dropout.py` | `.py` | 222 | 11373 | `21dbdccfb29bc4d5be4cec3532ff0309854ce1e99983eb1de96b6de6cbb5b1ee` |
| `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_full.ps1` | `.ps1` | 20 | 564 | `a55cf3dcbb55c5f562ad275722211c628d748f7ad7084c16e115d20eb15c37ee` |
| `archive\agent_b_lidar_pilot\root_helpers\run_all_perception_ablation_smoke.ps1` | `.ps1` | 36 | 845 | `1fdcd6075363b939faab30aad4aba8aea5dadaa906eaf226d41fa6d2383073ec` |
| `archive\agent_b_lidar_pilot\root_helpers\run_b10_full_experiment.ps1` | `.ps1` | 424 | 16021 | `e3fa9ffea95e7d5332f6fd5189b381c76f9648bc698acdc6a56e4d952768c07b` |
| `archive\agent_b_lidar_pilot\root_helpers\run_dropout_verification_stage1.ps1` | `.ps1` | 52 | 1538 | `bbc5c9a106b01bb38ab77533a929f1b104ff23ad089fcd4a377a9c92f1c78321` |
| `archive\agent_b_lidar_pilot\root_helpers\run_dropout_verification_stage2.ps1` | `.ps1` | 29 | 1050 | `a5dcf783339f39d2bb6d9093f941fada3f9196d51022a96484105a35eaaed2b4` |
| `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_full.ps1` | `.ps1` | 9 | 463 | `4e2901d1e752803154bc8e04a756405c7be3bdda996a95afeb5f2ba457c2782b` |
| `archive\agent_b_lidar_pilot\root_helpers\run_minimal_lane_features_smoke.ps1` | `.ps1` | 20 | 807 | `d882ff6f3b6c7c98e97990823d5ec427da170415b2ecdb936bd54a5927d885c6` |
| `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_full.ps1` | `.ps1` | 11 | 478 | `2b483e23c4881148b071e13da2291b66e8e19bc3227ee432a7f0028af89382bb` |
| `archive\agent_b_lidar_pilot\root_helpers\run_nearby_vehicle_ablation_smoke.ps1` | `.ps1` | 17 | 755 | `71b8a420a723b975062e7f66b91eae50d18e78976da2efc3b5833cf10a1b6335` |
| `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_full.ps1` | `.ps1` | 21 | 605 | `23a19a6018826b57061b1b048efbcef6bfbad2d55185287dd16dafd78cefff42` |
| `archive\agent_b_lidar_pilot\root_helpers\run_obs019_split_smoke.ps1` | `.ps1` | 52 | 1342 | `dc7e90f1a07112c3c4c1718adb9da952a283aa46d3a5a40d01e16ab61abec2b1` |
| `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_full.ps1` | `.ps1` | 21 | 639 | `edc883445ce805ab375acc6c09f4ab02eef17e398f616e364599ce813ff4d008` |
| `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_individual_smoke.ps1` | `.ps1` | 42 | 1164 | `5096b0cbdccf31ea80bcb70ffd8edc29b5f7c792862105d28248c74dd85823c6` |
| `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_full.ps1` | `.ps1` | 21 | 629 | `51a87a25c1186ad8da3cbe369ce3a46361504656c2788c8e028637096b63edc9` |
| `archive\agent_b_lidar_pilot\root_helpers\run_obs0_9_leave_one_out_smoke.ps1` | `.ps1` | 42 | 1186 | `3cee08f9fc4ecbc9e80494b1486a02fcf4421952684681d548dd2fe5d6f42431` |
| `archive\agent_b_lidar_pilot\root_helpers\stage2_reference_original.csv` | `.csv` | 22 | 2289 | `499f24659a35226ef0939cfa9f809b52fc8f6675cc52cdabdebfe92859bcefc3` |
| `baselines\eval_expert.py` | `.py` | 109 | 3097 | `0ec3ce9e0a1d52abe8f9fe40ab04b4e16efc8fba5e213d6980faafebafa9c55f` |
| `baselines\expert_eval_map3_traffic010.csv` | `.csv` | 102 | 5538 | `6a03a6afaf51320567da716d56229d824fb6df588f696f1cbe91094401b3eb5d` |
| `frozen\agent_a_v1\model_sha256.txt` | `.txt` | 6 | 892 | `8ddea986dbd7db17e973cfa074237f0f6cf473701e2c44e45f936683eda01485` |
| `frozen\agent_a_v1\repeat_verify_20260927_204422.txt` | `.txt` | 49 | 1806 | `be62db8a25d7efa0b30e212553aad182d0bfc1be2f0ef9f299fdd85d481318a0` |
| `frozen\agent_a_v1\representative\run.json` | `.json` | 142 | 4477 | `ba4bd2427a96a0c876aaf14c908f6d29362783d5ebe44b0207547564cdd902b4` |
| `frozen\agent_b_lidar_pilot\README_FREEZE.txt` | `.txt` | 56 | 1789 | `28dbee5d08cd2714331397e9f6b73a732ae38daccf0735e2205ed1f7c3eabe77` |
| `frozen\agent_b_lidar_pilot\provenance\checkpoint_sha256.csv` | `.csv` | 12 | 1521 | `bb00e539ae11e34b6495fbf34e4277348d10df98fc236a97dfcbee35dbe2a597` |
| `frozen\agent_b_lidar_pilot\provenance\git_head.txt` | `.txt` | 2 | 42 | `960a4c4bf6b139dd5964f26e394db8154a79652c218610596402f6028f3814d8` |
| `frozen\agent_b_lidar_pilot\provenance\git_last_commit.txt` | `.txt` | 2 | 97 | `1a980371d82d2ea22e31339b07466d6305f01e39bc6a9f0a3f3171ac3daee194` |
| `frozen\agent_b_lidar_pilot\provenance\git_status_short.txt` | `.txt` | 34 | 1108 | `8a67d7624ff27968ba308c0c08a1a0f78a82010e133d0c3fd4038f5b9f8b8b5d` |
| `frozen\agent_b_lidar_pilot\provenance\manifest_sha256.csv` | `.csv` | 3985 | 663924 | `95923c75faea171bcb7c62e4dc4e266d152d5a86a474dbb2bb0168d4e6e60f5e` |
| `frozen\agent_b_lidar_pilot\provenance\manifest_sha256.txt` | `.txt` | 2 | 66 | `0c5bcea74b4769a35c1d6becf2b992bafcdf322b28f375a0c0f8896172645d9a` |
| `frozen\agent_b_lidar_pilot\provenance\pip_freeze.txt` | `.txt` | 62 | 1144 | `47e43f260b54529542eb8478a80de43cfa144b6345e3b3f96ae1e59ef3b3a1a6` |
| `frozen\agent_b_lidar_pilot\provenance\python_version.txt` | `.txt` | 2 | 15 | `54dd674e238db92ba815319c6f6e36428f1c98648acb882d888b2b5ad4ce9ac4` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\AgentB_ProjectLog.md` | `.md` | 1011 | 31479 | `3fd8dc1bb961f4068ea9f5ad2b0c5560c3ce5630ced22b01dc9f46363903dcb2` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_config.py` | `.py` | 183 | 5807 | `27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\agent_b_env.py` | `.py` | 36 | 1248 | `27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_agent_b.py` | `.py` | 156 | 7899 | `737f0fbdb106166db7ec1bcd64fc085c360dc2e37b82fa1bce436abd0a55a6d3` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_all_perception_ablation.py` | `.py` | 241 | 7490 | `17466caf6954beafdc3f54afb9d2cbf10978ade425ddff6ca1e6f22cae6244e2` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_minimal_lane_features.py` | `.py` | 71 | 4741 | `ff90935e9bdac78a68afbaf41346de3690b2b78f70fdebe8a58c804f35ce2085` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_nearby_vehicle_ablation.py` | `.py` | 96 | 5458 | `c07c1f3865369e47ea6b0a3e2758d8e6fbeddc325c4ca3d2d69dd87a1ede2b90` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs019_split.py` | `.py` | 272 | 8301 | `cbbae04afc25581bced1d38cbb30602ddcf5104ce33b0c43c8cb0608f3775524` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_leave_one_out.py` | `.py` | 256 | 8065 | `a73e2f411e3e6fdfea01f5a0f20216c7a50e28bf13bf90b55bd975bab2bed79d` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\evaluate_obs0_9_single_feature.py` | `.py` | 254 | 7901 | `bf4bba2c815e64d01a1a858853e8ca4de34cf8a0a738b9b813a74d4e6c54ac78` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_all_perception_ablation_batch.py` | `.py` | 191 | 6888 | `4cc0a183cee95bbed5f12ace3534158ad1e82cf32526eb08f44953ba3a906d00` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_minimal_lane_features_batch.py` | `.py` | 55 | 4851 | `e8aeabf04a22afe0f1130a9c481a14983e8485ff6eaa9420bcf8acecb159104e` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_nearby_vehicle_ablation_batch.py` | `.py` | 55 | 4640 | `d60912fa22c43f8cb59845df10f726726c1324e329c6fdec018fb6a5130cb15b` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs019_split_batch.py` | `.py` | 255 | 8891 | `6c7c071942822f0c80d4c2daa4c92bf042177ab7e106813b45f73ad5e1322732` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_leave_one_out_batch.py` | `.py` | 251 | 8615 | `38ba58d2ca16ea5dc7cf6b2e9fe3ea444d785ff25ccd39f3b2480670c0b88e28` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\run_obs0_9_single_feature_batch.py` | `.py` | 246 | 8315 | `7f198ffa9ed45eda8e3b7b3a7b37ea82efe79ffa3547f87c2bcd8d9eb2fefbbd` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\sensor_dropout.py` | `.py` | 88 | 3804 | `b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\smooth_reward.py` | `.py` | 268 | 6666 | `932e5568ce7de5b03771ddde51d3669b7883e341a325d14bf353f51054866f06` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\stage2_reproduce_endpoints.py` | `.py` | 130 | 9386 | `180ff388b3f16a4911387c306b95cfdb6eb62495e3e9ef4ac2088185d651c56f` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\test_sensor_dropout.py` | `.py` | 63 | 2335 | `e61fbd8ecf84dc1e8b437a41447b3a990e9db2e00ace049933d0b831b8fc5947` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\train_agent_b.py` | `.py` | 1367 | 42464 | `928ba435927cbae97c72581c076cbc5a023d75ed4a0ebf26fb86266b88bb9106` |
| `frozen\agent_b_lidar_pilot\source_snapshot\agent_b\verify_dropout_pipeline.py` | `.py` | 503 | 16706 | `6f2185cc04828736bec2de60bc10dcfc16859fddd4a8db1e17a36a54a3e2fbdf` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_full.ps1` | `.ps1` | 20 | 564 | `a55cf3dcbb55c5f562ad275722211c628d748f7ad7084c16e115d20eb15c37ee` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_all_perception_ablation_smoke.ps1` | `.ps1` | 36 | 845 | `1fdcd6075363b939faab30aad4aba8aea5dadaa906eaf226d41fa6d2383073ec` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_full.ps1` | `.ps1` | 9 | 463 | `4e2901d1e752803154bc8e04a756405c7be3bdda996a95afeb5f2ba457c2782b` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_minimal_lane_features_smoke.ps1` | `.ps1` | 20 | 807 | `d882ff6f3b6c7c98e97990823d5ec427da170415b2ecdb936bd54a5927d885c6` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_full.ps1` | `.ps1` | 11 | 478 | `2b483e23c4881148b071e13da2291b66e8e19bc3227ee432a7f0028af89382bb` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_nearby_vehicle_ablation_smoke.ps1` | `.ps1` | 17 | 755 | `71b8a420a723b975062e7f66b91eae50d18e78976da2efc3b5833cf10a1b6335` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_full.ps1` | `.ps1` | 21 | 605 | `23a19a6018826b57061b1b048efbcef6bfbad2d55185287dd16dafd78cefff42` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs019_split_smoke.ps1` | `.ps1` | 52 | 1342 | `dc7e90f1a07112c3c4c1718adb9da952a283aa46d3a5a40d01e16ab61abec2b1` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_full.ps1` | `.ps1` | 21 | 639 | `edc883445ce805ab375acc6c09f4ab02eef17e398f616e364599ce813ff4d008` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_individual_smoke.ps1` | `.ps1` | 42 | 1164 | `5096b0cbdccf31ea80bcb70ffd8edc29b5f7c792862105d28248c74dd85823c6` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_full.ps1` | `.ps1` | 21 | 629 | `51a87a25c1186ad8da3cbe369ce3a46361504656c2788c8e028637096b63edc9` |
| `frozen\agent_b_lidar_pilot\source_snapshot\root_scripts\run_obs0_9_leave_one_out_smoke.ps1` | `.ps1` | 42 | 1186 | `3cee08f9fc4ecbc9e80494b1486a02fcf4421952684681d548dd2fe5d6f42431` |
| `smoke_tests\ppo_smoke.py` | `.py` | 42 | 774 | `2c11dc7091fd96f3c88cbd9701920a07a9dd1f12baa69328738db41d703a31f9` |
| `tools\demo_live.py` | `.py` | 108 | 3379 | `6e6a2ffc9e527e4d96b963158b18741be8497c80990471fde5772cf4248e23f9` |
| `tools\inspect_live.py` | `.py` | 61 | 1633 | `9ded5c8e564e205468e27254fb9111812c6115cb9e5139576d8b19ac8f97b08e` |
| `tools\inspect_metadrive_state.py` | `.py` | 68 | 2241 | `4267b604d72fabf261fb096969273a3d7247e3323c85a9a1c5d8ff327d7fa50a` |
| `tools\inspect_observation_layout.py` | `.py` | 51 | 1316 | `c76008e379ef1cdf39d32d81f9e508661ff38e003757617b808c614379c18a05` |
| `tools\play_metadrive.py` | `.py` | 20 | 420 | `a62bb1f6e00a8e73c5ab3b65126961db990c997e53b7d09261268edfa8ce03d4` |
| `tools\replay_seed.py` | `.py` | 41 | 1075 | `73f9a360ae54648b973ac3aa63c51e0e99867c60b32c7fbbea41594163b25662` |

## 15. Compact handoff summary for a future AI

If time/context is limited, read this Rosetta section plus the two project logs. Agent A is a frozen clean five-seed PPO baseline at 59.2% success. The first Agent B experiment trained B10/B20 with intermittent raw LiDAR `35:275` zeroing and unexpectedly found that dropout-trained B remained around mid-50s/low-60s success even at 100% LiDAR removal while clean A collapsed. The masking pipeline was independently verified. Diagnostic ablations showed the fallback lives largely in simulator-derived `0:9` state; indices 1 (right boundary distance) and 2 (reference-lane heading error) are jointly enough for about 53–54% B success under a highly artificial mask, while zeroing all 275 values collapses. The LiDAR pilot is now frozen and archived. The current plan is to validate a refined intermittent dropout that masks indices 1+2, first on frozen A, then train a **freshly initialized** feed-forward B and a **fresh recurrent** C under the same finalized dropout. Do not reuse B10/B20 weights and do not touch final-test seeds.

---

**Generated from source inspection, not filename guessing.** Where historical meaning matters, the document explicitly distinguishes active source, archived diagnostic code, and frozen experimental evidence.

## 16. 2026-10-02 append — refined lane-state Agent B is complete and frozen

> **This section is newer than Sections 1.3, 3, 6, 13, 14, and the compact handoff in Section 15.**
> Those earlier sections accurately describe the repository snapshot taken before the refined experiment was implemented. For current Agent B status, use this section first.

### 16.1 Refined Agent B experiment is no longer just a proposal

The proposed lane-state refinement described earlier in this Rosetta was implemented and completed.

Final refined corruption definition:

- masked observation indices: **`[1, 2]` together**
- index 1: normalized right road-boundary distance
- index 2: normalized heading alignment/error representation relative to the current reference lane
- replacement value: **`0.5`**
- burst length: **3 policy decisions**
- Agent B training target masked fraction: **30%**
- independent corruption RNG
- reset ends an active burst but does not reseed the corruption RNG
- terminal observations are not counted/masked because the policy does not act on them
- feed-forward PPO, freshly initialized; no Agent A or LiDAR-pilot weights were reused

The `0.5` value is an in-range substitution chosen to avoid the strong out-of-distribution confound seen with `-1`. It is **not** a formal missingness flag and should not be described as physically neutral.

### 16.2 Refined source files

The refined lane-state implementation uses the following primary files:

- `agent_b\agent_b_config.py`
- `agent_b\agent_b_env.py`
- `agent_b\train_agent_b_lane_state.py`
- `agent_b\lane_state_dropout.py`
- `agent_b\test_lane_state_dropout.py`
- `agent_b\evaluate_agent_a_lane_state_dropout.py`
- `agent_b\evaluate_agent_b_lane_state.py`
- `agent_b\smooth_reward.py`
- `agent_b\AgentB_ProjectLog.md`

The old raw-LiDAR pilot files are **not** the refined implementation:

- `agent_b\train_agent_b.py`
- `agent_b\evaluate_agent_b.py`
- `agent_b\sensor_dropout.py`
- `agent_b\test_sensor_dropout.py`

Those four LiDAR-specific files are temporarily still present in `agent_b\` only because the historical LiDAR reproducibility rerun is still pending. They remain historical compatibility code and should not be used for new lane-state training.

### 16.3 Refined Agent B training runs

Five independent refined Agent B policies were trained:

- `b_lane12_burst3_p30_2m_s0`
- `b_lane12_burst3_p30_2m_s1`
- `b_lane12_burst3_p30_2m_s2`
- `b_lane12_burst3_p30_2m_s3`
- `b_lane12_burst3_p30_2m_s4`

Common training facts:

- PPO seeds: `0..4`
- training scenarios: `0..499`
- validation scenarios: `1000..1049`
- reserved final test: `2000..2099` — still untouched
- requested steps: `2,000,000`
- actual steps: `2,007,040`
- same controlled environment/PPO recipe as frozen Agent A, except for the lane-state dropout intervention
- optional CPA/TTC/smooth reward shaping remained disabled

### 16.4 Main refined A-vs-B validation results

Primary planned evaluation severities were 0%, 10%, 20%, and 30% paired lane-state dropout.

| Evaluation dropout | Agent A success | Agent B success | Agent A route | Agent B route | Agent A off-road | Agent B off-road |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 59.2% | 55.6% | 85.20% | 82.62% | 6.4% | 6.8% |
| 10% | 57.2% | 58.4% | 83.21% | 82.79% | 10.4% | 8.8% |
| 20% | 54.4% | 53.6% | 80.30% | 81.05% | 18.8% | 14.8% |
| 30% | 44.8% | 53.6% | 73.66% | 79.42% | 29.6% | 16.0% |

At the training-matched 30% evaluation severity, refined B improved destination success by **8.8 percentage points** relative to frozen A and reduced off-road termination from **29.6% to 16.0%**. Clean performance showed a modest tradeoff: 55.6% for B versus 59.2% for A.

Interpretation should remain severity-dependent rather than claiming universal dominance.

### 16.5 Extended 40–100% stress sweep

A later stress sweep evaluated both frozen A and refined B from 40% through 100% paired `[1,2]` masking.

Destination-success means:

| Dropout | A | B |
|---:|---:|---:|
| 40% | 39.2% | 50.8% |
| 50% | 31.2% | 53.2% |
| 60% | 27.6% | 44.4% |
| 70% | 14.8% | 41.6% |
| 80% | 10.8% | 38.8% |
| 90% | 10.0% | 36.4% |
| 100% | 8.8% | 35.6% |

At 100% paired masking:

- A success: **8.8%**
- B success: **35.6%**
- A mean route completion: **32.79%**
- B mean route completion: **64.49%**
- A off-road: **86.8%**
- B off-road: **46.4%**
- A any collision: **88.4%**
- B any collision: **60.8%**

The 100% condition is a harsh out-of-training stress test, not the primary experimental condition. It means indices 1 and 2 are replaced by `0.5` for every policy decision; the other 273 observation values remain live.

### 16.6 Important refined diagnostics

#### Mask-value diagnostic

Frozen Agent A showed strong dependence on replacement value. At 100% paired `[1,2]` masking:

- mask `0.0`: **0% success**, about **9.50% route**, **99.2% off-road**, **100% any collision**
- mask `0.5`: **8.8% success**, **32.79% route**, **86.8% off-road**, **88.4% any collision**

This confirms that the corruption is being applied and that replacement-value semantics materially affect behavior. `0.0` is a real/extreme encoded value, not a generic missingness symbol.

#### Single-index frozen-A diagnostic

At 100% constant `0.5` substitution:

- clean A success: **59.2%**
- mask index 2 only: **50.4%**
- mask index 1 only: **32.8%**
- mask both 1+2: **8.8%**

Under this artificial permanent-ablation diagnostic, index 1 is more influential than index 2 individually, while paired removal is much more damaging than either single removal.

These are diagnostic/OOD results; they should not be generalized into a claim that one signal is universally more important across all policies or normal operating conditions.

### 16.7 Refined Agent B code/models are frozen

The completed refined experiment was frozen on 2026-10-02 under:

`frozen\agent_b_lane12_v1\`

The freeze contains:

- `active_refined_source\`
- `runs\b_lane12_burst3_p30_2m_s0\`
- `runs\b_lane12_burst3_p30_2m_s1\`
- `runs\b_lane12_burst3_p30_2m_s2\`
- `runs\b_lane12_burst3_p30_2m_s3\`
- `runs\b_lane12_burst3_p30_2m_s4\`
- `FREEZE_README.txt`
- `SHA256_MANIFEST.txt`

Each frozen training run contains:

- `run.json`
- `effective_env_config.json`
- `final.zip`
- exact `source\` snapshot with **6 source files**

The SHA-256 manifest contains **53 frozen files**.

Final checkpoint SHA-256 values:

| Seed | SHA-256 |
|---:|---|
| 0 | `76244017DC18548981CCC61D20F4D84F364FB68A3DA189C4E4AFE5F530D3B83F` |
| 1 | `EBA0EFA9318E9557760DA8C01B99E1AE40F73A2D5FF69AD9BEA2BE4140888A65` |
| 2 | `21D581BC4B8A5C44C2261AA96FE7776964DC027455D7CF66C8A385BFC290E0BF` |
| 3 | `A2875C843EB4E691A62DE863DB567B50A00BFDEDA731F3CD95CF629114938DAF` |
| 4 | `D6B1C0A2C520E04A53E2977738B715809442962F505AC9C05A226BCF129715C2` |

Treat `frozen\agent_b_lane12_v1` as immutable experimental evidence. Future reproduction runs must use new run names/output folders and must not modify this freeze.

### 16.8 Lane-state diagnostic/helper cleanup

Post-hoc refined-B helper files were moved out of active `agent_b\` into:

`archive\agent_b_lane12_v1\`

Current archived layout:

```text
archive\agent_b_lane12_v1\
├── SHA256_MANIFEST.txt
├── diagnostics\
│   └── evaluate_agent_a_single_index_dropout.py
├── helpers\
│   └── make_single_index_diagnostic.py
└── smoke\
    └── run_refined_b_smoke.ps1
```

The move was hash-checked, and `agent_b\__pycache__` was deleted because it is regenerated bytecode rather than research provenance.

### 16.9 Current `agent_b\` working-directory state

After cleanup, `agent_b\` contains:

```text
agent_b\
├── AgentB_ProjectLog.md
├── agent_b_config.py
├── agent_b_env.py
├── evaluate_agent_a_lane_state_dropout.py
├── evaluate_agent_b_lane_state.py
├── lane_state_dropout.py
├── smooth_reward.py
├── test_lane_state_dropout.py
├── train_agent_b_lane_state.py
├── evaluate_agent_b.py
├── sensor_dropout.py
├── test_sensor_dropout.py
└── train_agent_b.py
```

The first nine entries are the refined lane-state working set/documentation. The final four are historical raw-LiDAR compatibility files retained temporarily for the pending LiDAR reproducibility rerun.

### 16.10 Historical LiDAR pilot remains preserved

Nothing in the refined freeze/cleanup replaces or deletes the old LiDAR pilot.

The intended conceptual structure is now:

```text
frozen\
├── agent_a_v1\
├── agent_b_lidar_pilot\
└── agent_b_lane12_v1\

archive\
├── agent_b_lidar_pilot\
└── agent_b_lane12_v1\
```

The historical LiDAR pilot remains useful because it documents:

- B10/B20 raw-LiDAR training
- exact mask verification
- the surprising robustness finding
- the diagnostic path that identified lane-state indices 1 and 2
- old checkpoints/source needed for reproducibility

Do not delete or reinterpret that work as part of the refined experiment.

### 16.11 Reproducibility status

Two different reproducibility ideas must remain distinct:

1. **Saved-checkpoint evaluation reproduction**
   - rerun the historical LiDAR endpoint evaluations from the frozen checkpoints
   - pending
   - an archived frozen-Agent-A LiDAR evaluator was moved from the repository root during cleanup and has a root-relative path assumption; use a byte-identical repo-root copy rather than modifying the archived historical source

2. **Fresh-training reproduction**
   - later retrain at least one historical LiDAR condition and one refined `[1,2]` condition with fresh run names
   - compare whether the qualitative/quantitative robustness phenomenon reproduces
   - do not expect bit-identical trained policies
   - do not modify original frozen runs

### 16.12 Current next step

Agent B is scientifically closed enough to proceed toward Agent C after the planned reproducibility checks.

For Agent C:

- use a fresh recurrent PPO/LSTM policy
- use the **same finalized paired `[1,2]` corruption definition**
- mask value `0.5`
- burst length 3 policy decisions
- training target 30%
- preserve the same environment/data splits and controlled PPO recipe as closely as recurrent-PPO implementation permits
- fresh initialization
- do not reuse Agent B weights
- keep final-test seeds `2000..2099` untouched

The primary B-vs-C question remains whether recurrence/memory improves robustness to temporary missing lane-state information when both agents are trained under the same corruption process.

### 16.13 Updated compact handoff

As of 2026-10-02, Agent A is frozen; the historical raw-LiDAR B10/B20 pilot is frozen; and the refined feed-forward Agent B with paired `[1,2]` lane-state dropout is also complete and frozen. Refined B was trained at a 30% masked-decision target with `0.5` replacement and 3-decision bursts across five seeds. On the primary 30% evaluation condition, frozen A achieved 44.8% success and refined B 53.6%, with off-road rates of 29.6% and 16.0% respectively. Extended stress testing showed the robustness gap growing at severe dropout, although 100% masking is an out-of-training diagnostic. The refined implementation and all five final checkpoints are preserved under `frozen/agent_b_lane12_v1`; post-hoc helpers are under `archive/agent_b_lane12_v1`. The old LiDAR files remain temporarily visible in `agent_b\` for pending reproduction work. Final-test seeds remain untouched. The next model-development phase is Agent C using the exact same finalized corruption process with recurrence added.
