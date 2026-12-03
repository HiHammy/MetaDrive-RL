# Agent_C_Project_Log.md — MetaDrive Recurrent PPO / LSTM

**Project:** Texas A&M University — CSCE 642, Deep Reinforcement Learning  
**Repository context:** `C:\Projects\MetaDriveRL` (Windows PowerShell)  
**Owner/team role:** Agent C experimental development, diagnostics, validation and technical results  
**Record consolidated and updated:** November 15, 2026 (US Central; evidence includes November 16 UTC); archival material through November 11 and subsequent experiments through November 15 local time  
**Current scientific status:** **Original experiment complete and frozen; 20-seed exploratory replication and 20-seed LSTM memory-reset evaluation complete; diagnostic root cause unresolved.**  
**Evidence status:** **Validation only**. Reserved final-test scenario IDs **2000–2099 were not evaluated in the supplied project records**.  
**Purpose:** Single Git-ready master record that captures design, implementation, commands, all known experiments (including failures), quantitative outcomes, audit limitations, and next hypothesis.

> **READ THIS FIRST — AUTHORITATIVE STATUS.** The originally uploaded, 891-line append-only Agent C log ended on November 11 and contains historical statements such as “seeds 2–4 pending” or “only seeds 0/1 completed.” Those statements were true when written but are **superseded** by later work. All original fixed-0.5 C seeds **0–19** were ultimately completed; the same is true of B seeds **0–19**. The original log is preserved at the end of this file for traceability, not as an up-to-date to-do list. The course result was sent to teammate Sophie for inclusion in the joint report; this consolidated document is for project completion and version control. **The follow-up 20-seed memory-reset experiment is now complete (4,000 validation episodes); see Section 18 for the observed results and the reversed interpretation.**

## Navigation

1. [Executive outcome and claim boundaries](#1-executive-outcome-and-claim-boundaries)
2. [Research question and experimental matrix](#2-research-question-and-experimental-matrix)
3. [Simulator, observations, masking and reproducibility](#3-simulator-observations-masking-and-reproducibility)
4. [Architecture and PPO configuration](#4-architecture-and-ppo-configuration)
5. [Chronology and training-completion ledger](#5-chronology-and-training-completion-ledger)
6. [Primary original five-seed comparison](#6-primary-original-five-seed-comparison)
7. [Exploratory 20-seed replication and statistical analysis](#7-exploratory-20-seed-replication-and-statistical-analysis)
8. [Checkpoint learning curves](#8-checkpoint-learning-curves)
9. [Mechanism diagnostics](#9-mechanism-diagnostics)
10. [Alternative training and observation experiments](#10-alternative-training-and-observation-experiments)
11. [Explanation ledger: what we know and do not know](#11-explanation-ledger-what-we-know-and-do-not-know)
12. [Validity threats and reporting rules](#12-validity-threats-and-reporting-rules)
13. [20-seed memory-reset test — original pre-execution protocol](#13-memory-reset-test-original-pre-execution-protocol)
14. [Reproduction, local artifact locations and Git checklist](#14-reproduction-local-artifact-locations-and-git-checklist)
15. [Evidence and historical preservation](#15-evidence-and-historical-preservation)
16. [Complete original November 11 append-only project log](#16-complete-original-november-11-append-only-project-log)
17. [Historical experimental-results draft](#17-historical-experimental-results-draft)
18. [Completed 20-seed LSTM memory-reset experiment](#18-completed-20-seed-lstm-memory-reset-experiment)

---

## 1. Executive outcome and claim boundaries

**Primary question:** When road-boundary and heading observations disappear briefly, does an LSTM recurrent policy drive better than feedforward PPO trained with the same missing-data exposure?

**Observed answer:** Not with the implementations and training settings tested. In the **original five-seed final-model comparison**, Agent B (dropout-trained feedforward PPO) averaged **53.6%** destination success, while Agent C (Recurrent PPO + LSTM) averaged **16.8%**. An **exploratory independent-seed expansion** increased both cohorts to 20 trained models: **50.9% B** versus **19.0% C**, a **31.9-percentage-point** validation gap. Each independently trained final model was evaluated on the same 50 validation scenarios; B outperformed C for all 20 *same-numbered* seed labels, although seed 7 was nearly tied (32% vs 30%).

**Why this does not mean “LSTM makes PPO worse”:** B and C differ not only in memory but also parameter count (B 43,845 vs C 191,429), recurrent sequence handling, gradient dynamics and architecture. The experiment tests **the complete trained recipes**, not a capacity-matched ablation isolating the causal effect of memory. PPO and LSTM are compatible in principle. The failure may involve PPO update dynamics, learned recurrent-state behavior, missingness semantics, or some combination. **No single root cause has been proven.**

**Most informative observations:**

- C's learned recurrent state is **used**: retaining versus resetting it changes steering by the second decision of a matched rollout. Two selected intermediate policies benefited from retained state, but the **two selected final** policies drove farther when their recurrent state was reset every decision.
- Replacing lane-state index 1 with `0.5` changes C steering noticeably in fixed-state counterfactuals; index 2 had a much smaller immediate effect in sampled states.
- The 20-seed learning curves show **early poor learning/plateau** for C, not one common catastrophic failure at 1.5 million steps. B kept improving over the same training horizon.
- C recorded notable PPO update metrics, including sampled approximate-KL as high as **0.2642** in one run, without a configured `target_kl` stop. This makes optimization a plausible suspect, **not a demonstrated cause**.
- A separate one-seed random-valued masking pilot developed a functional C checkpoint, then suffered a sharp later degradation. That pilot is **not part of the original 20-seed results**.
- An explicit missingness flag, added in a separate 5-seed pilot, **did not close the observed gap**.

**Scope of claims:** simulated MetaDrive, fixed 30% paired lane-state corruption for B/C, validation scenarios `1000–1049`, full-budget final policies for primary outcomes. Neither an autonomous-driving safety guarantee nor held-out-generalization claim follows.

## 2. Research question and experimental matrix

| Experiment/agent | Policy | Training-time observations | Primary purpose | Analysis status |
|---|---|---|---|---|
| A | Feedforward PPO | Clean, never masked | Establish clean-trained reference | Frozen prior study |
| B | Feedforward PPO | Lane-state indices `[1,2]` replaced with 0.5 in bursts, ~30% decisions | Robustness gained by exposure to missing information | 5 original + 15 exploratory seeds |
| **C** | **RecurrentPPO / MlpLstmPolicy** | **Same intended 30% paired fixed-0.5 mask as B** | **Does recurrent memory add robustness?** | **5 original + 15 exploratory seeds; complete** |
| C-D1 | RecurrentPPO | Same fixed mask; only PPO epochs reduced 10 → 3 | Single-seed optimizer pilot at 614,400 steps | Diagnostic; not main comparison |
| B/C random-mask | PPO / RecurrentPPO | `U[0,1)` pair held throughout each three-decision outage | Different input-corruption semantics | One newly trained seed per agent |
| B/C missingness flag | PPO / RecurrentPPO | Fixed 0.5 mask plus extra binary masked/not-masked input | Can explicit missingness indicator rescue C? | Five **separate** seeds per agent; distinct 276-dimensional policy |

The **course-project original five seed comparison** is distinct from all retrospective diagnostics, the 15-seed expansion, the flagged models, and the separate random-trained models. Do not pool any pilot results into the original five- or 20-seed means.

## 3. Simulator, observations, masking and reproducibility

### 3.1 Core environment

| Item | Recorded setting |
|---|---|
| Simulator | MetaDrive 0.4.3 |
| Scenario/map setting | Map 3, procedural scenario generation |
| Traffic density | 0.10 |
| Episode horizon | 1,000 policy decisions |
| Physics decision repeat | 5 physics frames per policy decision |
| Maximum configured ego speed | 30 km/h |
| Observation | 275-dimensional vector |
| Actions | Two continuous controls: steering, longitudinal throttle/brake |
| Terminations | Destination success; actual road departure; vehicle/object collision as configured; horizon |
| Road-departure correction | Continuous white markings at road stitching do **not** terminate by themselves; true road departure and relevant forbidden markings remain terminal |
| Training scenarios | IDs 0–499, sampled using a separately seeded generator |
| Validation scenarios | IDs 1000–1049, consistently reused for stated comparisons |
| Reserved held-out test | IDs 2000–2099; no evaluation in supplied evidence |
| Normalization | No VecNormalize in frozen B reference; raw environment observations |

The underlying B and C source classes were **not literally identical**. Agent B used `ReproducibleMetaDriveEnv(AgentBMetaDriveEnv)` and Agent C used `AgentCTrainingEnv(AgentBMetaDriveEnv)`; optional B traffic-risk/smoothness shaping weights were zero in the frozen B configuration. Input environment overrides and shared dropout source were audited. A spawn-lane effective-metadata difference was subsequently explained by MetaDrive mutating the active spawn lane when a scenario is reset. This does **not** prove every realized B/C training trajectory was identical, which is neither expected nor required.

### 3.2 Full observation vector

| Indices (inclusive) | Count | Meaning |
|---|---:|---|
| `0–18` | 19 | Ego vehicle / road geometry / navigation |
| `19–34` | 16 | Up to four nearby-vehicle relative position/velocity features |
| `35–274` | 240 | LiDAR rays; nominal 50 m distance range |
| **Total** | **275** | No separate missingness flag in original study |

**Index 1** contains a right road-boundary-distance measurement; **index 2** contains heading difference relative to the reference lane. These exact indices are specific to the audited MetaDrive observation setup; don't treat the names as generic MetaDrive constants across versions.

### 3.3 Original fixed-value paired dropout

The wrapper **does not delete observations or stop the policy from receiving a 275-element vector**. It replaces **both** indices `[1, 2]` with **0.5** together for **three consecutive policy decisions** per outage, aiming to affect about **30% of all decisions**. The other **273 inputs, including LiDAR**, remain available. The LSTM itself runs on *every* decision; it is not switched on only while masked.

- Original training dropout RNG recorded as `1_000_033 + training_seed`.
- Original validation dropout RNG recorded as `2_000_033 + scenario_seed`.
- Training selection and masking randomness use independent seeded streams.
- No explicit flag indicates that 0.5 represents missingness. Because 0.5 can resemble a normalized sensor reading, the policy may interpret it as real road geometry.
- The **30%** refers to the targeted fraction of **policy decisions masked**, not 30% of the 275 features, not 30% of episodes, and not 30% chance that the LSTM is active.
- **100% paired lane-state dropout**, when used in the A/B stress test, means that only these **two** features are always replaced. It is **not** loss of all sensors and was **not** a completed 0–100% Agent C severity sweep.

## 4. Architecture and PPO configuration

| Parameter | Agent B reference | Agent C original |
|---|---|---|
| Algorithm | `stable_baselines3.PPO` | `sb3_contrib.RecurrentPPO` |
| Policy class | Feedforward MLP policy | `MlpLstmPolicy` |
| Network | 64 × 64 actor/critic MLP | Separate actor/critic single-layer 64-unit LSTMs; 64 × 64 heads |
| Parameters | **43,845** | **191,429** |
| Learning rate | 0.0003 | **0.0003** |
| Rollout length (`n_steps`) | 20,480 | **20,480** |
| Minibatch (`batch_size`) | 256 | **256** |
| PPO epochs per rollout | 10 | **10** |
| Discount factor (`gamma`) | 0.99 | **0.99** |
| GAE (`gae_lambda`) | 0.95 | **0.95** |
| Clip range | 0.2 | **0.2** |
| Entropy coefficient | 0.0 | **0.0** |
| Value-loss coefficient | 0.5 | **0.5** |
| Max gradient norm | 0.5 | **0.5** |
| `target_kl` stopping | Not configured in C training source | **None; no KL early stop** |
| Device / number of envs for C | — | **CPU; one environment per run** |
| Steps per independent run | 2,007,040 | **2,007,040 = 98 × 20,480** |

The installed recurrent implementation was audited against `sb3-contrib==2.5.0` and SB3 2.5.0. Actual run-level package versions should be verified in saved `run.json` for strict reproducibility.

At one environment, **20,480 / 256 = 80 nominal minibatches per epoch** and **10 epochs × 80 = 800 nominal minibatch optimizer passes per rollout**, or **78,400 over 98 rollouts**. Recurrent sequence packing and padding mean this arithmetic is an **estimate**, not a formal count of effective recurrent parameter updates. Reusing B's hyperparameters did **not** establish they are optimal for the larger recurrent model.

**Checkpoint timing trap:** `agent_c_2007040_steps.zip` (periodic checkpoint) is saved *during rollout collection, before the final rollout's PPO optimization update*. `final.zip` is saved *after training/optimization*. They have the same labeled environment-step count but **different weights**. The same distinction applies to B. Do not force final-model table values to equal periodic-learning-curve endpoints.

## 5. Chronology and training-completion ledger

| Date (US Central unless noted) | Work completed | Main result |
|---|---|---|
| Nov 8–9 | Initial C source checks; 2,048/20,480-step smoke tests; original full C seeds 0 and 1 | Both completed 2,007,040 steps; early functional policies, weak final validation |
| Nov 9 | Run/source audit, training-log audit, pre-final-update diagnostic, training-scenario/clean evaluation | Not merely a final optimizer update or unseen-scenario problem |
| Nov 9 | Three-epoch C-D1, steering/dropout transition audit, counterfactual masks, forward-fill | 3 epochs failed at 614K; index 1 replacement shifts steering |
| Nov 9–10 | Recurrent-state retention versus reset, reset-interval sweep, runtime audit | LSTM used; intermediate benefit and selected final harm; audit PASS |
| Nov 9–10 | Original C seeds 2–4 (launched in parallel; external queue incorrectly labeled failure) | Run-level metadata and model loads proved all three **complete** |
| Nov 10–11 | Random evaluation on frozen policies; separately trained random-mask B0/C0 | Original fixed-0.5 results remain distinct; random C final failed despite earlier learning |
| Nov 11 | Random-trained C late-checkpoint follow-up | Functional at 1,925,120 steps, 0% success by 1,966,080 steps |
| Nov 11–13 | New original-recipe B and C seeds 5–19 | 15 additional B and 15 additional C trained and validated; `ALL-DONE` 2026-11-13 08:41:59 UTC |
| Nov 14–15 | Explicit binary missingness-flag B/C pilots, five seeds per agent | Flag B 52.8%, flag C 10.4%; did not reverse gap |
| Nov 15 | Eleven-checkpoint × 20-seed × two-agent validation sweep | 440 checkpoint evaluations / 22,000 episodes; B improves, C largely plateaus |
| Nov 15 | Final concise results supplement submitted to team partner | A/B/C results and RQ answers prepared; exact merged paper unknown |

### 5.1 Original run directories and model integrity

```text
C:\Projects\MetaDriveRL\
  agent_c/
    agent_c_config.py
    agent_c_env.py
    train_agent_c.py
    evaluate_agent_c.py
  results/agent_c/
    c_lane12_lstm64_burst3_p30_2m_s0/
    c_lane12_lstm64_burst3_p30_2m_s1/
    ...
    c_lane12_lstm64_burst3_p30_2m_s19/
```

The original seed-0/1 models were trained in concurrent Windows processes. Their individual elapsed times were **29,271.0 seconds** (seed 0) and **29,470.3 seconds** (seed 1), with approximately **29.91%/29.94%** observed masked decisions. Each run reported `status=complete`, `actual_steps=2,007,040` and a loadable `final.zip`. Seeds 2–4 were originally launched in parallel and externally mislabeled as `FAILED` when the queue captured a blank exit-status field; inspecting each distinct `run.json`, final ZIP and loaded step count resolved **completion status**, not the exact cause of the external launcher bug. The later 15-seed expansion was separately verified at the controller/summary level.

Expected run-artifact structure:

```text
results/agent_c/c_lane12_lstm64_burst3_p30_2m_s<seed>/
  run.json
  train.monitor.csv
  logs/progress.csv
  source/                         # frozen source snapshots
  checkpoints/
    untrained.zip
    agent_c_<step>_steps.zip      # periodic snapshots
    final.zip                    # full-budget post-optimization model
  evaluation_lane_state/
    <timestamped_condition>/
      episodes.csv
      summary.json
      evaluation.json
```

Original runs recorded 98 periodic checkpoint snapshots plus untrained and final model files. Periodic models are **not bit-exact continuation checkpoints**: simulator state, active rollout and all random generator state were not saved for deterministic resumption.

## 6. Primary original five-seed comparison

### 6.1 Preplanned final policies at 30% fixed-0.5 masking

| C training seed | C successful scenarios / 50 | C success | Mean route | Off-road | Vehicle collision |
|---:|---:|---:|---:|---:|---:|
| 0 | 6/50 | 12% | 35.11% | 74% | 14% |
| 1 | 0/50 | 0% | 24.65% | 96% | 4% |
| 2 | 7/50 | 14% | 51.01% | 58% | 28% |
| 3 | 13/50 | 26% | 60.79% | 42% | 32% |
| 4 | 16/50 | 32% | 70.21% | 26% | 42% |
| **Mean** | — | **16.8%** | **48.36%** | **59.2%** | — |

Frozen Agent B's five final models averaged **53.6% success** and approximately **79.4% route completion** at the same intended fixed-0.5 corruption protocol. The original five-seed success gap is **36.8 percentage points** (B minus C). Success and route completion are episode-derived quantities averaged per training seed; the independently initialized **training seed**, not each of a model's 50 episodes, is the relevant independent replication unit when making claims about training repeatability.

### 6.2 Five-seed intermediate-versus-final comparison

| C seed | 1,433,600-step success | Final success | 1.43M mean route | Final mean route | Route delta (final − 1.43M) |
|---:|---:|---:|---:|---:|---:|
| 0 | 28% | 12% | 63.16% | 35.11% | −28.05 pp |
| 1 | 16% | 0% | 63.42% | 24.65% | −38.77 pp |
| 2 | 12% | 14% | 51.92% | 51.01% | −0.91 pp |
| 3 | 30% | 26% | 63.42% | 60.79% | −2.63 pp |
| 4 | 22% | 32% | 51.31% | 70.21% | +18.91 pp |
| **Mean** | **21.6%** | **16.8%** | **58.65%** | **48.36%** | **−10.29 pp** |

C0/C1 degraded substantially, C2 remained approximately stable, C3 declined modestly, and **C4 improved**. Claiming all recurrent runs suffered a late collapse would contradict these observations. Intermediate checkpoints were examined retrospectively on validation data, so their best observed scores are **not** a fair, precommitted model-selection endpoint.

---

## 7. Exploratory 20-seed replication and statistical analysis

### 7.1 Independent training expansion

Original seeds **0–4** were preplanned. Additional seeds **5–19** were trained with the original **fixed-0.5, 30%-dropout, full-budget** recipe, not the random/flag pilots. The B/C expansion controller reported successful completion and 50-scenario evaluation of all 15 additional runs per agent, ending `ALL-DONE` on **November 13, 2026 at 08:41:59 UTC**. Every final-model summary is a 50-scenario validation result for a completed run, giving **20 × 50 = 1,000 validation episodes per agent** and 2,007,040 collected environment steps per trained run.

| Cohort | B mean destination success | C mean destination success | B minus C |
|---|---:|---:|---:|
| Original seeds 0–4 | 53.6% | 16.8% | 36.8 pp |
| Additional seeds 5–19 | 50.0% | 19.73% | 30.27 pp |
| **All seeds 0–19** | **50.9%** | **19.0%** | **31.9 pp** |

### 7.2 Final-model summary (all 20 seeds)

| Metric | Agent B | Agent C |
|---|---:|---:|
| Independent trained models | 20 | 20 |
| Mean destination success | **50.9%** | **19.0%** |
| Sample SD of seed-level success | 12.10 percentage points | 8.74 percentage points |
| 95% t confidence interval for **seed-level mean** | 45.2%–56.6% | 14.9%–23.1% |
| Mean route completion | **77.73%** | **55.18%** |
| Mean off-road rate | 20.0% | **55.6%** |
| Mean vehicle-collision rate | **29.5%** | 25.5% |
| Mean realized masked decision fraction | 30.63% | 30.98% |

**Important safety-metric nuance:** C had far higher off-road failures, but B had a **slightly higher vehicle collision rate**. Do not claim B was safer on every metric. Off-road and collision flags can overlap; never make them sum to 100% as if they were mutually exclusive terminal categories.

### 7.3 All 20 final-policy seed results

The table below was generated from the supplied `MetaDrive_BC_20Seed_Analysis(1).xlsx` seed-level source sheet and cross-checked against the 20-seed technical report. Seed IDs are descriptive; sharing a numeric seed label does **not** make B and C stochastic training histories perfectly paired.

| Seed | B success | C success | B route | C route | C off-road | C vehicle collision |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 58% | 12% | 83.0% | 35.1% | 74% | 14% |
| 1 | 56% | 0% | 79.2% | 24.7% | 96% | 4% |
| 2 | 38% | 14% | 68.4% | 51.0% | 58% | 28% |
| 3 | 60% | 26% | 84.8% | 60.8% | 42% | 32% |
| 4 | 56% | 32% | 81.7% | 70.2% | 26% | 42% |
| 5 | 58% | 12% | 83.1% | 50.7% | 70% | 18% |
| 6 | 40% | 14% | 75.6% | 54.4% | 56% | 30% |
| 7 | 32% | 30% | 71.4% | 66.8% | 40% | 32% |
| 8 | 62% | 18% | 86.3% | 58.0% | 68% | 14% |
| 9 | 64% | 12% | 85.4% | 53.9% | 60% | 28% |
| 10 | 26% | 18% | 54.1% | 57.0% | 54% | 28% |
| 11 | 50% | 24% | 78.9% | 61.0% | 46% | 30% |
| 12 | 60% | 14% | 82.2% | 50.2% | 58% | 28% |
| 13 | 62% | 34% | 82.5% | 67.0% | 48% | 18% |
| 14 | 44% | 22% | 76.4% | 60.2% | 46% | 32% |
| 15 | 34% | 30% | 57.8% | 67.5% | 42% | 28% |
| 16 | 54% | 12% | 82.1% | 45.4% | 74% | 14% |
| 17 | 40% | 26% | 74.0% | 55.6% | 50% | 24% |
| 18 | 56% | 18% | 82.6% | 57.3% | 50% | 32% |
| 19 | 68% | 12% | 85.1% | 56.8% | 54% | 34% |
### 7.4 Statistical methodology and what intervals mean

From the independent training-seed success percentages in the source workbook:

- B mean = **50.9%**, sample SD ≈ **12.10 pp**, seed-level t 95% interval **[45.24%, 56.56%]**.
- C mean = **19.0%**, sample SD ≈ **8.74 pp**, seed-level t 95% interval **[14.91%, 23.09%]**.
- B − C mean difference = **31.9 pp**. An **unpaired Welch** 95% CI for this difference is **[25.12, 38.68] percentage points**, based on seed-level sampling assumptions; approximate two-sided `p ≈ 3.1 × 10⁻¹¹` in the archived analysis.

The t interval for one agent's mean is calculated as `mean ± t_(0.975, n−1) × (sample SD / sqrt(n))`, with `n=20` and `t≈2.093`. A confidence interval is **uncertainty in a population mean over hypothetical repeats of independent training runs**, conditional on these common scenarios and the statistical assumptions. It is **not** the minimum-to-maximum range of individual models and does not imply that 95% of individual models fall inside the shaded band. Intervals here do **not** quantify new-road generalization, because the validation scenario IDs remained fixed. The unpaired Welch interval is preferred for the cross-architecture comparison; equal integer seed labels do not prove paired initial randomness.

**Seed 7 near tie:** B7 succeeded 16/50 routes (**32%**) and C7 succeeded 15/50 (**30%**), with mean route completion approximately 71.4% vs 66.8%. This does not nullify the cohort gap; nor does it prove identical performance in an underlying population.

## 8. Checkpoint learning curves

### 8.1 Design and exact denominators

Twenty B models and twenty C models were evaluated at **eleven periodic checkpoint labels** under the **same 30% paired lane-state fixed-0.5 dropout**; every checkpoint was tested deterministically on the **same 50 validation scenarios**. That is **40 models × 11 checkpoints = 440 checkpoint-level evaluations** and **440 × 50 = 22,000 simulator validation episodes**. These episodes are longitudinal/reused across checkpoint policies, **not 22,000 independent training seeds**.

The 11 labels are `20,480; 204,800; 409,600; 614,400; 819,200; 1,024,000; 1,228,800; 1,433,600; 1,638,400; 1,843,200; 2,007,040` collected environment steps. **The first checkpoint is not an untrained step-zero measurement**, even if a plotting axis visually starts at zero. The evaluation completed as an exploratory follow-up on November 15; original final-policy outcomes remain the primary endpoints.

### 8.2 Measured trend and correct interpretation

| Periodic checkpoint | B mean success | C mean success |
|---|---:|---:|
| 20,480 | 0.0% | 0.0% |
| 204,800 | 13.6% | 0.0% |
| 409,600 | 28.8% | 17.7% |
| 409,600–1,843,200 | B generally rises | C mostly fluctuates in approximately 16.7%–22.0% range |
| 1,843,200 | — | 22.0% |
| 2,007,040 **periodic, before final update** | **50.0%** | **18.1%** |
| 2,007,040 **full-budget final.zip, after update** | **50.9%** | **19.0%** |

The apparent 50.0%/18.1% **versus** 50.9%/19.0% discrepancy is **not an error**: `*_2007040_steps.zip` periodic snapshots were saved before the last rollout's PPO optimizer update; `final.zip` was saved afterward. **Do not change the figure endpoints to match the final table.** They measure different weights.

C individual-model curves are highly variable: some trajectories rise, fall, reach 0% temporarily, then recover. The shaded band in the aggregate plot is the **t-based 95% CI around the 20-seed mean**, not an envelope that must contain the individual 0%–40% curves. An individual model can reach 0% while a CI around the mean stays above 0%.

At the last periodic interval **1,843,200 → 2,007,040**, C success decreased for **13** seeds and increased for **7**; mean change was **−3.9 pp**, with a paired seed-level 95% t interval **[−8.8, +1.0] pp** and `p≈0.112`. Because the interval crosses zero, a reliable *population-wide* late-period drop is **not established**. The stronger pattern is that C learned less effectively than B for much of the full training horizon.

### 8.3 Data outputs referenced by the November 15 checkpoint sweep

The 20-seed project report identifies `B20_Checkpoint_Validation_Results.csv`, `C20_Checkpoint_Validation_Results.csv` and `BC20_Mean_Comparison.csv` plus frozen per-checkpoint validation directories as the numerical sources. The earlier 20-seed controller/plot bundles include `agent_c_learning_curve/controller.py` and PowerShell scripts for launching/checking/plotting the sweep. **File availability and content on the user's Windows checkout must be checked before rerunning any commands.**

## 9. Mechanism diagnostics

### 9.1 Baseline reproduction, original last optimizer update, and train-scenario controls

Source/metadata audits reproduced original final evaluation baselines. Comparing **pre-final periodic** versus **post-final final.zip** for original C0/C1 on the same 50 validation scenarios demonstrated that **a single final update was not a sufficient explanation**:

| Final-step comparison | Pre-final success | Final success | Pre-final mean route | Final mean route |
|---|---:|---:|---:|---:|
| C seed 0 | 8% | 12% | 26.0% | 35.1% |
| C seed 1 | 0% | 0% | 35.0% | 24.7% |

The final update actually improved C0's measured success/route; earlier optimization history or other dynamics must explain the larger decline from its 1.43M checkpoint.

On **50 sampled training scenario IDs 0–49** (not validation), original C0 final reached **8%** destination success and **31.2%** route; original C1 reached **6%** success and **32.7%** route. Stochastic inference on those same 50 training scenarios yielded **0%** success in both seeds, worse than deterministic. This argues against explanations based solely on unseen validation maps or deterministic action selection. It does **not** reproduce the full on-policy training distribution.

Under **clean 0%-dropout validation** for original C0/C1 final, success was **22% / 0%** and route **51.0% / 30.5%**, respectively. Poor final performance therefore was not solely caused by masking at inference time.

### 9.2 Runtime and source integrity audit

The installed runtime audit `agent_c.audit_agent_c_lstm_runtime` reported **`AUDIT SUMMARY: PASS`** and **zero warnings**. It checked observed LSTM hidden-state dimensions/finite values, actor/critic recurrent configuration, episode-start semantics, scenario resets, loaded checkpoints, source hashes, known version expectations and validation split boundaries for C0 intermediate/final and C1 final. The evaluator's recurrent API usage resets `lstm_state=None`, `episode_start=True` at scenario start, then carries returned state with `episode_start=False`. This is **correct at the inspected interface**, not formal proof of entire recurrent learning correctness.

The run-specific input environment overrides matched the frozen B reference; an apparent effective spawn-lane index discrepancy was explained by scenario-reset mutation. The B versus C training wrapper classes differ, but optional B shaping weights were recorded zero; no substantive reward mismatch was demonstrated. A separate evaluator **reporting-only bug** labels intermediate evaluations' training steps with the run's full actual-step count even when a nonfinal checkpoint is selected. It affects metadata reporting, not simulated driving results; interpret checkpoint paths/names rather than that mistaken field.

### 9.3 Recurrent memory retained versus reset: selected original seeds

This evaluation-only intervention kept the same trained C weights but altered **inference-time state management**. Normal uses accumulated LSTM hidden/cell state within an episode; reset mode discards state before **every** decision. **This is an out-of-training-distribution intervention, not equivalent to training a new feedforward policy.**

**30% original dropout:**

| C checkpoint | Destination success retained / reset | Mean route retained / reset | Retention − reset route |
|---|---|---|---:|
| Seed 0, 1,433,600 | 28% / 18% | 63.2% / 58.1% | **+5.1 pp** |
| Seed 0, final | 12% / 22% | 35.1% / 61.5% | **−26.4 pp** |
| Seed 1, 1,433,600 | 16% / 8% | 63.4% / 45.6% | **+17.8 pp** |
| Seed 1, final | 0% / 0% | 24.7% / 33.6% | **−8.9 pp** |

**Clean 0% dropout:**

| C checkpoint | Destination success retained / reset | Mean route retained / reset | Retention − reset route |
|---|---|---|---:|
| Seed 0, 1,433,600 | 40% / 18% | 75.8% / 59.7% | +16.1 pp |
| Seed 0, final | 22% / 28% | 51.0% / 70.7% | −19.8 pp |
| Seed 1, 1,433,600 | 20% / 12% | 66.4% / 48.1% | +18.3 pp |
| Seed 1, final | 0% / 0% | 30.5% / 33.9% | −3.4 pp |

For **both selected original training seeds**, retaining state helped the earlier model's route completion and hurt the **final** model's route completion, even under clean inputs. This is concrete evidence that learned recurrent state affects driving and its consequences change with training, **not** that all LSTMs are harmful, that the state is numerically corrupted, or that an optimizer defect was proven. **This was a selected two-seed diagnostic; the completed 20-seed follow-up in Section 18 shows that extrapolating a general memory disadvantage from these two seeds was incorrect.**

A finer original **C0 final** state-reset interval sweep under 30% dropout found:

| Reset before decisions every... | Destination success | Mean route completion | Off-road | Any collision |
|---|---:|---:|---:|---:|
| Never within episode (normal) | 12% | 35.1% | 74% | 84% |
| 50 | 12% | 35.7% | 72% | 82% |
| 20 | 14% | 37.3% | 68% | 82% |
| 5 | 22% | 47.1% | 58% | 76% |
| Every decision | 22% | 61.5% | 38% | 52% |

At decision 1, normal and reset versions generated identical steering; by **decision 2**, steering differed while physical observations had not yet diverged from different actions. The mean **reset-minus-retained steering change at decision 2** was approximately **+0.126**, positive over all 50 tested scenarios. Thus the learned memory affects action selection immediately. Once actions diverge, subsequent observations/trajectories diverge too; long-run differences cannot be treated as identical-state counterfactuals.

### 9.4 Lane-state masking produces large steering perturbations

In ten-scenario observational transitions, C0 steering shifted negatively on mask onset and positively on mask restoration, at the original 614K, 1.43M, and final checkpoints. To control state drift, the stronger **fixed-observation and fixed-pre-action-LSTM-state** counterfactual calculated alternative deterministic steering after replacing only one input at a time:

| Frozen C0 checkpoint | Sampled policy states | Change when index 1 replaced | Change when index 2 replaced | Change when both replaced |
|---|---:|---:|---:|---:|
| 614,400 | 417 | **−0.1647** | +0.0082 | −0.1573 |
| 1,433,600 | 479 | **−0.1097** | +0.0104 | −0.0998 |
| Final | 215 | **−0.1011** | −0.0044 | −0.1068 |
| Diagnostic 3-epoch/614K | 63 | −0.0018 | +0.0002 | −0.0016 |

This isolates **immediate input sensitivity** and strongly implicates replacement of index 1 in steering shifts. It **does not** prove those shifts were physically incorrect without matched control/road geometry outcomes. The sampled decisions within each scenario are correlated.

### 9.5 External forward-fill of missing index 1 (not learned LSTM memory)

For selected fixed-trained C0 models, an evaluation-only preprocessing intervention substituted the last **valid** index-1 reading rather than `0.5` while index 2 kept the original mask schedule:

| C0 model | Original success / route | Carry-index-1 success / route | Original off-road | Carry-index-1 off-road |
|---|---|---|---:|---:|
| 1,433,600 | 28% / 63.2% | **42% / 75.5%** | 34% | **12%** |
| Final | 12% / 35.1% | **22% / 50.3%** | 74% | 56% |

C0's clean intermediate route was 75.8%, so last-valid-index1 substitution nearly recovered that selected policy's route progress. **Forward fill supplies an external form of temporal memory**; this cannot be credited to the trained LSTM and is not an architecture improvement experiment.

B feedforward control under the same intervention was mixed: **B0 58%→54%** success (route 83.0%→83.0%), **B1 56%→62%** (route 79.2%→84.9%). Do not claim the method benefits every seed.

### 9.6 Optimization diagnostics, KL excursions and the reduced-epoch test

Archived original training-log checks include:

| Quantity | C0 | C1 | Interpretation |
|---|---:|---:|---|
| Largest **sampled** `train/approx_kl` | **0.2642** around 1,024,000 steps | 0.0732 around 1,843,200 | Large measured policy changes; not precise event times |
| Highest sampled `train/clip_fraction` | **0.3524** around 1,126,400 | 0.2736 around 614,400 | Many samples reached PPO clipping condition in that logging window |
| Action standard deviation (first → last logged) | 0.8924 → 0.3498 | 0.8978 → 0.3220 | Exploration output distribution narrowed |
| Final logged rolling training reward | 140.7 | 105.5 | Not a validation success score |

For context, recorded maximum sampled approximate KL for frozen B0 was ~0.0697 and for B1 ~0.0360 at the same logging cadence. **This comparison is descriptive**, not an update-level causal experiment. Recurrent source had no configured `target_kl` stop.

Separate C-D1 training changed **only `n_epochs` from 10 to 3** and ran seed 0 to 614,400 steps; it used **70% fewer PPO optimizer epochs per rollout** at the same environment-step budget. Comparing matched pre-update periodic checkpoints on 50 validation scenarios:

| Metric | Original C0 10 epochs | New C-D1 3 epochs |
|---|---:|---:|
| Success | **24%** | **0%** |
| Route completion | **58.35%** | **8.29%** |
| Off-road | 42% | **100%** |
| Mean episode length | 247.98 decisions | 43.68 decisions |
| Approximate KL in logged row | ~0.0139 | 0.00275 |
| PPO clip fraction in logged row | 32.4% | 2.42% |

C-D1 produced nearly constant positive steering and throttle ≈+1 in inspected action logs. This pilot failed to learn useful driving by that budget. **It neither proves 3 epochs are always worse nor proves that 10-epoch PPO caused Agent C's failure.**

---

## 10. Alternative training and observation experiments

### 10.1 Fixed-trained model behavior under randomized inference inputs

An *evaluation-only* diagnostic tested original fixed-0.5-trained B0/C0/C4 with (a) original fixed-0.5 masked observations, (b) a new independent uniform pair at each masked **decision**, (c) a new uniform pair per masked **burst**, held for its 3 decisions, and (d) last-valid index-1 forward fill. All used 50 validation scenarios; no model weights were changed.

| Frozen model | Fixed 0.5 success / route | Uniform each decision | Uniform each burst | Carry index 1 |
|---|---|---|---|---|
| B0 final | **58% / 83.0%** | 54% / 82.2% | 38% / 68.2% | 54% / 83.0% |
| C0 final | **12% / 35.1%** | 12% / 38.9% | 4% / 27.5% | 22% / 50.3% |
| C4 final | **32% / 70.2%** | 18% / 62.8% | 20% / 61.1% | 24% / 68.1% |

A held-per-burst random pair is not the same as fixed-0.5 masking; a random value can resemble plausible but false road geometry. These results measure **evaluation distribution shift of fixed-trained models**, not whether retraining with random values would help.

### 10.2 Separate random-valued-mask training pilot, B0 and C0

A new, independent pilot trained B0 (PPO) and C0 (RecurrentPPO) **from scratch**, for **2,007,040 environment steps each**, with a random `U[0,1)` **pair held unchanged throughout each 3-decision masked burst**, targeting 30% dropout. Their test wrapper, preflights, and 20,480-step smoke tests passed. Original fixed-0.5 runs remained untouched.

| Pilot final policy | Success on 50 validation scenarios | Mean route completion | Off-road | Mean reward |
|---|---:|---:|---:|---:|
| New random-trained B0 | **42%** | **74.38%** | 36% | 236.95 |
| New random-trained C0 | **0%** | **2.65%** | **100%** | −2.04 |

The final random-trained C policy failed even under **clean** evaluation on 10 validation scenarios (0% success, ~2.23% route), which means its final breakdown is **not exclusively a response to randomized masked inputs at inference**. There was only one new training seed per agent; this pilot is not a new 20-seed B/C experiment.

**Important later checkpoint finding** (same 50 validation scenarios under the trained `random_outage` mode):

| Random-trained C0 checkpoint | Success | Mean route completion | Off-road |
|---:|---:|---:|---:|
| 614,400 | 26% | 62.47% | 36% |
| 1,433,600 | 16% | 60.26% | 44% |
| 1,843,200 | 18% | 57.84% | 56% |
| **1,884,160** | **24%** | **60.02%** | **46%** |
| **1,925,120** | **22%** | **64.17%** | **52%** |
| **1,966,080** | **0%** | **2.75%** | **100%** |
| **Final 2,007,040** | **0%** | **2.65%** | **100%** |

The sharp transition between **1,925,120** and **1,966,080** checkpoints narrows the timing of the random-pilot collapse. It does **not** identify a particular gradient step, prove an optimizer bug, or establish that every original fixed-mask seed failed this way. A ten-scenario action audit reported near-constant negative steering (~−0.397) at the degraded policy and centered/variable steering in an earlier checkpoint; because the raw per-decision table was not included in the archived evidence pack, these specific steering statistics should be rechecked before formal publication.

### 10.3 Explicit binary missingness-flag pilot (276 input dimensions)

A **separate 5-seed-per-agent** pilot appended a binary indicator at **index 275** (thus policy observation size 276), equal to **1** when indices 1 and 2 were masked on that decision and **0** otherwise. The original values were still replaced by `0.5` in three-decision bursts with a target mask rate of 30%; real hidden sensor readings were **not** revealed. Ten new B/C models each trained for 2,007,040 steps and were validated on the same 50 scenario identifiers. Reported mean destination success:

| Pilot cohort (seeds 0–4) | B | C |
|---|---:|---:|
| Original **no flag** fixed-0.5 baseline | 53.6% | 16.8% |
| **With additional missingness flag** | **52.8%** | **10.4%** |

An explicit flag **did not improve cohort means in this pilot**. Do not conclude that flags are universally useless: the architecture, training dynamics, capacity and other details were not independently optimized. **None of these ten flagged models is included in the original 20-seed table or learning curves.** The report cites `Flag276_10Run_Summary.csv` and `weekend_flag/lane_state_with_flag.py` as supporting local artifacts.

### 10.4 Original Agent B fixed-zero training branch: related but separate

Earlier B work (not Agent C primary) trained two actual B models with a constant **0.0** replacement for indices 1 and 2 at 30% dropout. Historical corresponding validation successes were 54% and 52% for B seeds 0 and 1, versus original fixed-0.5 B0/B1 58% and 56%. The historical fixed-zero B `run.json`/evaluation sources were not reattached in the original November 11 Agent C update; **reverify them before using precise values in a formal manuscript**. No comparable fixed-zero-trained C model is established in supplied records. This is distinct from the one-seed uniform-random training pilot and fixed-value evaluations.

---

## 11. Explanation ledger: what we know and do not know

| Candidate mechanism | Evidence supporting it | What is not proven |
|---|---|---|
| **Recurrent PPO optimization/update instability** | Some seed-specific checkpoint deterioration; sampled KL ≈0.264; no target-KL guard; one random-pilot C collapses between nearby late checkpoints | That KL caused a decline; the damaging gradient or the prevention effect of a safeguard |
| **Misinterpretation of fixed 0.5 sentinel** | Index-1-only replacement changes steering strongly with matched pre-action memory; C0 forward fill helps | That those changes are universally wrong steering or explain every off-road event; other encodings not ruled out |
| **Learned recurrent-state dependence** | Resetting improves route in two initially selected final policies but **decreases mean route by 12.89 pp across 20 final policies under dropout** (Section 18); early steering divergence confirms use of state | Why the effect differs greatly by seed, whether retained state is well utilized, or whether it explains the B–C architecture gap |
| **Insufficient/ineffective early recurrent learning** | 20-seed C learning-curve means plateau ~17%–22%, B climbs to ~50% | Exact representation failure or whether different tuning would fix it |
| **Generalization only** | C0/C1 also fail on 50 sampled training scenarios and often under clean evaluation | How much different training distributions contribute across all 20 seeds |
| **Software bookkeeping mistake** | Focused runtime audit PASS; episode-start resets, source hashes and reference environment reviewed | Formal correctness of all internal recurrent optimization or of every run-specific environment trajectory |
| **Different capacity/recurrent model vs B** | 191,429 C params vs 43,845 B params; different sequence optimization | Pure causal effect of recurrence when parameter count and optimizer are matched |

**Overall interpretation:** the results **support** brittle learned recurrent control under this fixed-missing-value representation and training recipe; they do not establish a uniquely attributable root cause. One must not write “LSTM memory itself made the policy worse” as a proven finding, or claim PPO clipping was implemented incorrectly without an instrumented fault-isolation experiment.

## 12. Validity threats and reporting rules

1. **Validation reuse and exploratory selection.** The same 50 scenarios were used to inspect many checkpoints and interventions. Retrospectively selecting the best training checkpoint or mask strategy risks optimistic validation bias.
2. **Unit of replication.** Independent **training models/seeds** are the replication units for seed-level intervals. Fifty scenarios for one model are not fifty independent training replications.
3. **Fixed scenario distribution.** Cross-seed 95% t intervals quantify uncertainty in model-training variability **conditional on the chosen scenario IDs**; they do not describe held-out-test generalization or real-world road safety.
4. **Architectural/parameter differences.** A 4.4× parameter-count difference and distinct recurrent optimizer dynamics mean B versus C does not isolate a general causal effect of LSTM memory.
5. **Original versus exploratory.** Primary five-seed original fixed-mask comparison must remain distinguishable from the 15 added seeds, all checkpoint sweeps, per-decision resets, random masking, and 276-input flagged pilot.
6. **Collision taxonomy.** Vehicle collision rates and off-road rates are not exclusive; `any_collision` may be broader than vehicle-only collision. Do not recompute complement/terminal fractions without code-confirmed definitions.
7. **Dropout semantics.** Fixed 0.5 corruption may produce incorrect-but-plausible readings; “missing” does not mean deleted observations, zero vector, or total blackout.
8. **Training checkpoints.** Periodic pre-update and `final.zip` post-update weights differ despite matching step labels; mean learning-curve endpoints need not equal final-table means.
9. **LSTM resets are out of distribution.** Clearing memory before every decision is a diagnostic perturbation, not a controlled replacement by a retrained feedforward network.
10. **Test set reserved.** No numerical held-out results on IDs 2000–2099 are recorded; don't claim an unseen-road improvement or independent test verification.
11. **Course-policy integrity.** The documentation is an experimental audit, not evidence of submission/acceptance by the university or proof of an official grade. Any later tests should respect the class's collaboration and AI-use policies.

## 13. Memory-reset test: original pre-execution protocol

**Historical design, written before execution:** The question, four test conditions, baseline checks and proposed analysis below were specified before the run. **The experiment has now been completed; measured results are in Section 18.** The original submitted course study remains separate. **Do not replace the frozen primary B/C outcomes with intervention results.**

### 13.1 Question

Do final Agent C policies perform worse when *retaining* their learned LSTM memory, and is any disadvantage more pronounced when indices 1 and 2 are temporarily replaced?

### 13.2 Factorial evaluation, frozen weights

Evaluate **all 20 original fixed-0.5-trained Agent C `final.zip` models** with each model's policy weights unchanged, deterministic inference, identical 50 validation scenario IDs `1000–1049`, and four conditions:

| Condition | Dropout during evaluation | LSTM state behavior | Purpose |
|---|---|---|---|
| A | 0% / clean | Retain within episode; reset at scenario start | Clean reference |
| B | 0% / clean | Reset before every policy decision | Memory dependence with complete observations |
| C | 30% paired fixed-0.5 | Retain within episode | Frozen original validation baseline |
| D | 30% paired fixed-0.5 | Reset before every policy decision | Memory dependence during outages |

If fully executed, there would be **20 models × 4 conditions × 50 scenarios = 4,000 validation episodes** (not 4,000 independent seeds). A run should be conducted with exactly one agent/environment active at a time to avoid resource contention and preserve deterministic scenario handling. Never access scenario IDs 2000–2099.

### 13.3 Required reproducibility controls

- Verify original **retained-30%** C0 baseline reproduces **12% success and ≈35.11% mean route**, and C1 reproduces **0% and ≈24.65%** before running all seeds.
- Verify original **retained-0%** C0 baseline reproduces **22% and ≈50.96% route**, C1 **0% and ≈30.47%**; compare dropout schedule/seeds from saved original evaluation source.
- Reuse the same `AgentCTrainingEnv`/`LaneStateBurstDropout` evaluation construction, scenario seeds and observation preprocessing as original `agent_c/evaluate_agent_c.py`; **do not invent a simplified alternative MetaDrive config**.
- At every new scenario: initialize LSTM state to empty and mark `episode_start=True`. In reset-every-decision mode, also discard LSTM state and use a fresh state/reset flag before **each** action; in retention mode, carry returned state and mark subsequent steps noninitial.
- Record full per-episode success, route completion, off-road, any/vehicle collision, episode length, reward, actual mask fraction, output model filename, and SHA-256. Keep randomized outage streams reproducible and identical between paired retained/reset conditions at the *same scenario ID* up to trajectory-dependent differences.
- Save timestamped outputs under a **new** diagnostic directory. Never overwrite original model ZIPs, frozen evaluations, `run.json`, or controller logs.
- First predefine the analysis across **20 training seeds**: difference in mean route and destination success from retain to reset, 95% t CI for **per-seed paired differences** within each observation condition, and the interaction `(reset−retain at 30%) − (reset−retain at 0%)` with its seed-wise CI. Inspect per-seed consistency and failure categories; **do not** count all episodes as independent training replications.

### 13.4 Possible interpretations, not predictions

- **Reset helps mainly at 30%:** stored history and artificial missing-data values may interact harmfully.
- **Reset helps equally at 0% and 30%:** a broader learned-state issue is plausible rather than a dropout-exclusive problem.
- **Reset effects heterogeneous:** no universal memory-harm account; seed-specific recurrent learning remains the main finding.
- **Reset seldom helps:** previously examined C0/C1 may not be representative; focus should shift to early learning and optimizer/representation issues.

**A memory-reset finding cannot, by itself, isolate a PPO-optimizer bug**, because the intervention operates at inference time and was not part of training. A causal optimizer experiment would need pre-registered *training* comparisons with matched budgets, seeds, source/configuration, and one controlled change (for example, a target-KL safeguard), not simply a strong effect from resetting memory.

**Historical status at the initial consolidation:** NOT RUN. **Updated status (November 15 local / November 16 UTC): COMPLETE**, all 20 seeds and four conditions, 4,000 episodes. The implemented code was built with the original evaluator as its reference, and baseline checks reproduced the original C0/C1 evaluations. Complete observed outcomes and remaining limitations are in **Section 18**.

## 14. Reproduction, local artifact locations and Git checklist

### 14.1 Read-only completion check in Windows PowerShell

From `C:\Projects\MetaDriveRL`:

```powershell
cd C:\Projects\MetaDriveRL
foreach ($seed in 0..19) {
    $run = "c_lane12_lstm64_burst3_p30_2m_s$seed"
    $dir = Join-Path '.\results\agent_c' $run
    if (!(Test-Path (Join-Path $dir 'run.json'))) { throw "Missing run.json: $run" }
    $info = Get-Content (Join-Path $dir 'run.json') -Raw | ConvertFrom-Json
    $final = Join-Path $dir 'checkpoints\final.zip'
    if ($info.status -ne 'complete' -or !(Test-Path $final)) {
        throw "Run incomplete or missing model: $run"
    }
    Write-Host ("Seed {0,2}: {1}, steps={2}, final={3}" -f $seed, $info.status, $info.actual_steps, (Test-Path $final))
}
```

This checks local **C** run status without training. It should not be mistaken for revalidation of all numeric episode summaries.

### 14.2 Original evaluation CLI (previously recorded, read-only evaluation)

```powershell
cd C:\Projects\MetaDriveRL
.\.venv\Scripts\python.exe -m agent_c.evaluate_agent_c `
    --run c_lane12_lstm64_burst3_p30_2m_s0 `
    --checkpoint final `
    --episodes 50 `
    --dropout-fraction 0.30
```

This is a documented **original evaluator invocation**, not the proposed reset-every-decision experiment. Confirm your installed evaluator CLI with `--help` before rerunning, and preserve timestamped output directories.

### 14.3 Git preservation checklist

- Store **this document** as `Agent_C_Project_Log.md` in the repository documentation location; update a README to link to it.
- Commit original fixed experiment source/configuration, evaluation scripts, small verified summary CSVs and plotting code as applicable. Keep copyrighted/third-party code and data licensing constraints in mind.
- Model ZIPs, thousands of checkpoint ZIPs, large per-decision CSVs and multi-gigabyte simulator assets may not belong in ordinary Git history; use Git LFS or an archived artifact store if needed. **Do not delete the local experiment source-of-record simply because files are not committed.**
- Run `git status` and inspect pending additions before staging. Do not commit `.venv/`, caches, full simulator installs, local secrets, personal tokens or large unintended binary archives.
- In the paper, link or cite the exact run/config source ledger and distinguish five-seed primary from 20-seed exploratory outcomes.

## 15. Evidence and historical preservation

### 15.1 Main numerical and supporting artifacts

| Source / path recorded in research evidence | Content | Verification caveat |
|---|---|---|
| `BC_20Seed_Master.csv` | 40 original fixed-mask final B/C models, each 50 validation scenarios, source paths and metrics | Referenced by detailed technical report; re-open locally for exact run-level audit |
| `MetaDrive_BC_20Seed_Analysis(1).xlsx` | Independently trained 20-seed summary and per-seed results; source for table in this log | Workbook supplied in conversation and numerical means cross-checked during consolidation |
| `B20_Checkpoint_Validation_Results.csv` / `C20_Checkpoint_Validation_Results.csv` | Original 11-checkpoint × 20-seed trajectories | Re-open original CSVs for all exact checkpoint-by-seed values |
| `BC20_Mean_Comparison.csv` | 20-seed mean learning curves and seed-level confidence intervals | Plot endpoints are **periodic** pre-final-update, not `final.zip` |
| `Flag276_10Run_Summary.csv` | Separate five-seed B/C explicit-flag pilot | Different observation dimension; cannot be pooled into original 20-seed cohort |
| `results/agent_c/<run>/run.json`, `source/`, `logs/progress.csv` | Training parameters, environment source and optimizer diagnostics | Version/configuration best checked from saved run-specific snapshots |
| `results/agent_c/<run>/checkpoints/final.zip` | Final trained C model | Preserve exact frozen weights and record checksum in future provenance checks |
| `results/agent_c/<run>/evaluation_lane_state/<timestamp>/` | Per-scenario `episodes.csv` and `summary.json` under original mask | Primary recorded validation metrics, not reserved test |
| `results/agent_c/diagnostics/` | LSTM runtime audit; memory reset/intervals; counterfactual masks; forward fill; randomized evaluation | Each is post hoc and may use selected checkpoints or few seeds |
| `results/agent_random/` | Separately trained random-mask B0/C0 and their diagnostics | Different training protocol; one seed per agent |
| `weekend_flag/lane_state_with_flag.py` | Flagged 276-input masking wrapper | Separate exploratory training branch |

### 15.2 Named diagnostic locations (as recorded)

```text
results/agent_c/diagnostics/
  control_actions_val10_20261109T135959_526518Z/
  forward_fill_v3_val50_20261109T155505_520321Z/
  agent_b_forward_fill_val50_20261109T161904_308497Z/
  memory_intervals_final_dropout_val50_20261109T220345_405983Z/
  lstm_runtime_audit_20261109T214257_572927Z.json
  random_mask_val50_20261110T185459_058049Z/

results/agent_random/
  b_rand_outage_p30_2m_s0/
  c_rand_outage_p30_2m_s0/
  parallel_logs/
```

Separate pilot checkpoints at 614K, 1.43M, 1.84M, 1.884M, 1.925M, 1.966M and final have their own `evaluation_random_ckpt/` directories. The historic archive below contains fuller timestamped names for early pilot checkpoints.

### 15.3 Evidence origin and no-invention rules

This authoritative summary was consolidated using: (a) the **user-uploaded 891-line historical Agent C project log** and **141-line historical experimental-results draft** through November 11; (b) the archived November 15 `Agent_C_MetaDrive_Detailed_Technical_Report_UPDATED` with full 20-seed Appendix A and late random-pilot checkpoints; (c) the supplied `MetaDrive_BC_20Seed_Analysis(1).xlsx` numerical workbook; (d) the final Agent A/B/C results supplement and preceding project discussion. Numerical results are **reported archived validation outcomes**, not models rerun or training independently executed during this consolidation. Source reports are strongest where they specify frozen artifacts; uncertainties and unperformed experiments remain explicitly named.

The following source archives are included immediately afterward so no early experiment or negative result vanishes when this consolidated file is pushed to Git. They contain **historical current-status statements now superseded** by Sections 1–15. The original files themselves have not been modified.

- November 11 complete historical project-log source SHA-256: `ddb933c3be7384ec4ce0c942670853741cead7a506fee8d8ed6ae3acaad48f82`
- November 11 historical experimental-results draft SHA-256: `8f64da87caaba7e57a381937937102302d4a4b91620c50dc3010085965fc74cd`

---

## 16. Complete original November 11 append-only project log

> **Archival source; do not follow its old "current status" or old "next actions" without checking Sections 1–15 above.** The body below is copied from the uploaded file for preservation. Historical notes about pending training are not edited to manufacture a different chronology.

<!-- BEGIN HISTORICAL LOG SOURCE -->

# Agent C Project Log — Recurrent PPO / LSTM

**Project:** Texas A&M CSCE 642 Deep Reinforcement Learning — MetaDrive robustness to missing lane-state observations  
**Phase:** C — recurrent-memory agent  
**Last updated:** November 9, 2026 (US Central; latest UTC evidence November 10)  
**Current status:** Original Agent C seeds **0 and 1 complete**. Extensive 50-scenario validation, forward-fill, memory ablation, and LSTM runtime checks complete; runtime audit **PASS, zero warnings**. Seeds **2–4 are planned but not yet confirmed started**.  
**Current decision (supersedes historical Sections 8 and 14):** Preserve all existing runs. Complete independent seeds **2–4 at the unchanged original 10-epoch, 2,007,040-step recipe** for better between-seed coverage. Queue sequentially to avoid compute contention. Do not access final-test scenarios 2000–2099 until a final protocol is locked.

---

## 1. Research question and controlled comparison

**Question:** Does recurrent memory improve a driving agent's robustness to temporary, missing lane-state observations, compared with a feed-forward PPO agent exposed to the same dropout during training?

| Agent | Method | Training observation condition | Purpose |
|---|---|---|---|
| A | Feed-forward PPO | Clean (0% dropout) | Clean-trained reference |
| B | Feed-forward PPO | Intermittent paired lane-state dropout (~30%) | Tests whether dropout exposure helps |
| C | Recurrent PPO (`MlpLstmPolicy`) | Same paired lane-state dropout (~30%) | Tests whether LSTM memory provides additional benefit over B |

**Primary comparison:** B versus C under the same environment, training step budget, dropout process, validation seeds, and evaluation protocol. Introducing the LSTM is the planned architectural difference; different optimizer dynamics and parameter count are material caveats, not controlled-away facts.

### Observation and dropout protocol

- MetaDrive policy observation: **275 dimensions** — `0:19` ego/navigation, `19:35` nearby-vehicle features, `35:275` LiDAR (240 rays).
- Mask **both indices 1 and 2 together**, representing right road-boundary distance and heading difference relative to the reference lane (terminology from the frozen Agent B metadata).
- Replace both values with **0.5** during outages.
- Target **30% of policy decisions masked**, using **3-decision bursts**. This percentage describes **observation dropout**, *not* whether the LSTM is enabled; the LSTM processes every decision.
- All other policy-visible values remain unchanged. Simulator-native LiDAR dropout disabled.
- Training dropout RNG seed: `1_000_033 + training_seed`.
- Validation dropout RNG seed: `2_000_033 + scenario_seed`.
- Splits: **train 0–499; validation 1000–1049; reserved test 2000–2099**. **Do not inspect reserved test** during development.

### Frozen environment reference (from Agent B evidence pack)

- MetaDrive version during C training was checked by its training script against installed package metadata; precise run-level package versions should be confirmed from `run.json`.
- Map `3`, traffic density `0.10`, horizon `1000`, decision repeat `5`, maximum speed `30 km/h`.
- Driving reward `1.0`, speed reward `0.1`, success reward `100`, out-of-road / collision penalties `5` each.
- `out_of_road_done=True`, `crash_vehicle_done=True`, `crash_object_done=True`.
- `on_continuous_line_done=False` to avoid false termination on white markings; project-specific out-of-road logic preserved.
- Observation shape `(275,)`; continuous action shape `(2,)` (steering and throttle/brake).

---

## 2. Agent C implementation and initial validation — November 8, 2026

**Core source files:**

- `agent_c/agent_c_config.py` — loads/checks frozen Agent B reference metadata, environment configurations and splits.
- `agent_c/agent_c_env.py` — training environment subclass with independently seeded scenario selection.
- `agent_c/train_agent_c.py` — full Recurrent PPO training, metadata, checkpoints, monitor, training logs.
- `agent_c/evaluate_agent_c.py` — validation-only deterministic evaluation with per-episode LSTM-state reset.
- `results/agent_c/<run>/source/` — source snapshots associated with a specific run.

**Agent C architecture and training settings:**

| Item | Value |
|---|---|
| Algorithm | `sb3_contrib.RecurrentPPO` |
| Policy | `MlpLstmPolicy` |
| LSTM | 1 layer, 64 hidden units |
| Actor/critic recurrent states | Separate LSTMs; critic LSTM enabled |
| Feed-forward policy/value heads | 64 × 64 per head |
| Model parameter count | **191,429** |
| Device | CPU |
| Learning rate | `0.0003` (constant) |
| Rollout length | `20,480` environment steps |
| Minibatch size | `256` |
| PPO epochs / rollout | `10` |
| Gamma / GAE lambda | `0.99` / `0.95` |
| PPO clipping range | `0.2` |
| Entropy coefficient | `0.0` |
| Target KL early stopping | **Not configured** in supplied training script |
| Requested and actual budget / seed | **2,007,040 steps** (98 rollouts) |

The optimizer settings were inherited from Agent B, but have **not been established as optimal or stable for this larger recurrent model**.

### Pre-full-run checks previously completed

- Verified recurrent state shapes, state persistence and explicit reset behavior in policy-prediction smoke tests.
- Verified genuine MetaDrive stepping with lane-state dropout and state carryover across successive decisions.
- Verified gradient updates in a short recurrent optimization benchmark.
- Completed 2,048-step and 20,480-step benchmark runs before full training; benchmark results do **not** establish policy quality.
- The periodic checkpoint callback saves during rollout collection, **before the optimizer update for that rollout**. A checkpoint named for step `N` is therefore not necessarily the post-optimization policy after exactly `N` samples. Keep this timing caveat in checkpoint plots.

---

## 3. Completed full-budget training — November 8–9, 2026

The two models were trained concurrently as separate Windows processes.

| Run | Training seed | Status | Steps | Elapsed | Throughput | Training observed dropout |
|---|---:|---|---:|---:|---:|---:|
| `c_lane12_lstm64_burst3_p30_2m_s0` | 0 | Complete | 2,007,040 | 29,271.0 s (8h 7m 51s) | 68.57 steps/s | 29.91% |
| `c_lane12_lstm64_burst3_p30_2m_s1` | 1 | Complete | 2,007,040 | 29,470.3 s (8h 11m 10s) | 68.10 steps/s | 29.94% |

**Verification completed:** Both runs' `run.json` reported `status=complete`, both final checkpoint ZIP files existed, both loaded through `RecurrentPPO.load`, and each loaded model reported `num_timesteps=2,007,040`.

**Files preserved for each run:**

```
results/agent_c/c_lane12_lstm64_burst3_p30_2m_s<seed>/
  run.json
  train.monitor.csv
  logs/progress.csv
  source/
  checkpoints/
    untrained.zip
    agent_c_<step>_steps.zip   # 98 periodic snapshots
    final.zip
  evaluation_lane_state/
    <timestamped_eval>/episodes.csv
    <timestamped_eval>/summary.json
    <timestamped_eval>/evaluation.json
```

Both runs contained **100 checkpoints**: 98 periodic, one untrained, and one final. Do not rename, overwrite, or resume these runs in place. Intermediate saved models are **not exact continuation checkpoints**: environment, rollout, and all random-state history were not preserved for bit-for-bit resumption.

---

## 4. Final-model validation — November 9, 2026

**Method:** For each trained model, evaluate scenarios `1000–1049` with deterministic actions, no training, and fresh LSTM hidden/cell state at the start of every scenario. All 50 episodes were completed per condition. The actual masked fraction is computed over total policy decisions, not over episodes.

### Final checkpoints, at 30% evaluation dropout

| Metric | Agent C seed 0 | Agent C seed 1 |
|---|---:|---:|
| Destination success | **12% (6/50)** | **0% (0/50)** |
| Mean route completion | 35.11% | 24.65% |
| Off-road rate | 74% | 96% |
| Any-collision rate | 84% | 76% |
| Vehicle-collision rate | 14% | 4% |
| Mean episode reward | 91.70 | 56.40 |
| Mean episode length | 151.70 | 115.44 |
| Actual masked-decision fraction | 31.00% | 31.48% |

**Frozen Agent B five-training-seed mean at 30% dropout:** destination success **53.6%**, mean route completion approximately **79.4%**, off-road rate **16%**. The B five-seed mean is context, **not a matched two-seed treatment effect**. Earlier B run-specific destination success for seeds 0/1 was 58%/56%; cross-check the relevant `summary.json` records before final-paper reporting.

### Final checkpoints, at 0% evaluation dropout (clean observations)

| Metric | Agent C seed 0 | Agent C seed 1 |
|---|---:|---:|
| Destination success | **22% (11/50)** | **0% (0/50)** |
| Mean route completion | 50.96% | 30.47% |
| Off-road rate | 54% | 92% |
| Any-collision rate | 76% | 76% |
| Actual masked-decision fraction | 0% | 0% |

**Frozen B five-seed mean success at clean evaluation:** approximately **55.6%**.

**Interpretation:** Dropout alone cannot explain Agent C's poor final performance, since both models are weak with unmasked lane-state observations. Seed 0 is sensitive to dropout (22% clean versus 12% masked); seed 1 is ineffective under both conditions.

---

## 5. Intermediate checkpoint experiment — November 9, 2026

**Purpose:** Test whether final-checkpoint failure reflects a policy that was always poor, or degradation late in optimization. Both selected earlier checkpoints were evaluated on exactly the same 50 validation seeds at the same 30% outage condition.

### Destination success

| Checkpoint label | C seed 0 | C seed 1 |
|---|---:|---:|
| `agent_c_614400_steps` | **24% (12/50)** | **24% (12/50)** |
| `agent_c_1433600_steps` | **28% (14/50)** | **16% (8/50)** |
| `final` (2,007,040 steps) | **12% (6/50)** | **0% (0/50)** |

### Mean route completion

| Checkpoint label | C seed 0 | C seed 1 |
|---|---:|---:|
| 614,400 | 58.35% | 57.72% |
| 1,433,600 | 63.16% | 63.42% |
| Final | 35.11% | 24.65% |

**Direct finding:** Both independent runs had **substantially better validation performance at an earlier checkpoint than at the final checkpoint**. This supports *late-stage policy degradation* in these runs. It does **not** demonstrate that all LSTMs are worse than feed-forward PPO, and it does **not** yet locate the cause.

**Selection caveat:** These earlier checkpoints were examined using the validation set. They can inform diagnosis and hyperparameter development, but any *selected best checkpoint* will have validation-selection bias. Final claims require a fixed selection protocol and untouched reserved test scenarios.

---

## 6. Training-log audit — November 9, 2026

This audit uses the user-supplied Agent C `progress.csv`, `progress(1).csv`, `train.monitor.csv` and `train.monitor(1).csv`, and the frozen Agent B evidence-pack logs.

### Diagnostic quantities

| Quantity | C seed 0 | C seed 1 | Interpretation |
|---|---:|---:|---|
| Completed training episodes in monitor | 12,057 | 12,312 | Last incomplete episode is not in the monitor count |
| Largest sampled `train/approx_kl` | **0.2642** at 1,024,000 steps | **0.0732** at 1,843,200 steps | Large logged policy-update changes; exact cause undetermined |
| Largest sampled clipping fraction | **0.3524** at 1,126,400 steps | **0.2736** at 614,400 steps | High fraction of samples affected by PPO clipping in some log windows |
| Action standard deviation: first logged → last logged | 0.8924 → **0.3498** | 0.8978 → **0.3220** | Exploration distribution narrowed during training |
| Final logged rolling training reward | 140.7 | 105.5 | Training reward alone is not validation success |
| Final logged mean episode length | 244.0 | 187.7 | Episodes remained relatively short on average |

For comparison, **frozen Agent B** seed 0's maximum sampled KL was ~0.0697, and seed 1's was ~0.0360, on the same logged progress cadence. This does not by itself establish an algorithm defect.

### Training performance downturns, from Monitor episodes

| Seed and interval | Mean completed-episode reward | Fraction with length <100 |
|---|---:|---:|
| C seed 0, 0.8–1.2M steps | 101.6 | 20.0% |
| C seed 0, 1.2–1.6M steps | 84.1 | 45.4% |
| C seed 0, **1.6–1.8M** steps | **28.5** | **75.7%** |
| C seed 0, 1.8–2.0M steps | 75.2 | 51.3% |
| C seed 1, **0.8–1.2M** steps | **39.6** | **67.2%** |
| C seed 1, 1.2–1.6M steps | 99.4 | 33.5% |
| C seed 1, 1.6–1.8M steps | 112.7 | 30.0% |
| C seed 1, 1.8–2.0M steps | 81.0 | 49.8% |

These fractions measure **episode duration**, not collision or off-road cause. Monitor does not contain terminal-reason fields, so do not label every short episode a crash.

### Comparison to the feed-forward PPO reference

The frozen Agent B run log shows much higher final sampled training rewards for seed 0 (~280.9) and seed 1 (~163.6) than Agent C (~140.7 and ~105.5). Training reward is only a supporting diagnostic: validation success must be measured separately, and recurrent optimization differs from feed-forward optimization.

---

## 7. Source-code audit: confirmed, unresolved, and candidate issues

### Confirmed from reviewed training/evaluation source

1. **Training architecture**: `RecurrentPPO("MlpLstmPolicy", ...)` with separate actor/critic LSTMs; parameter count reported 191,429.
2. **Training data**: source creates `AgentCTrainingEnv(environment_config("train"), training_seed=seed)`, wraps it with `LaneStateBurstDropout(target_fraction=0.30, burst_length=3, rng_seed=1_000_033+seed, mask_value=0.5)` and SB3 `Monitor`.
3. **Evaluation reset**: evaluator calls `env.reset(seed=scenario_seed)`, sets `lstm_state=None`, `episode_start=[True]`, passes the state returned by `predict` into the next decision, and switches `episode_start` to `False` after the first action. It begins anew for the next scenario. This is correct **at the wrapper-call level**.
4. **Validation bounds**: evaluator refuses access to the reserved test split and checks observation/action shapes.
5. **No implemented `target_kl`** in the supplied training source. The large observed KL spikes did not trigger configured KL-based early stopping.
6. **Frozen B-source hash verification**: training source refuses to run if the shared Agent B environment or dropout source no longer matches the frozen source snapshot.
7. **Shared dropout wrapper**: `LaneStateBurstDropout` masks policy observations only; it resets a burst at episode start; it does not mask terminal observations; source uses a separate random generator.

### Important difference requiring a final equivalence check

- **Agent B full training** uses its `ReproducibleMetaDriveEnv(AgentBMetaDriveEnv)` subclass, which includes additional training-time risk diagnostics and optional reward-shaping code.
- **Agent C training** uses `AgentCTrainingEnv(AgentBMetaDriveEnv)` directly, with its own training-scenario sampler.
- Agent B's optional shaping terms were configured to zero in the frozen experiment. Therefore this source difference is **not currently a demonstrated reward-function mismatch**, but it must not be overlooked when asserting an exact B/C reproduction of the training environment.
- To finish the audit against the **exact code that ran**, inspect both saved C `source/agent_c_env.py`, `source/agent_c_config.py`, the `run.json` `effective_ppo` and `effective_env_config`, and the B source reference. The currently available audit package included training/evaluation scripts, but not the run-specific Agent C config/environment source snapshots.

### Ranked hypotheses (not findings)

**H1 — Recurrent optimization instability / policy degradation.** Supported by the fall from earlier validation checkpoints, KL spikes, and deteriorating monitor-episode statistics. Shared feed-forward PPO optimizer settings were not tuned for recurrent policy training. `n_steps=20,480` with one environment and batch size 256 corresponds to ~80 minibatches per epoch, or ~800 minibatch updates per collected rollout (implementation-dependent details of sequence padding still matter). No target-KL stop was configured.

**H2 — Recurrent-policy/rollout integration mismatch.** No obvious evaluation LSTM-state reset bug in the inspected evaluator; still verify the environment subclass, SB3-contrib recurrent rollout episode-start bookkeeping, and exact package versions. Do not claim it is correct in every respect until run-specific snapshots are checked.

**H3 — Environment/reward or scenario sampling mismatch.** The shared MetaDrive configuration is intended to match Agent B, but the B and C training env classes are not identical. Verify source and metadata. No causal mismatch yet demonstrated.

**H4 — Generalization or action-control failure even under clean sensing.** Supported by weak 0%-dropout results. A small diagnostic for actions, speed, lane departure and early termination would help identify what the final C agents physically do. No termination-cause claims should be inferred from monitor episode length alone.

### Not established

- That the LSTM architecture itself is intrinsically worse.
- That `target_kl` or any specific learning-rate change would necessarily fix the issue.
- That a saved intermediate checkpoint is a fully fair final model selected independently of validation.
- That performance on reserved test seeds 2000–2099 is known.

---

## 8. Historical next actions (superseded by current Section 21)

1. **Finish remaining provenance checks**: the spawn-lane snapshot discrepancy was resolved by the Nov 9 reset test (see Section 12). Obtain seed-1 `run.json` and verify its exact saved source snapshots and training/evaluation configuration. Do not change the trained runs.
2. **Investigate recurrent optimization internals** for the installed `sb3-contrib==2.5.0`: rollout episode-start markers, LSTM state handoff, sequence minibatching, gradient steps, and whether any numerical/update anomalies coincide with the observed degradation. Do this before introducing another full-length run.
3. **Run a focused action/termination diagnostic** on a few fixed validation seeds for C earlier versus final checkpoints, under the identical observation/dropout schedule. Log steering, throttle/brake, speed, departure/collision flags, and route completion. No new training required.
4. **If code correctness is established**, predefine one controlled *short pilot* changing a small number of recurrent optimization hyperparameters. Record its hypothesis and stop condition. An exploratory pilot does not replace five-seed final training.
5. **Only after a validated training recipe emerges**, plan seeds 2–4 or a new fully labeled Agent C v2 study. Keep Agent A and B frozen and preserve the original C v1 as a negative/unstable result.
6. **Final-paper standards:** distinguish observed failure from suspected mechanism; show per-seed and aggregate performance; preserve an untouched reserved test set until development decisions are frozen.

---

## 9. Reproduction commands (PowerShell; from `C:\Projects\MetaDriveRL`)

**Read-only check: completed runs and checkpoint metadata**

```powershell
cd C:\Projects\MetaDriveRL
foreach ($seed in 0, 1) {
    $run = "c_lane12_lstm64_burst3_p30_2m_s$seed"
    $dir = ".\results\agent_c\$run"
    $m = Get-Content (Join-Path $dir 'run.json') -Raw | ConvertFrom-Json
    Write-Host "Seed $seed: $($m.status), steps=$($m.actual_steps), final=$(Test-Path (Join-Path $dir 'checkpoints\final.zip'))"
}
```

**Evaluation of a named saved checkpoint, same 50 validation scenarios (no training)**

```powershell
.\.venv\Scripts\python.exe -m agent_c.evaluate_agent_c `
  --run c_lane12_lstm64_burst3_p30_2m_s0 `
  --checkpoint agent_c_1433600_steps `
  --episodes 50 `
  --dropout-fraction 0.30
```

**Source files needed for a conclusive source-equivalence audit**

```
results/agent_c/c_lane12_lstm64_burst3_p30_2m_s0/source/agent_c_env.py
results/agent_c/c_lane12_lstm64_burst3_p30_2m_s0/source/agent_c_config.py
results/agent_c/c_lane12_lstm64_burst3_p30_2m_s0/run.json
results/agent_c/c_lane12_lstm64_burst3_p30_2m_s1/run.json
```

No new full training is authorized by this log. Exact training and evaluation artifacts should be retained in place.

---

## 10. Evidence ledger

- **Training source:** user-supplied `train_agent_c.py`; direct inspection November 9.
- **Evaluation source:** user-supplied `evaluate_agent_c.py`; direct inspection November 9.
- **Frozen B source:** `MetaDriveRL_Evidence_Pack.zip`, particularly `agent_b/train_agent_b_lane_state.py`, `agent_b/agent_b_env.py`, `agent_b/lane_state_dropout.py`, and frozen B `run.json` metadata.
- **Training log seed 0:** `progress.csv`, `train.monitor.csv` supplied November 9.
- **Training log seed 1:** `progress(1).csv`, `train.monitor(1).csv` supplied November 9.
- **Final evaluations:** PowerShell console results supplied November 9; locally saved full `summary.json` and `episodes.csv` directories are listed in the user's output.
- **Intermediate evaluations:** console output supplied November 9 with seed 0/1 checkpoints at 614,400 and 1,433,600; timestamped evaluation directories recorded in the console output.
- **Run-level completion/checkpoint validation:** user-supplied PowerShell output, November 9.

**Research status as of this entry:** Agent C v1 is an experimentally observed **underperforming, late-degrading recurrent policy** under this setup. Mechanism remains an open engineering and scientific question; no further result should be overstated as a proven root cause.

---

## 11. Seed-0 run-specific source and metadata audit — November 9, 2026

**Inputs directly examined:** `agent_c_env.py`, `agent_c_config.py`, and completed seed-0 `run.json`, supplied by the user. Cross-reference: archived frozen Agent B run metadata, source files, and effective configuration in `MetaDriveRL_Evidence_Pack.zip`. The Agent C training and evaluation scripts were also inspected from previously supplied copies. **Seed-1 `run.json` was not included in this upload**, and a cryptographic link from the uploaded Agent C source copies to their original training snapshots has not been established.

### Verified controls

| Check | Finding | Status |
|---|---|---|
| Frozen Agent B reference file | SHA-256 of the archived seed-0 B `run.json` matches C metadata `77af05e1efb54076ffb2e29af21289839f118533f732870c462aab5fdc2f3894`. | **Verified** |
| Underlying MetaDrive overrides | Seed-0 C `run.json["env_overrides"]` exactly equals frozen B seed-0 `env_overrides`. | **Verified** |
| Scenario split | Both use train `[0,500]`, validation `[1000,50]`, reserved test `[2000,100]`. | **Verified** |
| Shared B environment and dropout source | Archived `agent_b_env.py` and `lane_state_dropout.py` SHA-256 digests match C's recorded frozen source hashes. | **Verified** |
| Scenario selection logic | C `AgentCTrainingEnv.reset()` uses a persistent `np.random.RandomState(training_seed)` and selects a random seed in `[start_index, start_index + num_scenarios)` for implicit resets, matching frozen B `ReproducibleMetaDriveEnv.reset()`'s sampling logic. | **Verified at source level** |
| Dropout protocol | Both use the same `LaneStateBurstDropout`, mask `[1,2]` to `0.5` in bursts of three, with independent RNG seed `1_000_033 + training_seed`. Seed-0 C actual masked fraction: **29.91%**; archived seed-0 B: **29.98%**. | **Verified** |
| Reward difference | B's `ReproducibleMetaDriveEnv` calls optional traffic-risk/TTC/smooth-driving diagnostics, but frozen B metadata marks *all corresponding shaping weights zero*. C inherits `AgentBMetaDriveEnv` directly and therefore omits those diagnostics. The available source does not show a substantive reward-shaping mismatch. | **No demonstrated mismatch** |
| Recurrent policy evaluation | Supplied evaluator resets `lstm_state=None` and `episode_start=True` per scenario, carries returned state between steps, and uses deterministic actions. This follows the library's documented recurrent prediction interface. | **Verified at call level** |
| Run completion | Seed 0: `status=complete`, `actual_steps=2,007,040`, 191,429 parameters, observed mask fraction 0.299107..., elapsed 29,271.0 s. | **Verified** |

### One metadata discrepancy: effective spawn-lane index

The input `env_overrides` are **exactly identical**, including the initial vehicle configuration. But the archived B `effective_env_config.json` and C seed-0 `run.json["effective_env_config"]` differ in the serialized `agent_configs.default_agent.spawn_lane_index`: the B effective snapshot shows `('>', '>>', 0)` while the C effective snapshot shows `('>', '>>', 2)`. All other top-level fields compare equally when parsed as JSON.

**This discrepancy is not yet proven to change training conditions.** The snapshots are taken at different points in initialization: B writes its effective snapshot before PPO model creation; C writes its effective snapshot after `RecurrentPPO` model creation. The MetaDrive configuration may be modified by internal initialization or vehicle-spawn selection. Do **not** declare it an environment mismatch or silently discard it. A short read-only/diagnostic test comparing the configured and realized spawn-lane choice before/after reset can resolve this without retraining.

### Recurrent optimization assessment

The seed-0 training metadata confirms `RecurrentPPO('MlpLstmPolicy')`, LSTM hidden size 64, one layer, separate actor and critic LSTMs, `n_steps=20,480`, batch size 256, ten optimization epochs, constant learning rate 3e-4, and **no configured `target_kl`**. These are the frozen B feed-forward PPO settings carried over to a substantially different recurrent policy.

At one environment, the settings produce roughly 80 minibatches per PPO epoch and roughly 800 minibatch optimization passes per rollout before accounting for recurrent sequence packing/padding; that is an update-workload estimate, **not** proof of an erroneous optimizer. The archived seed-0 progress log reports approx-KL **0.264** near 1,024,000 steps and a clip fraction **0.352** near 1,126,400 steps. Official `sb3-contrib` v2.5.0 documentation describes `target_kl` as an optional guard against large policy updates and gives a default recurrent `n_steps=128`, not 20,480. These observations make update instability worth testing, but **none establishes causation**. Reference: <https://sb3-contrib.readthedocs.io/en/v2.5.0/modules/ppo_recurrent.html>.

### Revised diagnosis and decision

- The source and metadata examined so far **do not support the claim that C uses the wrong dropout indices, wrong training/validation split, wrong underlying B environment config, or obviously mishandles recurrent state during evaluation**.
- A difference between the B and C training *wrapper classes* exists, but archived reward-shaping weights of zero explain why it should not change numeric reward. Instrumented equivalence tests could provide stronger confirmation.
- The policy-degradation result is still real: both trained agents had much better *validation* success at 614,400 steps than at the final checkpoint, and neither achieved Agent B's performance.
- **Resolved:** the effective spawn-lane index changes with MetaDrive resets, so the prior snapshot difference does not establish a B/C environment mismatch. **Next priority:** inspect recurrent optimizer behavior and then perform a targeted short recurrent-optimization pilot only after pre-registering a single change and success criterion. Do not spend another full 2-million-step run until this is resolved.
- Maintain strict distinction between a validated source/metadata match and a demonstrated absence of runtime bugs. No final-test scenarios were accessed.

---

## 12. Runtime spawn-lane discrepancy resolved — November 9, 2026

**User-run diagnostic:** instantiate `AgentCTrainingEnv(environment_config("train"), training_seed=0)`, inspect `env.config["agent_configs"]["default_agent"]["spawn_lane_index"]` before reset, then call `env.reset(seed=0)` and `env.reset(seed=1)` and inspect after each reset. Close the environment afterward.

**Console output (verbatim):**

```text
Before reset: ['>', '>>', 0]
After reset seed 0: ('>', '>>', 0)
After reset seed 1: ('>', '>>', 1)
```

**Interpretation:** MetaDrive mutates the effective spawn-lane entry when loading/resetting different scenario seeds, including changing the list to a tuple. Consequently, the archived Agent B snapshot with lane index 0 and the Agent C metadata snapshot with lane index 2 can reflect different capture points/scenario states rather than different source configuration. The shared input `env_overrides` were already verified identical. **This resolves the alleged spawn-lane mismatch as a reason to suspect different training recipes; it does not by itself establish that every realized training episode is identical across B and C.** No changes were made to saved models or training files.

**Current engineering priority:** leave the environment and frozen Agent A/B/C-v1 models unchanged; scrutinize the actual recurrent PPO training/optimizer path, approximate-KL/clip excursions, checkpoint-save timing, and late policy degradation before authorizing any more full-budget C training.


---

## 13. Full training/evaluation source audit — November 9, 2026

**New source inputs:** `train_agent_c(2).py`, `evaluate_agent_c(1).py`, reviewed line-by-line against `sb3-contrib==2.5.0` RecurrentPPO and Stable-Baselines3 2.5.0 on-policy training flow. These are user-supplied files and have not yet been byte-verified against both `results/agent_c/<run>/source/` snapshots.

### Verified call patterns

| Area | Evidence | Conclusion |
|---|---|---|
| Train recurrent state handling | `RecurrentPPO('MlpLstmPolicy', env, ...)` and `model.learn(...)` delegate episode-start, recurrent-state carryover, recurrent rollout-buffer storage, padded minibatch sequence handling to `sb3-contrib` | **No manual-memory bug seen.** Correct use of library interface; runtime fidelity still requires test if suspected. |
| Evaluation recurrent state | `collect_episode`: reset simulator; `lstm_state=None`, `episode_start=np.array([True])`; recurrent `predict` receives/returns state every step; `episode_start=False` thereafter; fresh state per scenario | **Correct at source level.** |
| Training dropout and scenario sampler | `AgentCTrainingEnv` + same `LaneStateBurstDropout` as frozen B, 30% target, bursts 3, indices 1 and 2, mask value 0.5; `Monitor` wraps masked environment | **Matches intended experiment.** |
| Validation split and RNG | seeds 1000–1049; per-scenario dropout RNG reset with `2_000_033 + scenario_seed`; reserved 2000–2099 protected | **Matches intended protocol.** |
| Training and final artifact | 98 rollouts of 20,480 = 2,007,040 steps; `model.save(final)` **after** `model.learn` returns | **Final is post-optimization.** |
| Intermediate artifact | `CheckpointCallback(save_freq=n_steps)` operates from rollout `on_step`, before that rollout's ensuing policy update | **Intermediate N-step checkpoint is pre-update at N**; crucial for comparisons. |

### Optimization configuration and risk

- `B_PPO_REFERENCE` is copied and modified only for recurrent policy architecture, rollout length, minibatch size and epochs set by CLI. Observed full-run values: learning rate `0.0003` constant; `n_steps=20_480`; `batch_size=256`; `n_epochs=10`; `clip_range=0.2`; `max_grad_norm=0.5`; `ent_coef=0`; `target_kl` absent (thus `None`).
- At one environment: 20,480 / 256 = **80 minibatches per epoch**, × 10 epochs = **approximately 800 optimizer steps per rollout**, × 98 rollouts = **approximately 78,400 minibatch optimization steps per full run**, before considering recurrent padding/sequence packing. This is compute intensity, **not proof of an invalid algorithm**.
- From logs: seed 0 recorded maximum logged approximate KL ~**0.2642** near 1,024,000 steps and clip fraction ~**0.3524** near 1,126,400; seed 1 maximum logged approximate KL ~**0.0732** near 1,843,200 and clip fraction ~**0.2736** near 614,400. Logs are sampled about every 102,400 steps; they do **not** capture every optimizer update, and cannot identify the exact update that caused a decline.
- In `sb3-contrib==2.5.0`, policy optimization supports `target_kl` early stopping if provided, but no early stopping if absent. A safeguard is reasonable to **test in a preregistered future pilot**, not retroactively assume causation.
- `RecurrentPPO` episode-state resets and recurrent minibatch sequences are implemented within the library; no custom recurrent optimization loop exists in these scripts.

### One confirmed *reporting* defect (not a driving-policy bug)

`evaluate_agent_c.py` records `record['training_steps'] = metadata['actual_steps']` regardless of `--checkpoint`. Thus **intermediate** checkpoint evaluations are labeled as 2,007,040 training steps in `evaluation.json`, even when the checkpoint is named `agent_c_614400_steps` or `agent_c_1433600_steps`. The checkpoint path and SHA-256 are recorded correctly and console summaries are attributable, so **this does not change actions, dropout, success rate, or route completion**. Future audit reporting should derive the steps from a validated checkpoint name/metadata and preserve existing snapshots.

### Highest-information next experiment — no retraining

There is one particularly useful **pre-/post-optimizer comparison at the same 2,007,040 collected environment steps**:

- `checkpoints/agent_c_2007040_steps.zip` was saved by the on-step callback **before** optimization on the final rollout.
- `checkpoints/final.zip` was saved **after** optimization on the final rollout.
- Both are expected to have the same environment-step counter, but may have different learned weights.
- Evaluate `agent_c_2007040_steps` for **both seeds** on the same **50 validation scenarios** at **30% lane-state dropout**; use the existing final results (seed 0 **12%**, seed 1 **0%**) as comparison. If pre-final is much better, final SGD updates were specifically destructive; if similarly poor, deterioration predated final update. This is a diagnostic, *not* an unbiased final-model selection exercise.

```powershell
cd C:\Projects\MetaDriveRL
foreach ($seed in 0, 1) {
    .\.venv\Scripts\python.exe -m agent_c.evaluate_agent_c `
        --run "c_lane12_lstm64_burst3_p30_2m_s$seed" `
        --checkpoint agent_c_2007040_steps `
        --episodes 50 `
        --dropout-fraction 0.30
    if ($LASTEXITCODE -ne 0) { throw "Seed $seed evaluation failed" }
}
```

Expected runtime around 5–15 minutes for both, highly dependent on completed-episode lengths. **No changes to trained weights; creates only timestamped evaluation directories.**

### Decision after this audit

**No proven LSTM training-state bug found in reviewed scripts.** At present, the most defensible diagnosis is **late-stage policy degradation with strong circumstantial evidence for PPO update instability**, but undertraining/generalization and residual runtime mismatches remain possible. Do **not** start seeds 2–4 or change several hyperparameters simultaneously. Preserve the existing two complete runs. Once the pre-final vs final diagnostic is available, investigate targeted optimizer instrumentation and preregistered short pilot(s) before another full-budget run.

**External source checks (exact installed versions):**
- RecurrentPPO 2.5.0 implementation: <https://sb3-contrib.readthedocs.io/en/v2.5.0/_modules/sb3_contrib/ppo_recurrent/ppo_recurrent.html>
- Stable-Baselines3 2.5.0 on-policy training loop (collect rollout → optional log → optimize): <https://stable-baselines3.readthedocs.io/en/v2.5.0/_modules/stable_baselines3/common/on_policy_algorithm.html>

---

## 14. Post-audit evaluations and reduced-epoch diagnostic C-D1 — November 9, 2026

### Additional full-run failure-isolation tests

All tests below are **diagnostics**, not an unbiased final model-selection procedure. The reserved test split (2000–2099) remains untouched.

**Before versus after final optimizer update at 2,007,040 collected steps**, 50 validation scenarios at 30% paired lane-state dropout:

| Agent C seed | Pre-final-update success | Final success | Pre-final route completion | Final route completion |
|---|---:|---:|---:|---:|
| 0 | 8% | 12% | 26.0% | 35.1% |
| 1 | 0% | 0% | 35.0% | 24.7% |

**Inference:** degradation occurred over earlier updates, not solely during the last update. The final optimizer step improved seed 0's measured route completion and reduced seed 1's, so the single-final-update hypothesis is not sufficient.

**Final trained policies on 50 *training* scenarios (seeds 0–49), 30% dropout:**

| Agent C seed | Success | Mean route completion | Off-road rate | Any-collision rate |
|---|---:|---:|---:|---:|
| 0 | 8% | 31.2% | 64% | 90% |
| 1 | 6% | 32.7% | 72% | 86% |

**Inference:** final policies fail even on sampled training scenarios; validation generalization gap alone is not an adequate explanation. These are 50 of the 500 training scenarios, and conditions differ from stochastic on-policy training, so this is not a complete estimate of training-distribution returns.

**Deterministic versus stochastic final-checkpoint evaluation**, same 50 training scenarios, 30% dropout:

| Seed | Deterministic success | Stochastic success | Deterministic route completion | Stochastic route completion |
|---|---:|---:|---:|---:|
| 0 | 8% | 0% | 31.2% | 16.2% |
| 1 | 6% | 0% | 32.7% | 20.9% |

**Inference:** stochastic action sampling does not rescue these final policies. Single stochastic samples are noisy and do not reproduce the changing on-policy training policy; do not interpret this as proof that stochastic RL training was inherently invalid.

### Controlled pilot C-D1: reduce optimization epochs from 10 to 3

**Run:** `results/agent_c/c_diag_epochs3_614400_s0/`.

**Changed variable:** `n_epochs=3` instead of `10`, with seed 0, learning rate 0.0003, recurrent architecture (191,429 params), rollout 20,480, minibatch 256, matched MetaDrive environment/splits, indices 1 and 2 masked at 30% target with 3-decision bursts, and identical 614,400 total environment steps. Logged dropout 29.788%. Training marked complete, final checkpoint exists, elapsed 3,914.3 seconds (65.24 minutes), throughput 156.96 steps/s.

**Benchmarking convention:** both 614,400-step evaluations use their `agent_c_614400_steps.zip` periodic checkpoints, saved at the on-step callback before the last rollout's optimizer update; ensures consistent checkpoint timing. Each evaluated the same 50 validation scenarios (1000–1049) under paired 30% lane-state dropout.

| Metric at 614,400 steps | Original 10 epochs, seed 0 | C-D1 3 epochs, seed 0 |
|---|---:|---:|
| Validation destination success | 24% (12/50) | **0% (0/50)** |
| Validation mean route completion | 58.35% | **8.29%** |
| Validation off-road rate | 42% | **100%** |
| Validation any-collision rate | 66% | 0% |
| Validation mean episode length | 247.98 decisions | **43.68 decisions** |
| Logged rolling mean *training* reward | 92.61 | **8.30** |
| Logged rolling mean *training* episode length | 226.11 | **60.17** |
| Training episodes shorter than 100 decisions, last 100 | 10% | **89%** |
| Logged `train/approx_kl` | 0.0139 approx. | 0.00275 |
| Logged `train/clip_fraction` | 32.4% | 2.42% |
| Logged action `train/std` | 0.577 | 0.776 |
| Logged `train/explained_variance` | 0.281 | 0.125 |
| Logged `train/n_updates` at 614,400 | 290 | 87 |

The `n_updates` figures count PPO **epochs**, not minibatch gradient steps, and omit the current rollout's impending update at that log point. At equal environment steps, the 3-epoch configuration has 70% fewer optimizer passes. The smaller KL/clip numbers are expected under less aggressive total optimization and do not themselves demonstrate superior stability.

**Logged learning trajectory** (rolling mean of the last 100 completed training episodes at each step milestone):

| Environment steps | Original 10-epoch reward | C-D1 3-epoch reward | Original mean episode decisions | C-D1 mean episode decisions |
|---:|---:|---:|---:|---:|
| 102,400 | 10.43 | 11.95 | 424.44 | 550.33 |
| 204,800 | 10.82 | 10.29 | 147.08 | 141.29 |
| 307,200 | 17.11 | 8.05 | 147.60 | 92.78 |
| 409,600 | 44.75 | 8.68 | 198.91 | 76.69 |
| 512,000 | 59.48 | 7.80 | 195.35 | 64.25 |
| 614,400 | 92.61 | 8.30 | 226.11 | 60.17 |

**Episode-level corroboration:** the C-D1 `train.monitor.csv` has 5,923 completed episodes (versus much fewer completed episodes in the more successful original policy's first 614,400 steps). In the final 102,400 environment-step block, 83.3% of C-D1 episodes were shorter than 100 decisions; last 100 episodes, 89% shorter than 100 decisions. No training-episode termination reason is included in Monitor, so short training episodes alone cannot be automatically labeled off-road. The separate validation evaluator explicitly reports all 50 C-D1 scenarios ended off-road, without a recorded collision.

**Interpretation / conclusion:** reducing optimizer epochs to 3 was **not** an effective remedy at this fixed environment-step budget. The new policy largely failed to acquire useful driving, rather than showing the original policy's combination of early learning and later deterioration. The experiment changes optimizer exposure as well as PPO update frequency per rollout, so it does **not** establish that 3 epochs is universally inferior or that 10 epochs is intrinsically optimal. It also does **not** establish that large KL updates caused the late collapse of the 10-epoch run.

**Decision:** preserve both original full runs, their checkpoints, and the C-D1 diagnostic without overwriting. Do not launch full seeds 2–4 or repeatedly try arbitrary epoch counts. Next high-value diagnostic is to examine policy **action behavior** (steering/throttle distributions, whether the C-D1 policy systematically turns or accelerates off-road, recurrent state evolution) on a small identical set of training/validation scenarios, using existing checkpoints only. A future separately named, short controlled training experiment can restore 10 epochs while adding *one* pre-registered optimization safeguard (e.g., `target_kl`), but the early-vs-late timing of failure and the safeguard's actual activation should be measured, not assumed. The reserved test split remains untouched.

**Evidence files for C-D1:** user-uploaded `progress(2).csv`, `train.monitor(2).csv`, `run(1).json`; validation console excerpt ending `final_lane12_p030` at `20261109T132552_299955Z`; earlier user-uploaded `progress.csv` and `train.monitor.csv` for original seed 0. Training and evaluation scripts already audited in Section 13.

---

## 15. Decision-level control and dropout-transition analysis — November 9, 2026

**Evidence:** `results/agent_c/diagnostics/control_actions_val10_20261109T135959_526518Z/` uploaded as `decisions.csv` (8,387 policy decisions), `episodes(2).csv` (40 episodes), and `manifest.json`. Ten validation scenarios (1000–1009) per each of four seed-0 checkpoints; deterministic inference, 30% three-decision paired lane-state masking. Checkpoints: C-D1 3 epochs/614K, original 10 epochs/614K, original 10 epochs/1,433,600, and original final. No reserved test access.

### Aggregate behaviors

| Checkpoint | Mean absolute steering, decision-weighted | Steering standard deviation | Mean route completion, episode-weighted | Destination successes / 10 | Off-road episodes / 10 | Mean longitudinal action |
|---|---:|---:|---:|---:|---:|---:|
| C-D1 3 epochs / 614K | 0.0424 | 0.0062 | 8.46% | 0 | 10 | 1.000 |
| Original 10 epochs / 614K | 0.1610 | 0.2192 | 63.54% | 2 | 5 | 1.000 |
| Original 10 epochs / 1.43M | 0.1112 | 0.1506 | 73.69% | 3 | 4 | 1.000 |
| Original 10 epochs / final | 0.0862 | 0.1135 | 31.51% | 0 | 10 | 0.996 |

The earlier console SUMMARY used episode-averaged mean absolute steering and so differs modestly from the **decision-weighted** estimates in this table; both approaches indicate the same qualitative pattern. The full-throttle behavior occurs in every checkpoint, including the more successful intermediate policies; it is not a unique causal explanation for Agent C degradation.

**C-D1 near-constant control:** all 478 decisions had positive steering, ranging +0.004 to +0.051; steering SD 0.0062; longitudinal action constantly +1.000. Its observations changed over time but steering barely moved (mean absolute adjacent change 0.0012). Its actor hidden-state norm quickly rose from about 3.38 to about 5.15 and remained near that value. A stable *norm* does not establish that LSTM memory contents are static or that its gates are saturated. These data establish almost constant output/control and extremely poor outcomes, not their mechanism.

### Dropout transition response — stronger, previously unrecognized finding

A policy-visible masked step is identified by indices 1 **and** 2 both equal to the imposed sentinel 0.5. For each successive pair of decisions within the same scenario, calculate `delta_steer = steer[current] - steer[previous]`, classify transitions `unmasked→masked` (onset), `masked→unmasked` (restoration), or unchanged-mask state.

| Checkpoint | Onset events | Mean delta steer at onset | Restoration events | Mean delta steer at restoration | Mean delta steer when both decisions unmasked |
|---|---:|---:|---:|---:|---:|
| Original 10 epochs / 614K | 263 | -0.1486 | 260 | +0.1772 | +0.0005 |
| Original 10 epochs / 1.43M | 305 | -0.1008 | 301 | +0.1157 | -0.0032 |
| Original 10 epochs / final | 126 | -0.1091 | 120 | +0.1218 | -0.0036 |
| C-D1 3 epochs / 614K | 42 | -0.0010 | 39 | +0.0014 | +0.0009 |

For **each of the 10 validation scenarios**, the original ten-epoch model at all three checkpoints had a **negative episode-mean steering shift at masking onset** and a **positive episode-mean shift at restoration** (10/10 both signs for each checkpoint). This avoids claiming that all transition events are independent samples. In contrast, C-D1 was almost completely insensitive to masking, consistent with its almost-constant output.

For the original 614K policy, 93.2% of individual onset events were negative and 94.6% of restorations positive. At the final policy 97.6% of onset events were negative and 95% of restorations positive. Thus the discontinuity survives training and appears in the degraded final model.

**Interpretation:** paired lane-state masking generates systematic immediate steering changes, even though Agent C's proposed advantage was to use recurrent memory when those values disappear. At mask onset the observed lane-boundary index generally jumps **upward** toward 0.5 (scenario-mean delta +0.15–0.40 depending checkpoint), while the heading-error index changes only modestly on average. The strong negative steering response is therefore *consistent with* the controller treating index 1's artificial 0.5 as a meaningful lane-state value. This is a **specific, testable hypothesis**, not proven attribution: longitudinal state, curvature, other observations, and LSTM state also advance between the adjacent decisions, and the CSV does not contain counterfactual actions from the same exact state. The CSV also lacks ground-truth lateral error/road geometry and cannot certify whether steering has the correct physical sign in each situation.

Unmasked heading-observation versus steering correlation across all decisions: ~+0.545 (original 614K), +0.405 (original 1.43M), +0.388 (final), and +0.065 (C-D1). These are descriptive correlations within policy-generated trajectories, not causal responsiveness tests or proof of correct steering direction.

### Decision and proposed controlled next diagnostic

**Do not change the frozen B masking protocol, training reward, or pretrained checkpoints.** Before tuning more PPO epochs or spending hours on training, isolate whether the mask discontinuity is dominated by index 1, index 2, or their interaction. At a clean policy state with fixed 275-D observation and identical *pre-action* LSTM memory, compute deterministic counterfactual actions after replacing (a) index 1 alone, (b) index 2 alone, and (c) both with 0.5. Discard hypothetical recurrent states; advance the simulator only with the original observation/action. This removes time evolution as a confound for *immediate* action sensitivity; it still would not alone establish a long-horizon robustness fix. A ready-to-use, read-only diagnostic is `diagnose_agent_c_counterfactual_mask.py` (created in this analysis; place it in `agent_c/`), producing an independent timestamped CSV in `results/agent_c/diagnostics/`. Pre-register this comparison, and only after interpreting it decide whether an observation/mask-handling change is justified as an **explicit new experimental condition**, rather than silently altering the A/B/C protocol.

---

## 16. Counterfactual mask sensitivity and forward-fill intervention — November 9, 2026

### Causal *immediate-action* comparison (frozen recurrent state)

At sampled policy-visible states, the counterfactual diagnostic held the current observation and **pre-action LSTM state** constant and replaced index 1, index 2, or both with the original sentinel 0.5. It compared the deterministic steering outputs; hypothetical alternate LSTM states were not rolled into subsequent observations. This isolates immediate-action input sensitivity, **not** the entire long-horizon effect of an intervention.

| Seed-0 checkpoint | Sampled states | Mean steering delta, index 1 only | Mean delta, index 2 only | Mean delta, both |
|---|---:|---:|---:|---:|
| Diagnostic C-D1, 3 epochs, 614,400 | 63 | -0.0018 | +0.0002 | -0.0016 |
| Original C, 10 epochs, 614,400 | 417 | -0.1647 | +0.0082 | -0.1573 |
| Original C, 10 epochs, 1,433,600 | 479 | -0.1097 | +0.0104 | -0.0998 |
| Original C, 10 epochs, final | 215 | -0.1011 | -0.0044 | -0.1068 |

Under the original C checkpoints, mask index 1 accounts for almost all of the immediate negative steering shift. This is **not evidence that the LSTM ignores valid sensor data**; it indicates the artificial 0.5 replacement is interpreted by the trained policy as a meaningful input. Sampled states within scenarios are correlated.

### Agent C, seed 0: identical 50-scenario validation evaluation with alternative *inference-time* input handling

Original paired dropout: mask indices 1 and 2 with 0.5 in 3-decision bursts at nominal 30% of decisions. `carry_index1` instead substitutes the last observed valid index 1 value when it is missing, leaving the other masked value on the original schedule. `carry_both` substitutes the last valid values for both masked indices. These methods provide **external temporal information**; they do not retrain C or independently demonstrate LSTM memory utility.

| C checkpoint | Condition | Destination success | Mean route completion | Off-road rate | Any collision |
|---|---|---:|---:|---:|---:|
| 1,433,600 | Original mask | 28% | 63.2% | 34% | 62% |
| 1,433,600 | Carry index 1 | 42% | 75.5% | 12% | 48% |
| 1,433,600 | Carry both | 42% | 75.4% | 12% | 48% |
| 1,433,600 | Clean, zero dropout | 40% | 75.8% | 14% | 48% |
| Final 2,007,040 | Original mask | 12% | 35.1% | 74% | 84% |
| Final 2,007,040 | Carry index 1 | 22% | 50.3% | 56% | 76% |
| Final 2,007,040 | Carry both | 22% | 50.9% | 56% | 74% |
| Final 2,007,040 | Clean, zero dropout | 22% | 51.0% | 54% | 76% |

At 1.43M, forward-filling index 1 recovers +12.3 **percentage points** of route completion (63.2% -> 75.5%), virtually reaching the clean-observation average of 75.8%. At the final checkpoint, it improves route completion by +15.2 points but does **not** repair the severe deterioration (50.3% remains far below the earlier policy). The corrected v3 simulation first reproduced its original-mask baseline (`BASELINE REPRODUCIBILITY CHECK: PASS`) before calculating effects. An earlier nonmatching environment-lifecycle version of the forward-fill diagnostic **must not** be cited for outcome estimates.

**Evidence:** counterfactual-mask PowerShell summary (November 9); `forward_fill_v3_val50_20261109T155505_520321Z/{episodes.csv,decisions.csv}` and original seed-0 clean 1.43M evaluator output, validation seeds 1000–1049. Source diagnostics located in `agent_c/` on the user's machine.

## 17. Feedforward Agent B forward-fill control — November 9, 2026

To test whether forward-fill is a general missing-data mitigation rather than an LSTM-specific contribution, the frozen **feedforward Agent B** checkpoints were evaluated on the same 50 validation scenarios with the original mask and index-1 carry-forward.

| B checkpoint | Original success | Carry-index-1 success | Original route | Carry-index-1 route | Original off-road | Carry-index-1 off-road |
|---|---:|---:|---:|---:|---:|---:|
| Seed 0 final | 58% | 54% | 83.0% | 83.0% | 8% | 10% |
| Seed 1 final | 56% | 62% | 79.2% | 84.9% | 16% | 10% |

Both original-mask B baselines reproduced (`PASS`). B's forward-fill effect differs by seed and is much smaller/inconsistent than for the analyzed C seed-0 policy. **No LSTM advantage** follows: original B seed 0/1 success = 58%/56%, versus final C seed 0/1 = 12%/0% under the same original-mask condition. Cross-agent comparisons involving *inference-only* forward-fill are diagnostic, **not** a claim of matched retrained algorithms.

**Evidence:** `agent_b_forward_fill_val50_20261109T161904_308497Z/{episodes.csv,decisions.csv}` in `results/agent_c/diagnostics/`; original B reference checkpoints remain frozen.

## 18. LSTM retention versus reset: intermediate and final, independent training seeds — November 9–10 UTC

Memory ablation kept trained recurrent weights unchanged but reset the LSTM recurrent state **before every policy decision** for the intervention group. Normal operation resets state only at episode onset. This is an **out-of-training-distribution evaluation intervention**; the resulting change measures dependence on accumulated state, **not** the causal effect of LSTM architecture relative to a separately trained feedforward network.

### Original 30% dropout: 50 validation scenarios per seed/checkpoint

| C checkpoint | Success retained | Success reset each decision | Route retained | Route reset each decision | Route retention advantage |
|---|---:|---:|---:|---:|---:|
| Seed 0, 1,433,600 | 28% | 18% | 63.2% | 58.1% | **+5.1 pp** |
| Seed 0, final 2,007,040 | 12% | 22% | 35.1% | 61.5% | **-26.4 pp** |
| Seed 1, 1,433,600 | 16% | 8% | 63.4% | 45.6% | **+17.8 pp** |
| Seed 1, final 2,007,040 | 0% | 0% | 24.7% | 33.6% | **-8.9 pp** |

The sign of the effect changes between intermediate and final checkpoints for **both** trained seeds. That reversal also occurs with **clean (zero-dropout)** observations:

| C checkpoint | Clean success retained | Clean success reset | Clean route retained | Clean route reset | Route retention advantage |
|---|---:|---:|---:|---:|---:|
| Seed 0, intermediate | 40% | 18% | 75.8% | 59.7% | +16.1 pp |
| Seed 0, final | 22% | 28% | 51.0% | 70.7% | -19.8 pp |
| Seed 1, intermediate | 20% | 12% | 66.4% | 48.1% | +18.3 pp |
| Seed 1, final | 0% | 0% | 30.5% | 33.9% | -3.4 pp |

Intermediate seed-1 baseline under original dropout reproduces 16% success and 63.4% route completion (`PASS`); clean intermediate seed-1 result was measured here but did **not** have a prior preexisting baseline assertion.

### Reset intervals: final seed-0 model, 50 scenarios, 30% dropout

| Reset schedule | Success | Mean route | Off-road | Any collision |
|---|---:|---:|---:|---:|
| Normal retained until episode end | 12% | 35.1% | 74% | 84% |
| Reset every 50 decisions | 12% | 35.7% | 72% | 82% |
| Reset every 20 decisions | 14% | 37.3% | 68% | 82% |
| Reset every 5 decisions | 22% | 47.1% | 58% | 76% |
| Reset every decision | 22% | 61.5% | 38% | 52% |

Both the retained and reset-every-decision endpoints reproduced previously established 50-scenario metrics (`PASS`). The intermediate reset schedules did not consistently improve destination success, despite a notable monotonic rise in *mean route completion* as resets became more frequent in this sample.

### Early steering divergence

Paired seed-0 decision records (`memory_intervals_final_dropout_val50_20261109T220345_405983Z/decisions.csv`) show that retained-versus-reset steering was identical at decision 1 but diverged by decision 2, when the physical observations were still matched. Mean reset-minus-retained steering at decision 2 was about +0.126, with the difference positive in all 50 scenarios. Therefore the data **do not require** gradual accumulation across hundreds of decisions to explain the divergent behavior. The original masking also produced larger steering discontinuities at dropout transitions than reset-every-decision. Beyond the first divergent action, trajectories become endogenous and cannot be treated as identical states.

### Interpretation limits

- Dependence on retained LSTM state is empirically supported for the intermediate policies; this is **not** proof of better dropout robustness than PPO B.
- Continued training **coincides with a reversal of recurrent-state retention's benefit** in both seeds, under dropout and clean observation conditions. It remains **unproven** that an optimizer bug, LSTM-state corruption, or any particular training instability *causes* that reversal.
- All checkpoint choices, state-reset interventions, and forward-fill interventions were explored on validation data. They are not unbiased final-test scores, and numerous tested conditions increase exploratory selection risk.
- Only two independent C training seeds have been completed so far; 50 scenarios from one seed are not 50 independent training replications.

## 19. Runtime correctness audit — November 9, 2026

`agent_c.audit_agent_c_lstm_runtime` on the user's Windows environment reported **`AUDIT SUMMARY: PASS` / `Warnings: 0`**. Checks covered expected SB3 and sb3-contrib 2.5.0 versions, recurrent episode-start bookkeeping, finite 275-D observations, training scenario sampling 0–499, validation-only audit scenario 1000, stored split and source hash consistency, 64×1 separate actor/critic LSTMs, finite hidden state, checkpoint structure, and clearing stale recurrent state when `episode_start=True`. Checked C seed-0 intermediate and final checkpoints and seed-1 final checkpoint.

This rules out several elementary integration errors but **does not prove learning stability or semantic correctness of every component**. Do not describe the source as formally verified.

**Evidence:** `results/agent_c/diagnostics/lstm_runtime_audit_20261109T214257_572927Z.json` and user-supplied full PowerShell PASS log.

## 20. Interim synthesis / interpretation policy

**Primary original-protocol comparison (C final versus B final, validation 30% original mask):**

| Training seed | B final success | C final success | C final route completion | C final off-road |
|---|---:|---:|---:|---:|
| 0 | 58% | 12% | 35.1% | 74% |
| 1 | 56% | 0% | 24.7% | 96% |

Two seeds support the conclusion **in this implementation/training recipe**: a recurrent LSTM did not outperform feedforward PPO and exhibited deteriorating final-policy performance. The data do **not** establish that recurrence is intrinsically harmful or cannot outperform PPO with tuned optimization. The intermediate model is an *exploratory checkpoint*, not a replacement for precommitted primary final weights.

**Supported explanation layers:** (1) the fixed 0.5 sentinel induces a strong immediate steering shift, driven predominantly by index 1; (2) forward-fill mitigates much of the dropout-related performance loss for C seed 0; (3) both independent C models show a reversal in retained-state dependence from 1.43M to final training; (4) no straightforward LSTM reset bug was found in runtime audit. These are related observations, not a proven unified causal chain.

**Next prioritized work:** retain original C v1 protocol and finish independent seeds 2–4 before computing five-seed summary statistics. Pre-register final test protocol before any reserved test access. Preserve final checkpoints at the original full budget as the primary C evaluation; early checkpoints and memory-reset interventions belong in diagnostic/limitations sections. The project should not continue with unregistered hyperparameter changes to improve apparent test outcomes.

## 21. Planned original-recipe Agent C seeds 2–4 (pending actual launch)

**Queue:** `c_lane12_lstm64_burst3_p30_2m_s2`, `..._s3`, `..._s4`; one process at a time, in numeric order. The queue also verifies exact local training-file hashes match both original seed-0 and seed-1 saved source snapshots at launch, and checks that source files do not change between new seeds. Original model code already creates each run directory with `exist_ok=False` and fails closed on frozen Agent B environment/dropout source hash drift. Use `agent_c/train_c_seeds2to4.ps1` from the accompanying training bundle for no-overwrite execution, logging, exit-status validation, and run-metadata checks. The queue **does not resume incomplete runs** or overwrite existing checkpoints. If interrupted, inspect and decide explicitly how to proceed.

**Fixed training recipe per run:** seed ∈ {2,3,4}; total environment steps 2,007,040; rollout length 20,480; batch size 256; PPO epochs 10; `MlpLstmPolicy`, 64 hidden×1 layer, separate actor/critic; learning rate 0.0003; original dropout 30% bursts of 3 on indices 1 and 2 (sentinel 0.5); training scenarios 0–499 with independently seeded sampling; `device=cpu`. Do **not** use the three-epoch diagnostic D1 configuration for these full runs.

**Runtime planning:** seed-0 and seed-1 original completed in about 8.1h each while both were run concurrently. Three sequential runs would take about 24–25 hours if each run takes the same time; actual solo throughput may differ substantially. An unattended queue continues beyond a single night; Windows must remain awake and powered, and the user must monitor completion/error logs. Check `run.json` reports `status=complete`, `actual_steps=2007040`, `checkpoints/final.zip` exists, and actual dropout is close to 30% for each seed; do not count a launched run as a completed seed.

**Status at document creation:** launch is prepared but not executed on the user's Windows computer. Reserved test scenarios 2000–2099 remain untouched according to the supplied evidence.

---

## 22. Append-only status update: original Agent C five-seed expansion — November 10, 2026 (US Central)

**APPENDED RECORD; no earlier section has been modified.** Sections 1–21 above remain a historical snapshot as of November 9. In particular, their references to *planned*, *not launched*, or *sequential* seeds 2–4 are now superseded **for status purposes only** by the observed parallel completion documented below. Do not rewrite or retroactively treat those earlier statements as contemporary. The original 30% fixed-0.5 experiment remains frozen.

### Training execution and completion provenance

- Original Agent C training seeds **2, 3, 4** were launched **in parallel** on **November 9, 2026 at 23:16:16 CST**, using the original recipe: `MlpLstmPolicy`, 64-unit separate actor/critic LSTMs, `n_epochs=10`, `n_steps=20480`, 2,007,040 requested training steps per seed, 30% paired masking of indices `[1,2]` to fixed `0.5`, bursts of 3 policy decisions. The parallel launcher preflight reported **PASS**.
- Run directories: `results/agent_c/c_lane12_lstm64_burst3_p30_2m_s2`, `..._s3`, and `..._s4`. No original seed-0/1 run was resumed or overwritten.
- The launcher queue log labeled each process `FAILED` with an **empty exit-code field**, then `QUEUE STOPPED` (seed 2 at 06:57:14 CST; seeds 3 and 4 at 07:08:34 CST on November 10). Individual `seed2.stderr.log`, `seed3.stderr.log`, `seed4.stderr.log` tails were empty. **Do not claim to have proven the launcher bug's precise cause.**
- Independent run-level checks showed, for **each of seeds 2, 3, 4**, `run.json` **`status=complete`**, **`actual_steps=2007040`**, `checkpoints/final.zip` present, and `agent_c_2007040_steps.zip` present. Importantly, the final PowerShell loading loop explicitly set `$seed = $_` and successfully ran `RecurrentPPO.load(..., device='cpu')` on **each distinct final.zip**, with saved `num_timesteps=2007040` in all three models. Earlier checks accidentally reused a stale `$dir` or `$seed` and are **not** the basis for this independent verification.
- Consequently, **five original-protocol Agent C training seeds (0–4) were completed**. The failed queue-status text is a reporting discrepancy, not evidence that three trained final checkpoints are absent or corrupt. There has been no need to rerun these models.

### Final-checkpoint validation: five independent training seeds

All evaluations below used 50 **validation** scenarios **1000–1049**, deterministic policy predictions, episode-start LSTM-state reset and within-episode state retention, **30% target masking** of indices 1 and 2 to fixed `0.5` in three-decision bursts, and each seed's **final 2,007,040-step checkpoint**. Collision and off-road flags are **not mutually exclusive**.

| Original Agent C training seed | Success (of 50) | Mean route completion | Off-road | Any collision | Vehicle collision | Mean episode reward | Actual masked-decision fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12% (6) | 35.11% | 74% | 84% | 14% | 91.70 | 31.00% |
| 1 | 0% (0) | 24.65% | 96% | 76% | 4% | 56.40 | 31.48% |
| 2 | 14% (7) | 51.01% | 58% | 54% | 28% | 128.23 | 31.16% |
| 3 | 26% (13) | 60.79% | 42% | 74% | 32% | 167.05 | 30.96% |
| 4 | 32% (16) | 70.21% | 26% | 44% | 42% | 205.96 | 30.50% |
| **Across five seeds (arithmetic means)** | **16.8%** | **48.36%** | **59.2%** | — | — | — | — |

Across the five Agent C training seeds, final-checkpoint success ranged **0%–32%**; the **sample standard deviation** of seed-wise success rates was approximately **12.54 percentage points**. The already frozen Agent B five-seed final mean was reported in the existing log as **53.6% success**, with approximately **79.4% route completion** under the original 30% fixed-0.5 validation protocol. This gives an observed **36.8-percentage-point mean success gap** favoring feedforward B, but does **not** control all architecture/optimizer/capacity differences and is **not a final-test estimate**. Original B seed-0/1 success was 58%/56%.

### Intermediate-versus-final checkpoint experiment: five Agent C seeds

The same 50 validation scenarios and original fixed-0.5 dropout protocol were applied to each **1,433,600-step periodic** checkpoint. Values for seeds 0/1 were previously documented; values for seeds 2–4 were added November 10.

| Seed | 1.43M success | Final success | Success change (final − 1.43M) | 1.43M route | Final route | Route change |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 28% | 12% | −16 pp | 63.16% | 35.11% | −28.05 pp |
| 1 | 16% | 0% | −16 pp | 63.42% | 24.65% | −38.77 pp |
| 2 | 12% | 14% | +2 pp | 51.92% | 51.01% | −0.91 pp |
| 3 | 30% | 26% | −4 pp | 63.42% | 60.79% | −2.63 pp |
| 4 | 22% | 32% | +10 pp | 51.31% | 70.21% | +18.91 pp |
| **Mean** | **21.6%** | **16.8%** | **−4.8 pp** | **58.65%** | **48.36%** | **−10.29 pp** |

**Updated finding:** severe late deterioration occurred in original seeds **0 and 1**, whereas seed **2** was approximately stable in success/route, **3** declined modestly, and **4 improved**. Therefore it is **incorrect** to claim that late collapse is universal across original Agent C seeds; training-seed variability is substantial. Checkpoint comparisons are exploratory and use validation data. As recorded in Sections 2, 13, and 14, periodic checkpoints are saved **before** the relevant rollout's optimizer update, whereas `final.zip` is saved after training updates. A causal optimizer failure has not been established.

**Original Agent C evidence paths on the Windows project machine:**

- Seeds 2, 3, 4 final eval directories, respectively: `results/agent_c/c_lane12_lstm64_burst3_p30_2m_s2/evaluation_lane_state/final_lane12_p030_b3_m0p5_20261110T172434_676964Z`, `...s3/evaluation_lane_state/final_lane12_p030_b3_m0p5_20261110T172550_981034Z`, `...s4/evaluation_lane_state/final_lane12_p030_b3_m0p5_20261110T172720_981465Z`.
- Seeds 2, 3, 4 1.43M eval directories, respectively: `results/agent_c/c_lane12_lstm64_burst3_p30_2m_s2/evaluation_lane_state/agent_c_1433600_steps_lane12_p030_b3_m0p5_20261110T181315_283524Z`, `...s3/evaluation_lane_state/agent_c_1433600_steps_lane12_p030_b3_m0p5_20261110T181437_459020Z`, `...s4/evaluation_lane_state/agent_c_1433600_steps_lane12_p030_b3_m0p5_20261110T181610_446979Z`.
- Queue: `results/agent_c/seed2to4_queue/queue.log`; per-seed `seed{2,3,4}.stderr.log`. Saved `episodes.csv`/`summary.json` should be used for future exact reproductions; the above figures came from user-supplied console summaries.

## 23. Fixed-0.0 masking: previously trained Agent B comparison (historical result recorded November 10)

A prior Agent B experimental branch **did train** separately with a constant **`0.0` replacement** for both missing indices; it was not merely an evaluation-only substitution. This is distinct from the original fixed-`0.5` training and from the later uniform-random training below.

| Agent B training and matching evaluation protocol | Seed 0 success | Seed 1 success | Training budget per seed |
|---|---:|---:|---:|
| Original fixed `0.5`, 30% dropout, burst length 3 | 58% | 56% | 2,007,040 steps |
| Alternative fixed `0.0`, 30% dropout, burst length 3 | 54% | 52% | 2,007,040 steps |

Previously reported zero-mask run names: `b_lane12_mask0_burst3_p30_2m_s0` and `b_lane12_mask0_burst3_p30_2m_s1`; the earlier project conversation reported `status=complete` and saved mask configuration of `0.0`. These original zero-mask `run.json`/validation artifacts were **not in the November 11 attached source documents**; re-open those frozen records when producing the final manuscript rather than treating this appendix as an independent re-audit. No corresponding original **C trained at fixed `0.0`** is established by this record. The random-mask experiment below represents a **third trained input-replacement condition**, not an untested reinterpretation of a fixed-mask result.

## 24. Frozen-policy randomized-observation evaluation (no new training) — November 10

**Purpose:** Stress-test **previously trained fixed-`0.5`** policies under new *inference-time* replacement values. In the original and intervention conditions, indices `[1,2]` are masked in nominal 30% three-decision bursts; baseline sets both to `0.5`, `uniform_step` samples independent `U[0,1)` replacement values every masked decision, `uniform_outage` samples one random pair per outage and holds it for that burst, and `carry_index1` forwards the previous valid index-1 measurement while index 2 remains fixed-masked. Randomization uses reproducible, separate generators. **These original B/C weights were not retrained for random input.**

### Ten-scenario pilot (validation scenarios 1000–1009; success / mean route)

| Existing model | Fixed 0.5 | Uniform per decision | Uniform per outage | Carry index 1 |
|---|---|---|---|---|
| B seed 0 | 60% / 84.6% | 60% / 81.4% | 30% / 67.7% | 60% / 84.8% |
| C seed 0 final | 0% / 31.5% | 0% / 34.4% | 10% / 27.6% | 10% / 44.2% |
| C seed 4 final | 40% / 77.6% | 30% / 71.5% | 10% / 60.9% | 30% / 75.6% |

Pilot artifacts: `results/agent_c/diagnostics/random_mask_val10_20261110T184959_331363Z/{episodes.csv,decisions.csv}`. This pilot was superseded in precision, not erased, by the full 50-scenario validation run below.

### Full 50-scenario comparison (scenarios 1000–1049)

All three original-mask baseline checks reported **`BASELINE REPRODUCIBILITY CHECK: PASS`**.

| Existing checkpoint | Fixed 0.5 success / route | Uniform per decision success / route | Uniform per outage success / route | Carry index 1 success / route |
|---|---|---|---|---|
| B seed 0 final | **58% / 83.0%** | 54% / 82.2% | 38% / 68.2% | 54% / 83.0% |
| C seed 0 final | **12% / 35.1%** | 12% / 38.9% | 4% / 27.5% | **22% / 50.3%** |
| C seed 4 final | **32% / 70.2%** | 18% / 62.8% | 20% / 61.1% | 24% / 68.1% |

Further 50-scenario off-road rates (fixed / step / outage / carry) were B0 **8/12/32/10%**, C0 **74/72/90/56%**, C4 **26/44/48/28%**. Any-collision rates in the same order were B0 **38/36/42/38%**, C0 **84/82/94/76%**, C4 **44/40/38/50%**. The diagnostic labeled its `collision` percentage as a generic collision indicator; preserve the distinction from specific vehicle collisions unless confirmed in code. Paired aggregate route changes for `uniform_outage` relative to fixed were **−14.8, −7.6, and −9.1 pp**, respectively; net destination-success changes were **−10, −4, −6** out of 50.

Full artifacts: `results/agent_c/diagnostics/random_mask_val50_20261110T185459_058049Z/{episodes.csv,decisions.csv}`. The finding is **distribution-shift sensitivity of fixed-trained policies**, **not** evidence that training with random replacement inherently fails. Carry-forward was mixed across seeds, consistent with the earlier C0 and B forward-fill diagnostics.

## 25. New matched-seed randomized-*training* pilot — November 10–11

**Design:** Create two new runs without modifying original Agent A/B/C training or checkpoints. Train B (feedforward PPO) and C (Recurrent PPO with 64-unit LSTM and separate actor/critic recurrence) using **randomized missing observations during training**. At each scheduled outage, replace observation indices `[1,2]` with a freshly sampled **pair of uniform `U[0,1)` values**, held unchanged throughout that **three-policy-decision outage**; target masking fraction 30%. This is distinct from resampling on every decision and changes the scientific interpretation toward **plausible-looking corrupted measurements**, not a uniquely identified missing-value marker. Use **training seed 0** in each agent, **2,007,040 steps**, and training scenarios **0–499**; keep validation **1000–1049** and reserved final test **2000–2099** separate.

- New code package installed at `C:\Projects\MetaDriveRL\agent_random\` from `Agent_BC_Random_Mask_Training_Pilot.zip`. Main interfaces: `python -m agent_random.test_random_dropout`, `python -m agent_random.train_random`, `python -m agent_random.evaluate_random`, and later `python -m agent_random.evaluate_random_ckpt`. The random-checkpoint diagnostic was added from `AgentC_Random_Checkpoint_Diagnostic.zip` without changing frozen models.
- **Wrapper unit test:** `WRAPPER TEST PASS | identical dropout timing | one pair per burst | unmasked inputs unchanged | independent repeatable RNG | masked_fraction=0.291 | bursts=37`.
- **B and C preflights:** both `PREFLIGHT PASS`; indices `[1,2]`, 30% dropout, burst 3, `U[0,1)` once/burst, PPO epochs 10, rollout 20,480, correct training and reserved test bounds. This establishes interface/configuration checks, **not full numerical equivalence** to the frozen original wrappers.
- **Smoke tests:** `b_rand_smoke_s0` and `c_rand_smoke_s0` both completed **20,480 steps**, respectively in **80 seconds** and **164 seconds**. B parameter count was logged as **43,845**, C as **191,429**.
- **Full runs launched in parallel** November 10 at approximately 13:55 CST; parent process IDs B `23208` and C `21028`, worker process IDs B `35240` and C `36568`. At 14:49 CST, confirmed progress at **655,360 B steps** and **286,720 C steps**, with meaningful worker CPU time. Initial `untrained.zip` and periodic checkpoints saved to each run directory.

| Newly trained model | Run directory relative to `results/agent_random/` | Recorded final status | Actual steps | Elapsed seconds | Approx. elapsed |
|---|---|---|---:|---:|---|
| B, feedforward PPO | `b_rand_outage_p30_2m_s0` | `END B ... status=complete` | 2,007,040 | 10,636 | 2h 57m 16s |
| C, Recurrent PPO | `c_rand_outage_p30_2m_s0` | `END C ... status=complete` | 2,007,040 | 26,164 | 7h 16m 4s |

Both completed on November 10 local time; C `final.zip` was observed with saved modification time approximately 21:11:18 CST. The per-run status was also reported complete after training. Training logs: `results/agent_random/parallel_logs/B.stdout.log`, `C.stdout.log` (error logs had no output in the initial launch check). The absence of active worker PIDs after completion is expected. **No fresh full-run source-hash equivalence audit has been recorded here**, and no additional randomized-training seeds besides seed 0 have been performed.

**Methodological control still to verify before a causal claim:** the original frozen B training class and new shared random-training implementation may differ beyond the masking replacement; perform a run-specific source/configuration comparison before asserting that the replacement distribution alone caused differences. Likewise a one-seed B/C pilot is not a five-seed architecture comparison.

## 26. Random-trained final checkpoints: matched-condition validation — November 10–11

The two new **final** models were evaluated with the **same `random_outage` strategy used in their training** on 50 validation scenarios 1000–1049, using deterministic inference, and usual within-episode LSTM retention for C. Numbers below come from user-provided `RANDOM TRAINING VALIDATION SUMMARY` outputs.

| Metric | New random-trained Agent B seed 0 | New random-trained Agent C seed 0 |
|---|---:|---:|
| Destination success | **42% (21/50)** | **0% (0/50)** |
| Mean route completion | **74.3783%** | **2.6465%** |
| Off-road episodes | 36% | **100%** |
| Any-collision episodes | 38% | **100%** |
| Mean episode reward | 236.9480 | −2.0412 |
| Mean mask fraction **unweighted across episodes** | 30.6893% | 30.8583% |

The C final policy had only **approximately 1.2%–4.6% route completion per scenario** and failed every one of the 50 scenarios. The off-road and collision flags are not disjoint. Artifacts:

- B: `results/agent_random/b_rand_outage_p30_2m_s0/evaluation_random/random_outage_20261111T032748_460622Z/`.
- C: `results/agent_random/c_rand_outage_p30_2m_s0/evaluation_random/random_outage_20261111T032808_685437Z/`.

**Important non-equivalence:** Original fixed-0.5 B0 achieved **58% when evaluated with fixed-0.5 masking**, whereas new random-trained B0 reached **42% evaluated with random-outage masking**; these are **different evaluation conditions**, and the raw 58-vs-42 comparison does not isolate training masking. The old fixed-trained B0 achieved **38%** when *evaluated* under random outage (Section 24), versus new random-trained B0 **42%** under random outage—only **two additional successes among 50 scenarios**, subject to different training implementations, stochastic variance, and one training seed. Original fixed-trained C0 achieved **4%** when evaluated with random-outage masking, versus random-trained C0 final **0%**, but the failure described below shows checkpoint selection and training dynamics are essential.

## 27. Random-trained Agent C final: clean and fixed-0.5 failure-isolation tests

Ten validation scenarios **1000–1009** were evaluated using the **same new C final checkpoint** under alternate *evaluation-only* inputs, without retraining or changing model weights.

| Final C evaluation mode | Success | Mean route completion | Off-road | Any collision | Mean reward | Mean mask fraction (episode-unweighted) |
|---|---:|---:|---:|---:|---:|---:|
| Clean, **no dropout** | 0/10 | **2.2301%** | 100% | 100% | −2.4721 | 0% |
| Original fixed `0.5` masking | 0/10 | **2.2248%** | 100% | 100% | −2.4775 | 21.01% |

The low realized mask average in this 10-episode fixed test reflects **very short failed episodes**; do not replace the 30% *target* with this realized small-sample value. Because the final policy fails in almost the same way without dropout, its immediate failure **cannot be attributed solely to current randomized input corruption**. This does **not** by itself distinguish a degraded policy, hyperparameter instability, recurrent dynamics, or a software mismatch.

Evidence: `results/agent_random/c_rand_outage_p30_2m_s0/evaluation_random/clean_20261111T054928_809161Z/` and `.../fixed05_20261111T054938_017097Z/`.

## 28. Random-trained Agent C earlier checkpoints: clean and trained random-outage evaluations

**New, high-value finding:** The random-trained recurrent policy was **not always bad**. Several saved **earlier checkpoints** drove substantially farther and succeeded on validation scenarios; the final checkpoint subsequently deteriorated catastrophically. This is supported independently in **clean input tests** and in **the same randomized-outage input condition used during training**.

### Clean conditions (10 validation scenarios 1000–1009)

| Random-trained C checkpoint | Clean success | Mean route completion | Off-road | Any collision | Mean reward |
|---|---:|---:|---:|---:|---:|
| 614,400 steps (periodic) | **50% (5/10)** | **81.52%** | 0% | 50% | 268.56 |
| 1,433,600 steps (periodic) | 40% (4/10) | 78.61% | 40% | 30% | 257.54 |
| 1,843,200 steps (periodic) | 20% (2/10) | 69.77% | 50% | 50% | 225.56 |
| 2,007,040 steps (`final.zip`) | **0% (0/10)** | **2.23%** | 100% | 100% | −2.47 |

Ten-scenario checkpoint evaluations are **diagnostic and noisy**; they are not replacements for the 50-scenario trained-condition results below. Evidence paths under `results/agent_random/c_rand_outage_p30_2m_s0/evaluation_random_ckpt/`:

- `agent_c_614400_steps_clean_20261111T055701_226698Z/`
- `agent_c_1433600_steps_clean_20261111T055731_102778Z/`
- `agent_c_1843200_steps_clean_20261111T055758_949055Z/`

### Trained `random_outage` condition (50 validation scenarios 1000–1049)

| Random-trained C checkpoint | Destination success | Mean route completion | Off-road | Any collision | Mean episode reward | Mean mask fraction (episode-unweighted) |
|---|---:|---:|---:|---:|---:|---:|
| **614,400** | **26% (13/50)** | **62.4714%** | 36% | 50% | 170.50 | 30.9652% |
| **1,433,600** | **16% (8/50)** | **60.2636%** | 44% | 46% | 165.30 | 30.9338% |
| **1,843,200** | **18% (9/50)** | **57.8386%** | 56% | 44% | 169.94 | 31.6209% |
| **Final 2,007,040** | **0% (0/50)** | **2.6465%** | **100%** | **100%** | **−2.04** | 30.8583% |

The final policy lost **55.19 percentage points of mean route completion** and **18 percentage points of destination success** relative to the saved 1,843,200-step checkpoint under the **same random-outage validation condition**. The 614,400-step periodic checkpoint was stronger still: 26% success and 62.47% route completion. Therefore **random-outage training can yield an operational recurrent policy in this seed**, but did **not** yield a usable *final* policy at the precommitted 2,007,040-step training budget.

These snapshots **do not locate the exact update at which the collapse occurred**. In particular they do not prove that **the last PPO update alone** destroyed the policy; a pre-final (pre-update) checkpoint versus post-update `final.zip` comparison of the new random-trained C has not yet been reported. No new training, memory-reset ablation, or root-cause-specific optimizer test is established by these results.

**Evidence paths under `results/agent_random/c_rand_outage_p30_2m_s0/evaluation_random_ckpt/`:**

- `agent_c_614400_steps_random_outage_20261111T060027_075203Z/`
- `agent_c_1433600_steps_random_outage_20261111T060200_344721Z/`
- `agent_c_1843200_steps_random_outage_20261111T060327_592254Z/`

Each recorded 50 individual scenario results and `RANDOM TRAINING VALIDATION SUMMARY`. The full per-scenario console output was uploaded November 11 as `Pasted text(20261111-060333).txt` and is retained as a source for the append-only update. The saved Windows evaluation artifacts should remain the numerical source of record. **Do not access test scenarios 2000–2099.**

## 29. Updated synthesis, limitations, preservation, and next checks — appended November 11, 2026

**What is supported by the expanded experiments:**

1. Under the **original fixed-0.5** dropout protocol, Agent C's **five-seed final mean success was 16.8%**, well below Agent B's frozen five-seed mean **53.6%**; original Agent C checkpoint trajectories showed **heterogeneity**, not universal late collapse.
2. Existing fixed-trained B/C checkpoints usually responded poorly to randomized *evaluation-only* outage values, especially per-outage held random pairs, but those tests did **not** train a policy for that new input distribution.
3. A **new random-outage training** experiment was actually performed for B seed 0 and C seed 0, each 2,007,040 steps. At final checkpoints on 50 matched random-outage validation scenarios, B succeeded **42%** of the time, whereas C succeeded **0%** with near-zero route completion.
4. The new random-trained C **had functional earlier checkpoints**: **26%** success at 614,400 steps and **18%** at 1,843,200 steps under the **trained random-outage** condition; its full-budget final policy degraded severely. Its final failure also occurred with **clean** input, so simply blaming random sensor values at evaluation is not supported.
5. No final-test results exist in this appended record. All studies here use the **validation split**, with exploratory checkpoint selection, multiple interventions, and a limited number of independent training seeds.

**What has *not* been established:** that the LSTM is intrinsically inferior; that uniform random replacement is intrinsically a poor training strategy; a causal recurrent optimizer error; a particular PPO-update defect, KL spike, recurrent-state corruption, or environment discrepancy; superiority of the random-trained PPO over the frozen B reference; or a generalizable five-seed result for the *new* random-trained agents. The original and new training implementations require a direct run-level source and configuration equivalence audit before isolating the causal impact of the corruption distribution.

**Preservation rules and suggested order (not newly performed results):**

- **Do not overwrite or resume** original A/B/C runs, original fixed-zero B runs, new B/C random training runs, or any timestamped evaluation/diagnostic directories. Save any future experiments under unique run names.
- **Audit** run-specific `agent_random` training/evaluation source, effective environment, reward shaping, missing-observation schedule and RNG against the corresponding frozen B/C sources and recorded metadata. Confirm comparable action selection and LSTM state handling.
- **Evaluate the new random C `agent_c_2007040_steps.zip` periodic checkpoint** (pre-final-optimizer update) against `final.zip` on the same validation settings to determine whether the terminal update alone played a role. This is a planned diagnostic, **not yet executed**.
- If needed, use **read-only action and termination diagnostics** comparing new C at 614K, 1.84M and final: steering, throttle, speed, off-road/collision, recurrent-state dependence, and optimizer log trends. No new causal claim without these tests.
- Decide explicitly whether to **pre-register checkpoint selection/early stopping or a controlled optimizer change**; retrospective selection of a successful intermediate policy on the same 50 scenarios is exploratory. Do not spend another full training run without a defined question and controls.
- Keep **final-test scenarios 2000–2099 untouched** until the evaluation protocol, model selection procedure, and comparisons are frozen. This is a *record of no reported use*, not a live independent inspection of the local files.

**Append provenance:** this section was compiled from the existing log and results draft; user-supplied console summaries for original C seeds 2–4 training and final/intermediate validation; full 50-scenario frozen-policy random-mask diagnostic; new B/C random-training preflights, smoke tests and completion logs; random-trained final evaluations; clean/fixed-mask final C evaluations; ten-scenario clean intermediate evaluations; and the attached 50-scenario random-outage intermediate results. These records are **validation-only**. Historic Sections 1–21 were intentionally preserved byte-for-byte; this section adds a chronological evidence update without rewriting historical hypotheses or instructions.
<!-- END HISTORICAL LOG SOURCE -->

---

## 17. Historical experimental-results draft

> **Archival source** — a draft through November 11. Its opening "seeds 2–4 pending" statements are historical and superseded by the canonical results above. Included because some diagnostic interpretation and outcome tables were written originally for the technical paper rather than the chronological project log.

<!-- BEGIN HISTORICAL RESULTS DRAFT -->

# Agent C Experimental Results — Draft for CSCE 642 Technical Paper

**Status:** Validation-only exploratory results through November 9, 2026 (US Central). Not a final-test analysis. Re-run primary comparison after all five seeds complete; protect final test scenarios 2000–2099 until protocol is fixed.

## Experimental setup

We considered autonomous driving in MetaDrive as a partially observed control task under intermittent lane-state sensor dropout. Agent A used standard PPO trained without dropout. Agent B used feedforward PPO trained with dropout; Agent C used Recurrent PPO with an LSTM under the same intended dropout process as B. The policy received a 275-dimensional observation containing ego/navigation, nearby vehicles, and LiDAR information. Each dropout event replaced observation indices 1 and 2 (lane-boundary measurement and heading-related information) with the value 0.5 for three consecutive policy decisions; dropout targeted 30% of decisions. Training used 2,007,040 environment steps per seed; evaluation used 50 disjoint validation scenarios (1000–1049). The reserved final test scenarios (2000–2099) were not evaluated in the supplied experiments.

Agent C used `MlpLstmPolicy` with one 64-unit LSTM layer and separate actor and critic recurrence, totaling 191,429 trainable parameters. Its PPO settings inherited from Agent B included `learning_rate=3e-4`, rollout length 20,480, minibatch size 256, 10 optimization epochs, `gamma=0.99`, `gae_lambda=0.95`, and clip range 0.2. Runs 0 and 1 completed the full 2,007,040-step budget. Agents B and C differed in architecture, parameter count, and training dynamics, so comparisons isolate the implemented *recipe* rather than recurrence in a theoretical matched-capacity sense.

## Primary baseline outcomes: final checkpoints, original 30% masking

| Training seed | B destination success | C destination success | C mean route completion | C off-road rate |
|---|---:|---:|---:|---:|
| 0 | 58% | 12% | 35.1% | 74% |
| 1 | 56% | 0% | 24.7% | 96% |

Under the original masking protocol, recurrent Agent C was substantially weaker than feedforward Agent B for both paired training seeds. These are validation estimates, not independent held-out final-test results. With two C seeds, claims about the distribution over random training seeds are premature.

## Checkpoint trajectory and late degradation

Under original dropout, C seed 0 success was 24% at 614,400 steps, 28% at 1,433,600 steps, and 12% for the final post-update checkpoint. Seed 1 success was 24%, 16%, and 0% at the same checkpoints. Route completion at 1,433,600 was 63.2% (seed 0) and 63.4% (seed 1), versus 35.1% and 24.7% at the final checkpoints. Training reward curves and short episodes were consistent with substantial learning difficulties and degradation. The periodic checkpoint is recorded before the associated rollout's PPO optimization update; final checkpoints are saved after training updates, which must be stated when interpreting training-step labels.

A controlled diagnostic changed only PPO optimization epochs from 10 to 3 and trained seed 0 for 614,400 steps. Its periodic-checkpoint validation success was 0%, route completion 8.3%, and off-road 100% (50/50). This outcome cannot isolate an optimizer-stability effect because it also reduces the number of gradient updates by 70% at a fixed environment-step budget.

## Diagnostic finding A — Artificial missing-data values affect steering

Counterfactual action tests held the current observation and pre-action LSTM state fixed while changing only the missing-data inputs. For the original C checkpoint at 1,433,600 steps, replacing index 1 with 0.5 shifted mean steering by -0.1097, while replacing index 2 alone shifted it by +0.0104 (479 sampled policy states). Comparable negative index-1 sensitivity appeared in the original 614,400-step and final checkpoints. This supports immediate control sensitivity to the masking representation, but does not by itself identify the correct steering command or predict long-horizon intervention effects.

During dropout, feeding forward the most recent valid value of index 1 improved C seed-0 intermediate success from 28% to 42%, route completion from 63.2% to 75.5%, and reduced off-road rate from 34% to 12% across 50 validation scenarios. Clean-observation performance for the same checkpoint was 40% success and 75.8% route completion. The forward-fill intervention also improved the final seed-0 checkpoint from 12% to 22% success and from 35.1% to 50.3% route completion, but did not eliminate late-policy degradation. Forward-fill provides explicit memory as an input-processing method; its benefits cannot be attributed to learned LSTM memory.

Applying the identical index-1 forward-fill evaluation to B yielded mixed effects: seed 0 success changed from 58% to 54%, with route completion unchanged at 83.0%; seed 1 success changed from 56% to 62%, with route completion rising from 79.2% to 84.9%. Forward-fill is therefore not uniformly beneficial and is not an LSTM-only effect.

## Diagnostic finding B — Recurrent-state dependence reverses during training

To assess recurrent-state dependence without retraining, we compared each frozen C policy's usual within-episode recurrent state retention to forcibly resetting its recurrent state before every decision. This evaluation-only intervention is **outside the distribution of training-time recurrent dynamics**; it should not be equated to a separately trained feedforward PPO model.

| Checkpoint | Destination success: retained / reset | Mean route: retained / reset | Retention advantage (route percentage points) |
|---|---|---|---:|
| C seed 0 at 1.43M | 28% / 18% | 63.2% / 58.1% | +5.1 |
| C seed 0 final | 12% / 22% | 35.1% / 61.5% | -26.4 |
| C seed 1 at 1.43M | 16% / 8% | 63.4% / 45.6% | +17.8 |
| C seed 1 final | 0% / 0% | 24.7% / 33.6% | -8.9 |

Both independently trained seeds showed the same sign reversal: intermediate policies performed better with retained state, but final policies achieved higher route completion with the state reset every decision. A similar reversal occurred under clean observations, showing that the behavior is not limited to masked lane inputs. For final seed 0 under original dropout, resetting every 50, 20, 5, and 1 decisions resulted in mean route completion of 35.7%, 37.3%, 47.1%, and 61.5%, compared with 35.1% when memory was never reset within an episode. In a paired action comparison, steering differed already at the second decision; these data do not require a slowly accumulated hidden-state bias. The effect is evidence of **sensitivity to learned recurrent-state dynamics**, not proof of hidden-state corruption or a particular optimizer failure.

A runtime audit of three C checkpoints and the installed recurrent code verified checkpoint shapes, LSTM episode-reset behavior, scenario boundaries, original configuration/source snapshots, and fixed package versions, returning `AUDIT SUMMARY: PASS` with zero warnings. This does not constitute formal verification that all training behavior is correct.

## Interpretation and limitations

The current evidence does **not** support the hypothesis that adding an LSTM improves robustness relative to Agent B under this particular implementation and training recipe. It **does** show that the recurrent models were sensitive to previous states and that this sensitivity changed over training. The original 0.5 masking representation introduced a distinct steering disturbance, and inference-only forward-fill largely mitigated its immediate control consequences for the seed-0 intermediate C policy.

Causal claims remain limited by two independent training seeds, correlated validation trajectories, the large number of exploratory comparisons, checkpoint selection after viewing validation performance, differences in model capacity/optimizer behavior, and the artificial nature of forcing the hidden state to reset at every decision. The LSTM mechanism responsible for final-policy deterioration has **not** been established. The complete five-seed results and untouched final test will be reported separately after the evaluation protocol is locked.

## Planned five-seed expansion / reproducibility

The original C configurations for training seeds 2, 3, and 4 will be run unchanged at 2,007,040 steps each, without resuming or overwriting seeds 0/1. The `train_c_seeds2to4.ps1` queue will run one seed at a time, record per-seed stdout/stderr, verify `run.json` status, steps and `final.zip`, and stop on failure. The subsequent primary summary should report all five C seeds alongside the paired B seeds, retaining the precommitted final checkpoint as the primary model. Additional analyses of intermediate checkpoints and memory resets should remain explicitly labeled exploratory.

**Evidence locations:** `results/agent_c/` completed model directories; `results/agent_c/diagnostics/` forward-fill, action counterfactual, recurrent memory and runtime audit outputs; original and frozen B run metadata. This draft's numeric results are drawn from the recorded 50-scenario validation console summaries; they should be traceable to saved `episodes.csv`/`summary.json` artifacts before submission.

---

## Appendix A — Append-only experimental update (November 10–11, 2026)

**Status note:** The original draft above is preserved without edits, including its November 9 status statements that only original Agent C seeds 0 and 1 had completed and that seeds 2–4 remained planned. Those statements are now **historical**. This appendix reports the subsequent five-seed completion and randomized-observation experiments using *validation data only*. The reserved test scenarios **2000–2099** have not been reported as evaluated.

### A1. Original fixed-0.5 Agent C expanded to five training seeds

Original Recurrent PPO seeds **2, 3, and 4** were trained with the unchanged 10-epoch, 2,007,040-step protocol in parallel on November 9–10, 2026. Their `run.json` files reported completion, and their three distinct final checkpoints independently loaded with `num_timesteps=2,007,040`. The parallel queue erroneously labeled the processes failed with blank exit fields; the three trained models and their completed records were validated separately. The specific source of that launcher-reporting discrepancy remains unproven.

| Original C training seed | Final success at 30% fixed-0.5 dropout | Mean route completion | Off-road rate | 1.43M success | 1.43M mean route |
|---|---:|---:|---:|---:|---:|
| 0 | 12% | 35.11% | 74% | 28% | 63.16% |
| 1 | 0% | 24.65% | 96% | 16% | 63.42% |
| 2 | 14% | 51.01% | 58% | 12% | 51.92% |
| 3 | 26% | 60.79% | 42% | 30% | 63.42% |
| 4 | 32% | 70.21% | 26% | 22% | 51.31% |
| **Mean** | **16.8%** | **48.36%** | **59.2%** | **21.6%** | **58.65%** |

Each entry is based on **50 fixed validation scenarios 1000–1049** per seed and checkpoint. Final success standard deviation across the five training seeds (sample SD) was **12.54 percentage points**; the range was **0%–32%**. Frozen Agent B's original five-seed final mean was **53.6%** success (~79.4% route completion), a **36.8-percentage-point** gap favoring feedforward B over recurrent C for the *implemented protocols*. Original seed-0/1 C degraded severely from the earlier checkpoint to final; C2 remained close in success, C3 declined modestly, and C4 **improved**. **The degradation is seed-dependent, not universal.** Model capacity, optimization dynamics and checkpoint timing remain nontrivial caveats.

### A2. Previously trained fixed-zero PPO condition and randomized-mask inference-only tests

The earlier Agent B alternative condition **trained separate PPO models with fixed `0.0` replacement** for indices 1/2 at 30% dropout in 3-decision bursts, seeds 0–1, 2,007,040 steps each; previously reported matching-condition validation success was **54%/52%**, versus **58%/56%** for B0/B1 trained and evaluated with fixed `0.5`. This was **real training**, not merely evaluation substitution. The zero-mask run-level artifacts were not supplied with the present update, so the original records must be checked again before final publication. There is no established separately trained fixed-zero Agent C in these records.

For a different intervention, **originally fixed-0.5-trained** B0, C0 and C4 were evaluated **without retraining** on 50 validation scenarios under new replacement strategies. Original fixed-0.5 baselines all reproduced (`PASS`):

| Frozen model | Fixed 0.5 success / route | Random each decision | Random held for outage | Carry last valid index 1 |
|---|---|---|---|---|
| B0 final | 58% / 83.0% | 54% / 82.2% | 38% / 68.2% | 54% / 83.0% |
| C0 final | 12% / 35.1% | 12% / 38.9% | 4% / 27.5% | 22% / 50.3% |
| C4 final | 32% / 70.2% | 18% / 62.8% | 20% / 61.1% | 24% / 68.1% |

Here `random held for outage` means an independently drawn pair `U[0,1)` replacing both missing indices, fixed throughout each 3-decision masked burst; `random each decision` resamples the pair on each masked decision. The results measure **distribution-shift sensitivity of existing fixed-trained policies**. They **cannot** answer whether training with random values is beneficial. The preceding 10-scenario pilot yielded related but noisy results and is retained in the project-log evidence ledger.

### A3. New matched-seed randomized-*training* experiment

On November 10, new PPO B0 (43,845 parameters) and Recurrent PPO C0 (191,429 parameters) were actually **trained from scratch** with an identical intended random-outage observation corruption process: indices `[1,2]`, nominal 30% of policy decisions, bursts of 3, random `U[0,1)` **pair held per burst**, training scenarios 0–499, seed 0 and **2,007,040 steps** per agent. The wrapper test, each preflight, and each 20,480-step smoke test passed. Full runs completed in parallel; elapsed times were **10,636 s** for B (~2h57m) and **26,164 s** for C (~7h16m). Both training processes reported `status=complete`. Original runs were preserved.

| New final trained policy | Validation observation | Success (50 scenarios) | Route completion | Off-road | Any collision | Mean reward |
|---|---|---:|---:|---:|---:|---:|
| B0 random-trained PPO | Random held per outage | **42%** | **74.38%** | 36% | 38% | 236.95 |
| C0 random-trained recurrent PPO | Random held per outage | **0%** | **2.65%** | **100%** | **100%** | −2.04 |

The new B0 42% versus old fixed-trained B0 38% *under random-outage evaluation* represents **two additional successes among 50 validation scenarios**, with one training seed per recipe and possible training-wrapper differences. Original fixed-trained B0 **58%** was measured under the *different fixed-0.5 evaluation condition* and is not a like-for-like estimate of a masking-training effect. Do not claim randomized training improved PPO robustly or proved recurrence cannot work.

A direct final-checkpoint fault-isolation test of **new random-trained C** on ten validation scenarios found **0% success and 2.2301% route** under **clean observations** and **0% success and 2.2248% route** under *fixed-0.5* dropout; every episode ended off-road and with the logged generic collision flag. Thus its final failure is not specifically dependent on random dropout at inference time.

### A4. Random-trained recurrent checkpoint deterioration: a functional earlier policy

This is the key newly observed distinction. The new C was evaluated at three intermediate periodic checkpoints under the **same random-outage protocol used during training**, all on the identical **50 validation scenarios 1000–1049**:

| New random-trained C checkpoint | Random-outage success | Mean route completion | Off-road | Any collision | Mean reward |
|---|---:|---:|---:|---:|---:|
| 614,400 | **26%** | **62.47%** | 36% | 50% | 170.50 |
| 1,433,600 | 16% | 60.26% | 44% | 46% | 165.30 |
| 1,843,200 | 18% | 57.84% | 56% | 44% | 169.94 |
| Final, 2,007,040 | **0%** | **2.65%** | **100%** | **100%** | −2.04 |

Separately, under **clean** evaluation on **10** of the validation scenarios, new C checkpoints at 614,400, 1,433,600, and 1,843,200 steps achieved **50%, 40%, and 20% success**, with **81.52%, 78.61%, and 69.77%** mean route completion, versus **0% / 2.23%** for the final checkpoint. These 10-scenario observations corroborate that earlier policies could drive but are less reliable estimates than the 50-scenario trained-condition results.

**Supported inference:** training with random-outage replacement *did* generate a functional recurrent policy at an earlier checkpoint, followed by severe deterioration at the final saved model. The 1.8432M-to-final difference was **−18 percentage points success** and **−55.19 percentage points mean route completion** under the same randomized validation condition. The exact harmful update and mechanism have **not** been located. A comparison of new C's pre-final-update `agent_c_2007040_steps.zip` with its post-update `final.zip` is **not yet reported**. Validation-selected earlier checkpoints do **not** automatically become an unbiased final-test method.

### A5. Scientific interpretation, caveats and evidence preservation

- The **original five-seed study** still favors the implemented feedforward PPO B over original recurrent PPO C at the final full-budget checkpoints, but demonstrates substantial seed dependence and non-universal late deterioration.
- The **new random-training pilot** has a particularly poor **full-budget final C policy** despite nontrivially successful intermediate C checkpoints. It is not evidence that random replacement is always wrong, that recurrence is intrinsically harmful, or that the exact cause is recurrent-state corruption / optimizer instability.
- Fixed-0.5 versus random-outage replacements can be interpreted as **different sensor-corruption semantics**; neither has an explicit missingness flag. Random valid-range values can look physically meaningful to the policy. Training on random values and evaluating frozen fixed-trained policies under random values answer **different research questions**.
- These are **validation-only**, heavily explored results. There is one new random-trained B seed and one new random-trained C seed; paired trajectories within a training seed are not independent training replications. No reserved final-test scenarios **2000–2099** were accessed in the supplied evidence.
- Before attributing changes to the random training mask, inspect the exact saved run-specific source/configuration of `agent_random` versus the frozen original B/C wrappers, reward, scenario RNG and recurrent-state logic. Potential optimizer-update instability is a **hypothesis**, not a proven root cause.
- **Never modify historical run artifacts or this draft's earlier sections to force a preferred narrative.** For project-level chronology, full pilot tables, process status, checkpoint provenance, and exact evaluation artifact locations, see the **append-only Sections 22–29** added to `AgentC_ProjectLog` on November 11. Preserve `episodes.csv`, `summary.json`, model ZIP files, `run.json`, progress logs, and original pasted console evidence.

**Latest evidence locations:**

- Frozen-policy random-mask diagnostic: `results/agent_c/diagnostics/random_mask_val50_20261110T185459_058049Z/`.
- Random-trained model roots: `results/agent_random/b_rand_outage_p30_2m_s0/`, `results/agent_random/c_rand_outage_p30_2m_s0/`.
- New random-trained 50-scenario final validation: B `evaluation_random/random_outage_20261111T032748_460622Z/`, C `evaluation_random/random_outage_20261111T032808_685437Z/`.
- New C 50-scenario intermediate random-outage evaluations: `evaluation_random_ckpt/agent_c_614400_steps_random_outage_20261111T060027_075203Z/`, `...1433600_steps_random_outage_20261111T060200_344721Z/`, `...1843200_steps_random_outage_20261111T060327_592254Z/`.
- User-provided full console output of the last three 50-scenario evaluations: `Pasted text(20261111-060333).txt`, retained alongside this update as supporting evidence.

**Append-only integrity statement:** the November 9 text preceding this appendix is unchanged, including its provisional claims and planned next steps; this appendix updates the empirical record without rewriting earlier evidence or silently resolving uncertain issues.
<!-- END HISTORICAL RESULTS DRAFT -->

---

**End of consolidated Agent C project log.** The current primary experimental record is complete through November 15, 2026, subject to the explicit missing final-test and open-causal-mechanism limitations above. Any subsequent memory-reset experiment should be appended as a new dated section, with validated artifacts, **not** inserted retroactively into the original outcome narrative.

---

## 18. Completed 20-seed LSTM memory-reset experiment

**Execution date:** November 15, 2026, U.S. Central (session directory timestamp November 16 UTC).  
**Status:** **COMPLETE**; 20 trained policies × 4 conditions × 50 validation episodes = **4,000 executed simulator episodes**.  
**Experiment type:** **Post hoc, validation-only, evaluation-time intervention on original fixed-0.5-trained Agent C final checkpoints. No retraining and no test-set access.**  
**Local Windows evidence:** `results/agent_c/diagnostics/lstm_memory20_20261116T012723_454670Z/`.  
**Key output:** `per_seed_comparison.csv` in that session; retain the original per-condition `episodes.csv`/metadata/summary outputs for exact underlying values.  
**Source record:** the user-provided complete PowerShell console transcript `Pasted text(20261116-035349).txt` plus the earlier two-seed validation transcript from the same session. The tables below are calculated from the console's **rounded summaries** (route to one decimal place), so very small numeric discrepancies relative to unrounded CSVs are possible.

### 18.1 What was tested and why

The prior C0/C1 frozen-model experiment suggested that forcibly clearing hidden/cell state before every decision **improved** both final policies' route completion, under clean and 30% missing-data observation conditions. This prompted the hypothesis that retained recurrent state might be harmful generally, perhaps especially during sensor outages. **The original 20-seed extension was necessary because two selected training seeds could be unrepresentative.**

For every original Agent C `final.zip`, the diagnostic ran **the same 50 validation scenarios (1000–1049)** under a 2×2 evaluation design:

1. `clean_retain`: 0% lane-state dropout; normal LSTM state retention, reset at episode start;
2. `clean_reset`: 0% dropout; clear LSTM state before **every** decision;
3. `dropout30_retain`: original 30% paired three-step fixed-0.5 dropout, normal retention;
4. `dropout30_reset`: same 30% dropout, but clear state before every decision.

All models were trained independently with the **same original fixed-0.5 30% dropout recipe**, for 2,007,040 environment decisions each; only the **frozen-policy evaluation state handling and evaluation dropout condition** varied here. The procedure retained the original evaluation pipeline's 275-feature observation, environment configuration, deterministic actions, scenario selection and seeded masking rules. In every run, the hidden/cell state was correctly cleared at scenario onset; reset intervention additionally cleared state before every subsequent action. **Reset evaluation is out of the training distribution** and does not re-create a separately trained feedforward PPO architecture.

The first two training seeds were evaluated separately. All eight C0/C1 condition results reproduced the earlier retained/reset evaluations, including C0 clean 51.0→70.7% route and masked 35.1→61.5%, and C1 clean 30.5→33.9% and masked 24.7→33.6%. The main controller then resumed the *same existing session*, skipped those eight completed evaluations, and evaluated seeds 2–19 without overwriting them. The final console states `ANALYSIS: 20 complete training seeds` and `COMPLETE`. In the full set the `dropout30_retain` condition also reproduces the original C cohort's **19.0% success / 55.18% mean route / 55.6% off-road**, a particularly useful independent baseline check.

### 18.2 Final aggregate results

Values below are arithmetic means over **20 independently trained models**, each evaluated on 50 common validation scenarios. Route/success/off-road values are percentages. A lower off-road rate is better.

| Evaluation condition | Mean destination success | Mean route completion | Mean off-road rate |
|---|---:|---:|---:|
| Clean, retained memory | **23.9%** | **60.82%** | **44.7%** |
| Clean, reset each decision | 15.0% | 47.74% | 59.2% |
| Original 30% dropout, retained memory | **19.0%** | **55.18%** | **55.6%** |
| Original 30% dropout, reset each decision | 11.6% | 42.29% | 67.5% |

**Per-seed paired average change, reset minus retain** (negative route/success means that resetting hurt performance):

| Metric | Clean condition: mean change [approx. 95% t CI] | 30% dropout: mean change [approx. 95% t CI] |
|---|---:|---:|
| Destination success | **−8.9 pp** [−16.4, −1.4] | **−7.4 pp** [−12.7, −2.1] |
| Route completion | **−13.08 pp** [−24.41, −1.74] | **−12.89 pp** [−22.55, −3.23] |
| Off-road rate | **+14.5 pp** [+0.5, +28.5] | **+11.9 pp** [+0.7, +23.1] |

The 95% intervals above use **paired differences at the independent training-seed level**, not a false assumption that 1,000 scenarios per condition are 1,000 independent learned policies. They are **exploratory**, conditional on these same validation scenarios and the repeated examination of many candidate analyses. Nominal two-sided t-test p-values for *route* are approximately **0.026 clean** and **0.0116 masked**, without multiple-comparison adjustment. Statistical significance is not a mechanistic explanation.

For mean route completion, the effect of resetting was *numerically almost the same* with and without dropout. The preregistered interaction on per-seed route differences,

`(reset − retain at 30% dropout) − (reset − retain at 0% dropout)`,

averaged **+0.19 percentage points** (approximate 95% paired t CI **[−3.67, +4.04] pp**, nominal `p≈0.921`). **There is no measured evidence here of a larger average reset penalty specifically because observations are masked.** This does *not* prove identical mechanisms or exclude small dropout-specific interactions.

### 18.3 Complete per-seed success and route ledger

The table below includes **every seed 0–19**, including the previously completed C0/C1 runs. All values come from the supplied console output. A positive `Δroute` means resetting helps that policy; a negative number means normal recurrent memory is beneficial for that trained policy under the tested evaluation.

| Seed | Clean success retain → reset | Clean route retain → reset | 30% success retain → reset | 30% route retain → reset | 30% Δroute reset − retain |
|---:|---:|---:|---:|---:|---:|
| 0 | 22% → 28% | 51.0% → 70.7% | 12% → 22% | 35.1% → 61.5% | +26.4 pp |
| 1 | 0% → 0% | 30.5% → 33.9% | 0% → 0% | 24.7% → 33.6% | +8.9 pp |
| 2 | 12% → 14% | 50.4% → 51.7% | 14% → 4% | 51.0% → 41.1% | -9.9 pp |
| 3 | 36% → 44% | 70.4% → 76.9% | 26% → 32% | 60.8% → 63.5% | +2.7 pp |
| 4 | 32% → 4% | 70.8% → 28.2% | 32% → 4% | 70.2% → 26.2% | -44.0 pp |
| 5 | 14% → 16% | 53.1% → 56.4% | 12% → 10% | 50.7% → 53.7% | +3.0 pp |
| 6 | 12% → 18% | 55.5% → 55.8% | 14% → 12% | 54.4% → 49.0% | -5.4 pp |
| 7 | 32% → 12% | 68.5% → 46.6% | 30% → 10% | 66.8% → 42.3% | -24.5 pp |
| 8 | 22% → 22% | 62.0% → 62.5% | 18% → 20% | 58.0% → 58.6% | +0.6 pp |
| 9 | 16% → 12% | 56.2% → 54.5% | 12% → 12% | 53.9% → 53.1% | -0.8 pp |
| 10 | 24% → 2% | 58.8% → 17.5% | 18% → 0% | 57.0% → 13.1% | -43.9 pp |
| 11 | 30% → 14% | 72.1% → 48.5% | 24% → 14% | 61.0% → 46.0% | -15.0 pp |
| 12 | 26% → 20% | 61.3% → 57.5% | 14% → 16% | 50.2% → 48.2% | -2.0 pp |
| 13 | 42% → 16% | 78.0% → 49.2% | 34% → 10% | 67.0% → 40.8% | -26.2 pp |
| 14 | 24% → 6% | 61.2% → 39.9% | 22% → 6% | 60.2% → 36.1% | -24.1 pp |
| 15 | 32% → 30% | 70.4% → 71.7% | 30% → 26% | 67.5% → 59.7% | -7.8 pp |
| 16 | 16% → 0% | 48.7% → 3.3% | 12% → 0% | 45.4% → 3.3% | -42.1 pp |
| 17 | 54% → 0% | 81.7% → 3.7% | 26% → 0% | 55.6% → 3.7% | -51.9 pp |
| 18 | 16% → 14% | 58.2% → 58.4% | 18% → 16% | 57.3% → 57.7% | +0.4 pp |
| 19 | 16% → 28% | 57.5% → 67.9% | 12% → 18% | 56.8% → 54.6% | -2.2 pp |

Under 30% dropout, resetting **reduced route completion for 14 of 20 seeds** and improved it for 6. For success, it reduced outcomes for 13 seeds, improved 5 and tied 2. In contrast, under clean observations, route improved for 10 and fell for 10, but losses in some models were much more severe, explaining the large *negative mean* despite an even split in the sign count. The median per-seed reset-minus-retain route effect was approximately **−6.6 pp at 30%** and **−0.75 pp clean**: **the mean and direction counts tell different but compatible parts of a highly heterogeneous distribution**.

Particularly informative examples:

- **C0** (the original hypothesis-forming seed): route **35.1%→61.5%** with dropout and **51.0%→70.7%** clean. This seed genuinely benefits from artificial state resets.
- **C4**: dropout route **70.2%→26.2%**, success **32%→4%**; reset sharply worsens the same policy.
- **C10**: dropout route **57.0%→13.1%**, success **18%→0%**; memory retention matters substantially for useful control.
- **C16**: route **45.4%→3.3%** with dropout, and **48.7%→3.3%** clean; the reset policy effectively fails to progress.
- **C17**: dropout route **55.6%→3.7%** and clean route **81.7%→3.7%**; success in the clean condition falls **54%→0%**. This is a strong demonstration that at least some learned recurrent policies critically depend on their historical state.

### 18.4 Scientific conclusion: revised from the two-seed hypothesis

**The hypothesis that retaining LSTM memory is broadly harmful is contradicted by this broader experiment.** For the average trained Agent C policy, **retaining** LSTM state improves success, route completion, and off-road performance relative to forcing a new state before every action. Some individual seeds, notably C0 and C1, have the opposite outcome. There is therefore no universal direction of the intervention across seeds and no reliable dropout-specific average effect.

This overturns the proposed *mechanistic shortcut*, **not** the original project conclusion that Agent C's complete Recurrent PPO training recipe underperformed Agent B. Under original 30% conditions with normal memory retained, C is still only **19.0%** mean success, compared with B's **50.9%**. Put differently: **C generally benefits from using its own recurrent state, yet remains substantially worse than B.** It is not defensible to explain that gap by asserting the LSTM is always a harmful or unused component.

This result also does **not** prove the recurrent state is optimal, the recurrent optimizer has no problems, or LSTM would beat PPO B if more thoroughly tuned. Forced per-decision memory erasure is a large intervention on a model trained to rely on recurrence. A policy's collapse when that required input is removed establishes dependence, not that the component's learned representation is ideal or that PPO interacted correctly with its recurrent weights. The 20-seed learning-curve finding—C learned less effectively than B *throughout* much of training—remains an important unresolved clue. Candidate explanations include recurrent optimization choices, missingness representation, network capacity and brittle action policies. **None has a proven unique causal attribution.**

### 18.5 Reproducibility, evidence preservation and next scientific step

Original Windows experiment commands:

```powershell
cd C:\Projects\MetaDriveRL
.\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --dry-run
.\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --seeds 0,1 --episodes 50
.\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --session lstm_memory20_20261116T012723_454670Z --resume --seeds 0-19 --episodes 50
```

Experiment code: `agent_c/run_memory_20seed.py` and `agent_c/eval_memory_reset.py`; primary reference evaluator: `agent_c/evaluate_agent_c.py`. Preserve the run metadata, frozen checkpoints, source snapshots, 4,000-episode result directory, per-condition `episodes.csv` files, comparison CSV, and original console transcript. If archiving to Git, **add source code, this Markdown log and small result summaries; do not accidentally commit 20×100 large checkpoint ZIPs or bulky simulator artifacts.** The revised Markdown is an analysis document, not a mutation of any trained model or evaluation directory.

For a causal explanation of why the *trained* C policies underperform B, the next high-information work would be a **predefined, controlled training intervention** that targets a specific suspected mechanism (e.g. recurrent PPO update stability) while preserving fixed evaluation and independent training seeds, **rather than treating the artificial reset intervention as proof of an optimizer bug**. Because this is beyond the original completed project and uses heavily explored validation data, any additional performance claims require a separately documented protocol and a reserved, genuinely held-out evaluation when appropriate.

**Final Agent C status as of this entry:** Original 20-seed experiment frozen; 20-seed checkpoint sweeps and 20-seed memory ablation completed; primary B/C performance gap confirmed; the claim of a broadly harmful retained LSTM state rejected; exact cause of low C learning performance still unresolved. Reserved final-test IDs `2000–2099` were not used in this diagnostic.

