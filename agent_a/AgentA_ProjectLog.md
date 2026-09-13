# Agent A Project Log

## September 7, 2026 — Agent A initial devlopment 

Created the first working version of Agent A using standard PPO. 

Agent A starts with randomly initialized neural-network weights (called untrained in the table below) and learns entirely through its interactions with the simulator.

MetaDrive’s built-in expert is not being used to train it.

Confirmed that the complete pipeline works:

* Train Agent A without rendering the actual video footage (Faster sim times)
* Save copies of Agent A weights at different stages of training 
* Test saved versions of Agent A on new roads
    After training, we load a saved versions of AgentA and let that version of Agent A drive on different road seeds than those used during training.   
    Training scenarios: seeds 0–99
    Validation scenarios: seeds 1000–1049
    This tests whether Agent A learned general driving behavior instead of only becoming familiar with its training roads.
* Record success, collisions, off-road events, route completion, reward, and episode length
* Watch selected episodes in a live MetaDrive window

Note: Exact training settings, PPO hyperparameters, reward calculations, will be documented after the Agent A development process is finalized.

    We will want this for the final report but for now stay out of the weedy details

## Initial Results

| Metric                   | Untrained | After 100k Steps |
| ------------------------ | --------: | ---------------: |
| Destination success      |        0% |               0% |
| Average route completion |     11.1% |            25.1% |
| Vehicle collision rate   |        0% |              60% |
| Off-road rate            |       40% |              40% |
| Timeout rate             |       60% |               0% |

The untrained agent moved extremely slow and drifted off the road. 

After training, the agent drove faster and traveled farther, showing that PPO was learning. However, it swerved across lanes and frequently collided with traffic.

This means the agent learned to pursue speed and forward progress, but it has not yet learned safe or stable driving. 

## Add lateral reward 1.0 - 100k steps [ Test time of ~ 8 mins]

Next enable MetaDrive’s lateral reward weighting (Reduce the agent’s forward-progress reward when it moves away from the center of its lane.). 
I'm changing only this setting so that we can determine whether it improves lane control. Look in agent_a_config.py for the setting(s)
nope did not help much. Increasing step number instead of changing rewards

## 1.1 — Longer Training with Lateral Reward — 500k Steps [ Test time of ~ 45 mins]

Compared with the 100,000-step version, the 500,000-step agent increased average route completion from 24.1% to 28.4% and reduced the collision rate from 60% to 50%. However, its off-road rate increased from 50% to 80%, and neither version successfully reached a destination. This suggests that longer training produced only limited improvement and did not solve the unsafe-driving behavior.

I dug into why it was failing at this point. On several of the seeds the car is full throttling...agent has gotten better at steering and route following but not speed control.

going faster tends to produce more immediate progress reward too. Then if it eventually flies off the road, MetaDrive only replaces that one terminal step with: -5 points. That is weak compared with an episode like seed 1008 where Agent A accumulated about +214 total reward despite failing.

## 1.2 — Remove Speed Reward — 100k Steps[ Test time of ~ 8 mins]

Speed reward test: Set speed_reward from 0.1 to 0.0 and started a 100k-step to test whether removing the explicit speed bonus reduces Agent A’s full-throttle behavior.
did not work. still full throttle

## 1.3 Increase Crash and Off-Road Penalties — 100k Steps [ Test time of ~ 8 mins]

increase crash and off-road penalties to test whether stronger failure costs improve speed control and safer driving
Changed from 5.0 -> 20.0

'out_of_road_penalty': 20.0,
'crash_vehicle_penalty': 20.0,
'crash_object_penalty': 20.0


Increasing crash/off-road penalties to 20 eliminated the full-throttle behavior


## 1.4 Add 40 km/h Speed Cap — 100k Steps [Test time of ~8 mins]

Results:
- Success rate: 0%
- Mean route completion: 37.8%
- Vehicle collision rate: 60%
- Off-road rate: 40%
- Mean episode length: 147.7 steps

The 40 km/h cap substantially improved route completion compared with the original 100k Agent A (~24.1% -> 37.8%) and allowed the agent to survive longer.

However, Agent A still commanded full throttle on every step tested on seed 1008 (130/130 actions). Its speed stayed near the 40 km/h limit, showing that the speed cap improved driving performance mechanically but did not cause the PPO policy itself to learn meaningful speed control.

For comparison, the MetaDrive expert used full throttle on only 27/737 steps and averaged 17.7 km/h on the same seed.

# Agent A Project Log

## September 7, 2026 — Agent A initial development

Created the first working version of Agent A using standard PPO.

Agent A starts with randomly initialized neural-network weights and learns entirely through interaction with MetaDrive.

MetaDrive's built-in expert is not used to train Agent A. It is used only as a diagnostic/reference controller.

Confirmed that the complete pipeline works:

* Train Agent A without rendering video to make simulation faster.
* Save Agent A checkpoints at different stages of training.
* Test saved checkpoints on roads that were not used during training.
  * Training scenarios: seeds 0–99
  * Validation scenarios: seeds 1000–1049
  * Reserved final test scenarios: seeds 2000–2099
* Record success, collisions, off-road events, route completion, reward, and episode length.
* Watch selected episodes in a live MetaDrive window.
* Run detailed per-step diagnostics for Agent A and MetaDrive's expert under the same environment configuration.

> Note: Exact PPO hyperparameters, reward calculations, and final methodology will be documented after Agent A development is finalized.

---

## Initial Results

| Metric | Untrained | After 100k Steps |
| --- | ---: | ---: |
| Destination success | 0% | 0% |
| Average route completion | 11.1% | 25.1% |
| Vehicle collision rate | 0% | 60% |
| Off-road rate | 40% | 40% |
| Timeout rate | 60% | 0% |

The untrained agent moved extremely slowly and drifted off the road.

After training, Agent A drove faster and traveled farther, showing that PPO was learning. However, it swerved across lanes and frequently collided with traffic.

The agent learned to pursue forward progress before it learned safe or stable driving.

---

## 1.0 — Enable Lateral Reward — 100k Steps

Enabled MetaDrive's lateral reward weighting, which reduces forward-progress reward when the vehicle moves away from the center of its lane.

Only this setting was changed so that its effect on lane control could be isolated.

Result: little improvement. Mean route completion was about 24.1%, with 0% success. Longer training was tested next rather than continuing to change reward terms.

---

## 1.1 — Longer Training with Lateral Reward — 500k Steps

Compared with the 100k lateral-reward version, the 500k agent increased mean route completion from about 24.1% to 28.4% and reduced the any-collision rate from 60% to 50%. However, the off-road rate increased from 50% to 80%, and no validation route was completed.

Visual inspection showed that Agent A generally stayed on the road during straightforward sections but became unstable around intersections and road transitions.

Conclusion: longer training produced limited, non-monotonic improvement and did not solve the unsafe-driving behavior.

---

## 1.2 — Remove Explicit Speed Reward — 100k Steps

Changed `speed_reward` from `0.1` to `0.0` while keeping the other main settings unchanged.

10-seed validation:

| Metric | Result |
| --- | ---: |
| Success | 0% |
| Mean route completion | 31.2% |
| Vehicle collision | 30% |
| Any collision | 40% |
| Off-road | 70% |

On validation seed 1008, Agent A still commanded full throttle for all 73 steps.

Conclusion: removing the explicit speed reward did not eliminate the full-throttle behavior. The forward-progress incentive in the reward remained strong enough to encourage aggressive acceleration.

---

## 1.3 — Increase Crash and Off-Road Penalties — 100k Steps

With `speed_reward=0`, increased the main crash/off-road penalties from 5 to 20.

10-seed validation:

| Metric | Result |
| --- | ---: |
| Success | 0% |
| Mean route completion | 7.2% |
| Vehicle collision | 0% |
| Any collision | 0% |
| Off-road | 100% |

The stronger penalties reduced the full-throttle behavior, but driving performance collapsed.

Conclusion: simply increasing penalties is not a useful solution. No additional reward or penalty shaping will be added for now.

---

## 1.4 — Add 40 km/h Vehicle Speed Cap — 100k Steps

Added a 40 km/h maximum vehicle speed using MetaDrive's per-agent vehicle configuration.

This is a physical/environment constraint rather than a new reward or penalty. If retained, it must remain identical for Agents A, B, and C.

10-seed validation:

| Metric | Result |
| --- | ---: |
| Success | 0% |
| Mean route completion | 37.8% |
| Vehicle collision | 60% |
| Any collision | 60% |
| Off-road | 40% |
| Mean episode length | 147.7 |

This was a substantial route-completion improvement over the earlier 100k baseline.

However, on seed 1008 Agent A still commanded full throttle for all 130 steps and simply drove near the imposed speed cap.

Conclusion: the speed cap improved the physical behavior and allowed the agent to travel farther, but it did not prove that PPO had learned meaningful longitudinal speed control.

---

## 1.5 — Increase PPO Network Size to 256×256 — 100k Steps

Changed the policy/value network from 64×64 hidden layers to 256×256 while keeping the capped environment and other main settings unchanged.

10-seed validation:

| Metric | 64×64 | 256×256 |
| --- | ---: | ---: |
| Success | 0% | 0% |
| Mean route completion | 37.8% | 34.9% |
| Any collision | 60% | 70% |
| Off-road | 40% | 30% |

Conclusion: increasing network capacity did not improve Agent A at 100k steps. The configuration was reverted to 64×64.

---

## 1.6 — 40 km/h Speed Cap with Longer Training — 500k Steps

Trained a fresh 64×64 PPO agent for approximately 500k steps using the 40 km/h speed cap and original reward settings.

The first 10-seed validation produced the first successful validation route.

A later evaluation across all 50 validation seeds gave:

| Metric | 500k Final |
| --- | ---: |
| Success | 10% |
| Mean route completion | 50.2% |
| Vehicle collision | 32% |
| Any collision | 32% |
| Off-road | 58% |
| Mean reward | 118.2 |
| Mean episode length | 170.3 |

Agent A completed 5 of 50 unseen validation routes.

Conclusion: the speed-capped 500k configuration was the first version to demonstrate repeatable route completion on unseen validation scenarios, but a 10% success rate is still too low to call it a dependable clean baseline.

---

# September 8, 2026 — Longer-Training Investigation

## 1.7 — 3 Million Step Training Run

A fresh 64×64 PPO run was trained with the same 40 km/h capped configuration for 3,000,320 actual environment steps.

Training time:

* Elapsed: 16,573.4 s
* Approximately 4 h 36 min
* Approximately 181 FPS

The final 3M model did **not** improve over the 500k models.

Final 10-seed validation:

| Metric | 3M Final |
| --- | ---: |
| Success | 0% |
| Mean route completion | 37.7% |
| Vehicle collision | 30% |
| Any collision | 30% |
| Off-road | 70% |
| Mean episode length | 144.4 |

Representative checkpoints from the same 3M run were also evaluated:

| Checkpoint | Success | Mean route | Any collision | Off-road |
| --- | ---: | ---: | ---: | ---: |
| 512k | 0% | 45.4% | 50% | 50% |
| ~1.0M | 0% | 42.7% | 60% | 50% |
| ~1.5M | 0% | 17.3% | 10% | 90% |
| ~2.0M | 0% | 37.0% | 30% | 70% |
| ~2.5M | 0% | 39.7% | 30% | 70% |
| 3.0M final | 0% | 37.7% | 30% | 70% |

The large drop around 1.5M shows that PPO performance was strongly non-monotonic. The policy later partially recovered, but the final 3M model was still worse than the useful ~500k region.

Conclusion: **training longer by itself is not solving Agent A.**

---

## 1.8 — 50-Seed Comparison Near 500k

Because 10 validation seeds are noisy, the separate 500k final model and the 512k checkpoint from the 3M run were both evaluated on all 50 validation seeds.

| Metric | Separate 500k Final | 3M Run @ 512k |
| --- | ---: | ---: |
| Success | 10% | 10% |
| Mean route completion | 50.2% | 55.2% |
| Vehicle collision | 32% | 24% |
| Any collision | 32% | 24% |
| Off-road | 58% | 66% |
| Mean reward | 118.2 | 125.1 |
| Mean episode length | 170.3 | 188.8 |

The 512k checkpoint has better route completion, fewer collisions, higher reward, and longer episodes. The separate 500k model has the lower off-road rate.

Therefore, the 512k checkpoint is a strong current performance candidate, but it is not unambiguously safer on every metric. A final checkpoint-selection rule should be declared before choosing the frozen Agent A baseline.

Most importantly, both runs support the same conclusion: useful performance appears around roughly 500k steps, and simply extending training to several million steps does not reliably improve the policy.

---

## 1.9 — Successful Seed 1025 Diagnostic

Ran Agent A and MetaDrive's built-in expert on validation seed 1025 using the same Agent A environment configuration.

Agent A, 512k checkpoint:

* 242 steps
* Success: yes
* Route completion: 98.4%
* Vehicle collision: no
* Off-road: no
* Reward: 222.18
* Termination: destination reached

MetaDrive built-in expert:

* 562 steps
* Success: yes
* Route completion: 98.4%
* Vehicle collision: no
* Off-road: no
* Reward: 253.54
* Termination: destination reached

For both controllers, the navigation portion of the observation matched MetaDrive's internal navigation values.

This confirms that Agent A can successfully complete at least some unseen validation routes and that the navigation information reaching the policy is consistent with MetaDrive's internal state.

The diagnostic console output does **not** by itself establish whether the 512k policy learned meaningful throttle/brake control. The saved per-step CSV should be inspected before making that claim.

---

## Current Agent A Status

Agent A is no longer random and can complete some unseen validation routes, but it is not yet a dependable clean-driving baseline.

Current evidence:

* The 40 km/h speed cap materially improved route completion.
* Increasing network size did not help.
* Removing the speed reward did not eliminate full-throttle behavior.
* Stronger penalties damaged driving performance.
* Longer training beyond roughly 500k steps did not reliably improve the policy.
* PPO performance is non-monotonic and can substantially regress during a long run.
* Across 50 validation seeds, current ~500k policies succeed on about 10% of routes.
* The reserved final test seeds remain untouched.

### Next technical question

Before launching another long training run, investigate why the current PPO setup is unstable and whether it has learned real longitudinal control.

In particular, compare the current Stable-Baselines3 PPO training setup with MetaDrive's public PPO training example, including rollout/training-batch size, minibatch size, scenario diversity, and total training procedure.

Change one factor at a time so that the effect of each intervention remains interpretable.

# Agent A Project Log

## September 7, 2026 — Agent A initial development

Created the first working version of Agent A using standard PPO.

Agent A starts with randomly initialized neural-network weights and learns entirely through interaction with MetaDrive.

MetaDrive's built-in expert is not used to train Agent A. It is used only as a diagnostic/reference controller.

Confirmed that the complete pipeline works:

* Train Agent A without rendering video to make simulation faster.
* Save Agent A checkpoints at different stages of training.
* Test saved checkpoints on roads that were not used during training.
  * Training scenarios: seeds 0–99
  * Validation scenarios: seeds 1000–1049
  * Reserved final test scenarios: seeds 2000–2099
* Record success, collisions, off-road events, route completion, reward, and episode length.
* Watch selected episodes in a live MetaDrive window.
* Run detailed per-step diagnostics for Agent A and MetaDrive's expert under the same environment configuration.

> Note: Exact PPO hyperparameters, reward calculations, and final methodology will be documented after Agent A development is finalized.

---

## Initial Results

| Metric | Untrained | After 100k Steps |
| --- | ---: | ---: |
| Destination success | 0% | 0% |
| Average route completion | 11.1% | 25.1% |
| Vehicle collision rate | 0% | 60% |
| Off-road rate | 40% | 40% |
| Timeout rate | 60% | 0% |

The untrained agent moved extremely slowly and drifted off the road.

After training, Agent A drove faster and traveled farther, showing that PPO was learning. However, it swerved across lanes and frequently collided with traffic.

The agent learned to pursue forward progress before it learned safe or stable driving.

---

## 1.0 — Enable Lateral Reward — 100k Steps

Enabled MetaDrive's lateral reward weighting, which reduces forward-progress reward when the vehicle moves away from the center of its lane.

Only this setting was changed so that its effect on lane control could be isolated.

Result: little improvement. Mean route completion was about 24.1%, with 0% success. Longer training was tested next rather than continuing to change reward terms.

---

## 1.1 — Longer Training with Lateral Reward — 500k Steps

Compared with the 100k lateral-reward version, the 500k agent increased mean route completion from about 24.1% to 28.4% and reduced the any-collision rate from 60% to 50%. However, the off-road rate increased from 50% to 80%, and no validation route was completed.

Visual inspection showed that Agent A generally stayed on the road during straightforward sections but became unstable around intersections and road transitions.

Conclusion: longer training produced limited, non-monotonic improvement and did not solve the unsafe-driving behavior.

---

## 1.2 — Remove Explicit Speed Reward — 100k Steps

Changed `speed_reward` from `0.1` to `0.0` while keeping the other main settings unchanged.

10-seed validation:

| Metric | Result |
| --- | ---: |
| Success | 0% |
| Mean route completion | 31.2% |
| Vehicle collision | 30% |
| Any collision | 40% |
| Off-road | 70% |

On validation seed 1008, Agent A still commanded full throttle for all 73 steps.

Conclusion: removing the explicit speed reward did not eliminate the full-throttle behavior. The forward-progress incentive in the reward remained strong enough to encourage aggressive acceleration.

---

## 1.3 — Increase Crash and Off-Road Penalties — 100k Steps

With `speed_reward=0`, increased the main crash/off-road penalties from 5 to 20.

10-seed validation:

| Metric | Result |
| --- | ---: |
| Success | 0% |
| Mean route completion | 7.2% |
| Vehicle collision | 0% |
| Any collision | 0% |
| Off-road | 100% |

The stronger penalties reduced the full-throttle behavior, but driving performance collapsed.

Conclusion: simply increasing penalties is not a useful solution. No additional reward or penalty shaping will be added for now.

---

## 1.4 — Add 40 km/h Vehicle Speed Cap — 100k Steps

Added a 40 km/h maximum vehicle speed using MetaDrive's per-agent vehicle configuration.

This is a physical/environment constraint rather than a new reward or penalty. If retained, it must remain identical for Agents A, B, and C.

10-seed validation:

| Metric | Result |
| --- | ---: |
| Success | 0% |
| Mean route completion | 37.8% |
| Vehicle collision | 60% |
| Any collision | 60% |
| Off-road | 40% |
| Mean episode length | 147.7 |

This was a substantial route-completion improvement over the earlier 100k baseline.

However, on seed 1008 Agent A still commanded full throttle for all 130 steps and simply drove near the imposed speed cap.

Conclusion: the speed cap improved the physical behavior and allowed the agent to travel farther, but it did not prove that PPO had learned meaningful longitudinal speed control.

---

## 1.5 — Increase PPO Network Size to 256×256 — 100k Steps

Changed the policy/value network from 64×64 hidden layers to 256×256 while keeping the capped environment and other main settings unchanged.

10-seed validation:

| Metric | 64×64 | 256×256 |
| --- | ---: | ---: |
| Success | 0% | 0% |
| Mean route completion | 37.8% | 34.9% |
| Any collision | 60% | 70% |
| Off-road | 40% | 30% |

Conclusion: increasing network capacity did not improve Agent A at 100k steps. The configuration was reverted to 64×64.

---

## 1.6 — 40 km/h Speed Cap with Longer Training — 500k Steps

Trained a fresh 64×64 PPO agent for approximately 500k steps using the 40 km/h speed cap and original reward settings.

The first 10-seed validation produced the first successful validation route.

A later evaluation across all 50 validation seeds gave:

| Metric | 500k Final |
| --- | ---: |
| Success | 10% |
| Mean route completion | 50.2% |
| Vehicle collision | 32% |
| Any collision | 32% |
| Off-road | 58% |
| Mean reward | 118.2 |
| Mean episode length | 170.3 |

Agent A completed 5 of 50 unseen validation routes.

Conclusion: the speed-capped 500k configuration was the first version to demonstrate repeatable route completion on unseen validation scenarios, but a 10% success rate is still too low to call it a dependable clean baseline.

---

# September 8, 2026 — Longer-Training Investigation

## 1.7 — 3 Million Step Training Run

A fresh 64×64 PPO run was trained with the same 40 km/h capped configuration for 3,000,320 actual environment steps.

Training time:

* Elapsed: 16,573.4 s
* Approximately 4 h 36 min
* Approximately 181 FPS

The final 3M model did **not** improve over the 500k models.

Final 10-seed validation:

| Metric | 3M Final |
| --- | ---: |
| Success | 0% |
| Mean route completion | 37.7% |
| Vehicle collision | 30% |
| Any collision | 30% |
| Off-road | 70% |
| Mean episode length | 144.4 |

Representative checkpoints from the same 3M run were also evaluated:

| Checkpoint | Success | Mean route | Any collision | Off-road |
| --- | ---: | ---: | ---: | ---: |
| 512k | 0% | 45.4% | 50% | 50% |
| ~1.0M | 0% | 42.7% | 60% | 50% |
| ~1.5M | 0% | 17.3% | 10% | 90% |
| ~2.0M | 0% | 37.0% | 30% | 70% |
| ~2.5M | 0% | 39.7% | 30% | 70% |
| 3.0M final | 0% | 37.7% | 30% | 70% |

The large drop around 1.5M shows that PPO performance was strongly non-monotonic. The policy later partially recovered, but the final 3M model was still worse than the useful ~500k region.

Conclusion: **training longer by itself is not solving Agent A.**

---

## 1.8 — 50-Seed Comparison Near 500k

Because 10 validation seeds are noisy, the separate 500k final model and the 512k checkpoint from the 3M run were both evaluated on all 50 validation seeds.

| Metric | Separate 500k Final | 3M Run @ 512k |
| --- | ---: | ---: |
| Success | 10% | 10% |
| Mean route completion | 50.2% | 55.2% |
| Vehicle collision | 32% | 24% |
| Any collision | 32% | 24% |
| Off-road | 58% | 66% |
| Mean reward | 118.2 | 125.1 |
| Mean episode length | 170.3 | 188.8 |

The 512k checkpoint has better route completion, fewer collisions, higher reward, and longer episodes. The separate 500k model has the lower off-road rate.

Therefore, the 512k checkpoint is a strong current performance candidate, but it is not unambiguously safer on every metric. A final checkpoint-selection rule should be declared before choosing the frozen Agent A baseline.

Most importantly, both runs support the same conclusion: useful performance appears around roughly 500k steps, and simply extending training to several million steps does not reliably improve the policy.

---

## 1.9 — Successful Seed 1025 Diagnostic

Ran Agent A and MetaDrive's built-in expert on validation seed 1025 using the same Agent A environment configuration.

Agent A, 512k checkpoint:

* 242 steps
* Success: yes
* Route completion: 98.4%
* Vehicle collision: no
* Off-road: no
* Reward: 222.18
* Termination: destination reached

MetaDrive built-in expert:

* 562 steps
* Success: yes
* Route completion: 98.4%
* Vehicle collision: no
* Off-road: no
* Reward: 253.54
* Termination: destination reached

For both controllers, the navigation portion of the observation matched MetaDrive's internal navigation values.

Inspection of the saved per-step CSV later confirmed that Agent A commanded full throttle for all 242 steps of this successful episode. Therefore, although the policy completed the route, it had not learned meaningful longitudinal speed control; the 40 km/h vehicle cap was effectively regulating its maximum speed.

---

## 1.10 — PPO Minibatch Size 64 → 256

Changed only the PPO minibatch size from 64 to 256 and trained a fresh 3M-step run while retaining the 40 km/h speed cap, 64×64 network, learning rate, reward structure, seed, and other main settings.

Representative 10-seed checkpoint results:

| Checkpoint | Success | Mean route | Any collision | Off-road |
| --- | ---: | ---: | ---: | ---: |
| 512k | 0% | 41.1% | 50% | 50% |
| ~1.0M | 20% | 52.4% | 30% | 50% |
| ~1.5M | 10% | 46.7% | 50% | 40% |
| ~2.0M | 10% | 43.4% | 10% | 80% |
| ~2.5M | 10% | 45.9% | 20% | 70% |
| 3.0M final | 0% | 34.7% | 20% | 80% |

Compared with the batch-64 3M run, the batch-256 run avoided the severe collapse observed near 1.5M and produced successful validation episodes at several intermediate checkpoints. The final 3M model still regressed, so longer training remained non-monotonic.

The strongest checkpoint was approximately 1.0M steps. Evaluation across all 50 validation seeds produced:

| Metric | Batch 256 @ ~1.0M |
| --- | ---: |
| Destination success | 12% |
| Mean route completion | 57.7% |
| Vehicle collision | 38% |
| Any collision | 38% |
| Off-road | 50% |
| Mean reward | 134.2 |
| Mean episode length | 196.2 |

This became the strongest overall Agent A checkpoint at that stage.

A detailed diagnostic of successful seed 1000 showed:

* 293 steps
* 293/293 full-throttle commands
* 0 braking steps
* Average speed: 37.5 km/h
* Maximum speed: 41.0 km/h

Conclusion: increasing minibatch size improved route-level performance and training stability, but it did not solve the full-throttle behavior.

---

## 1.11 — Increase Destination Success Reward 10 → 100

Changed only MetaDrive's existing `success_reward` from 10 to 100 while retaining:

* PPO minibatch size = 256
* `n_steps` = 2048
* 64×64 policy/value network
* 40 km/h vehicle speed cap
* Learning rate = 0.0003
* 10 PPO epochs
* Same training scenarios and seed
* Same progress, speed, lateral, crash, and off-road settings

A fresh run was trained for 1,200,128 actual steps in approximately 1 h 42 min.

The ~1.0M checkpoint was evaluated across all 50 validation scenarios:

| Metric | Success Reward 10 | Success Reward 100 |
| --- | ---: | ---: |
| Destination success | 12% | 16% |
| Mean route completion | 57.7% | 58.2% |
| Vehicle collision | 38% | 18% |
| Any collision | 38% | 18% |
| Off-road | 50% | 66% |
| Mean episode length | 196.2 | 198.0 |

The larger success reward produced a modest increase in destination success and mean route completion and a large reduction in vehicle collisions. In raw counts across the 50 validation routes, outcomes changed from 6 successes / 19 collision failures / 25 off-road failures to 8 successes / 9 collision failures / 33 off-road failures. In other words, many failures shifted from collisions to off-road termination rather than becoming successful episodes. Because only one training seed has been used so far, the size of these differences should not yet be treated as statistically robust.

The successful seed-1000 diagnostic again showed:

* 293 steps
* 293/293 full-throttle commands
* 0 braking steps
* Average speed: 37.6 km/h
* Maximum speed: 41.0 km/h

Conclusion: increasing the destination success reward improved some task-level metrics but did **not** change the core longitudinal-control strategy. Agent A still relies on the 40 km/h speed cap and does not voluntarily reduce throttle or brake.

---

## 1.12 — Larger PPO Rollout Buffer — 3M Run Launched

Changed only:

`n_steps = 2048 → 20480`

while retaining:

* PPO minibatch size = 256
* `success_reward = 100`
* 64×64 network
* 40 km/h speed cap
* Learning rate = 0.0003
* 10 PPO epochs
* Same training scenarios and seed
* Same remaining environment and reward configuration

A fresh 3M-step run was launched:

`a_speedcap40_batch256_success100_nsteps20480_3m_s0`

Purpose: test whether collecting a much larger and more diverse block of experience before each PPO optimization cycle improves training stability and prevents the performance regression seen in earlier long runs.

Status at time of this log update: **training in progress**.

---

## Current Agent A Status

Agent A can now complete a subset of unseen validation routes, but it is not yet a dependable clean-driving baseline.

Current best measured result:

* Destination success: 16% across 50 validation scenarios
* Mean route completion: 58.2%
* Vehicle collision rate: 18%
* Off-road rate: 66%
* Mean episode length: 198.0 steps

Important findings so far:

* The 40 km/h speed cap materially improved route completion.
* Increasing the policy network from 64×64 to 256×256 did not help in the short controlled test.
* Removing the explicit speed reward did not eliminate full-throttle behavior.
* Stronger crash/off-road penalties damaged overall driving performance.
* PPO performance is non-monotonic; simply extending training to 3M steps can cause regression.
* Increasing minibatch size from 64 to 256 improved the useful training region and reduced the severe mid-run collapse seen with batch 64.
* Increasing destination success reward from 10 to 100 modestly improved success and sharply reduced collisions in the current single-seed comparison, but increased off-road failures.
* Even successful policies still command full throttle at every decision step and never brake.
* The reserved final test scenarios remain untouched.

### Current Technical Question

The current 3M experiment tests whether increasing PPO rollout size from 2,048 to 20,480 steps improves learning stability.

After this run, the next changes should be selected from evidence in MetaDrive's published training examples, Stable-Baselines3 guidance, and autonomous-driving RL literature rather than continuing ad-hoc hyperparameter tuning.


Reproducibility fix verified: After replacing MetaDrive's OS-random scenario selection with a persistent scenario RNG seeded from the PPO training seed, two independent sequential seed=1 102,400-step runs produced identical episode reward/length sequences across all 150 episodes and bit-for-bit identical final policy weights. The Agent A training reproducibility issue is therefore considered fixed.

## Reproducibility Fix and Controlled 8-Seed Baseline — Sep. 10–11, 2026

### Training reproducibility problem identified

Repeated 500-scenario, 2M-step Agent A runs using the same PPO training seed (`seed=1`) had previously produced very different validation results: approximately 52%, 14%, and 48% destination success. Investigation showed that this was not caused by different neural-network initialization.

The three runs had:
- identical untrained policy weights
- identical weights at the 20,480-step checkpoint
- different weights by the 40,960-step checkpoint
- different training episode sequences before the first PPO update

Inspection of MetaDrive 0.4.3 showed that automatic episode resets call `env.reset()` without an explicit scenario seed. MetaDrive then selects the next scenario using `get_np_random(None)`, whose seed ultimately comes from `os.urandom()`. Therefore, the PPO `--seed` argument controlled PPO/PyTorch randomness but did **not** control the sequence of MetaDrive training scenarios.

A `ReproducibleMetaDriveEnv` subclass was added to `train_agent_a.py`. It uses one persistent NumPy `RandomState` initialized from the PPO training seed and selects the next scenario from the configured training split deterministically.

Two independent sequential 100k-step `seed=1` verification runs were then performed. Both produced:
- identical episode reward/length sequences across all 150 episodes
- bit-for-bit identical final policy weights
- identical PPO training statistics

The Agent A training reproducibility issue is therefore considered fixed. Same seed + same configuration now reproduces the same training trajectory on the current system.

### New controlled Agent A baseline

Because the older 52% model was trained with uncontrolled MetaDrive scenario ordering, it is retained only as a historical development result. Final Agent A selection will use models trained under the new reproducible protocol.

Eight reproducible Agent A runs were trained for 2M requested steps each using training seeds 0–7. All used:
- 500 training scenarios: 0–499
- validation scenarios: 1000–1049
- `map=3`
- `traffic_density=0.10`
- 40 km/h max-speed cap
- PPO learning rate `3e-4`
- `n_steps=20480`
- `batch_size=256`
- `n_epochs=10`
- 64×64 policy/value networks
- `success_reward=100`
- all other current Agent A settings unchanged

Each run completed at 2,007,040 actual environment steps.

| Training Seed | Validation Success | Mean Route Completion | Collision Rate | Off-Road Rate |
|---:|---:|---:|---:|---:|
| 0 | 46% | 75.12% | 36% | 18% |
| 1 | **50%** | **79.48%** | 28% | 22% |
| 2 | 20% | 64.76% | 56% | 24% |
| 3 | 30% | 67.29% | 44% | 28% |
| 4 | 42% | 73.97% | 40% | 18% |
| 5 | 24% | 65.78% | 38% | 38% |
| 6 | 20% | 59.00% | 22% | 60% |
| 7 | 18% | 59.18% | 60% | 22% |

Across all eight seeds:
- mean destination success = **31.25%**
- mean route completion = **68.07%**
- best seed = **seed 1: 50% success, 79.48% route completion**
- worst success = **seed 7: 18%**
- substantial training-seed sensitivity remains even after reproducibility was fixed

This seed sensitivity is now considered genuine PPO/training-seed sensitivity rather than uncontrolled simulator randomness. :contentReference[oaicite:0]{index=0}

### Checkpoint sweep: should training be shortened?

To determine whether 2M steps were unnecessary, checkpoints near 0.5M, 1.0M, 1.5M, and 2.0M were evaluated on validation seeds 1000–1009 for all eight training seeds.

Mean results across the eight training seeds:

| Training Steps | Mean Success | Mean Route Completion |
|---:|---:|---:|
| ~0.5M | 0.0% | 37.17% |
| ~1.0M | 1.25% | 40.79% |
| ~1.5M | 6.25% | 45.36% |
| ~2.0M | **23.75%** | **56.05%** |

Performance generally improved late in training rather than peaking early. The clearest example was seed 1, which had 0% success on the 10-scenario screen at 0.5M, 1.0M, and 1.5M, then reached 50% at 2M. Most other seeds also improved substantially between 1.5M and 2M.

Therefore, the standard training budget will remain at **2M steps** for now. Reducing training duration would risk stopping before the strongest learning occurs. To reduce experiment time instead, future hyperparameter configurations can first be screened on a smaller validation subset, with full 50-scenario validation reserved for promising models. :contentReference[oaicite:1]{index=1}

### Current next step

Agent A is now operating under a reproducible training protocol with an established 8-seed baseline. The next phase is controlled hyperparameter tuning. Candidate configurations will be compared using the same training seeds and therefore the same deterministic training-scenario sequences, allowing performance changes to be attributed much more confidently to the hyperparameter change itself.

I’d treat this as a legitimate engineering/research finding in the project history:

A significant early effort was required to establish deterministic training. MetaDrive’s default episode reset logic selected training scenarios using OS-level randomness, so identical PPO seeds did not reproduce identical training trajectories. After replacing this with a persistent seed-controlled scenario RNG, repeated runs became exactly reproducible. This debugging step was necessary before meaningful hyperparameter comparisons could begin.

That is absolutely worth documenting.

## Agent A Controlled PPO Tuning and Training-Horizon Study — September 12, 2026

After fixing the MetaDrive training-scenario reproducibility issue, Agent A tuning was restarted using a controlled protocol. All comparisons in this section use the reproducible training environment, 500 training scenarios (`0–499`), fixed validation scenarios beginning at seed 1000, and matched PPO training seeds where applicable.

### Reproducible Baseline

The current reproducible Agent A baseline uses:

- PPO
- 500 training scenarios
- Learning rate: `3e-4`
- `n_steps = 20,480`
- `batch_size = 256`
- `n_epochs = 10`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- `clip_range = 0.2`
- 64×64 actor and critic networks
- 40 km/h vehicle speed cap
- Destination success reward = 100
- 2,000,000 requested training steps
- Actual final training step = 2,007,040

Eight independent reproducible baseline runs were previously completed using training seeds 0–7. Across the full 50-scenario validation set, performance remained meaningfully training-seed dependent.

The strongest reproducible baseline run so far is training seed 1:

- Destination success: 50%
- Mean route completion: 79.48%
- Vehicle collision rate: 28%
- Off-road rate: 22%

The mean destination success across all eight reproducible seeds was 31.25%.

---

### Learning-Rate Sweep

A controlled learning-rate sweep was performed while holding all other PPO and environment settings fixed.

Training seeds 0–3 were used for screening, and each model was evaluated on the same first 10 validation scenarios (`1000–1009`).

Previously tested:

- `1e-4`
- `3e-4` baseline

Additional tested learning rates:

- `2e-4`
- `2.5e-4`
- `4e-4`
- `5e-4`

Results:

| Learning Rate | Mean Success | Mean Route Completion |
|---:|---:|---:|
| `1e-4` | 12.5% | 50.0% |
| `2e-4` | 20.0% | 56.7% |
| `2.5e-4` | 22.5% | 57.0% |
| `3e-4` | **27.5%** | **59.5%** |
| `4e-4` | 10.0% | 49.8% |
| `5e-4` | 12.5% | 50.5% |

The sweep produced a reasonably clear performance region:

`1e-4 → 2e-4 → 2.5e-4 → 3e-4` improved overall performance, while increasing the learning rate above `3e-4` caused a substantial decline.

Decision:

- Keep `3e-4` as the current Agent A baseline learning rate.
- Keep `2.5e-4` as a secondary candidate if future experiments reveal an interaction with another PPO parameter.
- Do not continue testing `1e-4`, `2e-4`, `4e-4`, or `5e-4` unless later evidence provides a specific reason.

This result also supports the original SB3-style `3e-4` learning rate rather than requiring a large departure from the standard PPO setting.

---

### Longitudinal-Control Diagnostic

Earlier Agent A versions frequently learned a near-full-throttle policy, with the 40 km/h vehicle limit doing most of the effective speed control.

The current strong models were therefore inspected to determine whether they had learned meaningful throttle modulation and braking.

Validation scenario seed 1008 was used because both selected models successfully completed the route.

#### Baseline `3e-4`, training seed 1

- Success: Yes
- Route completion: 98.7%
- Episode length: 436 steps
- Mean throttle/brake action: 0.577
- Minimum throttle/brake action: -0.579
- Maximum throttle/brake action: 1.000
- Full-throttle steps: 114 / 436 = 26.1%
- Braking steps: 26 / 436 = 6.0%
- Mean speed: 29.75 km/h
- Maximum speed: 41.00 km/h
- Mean absolute steering: 0.279

#### `2.5e-4`, training seed 3

- Success: Yes
- Route completion: 98.7%
- Episode length: 355 steps
- Mean throttle/brake action: 0.549
- Minimum throttle/brake action: -0.114
- Maximum throttle/brake action: 1.000
- Full-throttle steps: 34 / 355 = 9.6%
- Braking steps: 19 / 355 = 5.4%
- Mean speed: 36.78 km/h
- Maximum speed: 40.94 km/h
- Mean absolute steering: 0.091

Conclusion:

The current Agent A is no longer behaving like the earlier full-throttle policies. Both inspected models modulate throttle and use braking. The `3e-4` seed-1 model used full throttle for only 26.1% of the episode and reduced the throttle/brake action as low as -0.579. Its average speed of 29.75 km/h was also well below the 40 km/h cap.

This provides evidence that the policy has learned nontrivial longitudinal control rather than relying entirely on the environment speed limiter.

The diagnostic is currently based on one successful validation scenario and should not yet be treated as a full validation-set statistic.

---

### 3M Training-Horizon Experiment

Before changing additional PPO hyperparameters, a controlled experiment was performed to determine whether the existing 2M-step training budget was simply too short.

Four new runs were launched using training seeds 0–3 with exactly the same baseline configuration:

- Learning rate: `3e-4`
- 500 training scenarios
- Same network
- Same rewards
- Same PPO hyperparameters
- Same reproducible scenario-sequence mechanism
- Only the requested training horizon changed from 2M to 3M steps

The 3M runs finished at approximately 3,010,560 environment steps.

Because checkpoints were stored every 20,480 steps, the experiment provided checkpoints very close to:

- 2.0M
- 2.5M
- 3.0M

#### Full-Length Reproducibility Confirmation

Before comparing performance, the original 2M runs were compared against the corresponding portions of the newly launched 3M runs.

For training seeds 0–3:

- Original `2,007,040` checkpoint vs. new `2,007,040` checkpoint:
  - Seed 0: bit-for-bit identical
  - Seed 1: bit-for-bit identical
  - Seed 2: bit-for-bit identical
  - Seed 3: bit-for-bit identical

An additional checkpoint-timing check was performed.

The original 2M `final.zip` is saved after the PPO optimization associated with the last rollout, whereas the `2,007,040` callback checkpoint is saved before that optimization. Therefore the original 2M final policy was compared against the next checkpoint in the 3M continuation at 2,027,520 steps.

Results:

- Seed 0: bit-for-bit identical
- Seed 1: bit-for-bit identical
- Seed 2: bit-for-bit identical
- Seed 3: bit-for-bit identical

This confirms that the reproducibility fix remains valid through more than two million training steps. Independently launched runs with the same training seed and configuration followed the same policy trajectory exactly through the original 2M stopping point.

This is substantially stronger evidence than the earlier 102,400-step reproducibility test.

---

### Training Horizon Results

The same four training seeds were evaluated on validation scenarios `1000–1009` at approximately:

- 2.007M steps
- 2.499M steps
- 3.011M steps

Aggregate results:

| Training Horizon | Mean Success | Mean Route Completion |
|---:|---:|---:|
| 2.007M | 27.5% | 59.5% |
| 2.499M | 27.5% | **62.2%** |
| 3.011M | **30.0%** | 60.7% |

The additional training did not produce a consistent improvement across seeds.

Examples:

- Seed 0 improved considerably by 3M.
- Seed 1 had 50% success at approximately 2M but only 40% success at both later checkpoints.
- Seed 2 improved somewhat around 2.5M but regressed substantially by 3M.
- Seed 3 did not improve its success rate beyond the 2M result.

The 2.5M checkpoint improved average route completion from approximately 59.5% to 62.2%, but destination success remained unchanged at 27.5%.

At approximately 3M, mean success increased only slightly to 30%, while mean route completion decreased from the 2.5M level to 60.7%.

### Training-Horizon Decision

Keep the standard Agent A training budget at approximately 2M environment steps.

This does **not** establish that exactly 2M steps is the mathematical optimum. Instead, the controlled experiment shows that increasing the compute budget by approximately 50% does not provide a reliable improvement across training seeds.

The additional compute therefore does not currently justify changing the standard training budget from 2M to 3M.

This is important for the later Agent B and Agent C experiments because the same fixed training budget should be used across agents for a fair comparison.

---

### Current Agent A Status

Agent A is now a functional and defensible clean-training baseline.

At this point:

- Training is reproducible under fixed seed/configuration.
- The best reproducible run reaches approximately 50% destination success on the full 50-scenario validation set.
- The policy has learned meaningful steering behavior.
- Strong models also demonstrate throttle modulation and braking rather than permanent full throttle.
- `3e-4` remains the best tested learning-rate setting.
- Extending training from 2M to 3M does not reliably improve performance.
- The 2M training budget will therefore remain the current standard.

Agent A is already sufficiently functional that Agent B could be developed from the same experimental framework if necessary. However, Agent A tuning will continue in a controlled manner before the configuration is formally frozen.

Agent B will **not** inherit Agent A's trained weights. Agent B will independently train from random initialization using the same baseline PPO/environment configuration, with intermittent sensor dropout during training as the intended experimental difference.

---

### Next Step

Do not immediately begin another hyperparameter sweep.

Before deciding whether to modify `n_epochs`, `batch_size`, `n_steps`, or another PPO parameter, inspect the PPO optimization diagnostics late in training, particularly approximately 1.5M–3M steps.

Metrics of interest include:

- `approx_kl`
- `clip_fraction`
- `entropy_loss`
- policy standard deviation
- `explained_variance`
- value loss

The purpose is to determine whether the late-training plateau/regression appears related to overly aggressive policy updates, excessive clipping, critic instability, continued exploration, or another identifiable PPO behavior.

Future tuning should be motivated by these diagnostics rather than selecting additional hyperparameters arbitrarily.

## Agent A Rollout-Length (`n_steps`) Study — September 13, 2026

After the learning-rate and training-horizon studies, the next controlled experiment investigated PPO rollout length (`n_steps`).

`n_steps` determines how many environment interactions/driving decisions PPO collects before pausing data collection and performing a learning phase.

The original SB3-style value used much earlier in development was:

- `n_steps = 2,048`

Increasing this by 10× to:

- `n_steps = 20,480`

had previously been one of the largest improvements observed during Agent A development.

However, that value had originally been selected as an aggressive engineering experiment rather than through a controlled bracket. Therefore, the reproducible training protocol was used to test values on both sides of the current setting.

### Experimental Design

The following rollout lengths were compared:

- `10,240`
- `20,480` — existing baseline
- `40,960`

The `20,480` models already existed and therefore did not need to be retrained.

For the two new settings, training seeds 0–3 were used.

Everything else was held constant:

- Learning rate: `3e-4`
- Batch size: `256`
- `n_epochs = 10`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- Clip range: `0.2`
- Network: `64 × 64`
- 500 training scenarios
- Same reward configuration
- Same environment configuration
- Same reproducible scenario-sequence mechanism
- 2,000,000 requested environment steps
- 2,007,040 actual environment steps

This was a particularly clean comparison because the tested rollout sizes all divide evenly into the same final training horizon.

With `batch_size = 256` and `n_epochs = 10`:

| `n_steps` | Minibatches / Epoch | Gradient Updates / Rollout | Rollouts to 2,007,040 | Approx. Total Minibatch Updates |
|---:|---:|---:|---:|---:|
| 10,240 | 40 | 400 | 196 | 78,400 |
| 20,480 | 80 | 800 | 98 | 78,400 |
| 40,960 | 160 | 1,600 | 49 | 78,400 |

Therefore, all three configurations receive:

- the same total environment experience,
- the same training seeds,
- the same approximate total number of minibatch optimization updates,

while primarily changing how much new driving experience is collected before each PPO optimization phase.

### Validation Results

Each model was screened on the same 10 held-out validation scenarios (`1000–1009`).

Results across training seeds 0–3:

| `n_steps` | Seed 0 Success | Seed 1 | Seed 2 | Seed 3 | Mean Success | Mean Route Completion |
|---:|---:|---:|---:|---:|---:|---:|
| 10,240 | 10% | 0% | 10% | 30% | **12.5%** | **44.5%** |
| **20,480** | **20%** | **50%** | **10%** | **30%** | **27.5%** | **59.5%** |
| 40,960 | 10% | 0% | 0% | 0% | **2.5%** | **42.9%** |

The `10,240` configuration was substantially worse than the current baseline. One particularly poor run, training seed 1, achieved:

- 0% destination success
- approximately 4.2% mean route completion
- 100% off-road termination

The `40,960` configuration was even less successful overall. Three of the four training seeds achieved 0% destination success.

The existing `20,480` configuration clearly outperformed both neighboring values on both destination success and mean route completion. :contentReference[oaicite:0]{index=0}

### `n_steps` Decision

Lock:

**`n_steps = 20,480`**

The complete rollout-length history now provides a strong empirical justification for this choice:

- `2,048` — poor performance during earlier development
- `10,240` — substantially worse than current baseline
- `20,480` — clearly strongest tested value
- `40,960` — substantially worse

The initial move from `2,048` to `20,480` was originally a large experimental jump. The new controlled bracket now shows that `20,480` is not simply an arbitrary value that happened to work once; performance degrades when moving substantially either below or above it.

No full 50-scenario validation will be performed for the `10,240` or `40,960` models because the four-seed 10-scenario screen already shows a large performance disadvantage. Additional evaluation would consume compute without materially changing the tuning decision.

---

## Updated Agent A Tuning Status

The current leading Agent A configuration is:

- PPO
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Batch size: `256`
- `n_epochs = 10`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- Clip range: `0.2`
- Entropy coefficient: `0`
- Value-function coefficient: `0.5`
- Max gradient norm: `0.5`
- Normalize advantage: `True`
- Actor network: `64 × 64`
- Critic network: `64 × 64`
- gSDE: disabled
- Approximately 2M environment steps
- 500 training scenarios

The strongest reproducible model under the current configuration remains training seed 1:

- 50% destination success
- 79.48% mean route completion

on the full 50-scenario validation set.

At this stage:

- Training-seed reproducibility has been verified bit-for-bit through more than 2M steps.
- Learning rate has been bracketed and `3e-4` remains strongest.
- Rollout length has been bracketed and `20,480` is clearly strongest.
- Extending training from approximately 2M to 3M steps does not consistently improve validation performance.
- Late-training PPO diagnostics do not show an obvious catastrophic optimization failure.
- Strong policies have learned meaningful steering, throttle modulation, and braking rather than relying on permanent full throttle.

Agent A is already a functional baseline, but further targeted tuning will continue before formally freezing the configuration.

---

## Next Agent A Experiments

Future experiments will continue to be selected based on a specific hypothesis rather than attempting an exhaustive sweep of every PPO parameter.

### 1. Controlled MetaDrive Expert Benchmark

Before another expensive training experiment, evaluate MetaDrive's built-in expert on:

- the same validation scenarios `1000–1049`,
- the same Agent A environment configuration,
- the same horizon,
- the same speed cap,
- the same traffic configuration,
- and the same termination rules.

The previously referenced expert performance of approximately 70% was obtained under a different evaluation setup and is therefore not yet a valid apples-to-apples comparison.

The controlled benchmark will establish how large the actual performance gap is between Agent A and the MetaDrive expert.

### 2. Network Capacity

The current actor and critic networks are only:

`64 × 64`

The next controlled training experiment will test:

`128 × 128`

while keeping all other settings fixed.

The hypothesis is that Agent A may be approaching a representational-capacity limitation rather than an optimization limitation.

If `128 × 128` clearly improves multi-seed validation performance, a later `256 × 256` experiment may be justified.

If `128 × 128` clearly performs worse, network capacity will not be increased further without additional evidence.

### 3. State-Dependent Exploration (gSDE)

SB3 PPO supports generalized State-Dependent Exploration for continuous-action environments.

Current configuration:

`use_sde = False`

A future experiment will evaluate gSDE because Agent A controls two continuous actions:

- steering
- throttle/brake

The gSDE experiment should also explicitly consider `sde_sample_freq` rather than simply enabling `use_sde=True`, because the current rollout length of 20,480 steps is unusually large.

### 4. Dynamic Learning Rate

All learning-rate experiments so far have used a constant learning rate.

The current best constant value is:

`3e-4`

A future experiment will investigate a learning-rate schedule.

Because Agent A historically learns relatively late in training, a simple linear schedule from `3e-4` to zero may reduce the learning rate too aggressively before the most important portion of training.

A more project-specific schedule may therefore be appropriate, such as maintaining a larger learning rate early and gradually reducing it toward a nonzero floor later in training.

### 5. `target_kl`

Late-training diagnostics showed approximate KL values generally around `0.017–0.020`, with occasional higher values.

SB3 PPO supports `target_kl` as an optional additional mechanism to prevent excessively large policy updates.

There is currently no evidence that KL instability is the primary limitation, so this is lower priority than network capacity, gSDE, and learning-rate scheduling. However, unlike arbitrary parameter experimentation, it has a direct motivation from the recorded PPO diagnostics.

### Lower-Priority Parameters

Only after the higher-priority experiments above will additional tuning be considered for parameters such as:

- Batch size
- `n_epochs`
- `gamma`
- `gae_lambda`
- Clip range
- Entropy coefficient
- Value-function coefficient
- Initial action standard deviation (`log_std_init`)
- Activation function
- Weight initialization

These parameters will not be exhaustively brute-forced. Any future experiment should have a specific reason based on Agent A behavior, PPO diagnostics, or published continuous-control PPO practice.

