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

---

# Agent A Targeted Tuning Results and Transition to Failure Analysis — September 13–14, 2026

The previously proposed Agent A tuning plan was carried out through several additional controlled experiments.

These experiments produced useful negative results and changed the direction of Agent A development.

The main conclusion is that further blind PPO hyperparameter tuning is no longer the preferred strategy.

Instead, Agent A development will transition to a more scientific failure-analysis workflow:

1. identify exactly where and why the current policy fails,
2. quantify the dominant failure modes,
3. formulate a specific hypothesis,
4. make a targeted intervention,
5. test whether that intervention reduces the intended failure mode.

The objective is no longer to change PPO settings simply because additional settings remain available.

---

## Symmetric Network-Capacity Experiment

The existing baseline uses:

- Actor: `64 × 64`
- Critic: `64 × 64`

A controlled experiment increased both networks to:

- Actor: `128 × 128`
- Critic: `128 × 128`

Everything else remained at the current baseline:

- Training seed: 1
- 500 training scenarios
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Batch size: `256`
- `n_epochs = 10`
- Approximately 2M environment steps
- Standard Gaussian exploration
- No sensor dropout

The run completed successfully at:

- 2,007,040 actual environment steps

The model was evaluated on validation scenarios `1000–1009`.

Results:

| Architecture | Success Rate | Mean Route Completion |
|---|---:|---:|
| `64×64 / 64×64` baseline | **50%** | **72.52%** |
| `128×128 / 128×128` | 10% | 46.26% |

The larger symmetric network performed substantially worse.

It achieved only one destination success on the 10-scenario screen.

### Network-Capacity Decision

Do not proceed directly to a symmetric `256 × 256` network.

The result provides no evidence that simply increasing both policy and value-network capacity improves Agent A.

The possibility that actor and critic capacity should be treated differently remained open and was investigated later with an asymmetric-network experiment.

---

## gSDE Exploration Experiment

Stable-Baselines3 PPO supports generalized State-Dependent Exploration (gSDE) for continuous-action environments.

Because Agent A controls:

- steering
- throttle/brake

gSDE was evaluated as a potentially more structured exploration mechanism than standard Gaussian action exploration.

The controlled experiment used:

- `use_sde = True`
- `sde_sample_freq = 4`
- Actor: `64 × 64`
- Critic: `64 × 64`
- Training seed: 1
- Learning rate: `3e-4`
- `n_steps = 20,480`
- 500 training scenarios
- Approximately 2M environment steps

Everything except the exploration mechanism remained at the baseline configuration.

The run completed successfully at:

- 2,007,040 environment steps
- approximately 7,357 seconds of training time

### gSDE Training Behavior

The run showed severe instability during training.

One particularly large PPO update occurred around 716,800 environment steps:

- `approx_kl ≈ 21.06`
- `clip_fraction ≈ 0.53`

Additional unusually large KL events occurred later.

At approximately the same time, rollout reward collapsed from large positive values to values near zero or slightly negative and remained poor for much of the remaining training.

### gSDE Validation Result

Evaluation on validation scenarios `1000–1009` produced:

- Destination success: **0%**
- Mean route completion: **1.50%**
- Vehicle collisions: 0%
- Any collisions: 0%
- Off-road rate: 10%
- Truncation rate: **90%**
- Mean episode length: approximately 922 steps

The policy generally did not crash.

Instead, it learned behavior characterized by extremely little route progress and often remained in the environment until the horizon expired.

### gSDE Decision

Reject the tested configuration:

`use_sde=True, sde_sample_freq=4`

No multi-seed follow-up is justified for this specific configuration.

This experiment does not prove that every possible gSDE configuration is unusable, but gSDE tuning is no longer a high-priority direction for Agent A.

---

## Initial Action Standard-Deviation Study

Standard PPO continuous-action policies begin with an action distribution whose initial exploration scale is controlled by:

`log_std_init`

The SB3 default is approximately:

`log_std_init = 0`

which corresponds to:

`initial standard deviation = exp(0) = 1.0`

After reviewing large-scale continuous-control PPO literature, two smaller initial exploration scales were tested:

- `log_std_init = -0.7`
- `log_std_init = -1.0`

These correspond approximately to:

- `exp(-0.7) ≈ 0.50`
- `exp(-1.0) ≈ 0.37`

Everything else remained identical to the current baseline.

All three configurations were therefore compared using:

- Training seed: 1
- 500 training scenarios
- 2M-step training budget
- Actor: `64 × 64`
- Critic: `64 × 64`
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Standard Gaussian exploration

### Validation Results

Validation scenarios `1000–1009`:

| `log_std_init` | Approx. Initial Std. Dev. | Success Rate | Mean Route Completion |
|---:|---:|---:|---:|
| **0.0** | **1.00** | **50%** | **72.52%** |
| -1.0 | 0.37 | 30% | 68.30% |
| -0.7 | 0.50 | 0% | 39.71% |

The default configuration remained strongest.

The `-1.0` configuration was reasonably functional but did not outperform the baseline.

The literature-motivated `-0.7` configuration performed substantially worse in this MetaDrive task.

### Initial-Exploration Decision

Keep:

`log_std_init = 0`

This is an important example of why published PPO settings should not be copied blindly across environments.

A value that performs strongly across other continuous-control benchmarks does not necessarily transfer to this driving task.

---

## Recovered 1000-Scenario Training Experiment

During the literature review, increasing training diversity from 500 to 1000 scenarios was initially identified as a potentially promising future experiment.

A review of the existing Agent A results directory showed that this experiment had already been completed earlier.

Four 1000-scenario runs were recovered:

- Training seed 0
- Training seed 1
- Training seed 4
- Training seed 5

All four used:

- Training scenarios: `0–999`
- 2,007,040 actual environment steps
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Batch size: `256`
- `n_epochs = 10`
- Success reward: `100`
- The same current PPO recipe

Therefore these are directly useful for determining whether simply doubling scenario diversity improves generalization under the same 2M-step compute budget.

### Full 50-Scenario Results

| Training Seed | 500 Scenarios Success | 500 Route | 1000 Scenarios Success | 1000 Route |
|---:|---:|---:|---:|---:|
| 0 | **46%** | **75.12%** | 10% | 50.70% |
| 1 | **50%** | **79.48%** | 24% | 66.50% |
| 4 | **42%** | **73.97%** | 28% | 68.22% |
| 5 | 24% | 65.78% | **30%** | **66.93%** |

Aggregate performance:

| Training Set | Mean Success | Mean Route Completion |
|---|---:|---:|
| **500 scenarios** | **40.5%** | **≈73.6%** |
| 1000 scenarios | 23.0% | ≈63.1% |

Three of the four paired training seeds performed worse when trained on 1000 scenarios.

### Scenario-Diversity Interpretation

This result does **not** establish that additional scenario diversity is inherently harmful.

Instead, it shows:

> Doubling training diversity from 500 to 1000 scenarios while keeping the total training budget fixed at approximately 2M environment steps degraded Agent A validation performance.

With twice as many scenarios but the same number of total interactions, the average amount of experience available per scenario is approximately halved.

A future experiment could investigate whether scenario diversity must be scaled together with the overall training budget, for example:

- 500 scenarios / 2M steps
- 1000 scenarios / approximately 4M steps

However, this is not currently a priority.

The existing 500-scenario baseline remains preferable.

---

## Asymmetric Actor/Critic Capacity Experiment

The poor `128×128 / 128×128` result did not completely answer whether the critic alone might benefit from additional representational capacity.

A new experiment therefore kept the successful policy network unchanged:

- Actor: `64 × 64`

while increasing only the value network:

- Critic: `128 × 128`

Everything else remained at baseline.

Training configuration:

- Training seed: 1
- 500 training scenarios
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Batch size: `256`
- `n_epochs = 10`
- `log_std_init = 0`
- gSDE disabled
- Approximately 2M environment steps

Training completed successfully at:

- 2,007,040 environment steps
- approximately 10,547 seconds

### Validation Result

Validation scenarios `1000–1009`:

| Architecture | Success | Mean Route Completion |
|---|---:|---:|
| **Actor 64×64 / Critic 64×64** | **50%** | 72.52% |
| Actor 64×64 / Critic 128×128 | 40% | **73.42%** |

The larger critic increased mean route completion by only approximately 0.9 percentage points while reducing destination success from 50% to 40%.

The failure pattern was also informative.

The asymmetric model produced:

- 4 destination successes
- 4 collision failures
- 2 off-road failures

Several collision failures occurred after substantial route progress:

- Seed 1000: 85.6% route completion before failure
- Seed 1005: 78.9%
- Seed 1003: 60.7%

### Asymmetric-Network Decision

Do not expand the asymmetric architecture to additional training seeds at this time.

The critic-capacity change did not produce a convincing performance improvement.

This experiment also reinforced an increasingly important observation:

Agent A often makes substantial route progress but fails because of a particular event near the end of the episode.

Increasing generic network capacity does not explain or directly address those failure mechanisms.

---

# Transition Away From Blind Hyperparameter Tuning

The recent experiments collectively show diminishing returns from generic PPO parameter tuning.

Recent tested ideas include:

- Learning-rate bracket
- Training-horizon extension
- Rollout-length bracket
- Symmetric network enlargement
- gSDE exploration
- Initial exploration-scale changes
- Increased training-scenario count
- Asymmetric critic enlargement

Several of these experiments produced clear negative results.

The current leading baseline remains:

- Actor: `64 × 64`
- Critic: `64 × 64`
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Batch size: `256`
- `n_epochs = 10`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- Clip range: `0.2`
- `log_std_init = 0`
- gSDE disabled
- 500 training scenarios
- Approximately 2M environment steps

The strongest reproducible model remains training seed 1:

- **50% destination success**
- **79.48% mean route completion**

on the full 50-scenario validation set.

At this stage, continuing to modify PPO parameters without understanding the actual failure mechanisms risks becoming an unfocused hyperparameter search.

Agent A development will therefore temporarily stop training new variants and move to systematic failure analysis.

---

# Agent A Failure Analysis Plan

The next research question is:

> Why does the current best Agent A fail on approximately half of the held-out validation scenarios?

The purpose of the failure-analysis phase is to determine whether the dominant limitation is:

- intersection/navigation handling,
- lane keeping or road curvature,
- traffic interaction,
- longitudinal control,
- early control instability,
- timeout / insufficient progress,
- or another failure mechanism.

The analysis will use the frozen current best Agent A model and validation scenarios:

`1000–1049`

No retraining is required.

---

## Diagnostic Tool Roles

The existing evaluation and diagnostic tools will remain in place.

They serve different purposes and should not be merged unnecessarily.

**Evaluator = scoreboard**

`evaluate_agent.py`

Purpose:

- Official validation measurement
- Success rate
- Mean route completion
- Collision rate
- Off-road rate
- Comparison between checkpoints and experimental variants
- Future A/B/C research comparison

This script should remain stable and relatively simple.

---

**Failure Analysis = autopsy report**

`failure_analysis.py`

Purpose:

- Run the frozen policy across the complete validation set
- Collect rich per-step telemetry
- Identify recurring failure patterns
- Quantify how and where failures occur
- Produce evidence for the next targeted intervention

This will be a new tool.

---

**Diagnose Seed = microscope**

`diagnose_seed.py`

Purpose:

- Deep inspection of an individual scenario
- Step-by-step navigation information
- Lane and reference-lane state
- Steering and throttle/brake behavior
- Comparison against the MetaDrive built-in expert
- Detailed investigation of representative failures discovered by the population-level failure analysis

The existing diagnostic will remain useful after the new failure-analysis tool is added.

---

## Failure-Analysis Data Architecture

Failure Analysis v1 will intentionally separate:

1. **Raw telemetry**
2. **Derived facts**
3. **Human or later rule-based interpretation**

This prevents the diagnostic code from prematurely deciding why an episode failed.

For example, the script should not automatically label a failure:

`INTERSECTION / NAVIGATION FAILURE`

simply because an off-road event happened near a lane transition.

Instead it should record the underlying facts first.

---

## Per-Step Raw Telemetry

Where supported by MetaDrive 0.4.3, the new tool should collect fields such as:

- Scenario seed
- Step number
- Route completion
- Steering action
- Throttle/brake action
- Vehicle speed
- Lateral position
- Current lane
- Reference lanes
- Navigation-state values
- Reward
- Cumulative reward
- Collision flags
- Off-road flag
- Termination state
- Truncation state
- Termination reason

The existing `diagnose_seed.py` already demonstrates that many of these values can be reliably collected.

---

## Additional Derived Context

Failure Analysis should additionally attempt to derive:

- Reference-lane changes
- Steps since the most recent navigation/reference-lane transition
- Distance traveled since the most recent reference transition
- Current lane type
- Reference-lane type
- Heading error relative to the reference lane
- Lateral error relative to the reference lane
- Nearby-vehicle count
- Nearest-vehicle distance
- Road curvature / bend context near failure
- Whether a navigation transition occurred shortly before failure

These fields should be treated as measured or derived context rather than automatically interpreted as the root cause.

---

## Episode-Level Summary

Each validation scenario should produce one episode-summary row containing information such as:

- Scenario seed
- Success
- Final route completion
- Episode length
- Termination reason
- Collision type
- Off-road status
- Final speed
- Mean speed
- Maximum speed
- Mean absolute steering
- Mean throttle/brake action
- Fraction of steps braking
- Fraction of steps at full throttle
- Final current lane
- Final reference lanes
- Number of reference/navigation transitions
- Steps since final reference transition
- Distance since final reference transition
- Nearby-vehicle count at failure
- Nearest-vehicle distance at failure

---

## Failure Review Taxonomy

After the raw telemetry and derived context have been generated, failed episodes can be manually reviewed and assigned to categories such as:

- `INTERSECTION / NAVIGATION FAILURE`
- `CURVE / LANE-KEEPING FAILURE`
- `TRAFFIC-CONFLICT FAILURE`
- `SPEED / LONGITUDINAL-CONTROL FAILURE`
- `EARLY OFF-ROAD / CONTROL INSTABILITY`
- `TIMEOUT / INSUFFICIENT PROGRESS`
- `OTHER / UNCLEAR`

The failure category should initially remain blank until the evidence is reviewed.

This preserves the distinction between:

**what happened**

and

**why we think it happened**

---

# New Scientific Agent A Workflow

Future Agent A modifications should follow:

**Observation → Hypothesis → Intervention → Prediction → Controlled Experiment → Result**

Example:

Observation:

A large fraction of failed validation episodes occur shortly after navigation/reference-lane transitions.

Hypothesis:

The policy does not reliably handle intersection/navigation transitions.

Intervention:

Modify training data, curriculum, observation representation, or reward design specifically to improve navigation-transition behavior.

Prediction:

The rate of transition-associated failures should decrease while performance on unrelated validation scenarios should remain approximately unchanged.

Controlled experiment:

Train the modified method using the same seeds, environment, compute budget, and validation protocol.

Result:

Compare both overall validation performance and the specific failure mode targeted by the intervention.

This workflow is preferred over arbitrary experiments such as changing `clip_range`, `gamma`, or another PPO parameter without evidence that the parameter is related to the observed failure mechanism.

---

# Immediate Next Step

Create:

`agent_a/failure_analysis.py`

Do not replace:

- `evaluate_agent.py`
- `diagnose_seed.py`

The first Failure Analysis run will use the current best reproducible Agent A:

- Training seed: 1
- 500-scenario training set
- Approximately 2M training steps
- Actor: `64 × 64`
- Critic: `64 × 64`

and evaluate all:

`1000–1049`

validation scenarios.

The first objective is not to improve Agent A.

The first objective is to determine, quantitatively and reproducibly:

> **What is actually preventing the current Agent A from reaching the destination on its failed validation scenarios?**

Only after that question is answered will the next Agent A training intervention be selected.

# Agent A Failure Analysis and Speed-Control Study — September 14–15, 2026

## Failure Analysis

Added `failure_analysis.py` to determine why the current best Agent A fails rather than continuing blind PPO tuning.

Current best reproducible model:

`a_repro500_baseline_2m_s1`

Full validation set (`1000–1049`):

| Metric | Result |
| --- | ---: |
| Destination success | **50%** |
| Mean route completion | **79.48%** |
| Vehicle collision | **28%** |
| Off-road | **22%** |

Of the 25 failures:

- 14 were vehicle collisions
- 11 were off-road failures
- 0 were timeouts

The Failure Analysis results matched `evaluate_agent.py` exactly, confirming that the additional telemetry did not change policy behavior.

Initial telemetry indicated that many failures occurred after substantial route progress and were associated with high speed, nearby traffic, difficult road geometry, and/or navigation transitions.

---

## Diagnose-Seed Replay Fix

The original `diagnose_seed.py` could produce a different trajectory when a validation seed was run by itself.

Example — seed 1048:

- Official evaluator / Failure Analysis: **off-road at 91.5%**
- Standalone diagnostic: **vehicle collision at 79.8%**

Added:

`--replay-validation-history`

This replays the earlier validation scenarios before the target seed.

With replay enabled, seed 1048 reproduced the official result exactly:

- Off-road
- 91.5% route completion
- Reward = 251.43

Replay mode will therefore be used when diagnosing failures from the official validation sequence.

---

## Frozen-Policy Speed-Cap Experiment

To test whether excessive speed was contributing causally to failures, the same frozen Agent A checkpoint was evaluated with lower vehicle-speed limits.

No retraining or PPO changes were performed.

| Max Speed | Success | Collision | Off-Road | Mean Route |
| ---: | ---: | ---: | ---: | ---: |
| **40 km/h** | 50% | 28% | 22% | 79.48% |
| **35 km/h** | 60% | 18% | 22% | 80.91% |
| **30 km/h** | **66%** | 20% | **14%** | **85.20%** |

Reducing the physical speed limit from 40 to 30 km/h improved destination success by **16 percentage points** without changing the trained policy weights.

Conclusion:

> Excessive operating speed is causally contributing to a meaningful fraction of Agent A's failures.

This does not prove that an agent trained at 30 km/h will achieve the same 66% result.

---

## Next Controlled Experiment

`train_agent_a.py` was extended with:

`--max-speed-kmh`

The next experiment changes only:

`40 km/h → 30 km/h`

while keeping the current reproducible PPO baseline unchanged.

Training seeds:

`0, 1, 2, 3`

Run names:

- `a_repro500_maxspeed30_2m_s0`
- `a_repro500_maxspeed30_2m_s1`
- `a_repro500_maxspeed30_2m_s2`
- `a_repro500_maxspeed30_2m_s3`

Each run uses:

- 500 training scenarios
- 2M requested training steps
- Learning rate `3e-4`
- `n_steps = 20480`
- Batch size `256`
- 10 PPO epochs
- 64×64 actor and critic
- `success_reward = 100`
- `speed_reward = 0.1`
- gSDE disabled
- Same reproducible training-scenario mechanism

### Hypothesis

If the 40 km/h operating point is limiting learning as well as evaluation performance, then the 30 km/h models should outperform their matched 40 km/h training seeds.

The 30 km/h configuration will only replace the current baseline if the improvement is reasonably consistent across multiple training seeds.

# Agent A 30 km/h Training-Speed Experiment — September 15, 2026

Following the failure-analysis study, a frozen-policy diagnostic showed that
reducing the evaluation-time maximum vehicle speed from 40 km/h to 30 km/h
improved the best reproducible Agent A from 50% to 66% destination success
without changing the trained policy weights.

This provided causal evidence that excessive operating speed contributed to
Agent A's failures, but it did not establish whether an agent actually trained
under the 30 km/h constraint would learn a stronger policy.

A controlled retraining experiment was therefore performed.

## Experimental Design

The only intended environment change was:

- Maximum vehicle speed: `40 km/h -> 30 km/h`

Eight independent reproducible PPO training runs were completed using training
seeds 0–7.

All other major settings remained at the established Agent A baseline:

- Training scenarios: seeds 0–499
- Validation scenarios: seeds 1000–1049
- 2,000,000 requested training steps
- Learning rate: `3e-4`
- `n_steps = 20,480`
- Batch size: `256`
- `n_epochs = 10`
- `gamma = 0.99`
- `gae_lambda = 0.95`
- Clip range: `0.2`
- Actor network: `64 x 64`
- Critic network: `64 x 64`
- `success_reward = 100`
- `speed_reward = 0.1`
- gSDE disabled
- Same deterministic training-scenario mechanism

Each 30 km/h policy was evaluated on the full 50-scenario validation set.

## Matched 40 km/h vs 30 km/h Results

| Training Seed | 40 km/h Success | 30 km/h Success | Success Change | 40 km/h Route | 30 km/h Route |
|---:|---:|---:|---:|---:|---:|
| 0 | 46% | 46% | 0 pp | 75.12% | 78.81% |
| 1 | 50% | 42% | -8 pp | 79.48% | 76.64% |
| 2 | 20% | 46% | +26 pp | 64.76% | 78.08% |
| 3 | 30% | 50% | +20 pp | 67.29% | 78.26% |
| 4 | 42% | 54% | +12 pp | 73.97% | 78.11% |
| 5 | 24% | 50% | +26 pp | 65.78% | 79.88% |
| 6 | 20% | 50% | +30 pp | 59.00% | 77.36% |
| 7 | 18% | 48% | +30 pp | 59.18% | 80.50% |

Aggregate results across the eight training seeds:

| Metric | 40 km/h | 30 km/h | Change |
|---|---:|---:|---:|
| Mean destination success | 31.25% | **48.25%** | **+17.0 pp** |
| Mean route completion | 68.07% | **78.46%** | **+10.38 pp** |
| Mean vehicle collision rate | 40.50% | **32.50%** | **-8.0 pp** |
| Mean off-road rate | 28.75% | **19.25%** | **-9.50 pp** |

The improvement was not caused by a single unusually strong training seed.

For destination success:

- 6 of 8 matched training seeds improved
- 1 seed tied
- 1 seed regressed

The range of destination-success results also narrowed substantially:

- 40 km/h: 18% to 50%
- 30 km/h: 42% to 54%

This indicates that the 30 km/h training condition not only increased average
validation performance but also substantially reduced sensitivity to PPO
training seed.

## Interpretation

The earlier frozen-policy speed-cap experiment established that excessive
operating speed causally contributed to failures of the existing 40 km/h
policy.

The new retraining experiment provides stronger evidence: training under the
30 km/h operating constraint itself produces substantially better and more
consistent policies across independently trained PPO seeds.

The effect is not universal at the individual-seed level. Training seed 1
decreased from 50% to 42% success, and individual collision/off-road failure
rates sometimes moved in opposite directions. Therefore the result should not
be interpreted as "30 km/h improves every training trajectory."

The supported conclusion is:

> Reducing Agent A's maximum training speed from 40 km/h to 30 km/h
> substantially improves average held-out validation performance and reduces
> training-seed sensitivity under the current reproducible PPO protocol.

## Decision

Adopt `max_speed_km_h = 30` as the current Agent A operating/training
configuration.

Generic PPO hyperparameter tuning will now pause.

The next Agent A phase will investigate the remaining failure mechanisms,
particularly traffic-interaction and LiDAR/nearby-vehicle representation.

The immediate question is whether vehicles involved in Agent A's remaining
collisions are:

1. not visible to the policy early enough,
2. spatially visible in LiDAR but absent from the four rich nearby-vehicle
   observation slots,
3. represented with adequate position/velocity information but poorly encoded
   for collision-risk reasoning,
4. or clearly represented while Agent A nevertheless makes an incorrect
   throttle/braking decision.

This will be investigated before changing Agent A's observation space or
launching further training experiments.

# Agent A Traffic-Interaction Diagnosis and Environment Correction — September 15–16, 2026

## Longitudinal-Control Finding

Detailed action analysis of the eight 30 km/h Agent A models showed that the improved performance did not correspond to sophisticated speed control.

Across the eight validation runs, approximately 99.1% of longitudinal actions were full throttle and no braking actions were observed.

The behavior was systematic across training seeds rather than isolated to one policy.

This contrasts with earlier 40 km/h policies, which were capable of learning reduced throttle and braking.

Conclusion:

> The 30 km/h speed limit improves driving performance, but the learned policy largely exploits the physical speed cap and does not learn meaningful longitudinal traffic control.

## Collision-Vehicle Observation Diagnosis

Failure Analysis was extended to decode the four nearby-vehicle observation slots and trace the exact vehicle ultimately involved in each collision.

For the seed-4 30 km/h model:

- 14 validation episodes ended in vehicle collision.
- The final 3 seconds before each collision contained 420 total policy decisions.
- The exact vehicle eventually struck was present in Agent A's explicit nearby-vehicle observation on all 420/420 decisions.
- The decoded relative position and relative velocity values matched simulator ground truth to numerical precision.
- Agent A used full throttle on all 420 decisions.
- Agent A used braking on 0/420 decisions.

Conclusion:

> The dominant collision problem is not that the dangerous vehicle is hidden from Agent A. The necessary nearby-vehicle position and relative-velocity information is already present, but PPO is not learning an appropriate longitudinal response.

## CPA Traffic-Risk Reward

A dense Closest Point of Approach (CPA) reward was added using only information already available in Agent A's observation.

Initial configuration:

- CPA horizon: 3.0 s
- CPA distance threshold: 4.0 m
- Risk weight: 0.5
- Observation space unchanged
- PPO architecture unchanged
- Maximum speed: 30 km/h

Four 2M-step models were trained using seeds 0–3.

Aggregate validation performance:

| Metric | Clean 30 km/h | CPA weight 0.5 |
|---|---:|---:|
| Mean success | 46.0% | 49.0% |
| Collision rate | 37.0% | 35.5% |
| Off-road rate | 17.0% | 15.5% |
| Mean route completion | 77.95% | 79.03% |

The scoreboard improved slightly, but the intended mechanism did not.

Across the four CPA models:

- Full throttle remained approximately 97–99%.
- No braking actions were observed.
- The CPA reward therefore did not yet teach meaningful longitudinal risk response.

A stronger `weight = 1.0` pilot was then trained for 500k requested steps using seed 4.

Its throttle probe showed:

- Full throttle: 99.72%
- Reduced positive throttle: 0.28%
- Braking: 0.00%

This pilot also failed to produce meaningful braking by 500k steps.

## MetaDrive Continuous-Line Termination Bug

While reviewing off-road failures visually, several episodes terminated when the vehicle crossed a perpendicular solid-white road marking even though it still appeared to be driving on valid pavement.

The behavior was reproduced with MetaDrive's built-in expert.

For validation seed 1016, the expert terminated with:

- `on_lane = True`
- `on_white_continuous_line = True`
- `out_of_road = True`
- no sidewalk or vehicle collision

The saved effective environment configuration confirmed:

`on_continuous_line_done = true`

Therefore MetaDrive was classifying contact with the solid white line as `out_of_road` even while the vehicle remained on its lane.

Similar suspicious behavior was observed on multiple validation scenarios.

## Environment Correction and Follow-Up Debugging

The first attempted correction was:

`on_continuous_line_done = False`

while retaining:

`out_of_road_done = True`

A direct verification on validation seed 1016 showed that this prevented the built-in MetaDrive expert from terminating when crossing the problematic perpendicular white line while still remaining on-lane.

However, additional visual inspection exposed an important side effect.

On validation seed 1004, Agent A visibly contacted the sidewalk but did not terminate. Diagnostic logging showed:

- `on_lane = True`
- `crash_sidewalk = True`
- `out_of_road = False`

Inspection of MetaDrive 0.4.3 showed that sidewalk and continuous-line behavior were coupled inside the original out-of-road logic. Therefore simply disabling `on_continuous_line_done` was too permissive.

A project-specific environment class, `AgentAMetaDriveEnv`, was created to separate these cases.

Further validation showed that yellow continuous-line violations should also remain terminal. Yellow-line contact was not part of the original false-positive problem; the problematic markings were perpendicular white continuous lines.

The final project-specific out-of-road rule is therefore:

- Continuous white-line contact alone: allowed
- Continuous yellow-line contact: terminal
- Sidewalk collision: terminal
- `on_lane = False`: terminal
- Existing out-of-route and broken-line behavior: preserved according to configuration

The observation space, PPO architecture, and policy-visible information remain unchanged.

This correction changes only the simulator termination definition and is applied consistently to Agent A training, evaluation, diagnosis, and visual playback.

## Corrected-Environment 500k Development Experiment

Before retraining the full Agent A baseline, two matched 500k-step seed-4 development runs were completed:

- Clean PPO
- PPO with CPA risk reward, weight 1.0

Both used the same 30 km/h speed limit, PPO configuration, training seed, and scenario population.

Validation results were:

| Metric | Clean 500k | CPA weight 1.0 500k |
|---|---:|---:|
| Success rate | 50% | 62% |
| Vehicle collision rate | 48% | 36% |
| Off-road rate | 2% | 2% |
| Mean route completion | 84.09% | 85.85% |

Throttle analysis showed:

Clean:
- Full throttle: 99.52%
- Reduced positive throttle: 0.48%
- Braking: 0%

CPA weight 1.0:
- Full throttle: 95.04%
- Reduced positive throttle: 4.96%
- Braking: 0%

Unlike the earlier CPA experiments, the stronger reward produced some reduction in throttle use, but still no actual braking behavior.

These runs remain development-only because the environment definition was refined further afterward to preserve sidewalk and yellow-line termination.

CPA tuning was therefore paused until a clean baseline could be retrained under the final environment definition.

## Final White-Line-Corrected Clean Baseline

Four new clean PPO models were trained for approximately 2M steps using independent training seeds 0–3:

- `a_whitefix_clean_2m_s0`
- `a_whitefix_clean_2m_s1`
- `a_whitefix_clean_2m_s2`
- `a_whitefix_clean_2m_s3`

All runs used:

- Maximum speed: 30 km/h
- Same PPO architecture and hyperparameters
- Same observation space
- No observation dropout
- No CPA risk reward
- Final `AgentAMetaDriveEnv` termination logic

Each model was evaluated on the same 50 validation scenarios, seeds 1000–1049.

Results:

| Training seed | Success | Vehicle collision | Off-road | Mean route completion |
|---|---:|---:|---:|---:|
| 0 | 58% | 26% | 16% | 85.99% |
| 1 | 58% | 36% | 6% | 85.26% |
| 2 | 58% | 42% | 0% | 84.78% |
| 3 | 54% | 42% | 4% | 82.37% |
| **Mean** | **57.0%** | **36.5%** | **6.5%** | **84.60%** |

For comparison, the previous pre-fix 30 km/h models using the same training seeds 0–3 averaged:

- Success: 46.0%
- Vehicle collision: 37.0%
- Off-road: 17.0%
- Mean route completion: 77.95%

The largest change after correcting the environment was the reduction in off-road termination:

`17.0% -> 6.5%`

while vehicle-collision rate remained approximately unchanged:

`37.0% -> 36.5%`

This indicates that the previous continuous-line termination behavior materially depressed Agent A's measured performance, while vehicle interaction remains a major remaining failure mode.

## Visual Validation of Final Environment

The visual playback tool was updated to:

- use `AgentAMetaDriveEnv`
- replay preceding validation scenarios before the target seed
- reproduce the same sequential simulator history used by the official evaluator

Several scored episodes were replayed and compared against their saved evaluation results.

Examples:

### Seed 1001, training seed 1

Official and replayed result:

- Success: True
- Vehicle collision: False
- Off-road: False
- Route completion: 98.3%
- Reward: 311.28

The episode visually completed the route successfully.

### Seed 1003, training seed 1

Official and replayed result:

- Success: False
- Vehicle collision: True
- Off-road: False
- Route completion: 62.2%
- Reward: 107.19

The episode visibly ended in a vehicle collision.

### Seed 1005, training seed 0

Official and replayed result:

- Success: False
- Vehicle collision: False
- Off-road: True
- Yellow continuous line: True
- White continuous line: False
- `on_lane = True`
- Route completion: 51.0%

This confirms that a detected yellow-line violation remains terminal under the final environment rule.

The original perpendicular white-line false termination issue is therefore considered resolved.

Agent A still exhibits imperfect lane discipline and poor traffic-following behavior in some scenarios, but these are policy-quality problems rather than the original simulator termination bug.

## Current Status

The final clean Agent A environment definition is now stable.

The next major decisions are:

- determine whether to extend the final clean baseline from four training seeds to eight,
- perform additional Agent A diagnostics if needed,
- and only then decide whether to resume CPA reward development.

The reserved final test split, seeds 2000–2099, remains untouched.

---

# Agent A Final Baseline Freeze and Independent Reproducibility Verification — September 27–28, 2026

## Final Clean PPO Configuration

Agent A development is complete for the controlled Agent A/B/C comparison. The selected baseline is standard feed-forward PPO trained from random initialization in MetaDrive 0.4.3, using the corrected `AgentAMetaDriveEnv` termination logic.

The final environment and training protocol are:

- Training scenarios: `0–499` (500 scenarios)
- Validation scenarios: `1000–1049` (50 scenarios per trained policy)
- Reserved final test scenarios: `2000–2099` (not used for baseline development or the reproducibility checks below)
- Independent PPO training seeds: `0–4`
- Maximum vehicle speed: `30 km/h`
- `map=3`, `traffic_density=0.10`, `horizon=1000`, `decision_repeat=5`
- Standard policy-visible observation space: `(275,)`; continuous action space: `(2,)`
- No observation dropout or observation noise; no CPA, TTC, or smooth-driving reward shaping
- Existing MetaDrive reward terms retained, including `driving_reward=1.0`, `speed_reward=0.1`, and `success_reward=100`
- Corrected road termination: continuous-white-line contact alone is allowed; yellow continuous-line contact, sidewalk collision, and genuine departure from the lane remain terminal
- PPO: learning rate `3e-4`, `n_steps=20,480`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, actor and critic networks `64×64`
- Requested training budget: `2,000,000` steps; actual final budget: `2,007,040` steps per policy
- CPU training; simulator-provided observations without `VecNormalize`

The configuration file retains a development default of `40 km/h`, so the final training runs explicitly passed `--max-speed-kmh 30`. The effective configuration saved with each frozen run records the correct `30 km/h` setting.

## Final Five-Seed Validation Results

Five original white-line-corrected clean PPO runs, `a_whitefix_clean_2m_s0` through `a_whitefix_clean_2m_s4`, were evaluated using deterministic actions on the same 50 validation scenarios (`1000–1049`).

| Training seed | Destination success | Vehicle collision | Any collision | Off-road | Mean route completion | Mean episode reward |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 58% | 26% | 36% | 16% | 85.99% | 289.27 |
| 1 | 58% | 36% | 42% | 6% | 85.26% | 295.37 |
| 2 | 58% | 42% | 42% | 0% | 84.78% | 296.92 |
| 3 | 54% | 42% | 44% | 4% | 82.37% | 294.13 |
| 4 | **68%** | **26%** | **30%** | 6% | **87.59%** | **324.68** |
| **Five-seed mean** | **59.2%** | **34.4%** | **38.8%** | **6.4%** | **85.20%** | **300.07** |

Training seed 4 is retained as the *representative checkpoint* for demonstrations and individual-episode inspection. The research baseline is the complete five-seed result, not seed 4 alone; subsequent controlled comparisons should report the matched multi-seed results.

## Frozen Agent A Package

The original baseline was preserved under:

`frozen/agent_a_v1/`

The freeze contains:

- `runs/a_whitefix_clean_2m_s0` through `runs/a_whitefix_clean_2m_s4`, each with its original `final.zip`, `run.json`, effective environment configuration, and source snapshot;
- `representative/agent_a_seed4_final.zip` and its run metadata;
- `model_sha256.txt` recording the original frozen checkpoint hashes; and
- `repeat_verify_20260927_204422.txt`, documenting repeat evaluation of the existing original checkpoints.

The repeat evaluation reproduced the original validation results, but **was not** a fresh training reproducibility test.

The historical source snapshots show that original seeds 0–3 used an earlier clean trainer, whereas seed 4 used a later trainer containing optional CPA, TTC, and smooth-driving support. These optional shaping terms were disabled for the final clean baseline. The frozen originals were retained rather than replaced with subsequently retrained models.

## Independent From-Scratch Reproducibility Study

On September 27–28, five new runs were independently trained from random initialization using new names:

`a_whitefix_clean_2m_repro_v2_s0` through `a_whitefix_clean_2m_repro_v2_s4`

All five completed `2,007,040` environment steps with separate output directories, final model checkpoints, and no errors. The new runs used the same recorded environment, PPO settings, software versions, and training seeds as the original baseline. They used the later trainer source with all optional reward shaping disabled.

Final policies were compared against the corresponding frozen originals **tensor by tensor**, rather than relying only on ZIP-file hashes or validation percentages:

| Training seed | First fresh retraining versus frozen original | Fresh 50-scenario validation |
|---:|---|---|
| 0 | Exact match: 0/13 policy tensors different | All reported metrics matched |
| 1 | Exact match: 0/13 policy tensors different | All reported metrics matched |
| 2 | Different: 13/13 policy tensors different | 54% success versus original 58% |
| 3 | Exact match: 0/13 policy tensors different | All reported metrics matched |
| 4 | Exact match: 0/13 policy tensors different | All reported metrics matched |

The fresh seed-2 model differed in several other validation metrics, including mean route completion (`82.47%` versus original `84.78%`) and mean episode reward (`268.04` versus original `296.92`). This established a **training** discrepancy, not merely a repeat-evaluation discrepancy.

### Seed-2 Divergence Investigation

The original and fresh seed-2 runs had matching saved environment settings, PPO settings, and recorded package versions. Their untrained policies and checkpoints at `20,480`, `40,960`, `204,800`, `409,600`, and `1,024,000` steps were identical. A sweep of the later checkpoints established:

- Last matching saved policy checkpoint: `1,433,600` steps
- First different saved policy checkpoint: `1,454,080` steps
- Optimizer states at `1,433,600`: exactly identical, with 690 recorded PPO updates in both models
- First different recorded training episode: episode 4,156; both episodes lasted 415 steps, but their logged rewards differed slightly (`238.251378` original versus `238.251488` fresh)

The first observed episode-level difference was therefore very small and occurred before the first differing saved policy checkpoint. The data do not establish its underlying cause.

To separate effects of the later trainer source from other intermittent variation, **two additional seed-2 runs** were trained sequentially using the exact original seed-2 archived trainer, staged under a separate filename. Their result folders were:

- `a_whitefix_original_s2_repro_r1` — final policy differed from the frozen seed-2 model in all 13 policy tensors.
- `a_whitefix_original_s2_repro_r2` — final policy matched the frozen seed-2 model exactly in all 13 policy tensors.

The matching second attempt was independently evaluated on validation scenarios `1000–1049` and reproduced the original seed-2 results: **58% destination success, 42% vehicle collisions, 42% any collisions, 0% off-road, 84.780449% mean route completion, and 296.924115 mean episode reward**.

Because one run using the *original* trainer diverged while another matched exactly, the newer trainer is **not necessary** for the observed discrepancy. Intermittent simulator or numerical nondeterminism is a plausible explanation, but the root cause has not been established. The earlier statement in this log that training reproducibility was fully fixed should therefore be read with this qualification: controlling the training-scenario RNG eliminated the original uncontrolled-scenario problem, but occasional late-training divergence was subsequently observed.

## Final Freeze Decision

**Agent A remains frozen and unchanged.** All five original frozen policies have now been reproduced bit-for-bit in at least one independent from-scratch training attempt. Repeat training is **not guaranteed** to match on every attempt, as demonstrated by the intermittent seed-2 divergence.

The frozen five-seed baseline remains **59.2% mean destination success**, and the representative original seed-4 checkpoint remains unchanged. No development result, fresh retraining, or investigation checkpoint replaces any original frozen model. The reserved final test scenarios (`2000–2099`) remain untouched.

Agent A development stops here for the planned comparison. Agent B should be developed separately, train independently from random initialization, and retain the same clean environment, PPO configuration, reward, training budget, and controlled scenario protocol; intermittent observation dropout during training is the intended experimental difference.
