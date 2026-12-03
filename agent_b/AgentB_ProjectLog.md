# Agent B Project Log

## September 28, 2026 — Initial Setup

Agent A development is complete and frozen.

Agent B will independently train a feed-forward PPO agent using
the frozen Agent A training recipe. Intermittent observation
dropout during training is the intended experimental difference.

The five essential Agent A source files were copied into
baseline_reference without modification.

No Agent B training code has been implemented or executed.

### Outstanding decisions

- Sensor group and exact observation indices
- Dropout masking value
- Dropout probability and outage duration
- Evaluation dropout conditions
- Verification of the independent dropout RNG
---

## September 29, 2026 — Agent B Dropout Implementation

Agent B was implemented as an independently initialized feed-forward PPO agent using the frozen Agent A training recipe.

The intended experimental difference is intermittent observation dropout during training.

### Finalized observation layout

The MetaDrive policy observation contains 275 values:

- `0:19` — ego vehicle and navigation features
- `19:35` — four nearby-vehicle slots, four values per vehicle
- `35:275` — 240 raw LiDAR beam values

The primary Agent B experiment masks only the raw LiDAR block:

`35:275`

The first 35 observation values remain unchanged.

### Dropout representation

Missing raw LiDAR values are represented by:

`0.0`

During a dropout event, all 240 raw LiDAR values are set to zero.

The environment, traffic, vehicle physics, action space, reward function, ego/navigation features, and nearby-vehicle features remain unchanged.

### Dropout timing

Dropout is implemented as short bursts lasting:

`3 consecutive policy decisions`

The dropout process uses a separate random-number stream so that sensor corruption is independently reproducible.

### Agent B training conditions

Two feed-forward PPO Agent B variants were trained:

- B10 — trained with approximately 10% raw-LiDAR dropout
- B20 — trained with approximately 20% raw-LiDAR dropout

Each configuration used five independent training seeds:

`0, 1, 2, 3, 4`

Each run requested 2 million environment steps and completed:

`2,007,040 steps`

All other major PPO and environment settings were held consistent with the frozen Agent A baseline.

---

## September 29–30, 2026 — LiDAR Dropout Evaluation Sweep

Agent A, B10, and B20 were evaluated on validation scenarios:

`1000–1049`

Evaluation raw-LiDAR dropout levels were:

`0%, 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%`

Each condition used five trained seeds and 50 validation scenarios per seed.

### Destination-success means

| Evaluation Dropout | Agent A | B10 | B20 |
|---:|---:|---:|---:|
| 0% | 59.2% | 55.6% | 53.6% |
| 10% | 45.2% | 53.2% | 50.8% |
| 20% | 11.2% | 56.0% | 52.8% |
| 30% | 1.2% | 54.4% | 53.6% |
| 40% | 0.0% | 53.2% | 54.8% |
| 50% | 0.0% | 53.6% | 54.8% |
| 60% | 0.0% | 56.8% | 57.2% |
| 70% | 0.0% | 55.6% | 58.0% |
| 80% | 0.0% | 55.2% | 59.6% |
| 90% | 0.0% | 56.0% | 58.8% |
| 100% | 0.0% | 56.0% | 60.8% |

### Initial interpretation

Agent A is strongly dependent on the raw LiDAR block and rapidly loses performance as raw-LiDAR dropout increases.

Both dropout-trained Agent B configurations remain unexpectedly stable across the entire evaluation range.

At 100% raw-LiDAR dropout:

- B10 success = 56.0%
- B20 success = 60.8%

These values are comparable to or better than their respective clean-observation results.

This result contradicts the original H3 expectation that all agents would degrade as sensor dropout severity increased.

Important limitation:

`100% dropout` currently means complete removal of the 240-dimensional raw LiDAR vector only.

The ego/navigation features (`0:19`) and nearby-vehicle features (`19:35`) remain available.

Therefore this should not be described as complete sensor or perception failure.

---

## September 30, 2026 — Stage 1 Dropout-Pipeline Verification

A direct verification test was performed before accepting the surprising 100% dropout result.

The audit tested B10 seed 0 and B20 seed 0 at:

- 0% raw-LiDAR dropout
- 100% raw-LiDAR dropout

Validation scenarios 1000–1004 were used.

### Verification results

All four audits passed.

At 0% dropout:

- the complete policy observation matched the original MetaDrive observation
- zero decisions were masked

At 100% dropout:

- every value in `35:275` was exactly zero
- every value in `0:35` remained exactly unchanged
- every policy decision was recorded as masked
- the observation being inspected was the same observation passed directly into `PPO.predict()`

Therefore the 100% dropout result is not caused by the evaluator failing to apply the requested raw-LiDAR mask.

### Action-sensitivity result

The same simulator observation was evaluated both with its original LiDAR values and with `35:275` zeroed.

Removing LiDAR changed the PPO action on:

- 100% of audited B10 decisions
- 100% of audited B20 decisions

Mean maximum action difference:

- B10 ≈ 0.064
- B20 ≈ 0.099

Therefore Agent B has not simply learned to ignore LiDAR.

LiDAR still affects the selected action when available, but the policy appears capable of maintaining useful driving behavior when that information disappears.

---

## September 30, 2026 — Stage 2 Endpoint Reproduction

The main 0% versus 100% dropout result was independently rerun using:

- all five B10 training seeds
- all five B20 training seeds
- all 50 validation scenarios
- 0% and 100% raw-LiDAR dropout

Total fresh evaluation:

`1,000 episodes`

No models were retrained.

No checkpoints were modified.

Reserved final-test scenarios were not used.

### B10 reproduction

0% dropout success by seed:

`60%, 54%, 38%, 60%, 66%`

Five-seed mean:

`55.6%`

100% dropout success by seed:

`56%, 56%, 60%, 52%, 56%`

Five-seed mean:

`56.0%`

### B20 reproduction

0% dropout success by seed:

`54%, 44%, 52%, 60%, 58%`

Five-seed mean:

`53.6%`

100% dropout success by seed:

`58%, 64%, 62%, 60%, 60%`

Five-seed mean:

`60.8%`

### Conclusion

The surprising raw-LiDAR dropout result reproduced across all five training seeds.

The result is therefore not explained by:

- one lucky training seed
- a single evaluation run
- failure of the dropout mask to reach the PPO policy

Current evidence supports the conclusion that dropout training makes Agent B substantially less critically dependent on the 240 raw LiDAR values.

The policy still responds to raw LiDAR when available, but appears able to rely on other information when raw LiDAR is unavailable.

The most likely remaining sources of useful information are:

- ego/navigation features (`0:19`)
- nearby-vehicle features (`19:35`)

This mechanism has not yet been proven.

---

## Next Planned Diagnostic — Observation-Block Ablation

Before training Agent C, the next experiment will investigate why Agent B remains functional without raw LiDAR.

The already-trained frozen Agent B policies will be evaluated under three controlled observation masks:

1. Raw LiDAR removed

   `35:275 = 0`

2. Nearby-vehicle block removed

   `19:35 = 0`

3. All perception removed

   `19:275 = 0`

   This leaves only ego/navigation information (`0:19`).

The purpose is to determine whether dropout training caused Agent B to:

- shift reliance from raw LiDAR to nearby-vehicle features,
- use raw LiDAR and nearby-vehicle information as redundant alternatives,
- or rely primarily on ego/navigation information.

No retraining will be performed for this diagnostic.

Reserved final-test scenarios `2000–2099` remain untouched.

---

## September 30, 2026 — Agent B Robustness Mechanism Investigation

The initial Agent B LiDAR-dropout evaluation produced an unexpected result.

Both dropout-trained feed-forward PPO agents remained highly successful even as evaluation LiDAR dropout increased to 100%.

Five-seed destination-success means were approximately:

- B10 clean observation: 55.6%
- B10 100% raw-LiDAR dropout: 56.0%
- B20 clean observation: 53.6%
- B20 100% raw-LiDAR dropout: 60.8%

This was unexpected because the original hypothesis predicted that performance should decrease as observation dropout becomes more severe.

Before interpreting this result, several diagnostics were performed to determine whether the result was caused by an implementation or evaluation error.

### Stage 1 — Dropout-Pipeline Verification

The exact observation passed into `PPO.predict()` was audited.

At 100% raw-LiDAR dropout:

- observation indices `35:275` were exactly zero
- indices `0:35` remained unchanged
- every policy input was correctly recorded as masked
- the altered observation was the observation actually supplied to PPO

The same raw observation was also evaluated both with and without the LiDAR mask.

Removing LiDAR changed the selected PPO action on essentially every audited policy decision.

Conclusion:

> Agent B has not simply learned to ignore LiDAR.

LiDAR still affects the policy's action when available.

However, Agent B is capable of maintaining driving performance when the raw LiDAR vector is unavailable.

---

### Stage 2 — Independent Endpoint Reproduction

The 0% and 100% raw-LiDAR conditions were rerun using:

- all five B10 training seeds
- all five B20 training seeds
- all 50 validation scenarios per seed

This produced 1,000 fresh evaluation episodes.

The original five-seed endpoint results reproduced:

- B10: 55.6% success at 0% dropout and 56.0% at 100%
- B20: 53.6% success at 0% dropout and 60.8% at 100%

Conclusion:

> The high success rate under complete removal of the raw LiDAR vector is reproducible across independent evaluation runs and across all five trained seeds.

The result is therefore unlikely to be caused by a single lucky seed or a failure of the LiDAR masking implementation.

---

## Observation-Block Diagnostics

The next goal was to determine what information Agent B was using when LiDAR was unavailable.

The 275-dimensional policy observation was divided into:

- `0:19` — ego, lane, and navigation state
- `19:35` — nearby-vehicle features
- `35:275` — raw LiDAR

### Nearby-Vehicle Block Removed

The already-trained B10 and B20 policies were evaluated with only:

`19:35 = 0`

Raw LiDAR remained fully available.

Five-seed destination success remained approximately:

- B10: 54.8%
- B20: 55.2%

This was similar to normal-observation performance.

Conclusion:

> The nearby-vehicle block is not individually required for Agent B to maintain substantial destination success.

---

### All Perception Removed

The next diagnostic removed both the nearby-vehicle block and raw LiDAR:

`19:275 = 0`

Only `0:19` remained.

Five-seed destination success was:

- B10: 58.0%
- B20: 57.2%

This demonstrated that Agent B could still complete approximately half of the validation routes even without the nearby-vehicle block or raw LiDAR.

This changed the main diagnostic question from:

> "What perception source replaces LiDAR?"

to:

> "What information inside `0:19` is sufficient to keep the policy driving?"

---

## Exact Meaning of `0:19`

The installed MetaDrive source was inspected directly.

Under the current configuration, `0:19` contains:

| Index | Information |
| ---: | --- |
| 0 | Distance to left road boundary |
| 1 | Distance to right road boundary |
| 2 | Heading difference from current reference lane |
| 3 | Normalized vehicle speed |
| 4 | Current steering |
| 5 | Previous action value 0 |
| 6 | Previous action value 1 |
| 7 | Yaw rate |
| 8 | Lateral position in current lane |
| 9:14 | First navigation checkpoint information |
| 14:19 | Second navigation checkpoint information |

Therefore, removing LiDAR does not make the vehicle completely blind.

The policy still receives strong simulator-derived information about:

- road boundaries
- lane alignment
- lane position
- vehicle dynamics
- navigation geometry

---

## Splitting `0:19`

Three additional conditions were evaluated across B10 and B20:

### Ego/Lane State Only

Preserved:

`0:9`

Zeroed:

`9:275`

Five-seed destination success:

- B10: 50.4%
- B20: 50.0%

Off-road rates were extremely low:

- B10: 0.8%
- B20: 0.0%

Vehicle-collision rates were approximately 49–50%.

This suggests that `0:9` is sufficient for strong lane following but not sufficient for reliable traffic avoidance.

### Navigation Only

Preserved:

`9:19`

Everything else zeroed.

Result:

- B10: 0% success
- B20: 0% success
- approximately 100% off-road

### Entire Observation Zeroed

`0:275 = 0`

Result:

- B10: 0% success
- B20: 0% success
- approximately 100% off-road

Conclusion:

> Agent B is not driving from memorized actions stored in its weights alone.

The policy still requires live observation feedback.

The information supporting the fallback behavior is primarily located inside `0:9`.

---

## Single-Feature Sufficiency Test

Each feature in `0:9` was then tested individually.

For each condition:

- one index from `0:8` was preserved
- all other 274 observation values were set to zero

No individual feature successfully completed a destination in the smoke test.

Index 8, lateral lane position, allowed substantially longer route progress than most other single features, but still produced 0% destination success.

Conclusion:

> No single `0:9` feature appears sufficient by itself.

The approximately 50% success achieved using the complete `0:9` block depends on a combination of signals.

---

## Leave-One-Out Necessity Test

A full leave-one-out diagnostic was then performed.

For each condition:

- eight of the nine `0:9` features remained available
- one selected `0:9` feature was set to zero
- everything in `9:275` remained zero

The full experiment contained:

- 9 leave-one-out conditions
- B10 and B20
- five training seeds each
- 50 validation scenarios per seed
- 4,500 evaluation episodes

Reference performance with all `0:9` features available:

- B10: 50.4%
- B20: 50.0%

Two removals caused complete collapse.

### Remove Index 1 — Right Road-Boundary Distance

Result:

- B10 success: 0.0%
- B20 success: 0.0%
- off-road: 100%
- route completion: approximately 3%

### Remove Index 2 — Heading Error to Reference Lane

Result:

- B10 success: 0.0%
- B20 success: 0.0%
- off-road: approximately 99%
- route completion: approximately 5–6%

Removing any of the other seven features individually did not cause a comparable collapse.

Conclusion:

> Right road-boundary distance and heading error relative to the current reference lane are currently the strongest identified dependencies of Agent B's perception-free fallback behavior.

Neither feature was sufficient by itself in the previous single-feature test.

Therefore they should currently be described as:

**necessary under this ablation, but not individually sufficient.**

---

## Important Distinction — Informative Inputs vs. Learned Use of Inputs

The discovery that indices 1 and 2 are highly important does **not** mean that MetaDrive automatically gives an agent good driving behavior.

The observation supplies information.

The neural-network policy must still learn how to transform that information into useful actions.

For example, index 2 can tell the agent that its heading differs from the reference lane.

That value does not itself tell the vehicle:

> "Steer left by this amount."

The PPO policy must learn a relationship similar to:

> "When my heading error moves in this direction, adjust steering in the opposite direction until the error becomes smaller."

The same distinction applies to road-boundary distance.

Knowing the distance to the right boundary is useful only after the learned policy develops weights that associate changes in that signal with corrective steering behavior.

### Why This Does Not Contradict Early Agent A Development

These lane-state signals were available during the early Agent A experiments as well.

However, the initial PPO policy began with randomly initialized neural-network weights.

A randomly initialized network has not yet learned what any observation feature means behaviorally.

This is consistent with the early Agent A results:

- untrained destination success: 0%
- untrained average route completion: 11.1%
- the untrained vehicle moved extremely slowly and drifted off the road
- after 100,000 training steps, route completion increased to 25.1%, showing that PPO was beginning to learn useful behavior, but destination success remained 0%

Therefore:

> Having an informative observation is not equivalent to having a controller that knows how to use it.

A useful analogy is a dashboard gauge.

A heading-error gauge can provide perfect information about whether the vehicle is pointing away from the lane direction.

An inexperienced driver who does not understand the gauge receives the same information as an experienced driver, but cannot yet convert that information into the correct steering response.

PPO training performs this learning process by adjusting the network weights over repeated interactions.

By the time the final Agent A and Agent B policies had completed approximately two million environment interactions, the learned weights had developed strong mappings between lane-state observations and steering behavior.

Agent B's dropout training appears to have made those always-available lane-state signals particularly useful as a fallback when raw LiDAR is missing.

This explains why the early randomly initialized Agent A could creep forward and drift off the road even though indices 1 and 2 already existed, while the fully trained Agent B can use those same signals to maintain stable lane following.

---

## Current Interpretation

The original surprising result can now be stated more precisely.

Agent B does not remain robust to LiDAR dropout because:

- the mask is failing,
- the policy ignores LiDAR completely,
- the weights contain a memorized open-loop driving sequence,
- or the nearby-vehicle block simply replaces LiDAR.

Instead, current evidence suggests:

> LiDAR-dropout training produced policies capable of falling back to simulator-derived lane-state feedback when LiDAR information disappears.

The strongest identified fallback signals are currently:

1. right road-boundary distance
2. heading error relative to the current reference lane

These signals appear to help keep the vehicle on the roadway.

They do not solve the complete autonomous-driving task.

When only `0:9` is available, the policies still collide with vehicles in approximately half of the validation episodes.

This helps explain why overall destination success has remained near 50–60% rather than approaching 100%.

The fallback controller appears to be strong at:

- road following
- lane alignment
- avoiding off-road failures

but weak at:

- traffic interaction
- collision avoidance

---

## Next Diagnostic — Minimal Lane-State Combination

The next experiment will determine how small the fallback observation can become while retaining useful driving behavior.

Three combinations will be evaluated:

### Condition 1

Keep only:

`1 + 2`

- right road-boundary distance
- heading error to reference lane

### Condition 2

Keep only:

`1 + 2 + 8`

Adds:

- lateral lane position

### Condition 3

Keep only:

`0 + 1 + 2 + 8`

Adds both road-boundary distances together with heading and lateral lane position.

Every other observation value will be zero.

This is an evaluation-only diagnostic using the already-trained B10 and B20 models.

No retraining will occur.

The goal is to determine whether indices 1 and 2 form the core of Agent B's learned fallback controller or whether additional lane-state feedback is required.

Reserved final-test scenarios `2000–2099` remain untouched.

---

## Minimal Lane-State Combination Results

The planned minimal lane-state diagnostic was completed after the leave-one-out analysis identified indices 1 and 2 as the strongest dependencies inside `0:9`.

Three observation conditions were evaluated:

1. `keep_1_2`
   - index 1: right road-boundary distance
   - index 2: heading error to the current reference lane

2. `keep_1_2_8`
   - indices 1 and 2
   - index 8: lateral lane position

3. `keep_0_1_2_8`
   - index 0: left road-boundary distance
   - index 1: right road-boundary distance
   - index 2: heading error to the reference lane
   - index 8: lateral lane position

For every condition, all other values in the 275-dimensional observation were set to zero.

The full experiment used:

- B10 and B20
- five training seeds per agent
- 50 validation scenarios per seed
- 1,500 total evaluation episodes
- no retraining
- no use of the reserved final-test scenarios

### Five-Seed Mean Results

| Observation retained | Agent | Destination success | Vehicle collision | Off-road | Route completion |
| --- | --- | ---: | ---: | ---: | ---: |
| Full `0:9` reference | B10 | 50.4% | 48.8% | 0.8% | 81.1% |
| Full `0:9` reference | B20 | 50.0% | 50.0% | 0.0% | 81.4% |
| **Only 1 + 2** | **B10** | **54.0%** | **38.0%** | **8.0%** | **80.5%** |
| **Only 1 + 2** | **B20** | **53.2%** | **38.8%** | **8.0%** | **81.1%** |
| 1 + 2 + 8 | B10 | 28.0% | 16.4% | 55.6% | 51.9% |
| 1 + 2 + 8 | B20 | 14.0% | 9.2% | 76.8% | 29.9% |
| 0 + 1 + 2 + 8 | B10 | 0.4% | 2.8% | 96.8% | 10.1% |
| 0 + 1 + 2 + 8 | B20 | 0.0% | 1.6% | 98.4% | 5.4% |

The two-feature `1+2` condition therefore reproduced essentially the same destination-success and route-completion performance as the entire `0:9` observation block. :chatgpt-content-reference{index="0"}

---

## Core Finding — Two Features Reproduce the Fallback Behavior

The strongest result from this diagnostic is:

> The trained B10 and B20 policies can achieve approximately 53–54% destination success using only two values from the original 275-dimensional observation: right road-boundary distance and heading error relative to the current reference lane.

This result complements the previous leave-one-out experiment.

Earlier:

- removing index 1 from `0:9` caused both B10 and B20 to fall to 0% success
- removing index 2 from `0:9` also caused both agents to fall to 0% success
- index 1 alone was not sufficient
- index 2 alone was not sufficient

Now:

- indices 1 and 2 together produce approximately the same destination-success rate as the entire `0:9` block

The current evidence therefore supports the following interpretation:

> Indices 1 and 2 form a compact and highly important feedback pair used by the trained Agent B policies for lane and route following when raw perception is unavailable.

They should not be described as automatically producing good driving behavior.

Rather, the trained PPO network has learned how to convert these two live simulator-derived measurements into useful steering behavior.

---

## Why Two Values Can Support Closed-Loop Driving

The important point is that these are not static values.

They are updated continuously as the vehicle moves.

### Index 1 — Right Road-Boundary Distance

This value changes as the vehicle shifts laterally relative to the roadway.

The policy can therefore use it as feedback about whether the vehicle is moving toward or away from the road boundary.

### Index 2 — Heading Error to Reference Lane

This value changes as the vehicle rotates relative to MetaDrive's current reference lane.

It therefore provides direct feedback about whether the vehicle is pointing in approximately the correct route direction.

Together, these signals can support a feedback loop conceptually similar to:

1. Observe current road-boundary distance.
2. Observe current heading error.
3. Produce a steering action.
4. Vehicle moves.
5. MetaDrive recomputes both values.
6. Policy observes the new error.
7. Steering is corrected again.

This process repeats at every policy decision.

The policy therefore does not need to memorize an entire road trajectory.

It receives continuous information about the consequence of its previous actions and can repeatedly correct its steering.

---

## Why This Does Not Mean the Original Untrained Agent Should Have Driven Well

This finding must be distinguished from the behavior of the original untrained Agent A.

Indices 1 and 2 were present in the observation during early Agent A development as well.

However, the initial policy began with randomly initialized neural-network weights.

The existence of informative inputs does not mean that an untrained neural network knows what actions should be associated with those inputs.

For example:

> A heading-error value can tell the policy that the car is pointing away from the reference lane, but the number itself does not tell PPO whether it should steer left, steer right, or by how much.

Those relationships must be learned through interaction.

This matches the early Agent A development results:

- untrained destination success: 0%
- untrained route completion: 11.1%
- vehicle moved extremely slowly and drifted off-road
- after 100,000 PPO steps, route completion increased to 25.1%, although destination success remained 0%

The observation already contained useful information.

What changed during training was the neural-network mapping from:

`observation -> action`

The trained policy gradually learned how to use lane-state information to control the vehicle.

A useful analogy is a dashboard instrument.

A vehicle may display a perfect error measurement, but an inexperienced driver does not automatically know how to respond to it.

Training teaches the controller how to interpret the signal and convert it into corrective action.

This distinction is important for interpreting the present Agent B results:

> Agent B's robustness is not caused simply by MetaDrive exposing indices 1 and 2. It is caused by PPO having learned policy weights that make effective use of those continuously updated signals.

---

## Why Agent B Still Does Not Achieve Near-Perfect Success

The two-feature result also helps explain why Agent B remains near approximately 50–60% destination success instead of approaching 100%.

Indices 1 and 2 provide strong information for:

- road alignment
- route-direction correction
- staying near the roadway

They provide essentially no direct information about:

- nearby traffic
- distance to another vehicle
- relative vehicle velocity
- collision risk
- whether braking is necessary

This is consistent with the earlier `0:9`-only experiment, where off-road failure was nearly eliminated but vehicle-collision rates remained approximately 50%.

The fallback behavior can therefore be summarized as:

> strong road/lane following, but weak traffic interaction.

This explains how Agent B can remain surprisingly robust to raw-LiDAR dropout while still failing a large fraction of episodes.

---

## Important Caution — Partial Observation Ablations Are Out-of-Distribution

An additional unexpected result occurred when more lane-state features were added.

Adding index 8 to indices 1 and 2 reduced success substantially:

- B10: 28.0%
- B20: 14.0%

Adding indices `0+1+2+8` caused almost complete collapse:

- B10: 0.4%
- B20: 0.0%

These results should **not** be interpreted as evidence that index 8 or index 0 is inherently harmful information.

The trained policies were not trained on these artificial observation combinations.

For example, a condition in which:

- indices 0, 1, 2, and 8 contain realistic values
- all other 271 values are exactly zero

is a highly unusual observation pattern relative to the agent's training distribution.

Neural-network policies are not guaranteed to improve monotonically when additional real-valued inputs are restored inside an otherwise artificial zeroed observation.

Adding another nonzero feature changes hidden-layer activations and can move the policy into a different operating regime.

Therefore:

> The `1+2` result provides strong evidence about the existence of a compact successful operating regime, but the poorer `1+2+8` and `0+1+2+8` results should be treated as diagnostic behavior under out-of-distribution perturbations rather than evidence that the additional features themselves are harmful.

---

## Current Mechanistic Explanation of Agent B LiDAR Robustness

The original Agent B result can now be explained much more concretely.

When raw LiDAR is removed:

1. Agent B loses the 240-dimensional raw LiDAR vector.
2. The simulator-derived lane-state information remains available.
3. PPO has learned a policy that can operate effectively using a small subset of that information.
4. In particular, right road-boundary distance and heading error to the reference lane can jointly support continuous corrective steering.
5. This fallback behavior is strong enough to keep the car on-route for many validation scenarios.
6. The policy remains weak at traffic interaction, which limits destination success to roughly half of the validation episodes.

Thus:

> Increasing LiDAR dropout severity does not necessarily destroy Agent B because the increasing dropout removes raw LiDAR but does not remove the lane-state feedback that supports its learned fallback controller.

This is currently the strongest explanation for why B10 and B20 remain stable even under 100% raw-LiDAR dropout.

---

## Status of the Mechanism Investigation

At this point, the main mechanism responsible for Agent B's unexpected LiDAR robustness has been substantially isolated.

Evidence now shows:

- raw LiDAR masking reaches PPO correctly
- LiDAR does influence Agent B's actions
- the high-dropout result reproduces across all five training seeds
- nearby-vehicle information is not required for substantial success
- explicit navigation `9:19` alone is insufficient
- zeroing the entire observation causes complete failure
- `0:9` alone preserves approximately 50% success
- removing index 1 causes complete collapse
- removing index 2 causes complete collapse
- neither index 1 nor index 2 is individually sufficient
- **indices 1 and 2 together reproduce approximately the full `0:9` success rate**

The mechanism investigation therefore no longer points toward a masking bug or open-loop memorization.

It points toward a learned closed-loop lane-following fallback built primarily around MetaDrive's simulator-derived road-boundary and reference-lane feedback.

---

## Proposed Final Confirmation

Before closing this diagnostic phase completely, one final evaluation-only comparison is proposed.

For matched validation scenarios, record policy actions under:

1. normal observation
2. 100% raw-LiDAR dropout
3. only indices 1 and 2 available

The purpose is not to retrain the policies.

The purpose is to determine whether steering behavior under complete LiDAR loss resembles the behavior of the isolated `1+2` operating regime.

If the action trajectories are similar, this would provide additional direct evidence connecting the two-feature controller to Agent B's behavior under LiDAR dropout.

After this confirmation, the Agent B mechanism investigation can be considered complete enough to guide the next experimental-design decision.
One wording point I deliberately kept conservative: I called 1+2 a “compact successful operating regime” rather than claiming those are literally the only two features Agent B uses during normal driving. What we've demonstrated is that they're sufficient under this diagnostic and individually necessary within the 0:9 ablation—not that the full policy never uses anything else.

# Agent B Project Log

## September 28, 2026 — Initial Setup

Agent A development is complete and frozen.

Agent B will independently train a feed-forward PPO agent using
the frozen Agent A training recipe. Intermittent observation
dropout during training is the intended experimental difference.

The five essential Agent A source files were copied into
baseline_reference without modification.

No Agent B training code has been implemented or executed.

### Outstanding decisions

- Sensor group and exact observation indices
- Dropout masking value
- Dropout probability and outage duration
- Evaluation dropout conditions
- Verification of the independent dropout RNG
---

## September 29, 2026 — Agent B Dropout Implementation

Agent B was implemented as an independently initialized feed-forward PPO agent using the frozen Agent A training recipe.

The intended experimental difference is intermittent observation dropout during training.

### Finalized observation layout

The MetaDrive policy observation contains 275 values:

- `0:19` — ego vehicle and navigation features
- `19:35` — four nearby-vehicle slots, four values per vehicle
- `35:275` — 240 raw LiDAR beam values

The primary Agent B experiment masks only the raw LiDAR block:

`35:275`

The first 35 observation values remain unchanged.

### Dropout representation

Missing raw LiDAR values are represented by:

`0.0`

During a dropout event, all 240 raw LiDAR values are set to zero.

The environment, traffic, vehicle physics, action space, reward function, ego/navigation features, and nearby-vehicle features remain unchanged.

### Dropout timing

Dropout is implemented as short bursts lasting:

`3 consecutive policy decisions`

The dropout process uses a separate random-number stream so that sensor corruption is independently reproducible.

### Agent B training conditions

Two feed-forward PPO Agent B variants were trained:

- B10 — trained with approximately 10% raw-LiDAR dropout
- B20 — trained with approximately 20% raw-LiDAR dropout

Each configuration used five independent training seeds:

`0, 1, 2, 3, 4`

Each run requested 2 million environment steps and completed:

`2,007,040 steps`

All other major PPO and environment settings were held consistent with the frozen Agent A baseline.

---

## September 29–30, 2026 — LiDAR Dropout Evaluation Sweep

Agent A, B10, and B20 were evaluated on validation scenarios:

`1000–1049`

Evaluation raw-LiDAR dropout levels were:

`0%, 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%`

Each condition used five trained seeds and 50 validation scenarios per seed.

### Destination-success means

| Evaluation Dropout | Agent A | B10 | B20 |
|---:|---:|---:|---:|
| 0% | 59.2% | 55.6% | 53.6% |
| 10% | 45.2% | 53.2% | 50.8% |
| 20% | 11.2% | 56.0% | 52.8% |
| 30% | 1.2% | 54.4% | 53.6% |
| 40% | 0.0% | 53.2% | 54.8% |
| 50% | 0.0% | 53.6% | 54.8% |
| 60% | 0.0% | 56.8% | 57.2% |
| 70% | 0.0% | 55.6% | 58.0% |
| 80% | 0.0% | 55.2% | 59.6% |
| 90% | 0.0% | 56.0% | 58.8% |
| 100% | 0.0% | 56.0% | 60.8% |

### Initial interpretation

Agent A is strongly dependent on the raw LiDAR block and rapidly loses performance as raw-LiDAR dropout increases.

Both dropout-trained Agent B configurations remain unexpectedly stable across the entire evaluation range.

At 100% raw-LiDAR dropout:

- B10 success = 56.0%
- B20 success = 60.8%

These values are comparable to or better than their respective clean-observation results.

This result contradicts the original H3 expectation that all agents would degrade as sensor dropout severity increased.

Important limitation:

`100% dropout` currently means complete removal of the 240-dimensional raw LiDAR vector only.

The ego/navigation features (`0:19`) and nearby-vehicle features (`19:35`) remain available.

Therefore this should not be described as complete sensor or perception failure.

---

## September 30, 2026 — Stage 1 Dropout-Pipeline Verification

A direct verification test was performed before accepting the surprising 100% dropout result.

The audit tested B10 seed 0 and B20 seed 0 at:

- 0% raw-LiDAR dropout
- 100% raw-LiDAR dropout

Validation scenarios 1000–1004 were used.

### Verification results

All four audits passed.

At 0% dropout:

- the complete policy observation matched the original MetaDrive observation
- zero decisions were masked

At 100% dropout:

- every value in `35:275` was exactly zero
- every value in `0:35` remained exactly unchanged
- every policy decision was recorded as masked
- the observation being inspected was the same observation passed directly into `PPO.predict()`

Therefore the 100% dropout result is not caused by the evaluator failing to apply the requested raw-LiDAR mask.

### Action-sensitivity result

The same simulator observation was evaluated both with its original LiDAR values and with `35:275` zeroed.

Removing LiDAR changed the PPO action on:

- 100% of audited B10 decisions
- 100% of audited B20 decisions

Mean maximum action difference:

- B10 ≈ 0.064
- B20 ≈ 0.099

Therefore Agent B has not simply learned to ignore LiDAR.

LiDAR still affects the selected action when available, but the policy appears capable of maintaining useful driving behavior when that information disappears.

---

## September 30, 2026 — Stage 2 Endpoint Reproduction

The main 0% versus 100% dropout result was independently rerun using:

- all five B10 training seeds
- all five B20 training seeds
- all 50 validation scenarios
- 0% and 100% raw-LiDAR dropout

Total fresh evaluation:

`1,000 episodes`

No models were retrained.

No checkpoints were modified.

Reserved final-test scenarios were not used.

### B10 reproduction

0% dropout success by seed:

`60%, 54%, 38%, 60%, 66%`

Five-seed mean:

`55.6%`

100% dropout success by seed:

`56%, 56%, 60%, 52%, 56%`

Five-seed mean:

`56.0%`

### B20 reproduction

0% dropout success by seed:

`54%, 44%, 52%, 60%, 58%`

Five-seed mean:

`53.6%`

100% dropout success by seed:

`58%, 64%, 62%, 60%, 60%`

Five-seed mean:

`60.8%`

### Conclusion

The surprising raw-LiDAR dropout result reproduced across all five training seeds.

The result is therefore not explained by:

- one lucky training seed
- a single evaluation run
- failure of the dropout mask to reach the PPO policy

Current evidence supports the conclusion that dropout training makes Agent B substantially less critically dependent on the 240 raw LiDAR values.

The policy still responds to raw LiDAR when available, but appears able to rely on other information when raw LiDAR is unavailable.

The most likely remaining sources of useful information are:

- ego/navigation features (`0:19`)
- nearby-vehicle features (`19:35`)

This mechanism has not yet been proven.

---

## Next Planned Diagnostic — Observation-Block Ablation

Before training Agent C, the next experiment will investigate why Agent B remains functional without raw LiDAR.

The already-trained frozen Agent B policies will be evaluated under three controlled observation masks:

1. Raw LiDAR removed

   `35:275 = 0`

2. Nearby-vehicle block removed

   `19:35 = 0`

3. All perception removed

   `19:275 = 0`

   This leaves only ego/navigation information (`0:19`).

The purpose is to determine whether dropout training caused Agent B to:

- shift reliance from raw LiDAR to nearby-vehicle features,
- use raw LiDAR and nearby-vehicle information as redundant alternatives,
- or rely primarily on ego/navigation information.

No retraining will be performed for this diagnostic.

Reserved final-test scenarios `2000–2099` remain untouched.

---

## September 30, 2026 — Agent B Robustness Mechanism Investigation

The initial Agent B LiDAR-dropout evaluation produced an unexpected result.

Both dropout-trained feed-forward PPO agents remained highly successful even as evaluation LiDAR dropout increased to 100%.

Five-seed destination-success means were approximately:

- B10 clean observation: 55.6%
- B10 100% raw-LiDAR dropout: 56.0%
- B20 clean observation: 53.6%
- B20 100% raw-LiDAR dropout: 60.8%

This was unexpected because the original hypothesis predicted that performance should decrease as observation dropout becomes more severe.

Before interpreting this result, several diagnostics were performed to determine whether the result was caused by an implementation or evaluation error.

### Stage 1 — Dropout-Pipeline Verification

The exact observation passed into `PPO.predict()` was audited.

At 100% raw-LiDAR dropout:

- observation indices `35:275` were exactly zero
- indices `0:35` remained unchanged
- every policy input was correctly recorded as masked
- the altered observation was the observation actually supplied to PPO

The same raw observation was also evaluated both with and without the LiDAR mask.

Removing LiDAR changed the selected PPO action on essentially every audited policy decision.

Conclusion:

> Agent B has not simply learned to ignore LiDAR.

LiDAR still affects the policy's action when available.

However, Agent B is capable of maintaining driving performance when the raw LiDAR vector is unavailable.

---

### Stage 2 — Independent Endpoint Reproduction

The 0% and 100% raw-LiDAR conditions were rerun using:

- all five B10 training seeds
- all five B20 training seeds
- all 50 validation scenarios per seed

This produced 1,000 fresh evaluation episodes.

The original five-seed endpoint results reproduced:

- B10: 55.6% success at 0% dropout and 56.0% at 100%
- B20: 53.6% success at 0% dropout and 60.8% at 100%

Conclusion:

> The high success rate under complete removal of the raw LiDAR vector is reproducible across independent evaluation runs and across all five trained seeds.

The result is therefore unlikely to be caused by a single lucky seed or a failure of the LiDAR masking implementation.

---

## Observation-Block Diagnostics

The next goal was to determine what information Agent B was using when LiDAR was unavailable.

The 275-dimensional policy observation was divided into:

- `0:19` — ego, lane, and navigation state
- `19:35` — nearby-vehicle features
- `35:275` — raw LiDAR

### Nearby-Vehicle Block Removed

The already-trained B10 and B20 policies were evaluated with only:

`19:35 = 0`

Raw LiDAR remained fully available.

Five-seed destination success remained approximately:

- B10: 54.8%
- B20: 55.2%

This was similar to normal-observation performance.

Conclusion:

> The nearby-vehicle block is not individually required for Agent B to maintain substantial destination success.

---

### All Perception Removed

The next diagnostic removed both the nearby-vehicle block and raw LiDAR:

`19:275 = 0`

Only `0:19` remained.

Five-seed destination success was:

- B10: 58.0%
- B20: 57.2%

This demonstrated that Agent B could still complete approximately half of the validation routes even without the nearby-vehicle block or raw LiDAR.

This changed the main diagnostic question from:

> "What perception source replaces LiDAR?"

to:

> "What information inside `0:19` is sufficient to keep the policy driving?"

---

## Exact Meaning of `0:19`

The installed MetaDrive source was inspected directly.

Under the current configuration, `0:19` contains:

| Index | Information |
| ---: | --- |
| 0 | Distance to left road boundary |
| 1 | Distance to right road boundary |
| 2 | Heading difference from current reference lane |
| 3 | Normalized vehicle speed |
| 4 | Current steering |
| 5 | Previous action value 0 |
| 6 | Previous action value 1 |
| 7 | Yaw rate |
| 8 | Lateral position in current lane |
| 9:14 | First navigation checkpoint information |
| 14:19 | Second navigation checkpoint information |

Therefore, removing LiDAR does not make the vehicle completely blind.

The policy still receives strong simulator-derived information about:

- road boundaries
- lane alignment
- lane position
- vehicle dynamics
- navigation geometry

---

## Splitting `0:19`

Three additional conditions were evaluated across B10 and B20:

### Ego/Lane State Only

Preserved:

`0:9`

Zeroed:

`9:275`

Five-seed destination success:

- B10: 50.4%
- B20: 50.0%

Off-road rates were extremely low:

- B10: 0.8%
- B20: 0.0%

Vehicle-collision rates were approximately 49–50%.

This suggests that `0:9` is sufficient for strong lane following but not sufficient for reliable traffic avoidance.

### Navigation Only

Preserved:

`9:19`

Everything else zeroed.

Result:

- B10: 0% success
- B20: 0% success
- approximately 100% off-road

### Entire Observation Zeroed

`0:275 = 0`

Result:

- B10: 0% success
- B20: 0% success
- approximately 100% off-road

Conclusion:

> Agent B is not driving from memorized actions stored in its weights alone.

The policy still requires live observation feedback.

The information supporting the fallback behavior is primarily located inside `0:9`.

---

## Single-Feature Sufficiency Test

Each feature in `0:9` was then tested individually.

For each condition:

- one index from `0:8` was preserved
- all other 274 observation values were set to zero

No individual feature successfully completed a destination in the smoke test.

Index 8, lateral lane position, allowed substantially longer route progress than most other single features, but still produced 0% destination success.

Conclusion:

> No single `0:9` feature appears sufficient by itself.

The approximately 50% success achieved using the complete `0:9` block depends on a combination of signals.

---

## Leave-One-Out Necessity Test

A full leave-one-out diagnostic was then performed.

For each condition:

- eight of the nine `0:9` features remained available
- one selected `0:9` feature was set to zero
- everything in `9:275` remained zero

The full experiment contained:

- 9 leave-one-out conditions
- B10 and B20
- five training seeds each
- 50 validation scenarios per seed
- 4,500 evaluation episodes

Reference performance with all `0:9` features available:

- B10: 50.4%
- B20: 50.0%

Two removals caused complete collapse.

### Remove Index 1 — Right Road-Boundary Distance

Result:

- B10 success: 0.0%
- B20 success: 0.0%
- off-road: 100%
- route completion: approximately 3%

### Remove Index 2 — Heading Error to Reference Lane

Result:

- B10 success: 0.0%
- B20 success: 0.0%
- off-road: approximately 99%
- route completion: approximately 5–6%

Removing any of the other seven features individually did not cause a comparable collapse.

Conclusion:

> Right road-boundary distance and heading error relative to the current reference lane are currently the strongest identified dependencies of Agent B's perception-free fallback behavior.

Neither feature was sufficient by itself in the previous single-feature test.

Therefore they should currently be described as:

**necessary under this ablation, but not individually sufficient.**

---

## Important Distinction — Informative Inputs vs. Learned Use of Inputs

The discovery that indices 1 and 2 are highly important does **not** mean that MetaDrive automatically gives an agent good driving behavior.

The observation supplies information.

The neural-network policy must still learn how to transform that information into useful actions.

For example, index 2 can tell the agent that its heading differs from the reference lane.

That value does not itself tell the vehicle:

> "Steer left by this amount."

The PPO policy must learn a relationship similar to:

> "When my heading error moves in this direction, adjust steering in the opposite direction until the error becomes smaller."

The same distinction applies to road-boundary distance.

Knowing the distance to the right boundary is useful only after the learned policy develops weights that associate changes in that signal with corrective steering behavior.

### Why This Does Not Contradict Early Agent A Development

These lane-state signals were available during the early Agent A experiments as well.

However, the initial PPO policy began with randomly initialized neural-network weights.

A randomly initialized network has not yet learned what any observation feature means behaviorally.

This is consistent with the early Agent A results:

- untrained destination success: 0%
- untrained average route completion: 11.1%
- the untrained vehicle moved extremely slowly and drifted off the road
- after 100,000 training steps, route completion increased to 25.1%, showing that PPO was beginning to learn useful behavior, but destination success remained 0%

Therefore:

> Having an informative observation is not equivalent to having a controller that knows how to use it.

A useful analogy is a dashboard gauge.

A heading-error gauge can provide perfect information about whether the vehicle is pointing away from the lane direction.

An inexperienced driver who does not understand the gauge receives the same information as an experienced driver, but cannot yet convert that information into the correct steering response.

PPO training performs this learning process by adjusting the network weights over repeated interactions.

By the time the final Agent A and Agent B policies had completed approximately two million environment interactions, the learned weights had developed strong mappings between lane-state observations and steering behavior.

Agent B's dropout training appears to have made those always-available lane-state signals particularly useful as a fallback when raw LiDAR is missing.

This explains why the early randomly initialized Agent A could creep forward and drift off the road even though indices 1 and 2 already existed, while the fully trained Agent B can use those same signals to maintain stable lane following.

---

## Current Interpretation

The original surprising result can now be stated more precisely.

Agent B does not remain robust to LiDAR dropout because:

- the mask is failing,
- the policy ignores LiDAR completely,
- the weights contain a memorized open-loop driving sequence,
- or the nearby-vehicle block simply replaces LiDAR.

Instead, current evidence suggests:

> LiDAR-dropout training produced policies capable of falling back to simulator-derived lane-state feedback when LiDAR information disappears.

The strongest identified fallback signals are currently:

1. right road-boundary distance
2. heading error relative to the current reference lane

These signals appear to help keep the vehicle on the roadway.

They do not solve the complete autonomous-driving task.

When only `0:9` is available, the policies still collide with vehicles in approximately half of the validation episodes.

This helps explain why overall destination success has remained near 50–60% rather than approaching 100%.

The fallback controller appears to be strong at:

- road following
- lane alignment
- avoiding off-road failures

but weak at:

- traffic interaction
- collision avoidance

---

## Next Diagnostic — Minimal Lane-State Combination

The next experiment will determine how small the fallback observation can become while retaining useful driving behavior.

Three combinations will be evaluated:

### Condition 1

Keep only:

`1 + 2`

- right road-boundary distance
- heading error to reference lane

### Condition 2

Keep only:

`1 + 2 + 8`

Adds:

- lateral lane position

### Condition 3

Keep only:

`0 + 1 + 2 + 8`

Adds both road-boundary distances together with heading and lateral lane position.

Every other observation value will be zero.

This is an evaluation-only diagnostic using the already-trained B10 and B20 models.

No retraining will occur.

The goal is to determine whether indices 1 and 2 form the core of Agent B's learned fallback controller or whether additional lane-state feedback is required.

Reserved final-test scenarios `2000–2099` remain untouched.

---

## Minimal Lane-State Combination Results

The planned minimal lane-state diagnostic was completed after the leave-one-out analysis identified indices 1 and 2 as the strongest dependencies inside `0:9`.

Three observation conditions were evaluated:

1. `keep_1_2`
   - index 1: right road-boundary distance
   - index 2: heading error to the current reference lane

2. `keep_1_2_8`
   - indices 1 and 2
   - index 8: lateral lane position

3. `keep_0_1_2_8`
   - index 0: left road-boundary distance
   - index 1: right road-boundary distance
   - index 2: heading error to the reference lane
   - index 8: lateral lane position

For every condition, all other values in the 275-dimensional observation were set to zero.

The full experiment used:

- B10 and B20
- five training seeds per agent
- 50 validation scenarios per seed
- 1,500 total evaluation episodes
- no retraining
- no use of the reserved final-test scenarios

### Five-Seed Mean Results

| Observation retained | Agent | Destination success | Vehicle collision | Off-road | Route completion |
| --- | --- | ---: | ---: | ---: | ---: |
| Full `0:9` reference | B10 | 50.4% | 48.8% | 0.8% | 81.1% |
| Full `0:9` reference | B20 | 50.0% | 50.0% | 0.0% | 81.4% |
| **Only 1 + 2** | **B10** | **54.0%** | **38.0%** | **8.0%** | **80.5%** |
| **Only 1 + 2** | **B20** | **53.2%** | **38.8%** | **8.0%** | **81.1%** |
| 1 + 2 + 8 | B10 | 28.0% | 16.4% | 55.6% | 51.9% |
| 1 + 2 + 8 | B20 | 14.0% | 9.2% | 76.8% | 29.9% |
| 0 + 1 + 2 + 8 | B10 | 0.4% | 2.8% | 96.8% | 10.1% |
| 0 + 1 + 2 + 8 | B20 | 0.0% | 1.6% | 98.4% | 5.4% |

The two-feature `1+2` condition therefore reproduced essentially the same destination-success and route-completion performance as the entire `0:9` observation block. :chatgpt-content-reference{index="0"}

---

## Core Finding — Two Features Reproduce the Fallback Behavior

The strongest result from this diagnostic is:

> The trained B10 and B20 policies can achieve approximately 53–54% destination success using only two values from the original 275-dimensional observation: right road-boundary distance and heading error relative to the current reference lane.

This result complements the previous leave-one-out experiment.

Earlier:

- removing index 1 from `0:9` caused both B10 and B20 to fall to 0% success
- removing index 2 from `0:9` also caused both agents to fall to 0% success
- index 1 alone was not sufficient
- index 2 alone was not sufficient

Now:

- indices 1 and 2 together produce approximately the same destination-success rate as the entire `0:9` block

The current evidence therefore supports the following interpretation:

> Indices 1 and 2 form a compact and highly important feedback pair used by the trained Agent B policies for lane and route following when raw perception is unavailable.

They should not be described as automatically producing good driving behavior.

Rather, the trained PPO network has learned how to convert these two live simulator-derived measurements into useful steering behavior.

---

## Why Two Values Can Support Closed-Loop Driving

The important point is that these are not static values.

They are updated continuously as the vehicle moves.

### Index 1 — Right Road-Boundary Distance

This value changes as the vehicle shifts laterally relative to the roadway.

The policy can therefore use it as feedback about whether the vehicle is moving toward or away from the road boundary.

### Index 2 — Heading Error to Reference Lane

This value changes as the vehicle rotates relative to MetaDrive's current reference lane.

It therefore provides direct feedback about whether the vehicle is pointing in approximately the correct route direction.

Together, these signals can support a feedback loop conceptually similar to:

1. Observe current road-boundary distance.
2. Observe current heading error.
3. Produce a steering action.
4. Vehicle moves.
5. MetaDrive recomputes both values.
6. Policy observes the new error.
7. Steering is corrected again.

This process repeats at every policy decision.

The policy therefore does not need to memorize an entire road trajectory.

It receives continuous information about the consequence of its previous actions and can repeatedly correct its steering.

---

## Why This Does Not Mean the Original Untrained Agent Should Have Driven Well

This finding must be distinguished from the behavior of the original untrained Agent A.

Indices 1 and 2 were present in the observation during early Agent A development as well.

However, the initial policy began with randomly initialized neural-network weights.

The existence of informative inputs does not mean that an untrained neural network knows what actions should be associated with those inputs.

For example:

> A heading-error value can tell the policy that the car is pointing away from the reference lane, but the number itself does not tell PPO whether it should steer left, steer right, or by how much.

Those relationships must be learned through interaction.

This matches the early Agent A development results:

- untrained destination success: 0%
- untrained route completion: 11.1%
- vehicle moved extremely slowly and drifted off-road
- after 100,000 PPO steps, route completion increased to 25.1%, although destination success remained 0%

The observation already contained useful information.

What changed during training was the neural-network mapping from:

`observation -> action`

The trained policy gradually learned how to use lane-state information to control the vehicle.

A useful analogy is a dashboard instrument.

A vehicle may display a perfect error measurement, but an inexperienced driver does not automatically know how to respond to it.

Training teaches the controller how to interpret the signal and convert it into corrective action.

This distinction is important for interpreting the present Agent B results:

> Agent B's robustness is not caused simply by MetaDrive exposing indices 1 and 2. It is caused by PPO having learned policy weights that make effective use of those continuously updated signals.

---

## Why Agent B Still Does Not Achieve Near-Perfect Success

The two-feature result also helps explain why Agent B remains near approximately 50–60% destination success instead of approaching 100%.

Indices 1 and 2 provide strong information for:

- road alignment
- route-direction correction
- staying near the roadway

They provide essentially no direct information about:

- nearby traffic
- distance to another vehicle
- relative vehicle velocity
- collision risk
- whether braking is necessary

This is consistent with the earlier `0:9`-only experiment, where off-road failure was nearly eliminated but vehicle-collision rates remained approximately 50%.

The fallback behavior can therefore be summarized as:

> strong road/lane following, but weak traffic interaction.

This explains how Agent B can remain surprisingly robust to raw-LiDAR dropout while still failing a large fraction of episodes.

---

## Important Caution — Partial Observation Ablations Are Out-of-Distribution

An additional unexpected result occurred when more lane-state features were added.

Adding index 8 to indices 1 and 2 reduced success substantially:

- B10: 28.0%
- B20: 14.0%

Adding indices `0+1+2+8` caused almost complete collapse:

- B10: 0.4%
- B20: 0.0%

These results should **not** be interpreted as evidence that index 8 or index 0 is inherently harmful information.

The trained policies were not trained on these artificial observation combinations.

For example, a condition in which:

- indices 0, 1, 2, and 8 contain realistic values
- all other 271 values are exactly zero

is a highly unusual observation pattern relative to the agent's training distribution.

Neural-network policies are not guaranteed to improve monotonically when additional real-valued inputs are restored inside an otherwise artificial zeroed observation.

Adding another nonzero feature changes hidden-layer activations and can move the policy into a different operating regime.

Therefore:

> The `1+2` result provides strong evidence about the existence of a compact successful operating regime, but the poorer `1+2+8` and `0+1+2+8` results should be treated as diagnostic behavior under out-of-distribution perturbations rather than evidence that the additional features themselves are harmful.

---

## Current Mechanistic Explanation of Agent B LiDAR Robustness

The original Agent B result can now be explained much more concretely.

When raw LiDAR is removed:

1. Agent B loses the 240-dimensional raw LiDAR vector.
2. The simulator-derived lane-state information remains available.
3. PPO has learned a policy that can operate effectively using a small subset of that information.
4. In particular, right road-boundary distance and heading error to the reference lane can jointly support continuous corrective steering.
5. This fallback behavior is strong enough to keep the car on-route for many validation scenarios.
6. The policy remains weak at traffic interaction, which limits destination success to roughly half of the validation episodes.

Thus:

> Increasing LiDAR dropout severity does not necessarily destroy Agent B because the increasing dropout removes raw LiDAR but does not remove the lane-state feedback that supports its learned fallback controller.

This is currently the strongest explanation for why B10 and B20 remain stable even under 100% raw-LiDAR dropout.

---

## Status of the Mechanism Investigation

At this point, the main mechanism responsible for Agent B's unexpected LiDAR robustness has been substantially isolated.

Evidence now shows:

- raw LiDAR masking reaches PPO correctly
- LiDAR does influence Agent B's actions
- the high-dropout result reproduces across all five training seeds
- nearby-vehicle information is not required for substantial success
- explicit navigation `9:19` alone is insufficient
- zeroing the entire observation causes complete failure
- `0:9` alone preserves approximately 50% success
- removing index 1 causes complete collapse
- removing index 2 causes complete collapse
- neither index 1 nor index 2 is individually sufficient
- **indices 1 and 2 together reproduce approximately the full `0:9` success rate**

The mechanism investigation therefore no longer points toward a masking bug or open-loop memorization.

It points toward a learned closed-loop lane-following fallback built primarily around MetaDrive's simulator-derived road-boundary and reference-lane feedback.

---

## Proposed Final Confirmation

Before closing this diagnostic phase completely, one final evaluation-only comparison is proposed.

For matched validation scenarios, record policy actions under:

1. normal observation
2. 100% raw-LiDAR dropout
3. only indices 1 and 2 available

The purpose is not to retrain the policies.

The purpose is to determine whether steering behavior under complete LiDAR loss resembles the behavior of the isolated `1+2` operating regime.

If the action trajectories are similar, this would provide additional direct evidence connecting the two-feature controller to Agent B's behavior under LiDAR dropout.

After this confirmation, the Agent B mechanism investigation can be considered complete enough to guide the next experimental-design decision.
One wording point I deliberately kept conservative: I called 1+2 a “compact successful operating regime” rather than claiming those are literally the only two features Agent B uses during normal driving. What we've demonstrated is that they're sufficient under this diagnostic and individually necessary within the 0:9 ablation—not that the full policy never uses anything else.

---

## October 1, 2026 — Refined Lane-State Dropout Experiment

The historical raw-LiDAR Agent B pilot and its mechanism investigation remain frozen as completed exploratory work.

A refined main experiment was then defined to test intermittent dropout on the lane-state feedback that the earlier mechanism diagnostics identified as especially important for closed-loop driving.

### Finalized Refined Dropout Definition

The refined corruption masks observation indices:

`1 and 2 together`

These correspond to:

- index 1 — normalized right road-boundary distance
- index 2 — heading alignment/error relative to the current reference lane

The two values are masked atomically with:

`mask value = 0.5`

Dropout occurs in bursts lasting:

`3 consecutive policy decisions`

Agent B was trained with a target masked-decision fraction of:

`30%`

The dropout process uses a separate seeded RNG. Reset terminates any active burst, and the underlying MetaDrive state, traffic, physics, reward function, action space, and the other 273 observation values are unchanged.

The `0.5` mask is an in-range substitution value. It should not be described as a formal missingness flag or as physically neutral for both features.

### Why the Mask Value Was Changed from the Initial -1 Sentinel

Before refined Agent B training, frozen Agent A was evaluated with candidate mask values `-1`, `0`, and `0.5` at 10%, 20%, and 30% dropout.

The `-1` sentinel produced a very severe collapse and was rejected because it introduced an obvious out-of-distribution magnitude that clean-trained Agent A had never observed.

The `0.5` value produced a graded but non-catastrophic Agent A degradation curve and was therefore selected for the refined experiment.

Frozen Agent A destination success with the finalized `0.5` mask was:

- 0% dropout — 59.2%
- 10% dropout — 57.2%
- 20% dropout — 54.4%
- 30% dropout — 44.8%

This provided a useful baseline curve before any refined Agent B result was observed.

### Refined Agent B Training

Five fresh feed-forward PPO policies were trained from independent random initialization:

`b_lane12_burst3_p30_2m_s0` through `b_lane12_burst3_p30_2m_s4`

Training seeds were:

`0, 1, 2, 3, 4`

Each run used the frozen Agent A training recipe except for the finalized paired lane-state dropout during training.

Each run requested:

`2,000,000 environment steps`

and completed:

`2,007,040 environment steps`

No Agent A weights and no historical LiDAR-pilot Agent B weights were used to initialize these policies.

The smoke test verified that:

- only indices 1 and 2 were changed
- the mask value was exactly 0.5
- the burst length was exactly 3 policy decisions
- all other 273 observation values were unchanged
- 0% and 100% masking behaved correctly
- seeded dropout schedules were repeatable
- reset and terminal handling were correct
- the realized long-run 30% masked-decision fraction was approximately correct

### Main Validation Sweep — 0% to 30%

Agent A and refined Agent B were evaluated on validation scenarios `1000–1049`.

For each dropout level, five trained seeds were evaluated over 50 scenarios each.

Five-seed mean results were:

| Dropout | A Success | B Success | A Route | B Route | A Off-road | B Off-road |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 59.2% | 55.6% | 85.20% | 82.62% | 6.4% | 6.8% |
| 10% | 57.2% | 58.4% | 83.21% | 82.79% | 10.4% | 8.8% |
| 20% | 54.4% | 53.6% | 80.30% | 81.05% | 18.8% | 14.8% |
| 30% | 44.8% | 53.6% | 73.66% | 79.42% | 29.6% | 16.0% |

At the 30% evaluation condition used during Agent B training, Agent B therefore achieved:

- +8.8 percentage points destination success relative to Agent A
- +5.76 percentage points mean route completion
- -13.6 percentage points off-road failure

Agent B paid a modest clean-observation cost:

- Agent A clean success — 59.2%
- Agent B clean success — 55.6%

The main interpretation is therefore not that dropout training makes the policy uniformly better.

Rather:

> Training with intermittent paired lane-state dropout produced a small clean-performance tradeoff while substantially reducing degradation under the strongest planned dropout condition.

### Extended Stress Test — 40% to 100%

After the planned 0–30% sweep, both frozen Agent A and refined Agent B were evaluated at additional dropout severities:

`40%, 50%, 60%, 70%, 80%, 90%, 100%`

This was an evaluation-only stress test. No additional training occurred.

Five-seed destination-success means were:

| Dropout | Agent A | Agent B |
|---:|---:|---:|
| 40% | 39.2% | 50.8% |
| 50% | 31.2% | 53.2% |
| 60% | 27.6% | 44.4% |
| 70% | 14.8% | 41.6% |
| 80% | 10.8% | 38.8% |
| 90% | 10.0% | 36.4% |
| 100% | 8.8% | 35.6% |

The corresponding mean route-completion and off-road results were:

| Dropout | A Route | B Route | A Off-road | B Off-road |
|---:|---:|---:|---:|---:|
| 40% | 68.44% | 78.30% | 40.0% | 21.2% |
| 50% | 60.29% | 78.71% | 51.6% | 20.8% |
| 60% | 55.91% | 73.59% | 56.8% | 31.2% |
| 70% | 42.52% | 70.21% | 75.6% | 36.4% |
| 80% | 38.39% | 67.97% | 79.6% | 39.6% |
| 90% | 36.25% | 66.44% | 84.0% | 44.0% |
| 100% | 32.79% | 64.49% | 86.8% | 46.4% |

### Unexpected 100% Dropout Result

The 100% condition does **not** remove the full 275-dimensional observation.

It means only indices 1 and 2 are replaced with `0.5` on every policy decision for the entire episode. The remaining 273 observation values, including navigation, speed, nearby-vehicle information, and raw LiDAR, remain available.

Before running the stress test, a near-total collapse of Agent B at 100% paired lane-state dropout was considered plausible because Agent B had been trained on temporary 30% bursts rather than permanent removal.

That expectation was not observed.

At 100% dropout:

- Agent A success — 8.8%
- Agent B success — 35.6%
- Agent A route completion — 32.79%
- Agent B route completion — 64.49%
- Agent A off-road rate — 86.8%
- Agent B off-road rate — 46.4%

Agent B therefore retained substantial function even when the two targeted lane-state values were permanently replaced throughout the episode.

This result is consistent with refined Agent B learning a policy that is less dependent on those two specific lane-state inputs and can make greater use of the remaining observation channels.

However, the result should not be overstated as proof that Agent B ignores indices 1 and 2 or that the remaining observation channels alone are always sufficient. The evaluation establishes behavior under this specific trained policy and corruption regime.

### Training-Seed Variability at 100% Dropout

Agent B destination success at 100% dropout varied substantially across training seeds:

- seed 0 — 52%
- seed 1 — 38%
- seed 2 — 12%
- seed 3 — 40%
- seed 4 — 36%

Five-seed mean:

`35.6%`

This variability is important and should remain visible in later plots and reporting. Mean curves should be accompanied by per-seed points or uncertainty/error bars rather than presented as deterministic performance.

### Current Refined Agent B Conclusion

The refined experiment supports the central Agent A versus Agent B hypothesis:

> Exposing a feed-forward PPO driving agent to intermittent paired lane-state dropout during training can reduce its performance degradation when the same type of observation loss is encountered at evaluation time.

The strongest evidence is the divergence at higher dropout severity.

Agent A progressively collapses as paired lane-state dropout increases, while Agent B maintains substantially higher destination success, route completion, and road retention.

The effect is not free: Agent B is slightly worse under clean observations.

The extended 40–100% sweep was not required to establish the main 0–30% comparison, but it revealed a stronger-than-expected generalization result and provides useful stress-test evidence for the final report.

### Next Step

Before beginning Agent C, the refined Agent B experiment should be treated as frozen:

- preserve all five trained checkpoints
- preserve the finalized paired `[1,2]` mask definition
- preserve mask value `0.5`
- preserve burst length `3` policy decisions
- preserve the 30% Agent B training dropout condition
- preserve the matched validation scenarios and evaluation RNG rule

Agent C should then use the same finalized corruption process so that the B-versus-C comparison changes recurrence/memory rather than changing the observation corruption itself.


# November 8, 2026 — LiDAR Gaussian-Noise Robustness and Policy-Sensitivity Investigation

## Background and Motivation

The earlier Agent B experiments revealed an important weakness in how we were interpreting sensor robustness.

Our original LiDAR-dropout experiments (B10 and B20) showed that PPO agents trained with intermittent LiDAR dropout could maintain substantial driving performance even when the entire 240-dimensional LiDAR block was removed during evaluation.

Subsequent observation-ablation experiments revealed that much of this behavior could be supported by just two simulator-provided lane-state features:

- **Index 1:** right road-boundary distance
- **Index 2:** heading error relative to the reference lane

These findings suggested that the agents were learning an alternative lane-following strategy rather than necessarily developing robust obstacle perception.

This was an important distinction because the project aims to study robustness under incomplete observations, not merely an agent's ability to exploit alternative simulator-provided features.

We subsequently developed the refined Agent B, which was trained with intermittent paired dropout of indices 1 and 2 instead of LiDAR dropout. That experiment demonstrated improved robustness relative to Agent A when those lane-state features were unavailable.

However, the earlier LiDAR findings raised an additional question:

**Would introducing realistic measurement noise into LiDAR, rather than removing it completely, reveal a more meaningful difference in how Agent A and refined Agent B use their sensor observations?**

The November 8 investigation addressed this question through Gaussian-noise evaluation, policy-action sensitivity testing, and complete LiDAR replacement diagnostics.

---

## 1. Experimental Objective

The investigation had three primary objectives:

1. Determine whether Gaussian noise applied to LiDAR distance measurements significantly changes destination success, route completion, or failure behavior.
2. Determine whether the policies respond directly to changes in LiDAR observations, independent of the resulting driving trajectories.
3. Distinguish limited sensitivity to measurement noise from complete independence from LiDAR.

These experiments were exploratory diagnostics. They did not constitute a new Agent B training configuration.

**No Agent A or Agent B weights were modified or retrained.**

---

## 2. Observation Representation

The existing MetaDrive observation remained 275-dimensional:

| Observation indices | Information |
|---|---|
| `0:19` | Ego vehicle, lane-state, and navigation features |
| `19:35` | Four nearby-vehicle observation slots |
| `35:275` | 240 normalized LiDAR distance measurements |

LiDAR was configured with 240 beams and a maximum sensing range of 50 meters.

The normalized LiDAR measurements range from 0 to 1:

- Values near `0.0` indicate very short measured distances.
- Values near `1.0` represent the maximum sensing range.
- A value of `1.0` is consistent with no closer obstacle return within the configured range.

The refined Agent B's existing lane-state dropout was preserved throughout the controlled evaluation:

- Masked indices: `[1, 2]`
- Mask value: `0.5`
- Training/evaluation dropout target: 30% of policy decisions
- Dropout burst length: 3 consecutive policy decisions

All other observation channels remained available unless specifically modified by the LiDAR diagnostic.

---

## 3. Initial Gaussian-Noise Implementation

A separate wrapper, `lidar_gaussian_noise.py`, was introduced to perturb the LiDAR portion of the observation.

The Gaussian perturbation was defined in physical distance units and converted to normalized observation units:

\[
\epsilon \sim \mathcal{N}\left(0,\left(\frac{\sigma_m}{50}\right)^2\right)
\]

The resulting LiDAR reading was clipped to the valid normalized interval `[0, 1]`.

The implementation was tested to verify:

- Zero noise preserved the original observation.
- Identical random seeds produced reproducible noise.
- Non-LiDAR observation indices remained unchanged.
- LiDAR values remained within the expected range.
- New noise was sampled as the agent received successive observations.

All synthetic wrapper tests passed.

A subsequent integration smoke test using frozen Agent B also passed. Both the lane-state dropout wrapper and Gaussian LiDAR wrapper operated together during real MetaDrive policy execution.

### Unexpected Clipping Behavior

The first real MetaDrive smoke test applied Gaussian noise with:

`sigma = 2.5 meters`

It produced a LiDAR clipping fraction of approximately:

`50.12%`

This initially appeared unusually high.

Further inspection showed that approximately 98.93% of clean LiDAR readings in that short test were already equal to `1.0`.

Because these readings were at the maximum normalized sensing distance, positive Gaussian noise immediately pushed them beyond the permitted interval and caused clipping.

Negative Gaussian noise, however, reduced those maximum-range values below `1.0`, creating apparent closer returns where the clean observation reported none.

Therefore, the initial full-beam Gaussian wrapper did more than perturb existing detected distances.

It also generated apparent returns in previously empty beams.

This behavior could represent a synthetic false-detection disturbance, but it should not be confused with ordinary measurement noise on detected objects.

---

## 4. LiDAR Return-Distribution Audit

Before modifying the noise model, we examined clean LiDAR measurements across five validation scenarios:

`1000, 1003, 1010, 1020, 1040`

The audit used frozen Agent B, with a maximum of 200 driving decisions per scenario.

### Results

| Measurement | Result |
|---|---:|
| Scenarios evaluated | 5 |
| LiDAR observations collected | 951 |
| Individual LiDAR measurements | 228,240 |
| Measurements at maximum range | 97.35% |
| Measurements indicating closer returns | 2.65% |
| Scans containing at least one closer return | 88.96% |
| Mean distance among closer returns | 24.76 m |

These results established that the tested driving scenarios were dominated by maximum-range LiDAR readings.

However, almost 89% of scans still contained at least one closer return, meaning the smaller subset of valid detections could still contain useful obstacle information.

This motivated a second, more specifically defined corruption model.

---

## 5. Valid-Return-Only Gaussian Noise

A new wrapper was created:

`agent_b/lidar_gaussian_valid_returns.py`

Unlike the original full-beam Gaussian implementation, the new wrapper applied Gaussian noise only to LiDAR beams whose clean normalized reading was less than `1.0`.

Maximum-range readings were preserved.

For detected returns, the implementation:

1. Sampled Gaussian noise in meters.
2. Converted the noise to normalized distance units using the 50-meter LiDAR range.
3. Added noise to the detected distance.
4. Clipped the result to `[0, 1]`.

A sufficiently large positive perturbation could still clip a detected return to the maximum range. Therefore, the model was not perfectly unbiased after clipping.

Nevertheless, it avoided the original wrapper's systematic creation of artificial shorter-range returns from maximum-range readings.

### Verification

The valid-return wrapper passed tests confirming that:

- A valid 275-dimensional observation was returned.
- Non-LiDAR features remained unchanged.
- Maximum-range beams remained unchanged.
- Detected returns received Gaussian perturbations.

The original full-beam wrapper was preserved separately rather than overwritten.

The two implementations represent different synthetic sensor-disturbance models.

---

## 6. Frozen Agent A/B Evaluation Protocol

The main Gaussian robustness evaluation compared:

**Agent A:** frozen clean-trained feed-forward PPO.

**Agent B:** frozen refined feed-forward PPO trained with 30% paired lane-state dropout.

For the exploratory evaluation, both used training seed 0.

The same original validation scenarios were used:

`1000–1009`

The Gaussian-noise standard deviations were:

`0.0, 2.5, 5.0, 10.0 meters`

Both agents were evaluated with 30% paired lane-state dropout, using:

- Mask indices `[1, 2]`
- Mask value `0.5`
- Burst length `3`
- Lane-state dropout RNG seed: `2000033 + scenario_seed`
- Gaussian-noise RNG seed: `3000033 + scenario_seed`
- Deterministic PPO action selection

The original frozen environment configurations were checked for equality.

### Zero-Noise Baseline Reproduction

Before accepting the Gaussian-noise results, all 20 zero-noise episodes were checked against their corresponding archived evaluation records.

The checks included:

- Destination success
- Vehicle collision and off-road outcomes
- Episode length
- Route completion
- Episode reward
- Lane-state masking counts

**All 20 zero-noise episodes reproduced the archived baseline results.**

This verified that adding the new wrapper did not unintentionally change the original evaluation behavior when Gaussian noise was disabled.

The completed experiment contained:

`2 agents × 10 scenarios × 4 noise levels = 80 episodes`

All 80 evaluations completed.

Only validation scenarios were used. The reserved final-test scenarios `2000–2099` remained untouched.

---

## 7. Gaussian-Noise Evaluation Results

### Destination Success and Route Completion

| Gaussian σ | Agent A success | Agent B success | A mean route | B mean route |
|---|---:|---:|---:|---:|
| 0 m | 2/10 | 6/10 | 56.1% | 84.6% |
| 2.5 m | 2/10 | 6/10 | 55.8% | 84.7% |
| 5 m | 2/10 | 7/10 | 55.8% | 86.2% |
| 10 m | 2/10 | 6/10 | 56.4% | 84.9% |

### Interpretation

Increasing Gaussian noise did not produce a meaningful deterioration in success rate for either policy over these ten scenarios.

Agent A succeeded in the same two scenarios at every noise level.

Agent B succeeded in six scenarios at zero noise, six scenarios at 2.5 meters, seven scenarios at 5 meters, and six scenarios at 10 meters.

The sole success-status change involved Agent B on validation scenario 1000.

At zero noise, Agent B collided with another vehicle after approximately 85.35% route completion.

At 5-meter Gaussian noise, Agent B instead reached the destination at approximately 98.3% route completion.

However, the improvement disappeared at 10-meter noise.

This should not be interpreted as evidence that Gaussian noise improves PPO performance. The altered observations likely changed the resulting control trajectory, and the favorable result occurred in only one scenario.

The observed differences were too small and inconsistent to establish a Gaussian-noise robustness advantage.

### Noise Clipping

The fraction of perturbed detected returns that required clipping increased with noise magnitude.

| Gaussian σ | Agent A clipped valid returns | Agent B clipped valid returns |
|---|---:|---:|
| 2.5 m | 1.8% | 3.5% |
| 5 m | 4.9% | 8.7% |
| 10 m | 12.6% | 17.2% |

These values are calculated from the total valid-return and clipping counts across episodes for each condition.

At larger standard deviations, the effective measurement corruption becomes increasingly influenced by clipping rather than following an unrestricted Gaussian distribution.

Another instrumentation detail is that the σ = 0 branch records zero perturbed returns because it bypasses noise-processing counters. This does not mean that no obstacles were detected.

---

## 8. Policy Action-Sensitivity Investigation

Because Gaussian noise had little effect on completed driving episodes, we investigated whether the neural network itself was sensitive to the noisy measurements.

This required separating the immediate action response from changes in future driving trajectories.

### Method

Each frozen policy drove using its original clean LiDAR observations, while the 30% paired lane-state dropout remained active.

At each policy decision, we computed two actions:

- The action predicted from the original observation.
- The counterfactual action predicted after introducing Gaussian noise into the same observation.

Only the original clean action was executed in MetaDrive.

The counterfactual noisy action was recorded but not executed.

Therefore, the comparison isolated immediate policy sensitivity while keeping the underlying executed driving trajectory unchanged.

The diagnostic again used scenarios `1000–1009`, with noise levels:

`2.5, 5.0, 10.0 meters`

### Data Collected

- Agent A: 2,573 unique policy decisions
- Agent B: 3,946 unique policy decisions
- Three Gaussian-noise conditions per decision
- Total paired action comparisons: 19,557

All 20 clean trajectories reproduced their archived baseline outcomes.

### Mean Absolute Steering Changes

| Gaussian σ | Agent A | Agent B |
|---|---:|---:|
| 2.5 m | 0.00323 | 0.00323 |
| 5 m | 0.00633 | 0.00622 |
| 10 m | 0.01206 | 0.01179 |

Changes generally increased with the Gaussian-noise standard deviation, as expected.

However, the average immediate steering response remained small.

At σ = 10 meters:

- Agent A changed at least one action component by more than 0.05 on 1.9% of decisions.
- Agent B changed at least one action component by more than 0.05 on 3.1% of decisions.

The effect on longitudinal action was even smaller.

### Effect of Lane-State Dropout

At σ = 10 meters, Agent B's mean absolute steering change was:

- Lane-state available: `0.01148`
- Lane-state masked: `0.01253`

The policy appeared slightly more sensitive to noisy LiDAR when indices 1 and 2 were masked.

However, the difference was modest and was not sufficient to establish a statistically meaningful interaction.

### Longitudinal Action Saturation

An additional finding was that both frozen policies commanded maximum forward action on the overwhelming majority of clean-trajectory decisions:

- Agent A: `100.00%`
- Agent B: `99.27%`

This helps explain the negligible longitudinal action changes under Gaussian noise.

It does not necessarily imply maximum physical vehicle speed, because the environment applies its own vehicle dynamics and speed constraints.

### Interpretation

The action-sensitivity diagnostic supported the episode-level finding:

**For the tested trajectories, valid-return Gaussian LiDAR noise generally produced only small immediate changes in policy behavior.**

Nevertheless, these results did not establish that the policies ignored LiDAR altogether.

A stronger diagnostic was therefore performed.

---

## 9. Complete LiDAR Replacement Diagnostic

The final investigation tested whether the policies responded to more severe changes in LiDAR observations.

Two counterfactual interventions were implemented.

### Condition A — No-Return Replacement

All 240 LiDAR measurements were replaced with:

`1.0`

This intervention removed all closer obstacle returns from the policy's LiDAR observation, replacing them with maximum-range readings.

It represented complete suppression of LiDAR obstacle detections, not necessarily a realistic physical sensor failure.

### Condition B — All-Near Replacement

All 240 LiDAR measurements were replaced with:

`0.0`

This represented an extreme artificial observation in which every beam reported a near-zero distance.

It was explicitly treated as an out-of-distribution stress test, not a realistic missing-sensor model.

### Evaluation Method

The same ten validation scenarios and frozen Agent A/B seed-0 checkpoints were used.

Only the original clean-policy actions were executed.

Both replacement interventions were used exclusively to compute counterfactual actions on the same observations.

All 20 clean driving episodes again reproduced their baseline outcomes.

### Results

| Intervention | Agent A mean steering change | Agent B mean steering change |
|---|---:|---:|
| All LiDAR = `1.0` | 0.04865 | 0.03238 |
| All LiDAR = `0.0` | 0.73329 | 0.90528 |

The fraction of decisions with at least one action-component change greater than 0.05 was:

| Intervention | Agent A | Agent B |
|---|---:|---:|
| All LiDAR = `1.0` | 32.0% | 19.0% |
| All LiDAR = `0.0` | 100.0% | 100.0% |

For the all-zero condition, mean absolute longitudinal action changes were also substantial:

- Agent A: `0.67608`
- Agent B: `0.61496`

### Interpretation

These results established that both PPO policies responded strongly to sufficiently severe LiDAR observation changes.

In particular, the all-zero condition changed the predicted action on every tested decision by more than the selected 0.05 threshold.

Thus, the low Gaussian-noise sensitivity should not be interpreted as complete independence from LiDAR.

The no-return replacement also produced a larger response than valid-return Gaussian noise.

Agent B exhibited a smaller mean steering response than Agent A under the no-return condition.

However, the agents followed different clean trajectories and encountered different observations. The experiment used one training seed per agent, and these counterfactual results did not measure completed driving outcomes.

Therefore, the smaller steering response cannot independently establish that Agent B is more robust to LiDAR loss.

The strong all-zero response also does not imply that either agent would necessarily fail if those actions were executed.

The counterfactual experiment measured instantaneous action changes only.

---

## 10. Overall Findings

The November 8 investigation produced five important findings.

**Finding 1 — Gaussian observation corruption was successfully implemented and verified.**

The wrappers modified only the intended LiDAR observations. Seeded reproducibility and zero-noise baseline reproduction were confirmed.

**Finding 2 — Most LiDAR beams were already at maximum sensing range.**

The five-scenario sensor audit found that approximately 97.35% of readings reported the maximum normalized distance.

This made the distinction between detected returns and no-return beams important.

**Finding 3 — Valid-return Gaussian noise had little effect on the tested driving outcomes.**

Destination success and route completion remained nearly unchanged from σ = 0 through σ = 10 meters.

No consistent Gaussian-noise robustness advantage was demonstrated.

**Finding 4 — The neural-network policies were only weakly sensitive to valid-return Gaussian noise on the tested observations.**

The matched-observation analysis showed small mean steering changes and almost no longitudinal action changes.

**Finding 5 — Both agents nevertheless responded to complete LiDAR replacement.**

Suppressing all detected returns produced larger steering changes, while setting all beams to zero produced very large steering and longitudinal changes.

Therefore, the policies cannot accurately be described as completely ignoring LiDAR.

---

## 11. Limitations

Several limitations must remain explicit in any final technical report.

**Limited training-seed coverage**

The Gaussian-noise and action-sensitivity diagnostics used only training seed 0 for Agent A and Agent B.

The results do not characterize variation across all five independently trained policies.

**Limited scenario coverage**

The main Gaussian evaluation used ten validation scenarios rather than the complete set of fifty.

The findings are exploratory and not sufficient for a statistically reliable A/B Gaussian-noise comparison.

**Different policy trajectories**

Agent A and Agent B did not necessarily visit the same states.

The counterfactual comparisons control observations within each policy, but pooled action differences across agents are not perfectly state-matched comparisons.

**Correlated decision-level measurements**

Consecutive policy decisions within a driving episode are strongly related.

Thousands of recorded action comparisons should not be interpreted as thousands of independent experimental replications.

**Synthetic noise model**

Valid-return Gaussian perturbations approximate uncertainty in measured distance but do not fully model real LiDAR failure modes, such as occlusion, motion artifacts, weather effects, or false detections.

**Distribution shift**

The complete all-zero and all-one LiDAR replacement conditions are severe observation interventions.

In particular, all-zero replacement is not equivalent to physically disconnecting a real sensor.

**No Gaussian-noise training**

Neither Agent A nor refined Agent B was retrained with Gaussian LiDAR noise.

These evaluations assess how the existing policies respond to noise, not whether training with Gaussian noise could produce better robustness.

---

## 12. Scientific Conclusion

The investigation did not demonstrate a meaningful Gaussian-noise robustness advantage for either policy.

Valid-return Gaussian LiDAR noise produced small immediate action changes and nearly unchanged destination-success outcomes across the tested scenarios.

However, complete LiDAR replacement produced substantially larger action changes, establishing that the policies were not entirely insensitive to LiDAR observations.

The earlier LiDAR-dropout experiments therefore remain subject to the original mechanistic caution: an agent's ability to function without LiDAR does not necessarily demonstrate robust obstacle perception when other simulator-provided features can support lane-following behavior.

The refined Agent B experiment addresses a more direct version of this issue by intentionally degrading the two particularly informative lane-state features during training.

The Gaussian-noise experiments are best documented as an exploratory negative result that clarified the observation-dependence of the existing policies.

They do not invalidate the stronger, five-seed refined Agent B lane-state robustness results.

---

## 13. Experimental Artifacts and Reproducibility

### Python Modules

- `agent_b/lidar_gaussian_noise.py`
- `agent_b/lidar_gaussian_valid_returns.py`
- `agent_b/eval_gaussian_pilot.py`
- `agent_b/eval_gaussian_10scenario.py`
- `agent_b/agent_b_gaussian_action_sensitivity.py`
- `agent_b/agent_b_lidar_ablation_sensitivity.py`

### Saved Results

**Gaussian 10-scenario evaluation**

`results/agent_b/gaussian_valid_return_pilot/matched_a_b_s0_10scenarios_20261108T063003_949012Z/`

**Gaussian action-sensitivity diagnostic**

`results/agent_b/gaussian_action_sensitivity/frozen_A_B_s0_10scenarios_20261108T064428_179432Z/`

**Complete LiDAR replacement diagnostic**

`results/agent_b/lidar_ablation_sensitivity/frozen_A_B_s0_10scenarios_20261108T064930_235290Z/`

These directories contain the relevant episode-level or action-level outputs and associated experimental metadata.

Frozen checkpoint SHA-256 identifiers used in the uploaded Gaussian protocols:

- Agent A: `95b8114c61b14fce225c7e07e46c9d91d95e57db6a425c26b510f711573dac95`
- Agent B: `76244017dc18548981ccc61d20f4d84f364fb68a3da189c4e4afe5f530d3b83f`

The original frozen training checkpoints were not changed.

Reserved final-test scenarios `2000–2099` were not used.

---

## 14. Decision — Close the Exploratory LiDAR Diagnostics

The Gaussian-noise investigation is considered complete for the current project phase.

A full five-seed Gaussian-noise evaluation will not be conducted at this stage because the exploratory results do not establish a sufficiently strong or consistent outcome-level effect to justify prioritizing additional computation.

This is a project-prioritization decision, not evidence that Gaussian-noise training or other sensor-corruption methods cannot work.

The principal Agent B result remains the five-seed comparison demonstrating improved robustness under paired lane-state dropout.

The next development phase will focus on **Agent C: Recurrent PPO with LSTM memory**.

The primary comparison will be between refined Agent B and Agent C under an otherwise matched observation-dropout protocol.

The key research question is:

**Can temporal memory improve an autonomous driving policy's robustness to intermittent loss of informative lane-state observations, beyond what can be achieved through dropout-trained feed-forward PPO alone?**

Agent C development should preserve the frozen environment, training/validation/test splits, observation definitions, masking mechanism, and evaluation protocol so that the influence of recurrence can be studied as directly as possible.

**Status: LiDAR diagnostics completed. Agent A and refined Agent B remain frozen. Agent C planning begins.**