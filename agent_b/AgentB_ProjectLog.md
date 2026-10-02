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

