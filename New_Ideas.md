Network size. Our policy is only 64×64. MetaDrive’s built-in expert uses a much larger hidden network around 256×256. We tried 256×256 once a long time ago and it looked worse, but that was during the messy early phase before the current reproducibility fix and before our current training recipe. I would not consider that question closed.
State-dependent exploration (use_sde=True). SB3 supports this specifically for continuous actions, and RL Zoo uses it in several tuned continuous-control PPO tasks—including CarRacing. That changes how action exploration is generated rather than just turning up entropy.
Learning-rate schedule. We tested constant LRs. SB3 allows LR to change over training, and RL Zoo frequently uses linear schedules such as lin_1e-4 or lin_2.5e-4.
Initial action standard deviation / exploration scale (log_std_init). This controls how noisy the continuous steering/throttle policy starts. RL Zoo tunes this explicitly in continuous-control tasks.
Then the remaining classic knobs: gamma, GAE lambda, clip range, epochs, batch size, vf_coef, and so on.

And there’s a big distinction I want us to make now:

We should not give every knob equal attention.

For this driving problem, my current priority order would be:

1. Finish the n_steps bracket we’re doing.
We already have direct evidence rollout size matters enormously.

2. Revisit network capacity under the clean protocol.
Something like 64×64 versus 128×128 versus possibly 256×256. This could plausibly increase what the policy can represent, rather than merely changing optimization behavior.

3. Test use_sde=True.
This is particularly interesting because steering + throttle are continuous actions, and SB3/RL Zoo specifically use SDE in continuous-control configurations.

4. Test a linear LR schedule starting around 3e-4.

Only after those would I spend lots of compute on things like gamma=.98/.995, gae_lambda=.9/.98, clip .1/.3, epochs, etc. Those can matter, but I don't see evidence yet that they're the bottleneck.

Also, one thing jumped out at me: our 64×64 network is tiny compared with the MetaDrive expert. That does not prove the expert is better because of network size, but if your goal is to get Agent A mint, I think capacity is a much more interesting thing to revisit than endlessly nudging LR from 0.00025 to 0.0003.

So no, we are not running out of useful ideas yet. We’ve probably got 3–4 genuinely meaningful experiments left, rather than 30 random knobs.