# Agent C — Project Development Log

## November 8, 2026 — Initialization

### Objective
Compare Recurrent PPO (LSTM) against frozen Agent B
to determine whether temporal memory improves driving
robustness under intermittent lane-state dropout.

### Controlled Experiment
- Agent B: Feed-forward PPO
- Agent C: Recurrent PPO with LSTM
- Observation indices: 1 and 2
- Mask replacement: 0.5
- Training dropout: 30%
- Burst length: 3 decisions
- Planned training seeds: 0–4
- Target training budget: 2,007,040 steps per seed

### Requirements
- Preserve Agent B's environment and reward behavior.
- Preserve deterministic training-scenario sampling.
- Preserve the original scenario splits.
- Preserve Agent B's exact observation-dropout process.
- Verify recurrent hidden-state handling before training.
- Record any necessary PPO hyperparameter differences.

### Status
Agent C planning.
No training has started.
