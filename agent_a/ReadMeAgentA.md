# Agent A Python Files

- `agent_a_config.py` — Central configuration and shared helper functions for Agent A environments, PPO settings, splits, evaluation summaries, and result paths.
- `train_agent_a.py` — Trains reproducible PPO Agent A runs and supports controlled experiment overrides such as learning rate, rollout length, network sizes, scenario splits, exploration settings, and action standard deviation.
- `evaluate_agent.py` — **Scoreboard:** evaluates a frozen Agent A checkpoint on the validation set and reports official performance metrics.
- `failure_analysis.py` — **Autopsy report:** runs the frozen Agent A across the validation set and records detailed telemetry to identify recurring failure patterns.
- `diagnose_seed.py` — **Microscope:** performs step-by-step inspection of one validation scenario and can compare Agent A against MetaDrive's built-in expert.
- `watch_agent_playlist.py` — Plays selected Agent A scenarios visually so policy behavior and failures can be inspected directly.
