AGENT B REFINED LANE-STATE FREEZE
=================================

Freeze name:
agent_b_lane12_v1

Experimental condition:
- Feed-forward PPO
- Masked observation indices: [1, 2]
- Mask value: 0.5
- Burst length: 3 policy decisions
- Training target masked fraction: 0.30
- Training seeds: 0,1,2,3,4
- Training scenarios: 0-499
- Validation scenarios: 1000-1049
- Reserved final test: 2000-2099
- Final test remains untouched
- Requested training steps: 2,000,000
- Actual training steps: 2,007,040

Purpose:
Immutable provenance copy of the refined Agent B experiment.
Future reproducibility runs must use new run names and must not
modify this directory.

Created:
2026-10-02 00:36:05
