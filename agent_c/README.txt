AGENT B/C RANDOM MASK VALIDATION-ONLY DIAGNOSTIC
================================================

Extract this ZIP into: C:\Projects\MetaDriveRL\agent_c
Then, from C:\Projects\MetaDriveRL, run:

PILOT (10 validation scenarios, models B0, C0, C4):
.\.venv\Scripts\python.exe -m agent_c.diagnose_random_mask --episodes 10 --models B0 C0 C4

FULL (50 scenarios, 2 B seeds, 5 C seeds):
.\.venv\Scripts\python.exe -m agent_c.diagnose_random_mask --episodes 50 --models B0 B1 C0 C1 C2 C3 C4

IMPORTANT:
- Evaluation-only. Existing models trained with fixed 0.5 masking; no retraining.
- Random U(0,1) values are assigned to BOTH index 1 and index 2 only when the
  original sensor-dropout wrapper reports the observation is masked.
- Modes: original 0.5; random independently each decision; random one pair
  held over a contiguous outage; carry forward index 1 (positive control).
- Recurrent state is carried normally within episodes for Agent C.
- No final reserved test data is touched.
- At 50 scenarios, 'BASELINE REPRODUCIBILITY CHECK: PASS' is required for
  each model before its comparisons can be interpreted.
- Compare PAIRED summaries, not individual anecdotal trajectories.
- This test DOES NOT establish whether training from scratch with random
  replacement would improve an agent. That requires matched new B/C runs.
- Do not use results as checkpoint selection criteria for the reserved test.
