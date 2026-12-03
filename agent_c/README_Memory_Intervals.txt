Agent C: validation-only LSTM memory reset interval diagnostic

Prerequisite: agent_c/diagnose_agent_c_forward_fill_v3.py (already installed in project)

Install:
  cd C:\Projects\MetaDriveRL
  Expand-Archive "$HOME\Downloads\AgentC_Memory_Reset_Intervals.zip" -DestinationPath ".\agent_c" -Force

Run first pilot:
  .\.venv\Scripts\python.exe -m agent_c.diagnose_agent_c_memory_intervals --episodes 10

After pilot, optionally run all 50 validation scenarios:
  .\.venv\Scripts\python.exe -m agent_c.diagnose_agent_c_memory_intervals --episodes 50

No training; uses validation scenarios 1000-1049 only. Never touches reserved test 2000-2099.
Compares both original seed0 checkpoints (1.43M and final), original 30% mask
and clean conditions, and retained / reset 50 / 20 / 5 / 1.

Uses the same baseline-reproducing simulation harness as the prior Agent C tests.
Checks retained baseline at N=10 or 50, and reset-every-step at N=50.
Shows success, mean route completion, offroad, collisions, paired route deltas,
and writes episodes.csv, decisions.csv and manifest.json under results/agent_c/diagnostics.

Interpretation warning: periodic resets are not training conditions; this is a
mechanistic diagnostic, not proof that LSTM memory is superior/inferior to PPO.
