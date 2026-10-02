Agent B full-frame LiDAR outage pilot, September 2026.

Contents: patched agent_b_config.py, agent_b_env.py, train_agent_b.py,
new sensor_dropout.py, and optional test_sensor_dropout.py.

Changes compared with your uploaded untouched copies:
- All Agent A imports/snapshot labels/checkpoint prefixes were renamed for B.
- Results now write to repo/results/agent_b only; never to repo/results/agent_a.
- B config effective speed cap defaults to 30 km/h to match frozen A training.
- Burst masking occurs AFTER MetaDrive produces the 275-value observation.
  Only Python slice [35:275] is zeroed, the four vehicle slots are preserved.
  First 35 values are untouched; MetaDrive physics and reward are untouched.
- Per-run source snapshot also captures sensor_dropout.py.
- Default: approx 20% of policy decision observations, outage length 3.
  Dropout RNG uses seed=1000033+PPO seed and does not consume scenario RNG.
- Run JSON records planned and observed dropout statistics.
- Auxiliary risk/TTC/smooth shaping is blocked for the controlled experiment.

Important: the existing evaluate_agent_b.py and smooth_reward.py must ALREADY
exist in your agent_b folder. This pilot package does not include them.
The copied evaluate_agent_b.py is NOT YET ADAPTED TO RUN AGENT B EVALUATIONS.
Do not run B evaluator or start 2M until the pilot smoke test and evaluator
adaptation are completed.

In PowerShell from C:\Projects\MetaDriveRL:
  1. Put downloaded ZIP in C:\Projects\MetaDriveRL (do not re-zip files).
  2. Expand-Archive -Path .\AgentB_LiDAR_Pilot.zip -DestinationPath .\agent_b -Force
  3. .\.venv\Scripts\python.exe .\agent_b\test_sensor_dropout.py
  4. .\.venv\Scripts\python.exe .\agent_b\train_agent_b.py --run b_lidar_burst3_p20_smoke_s0 --steps 20480 --seed 0

Inspect results\agent_b\b_lidar_burst3_p20_smoke_s0\run.json afterwards.
The run directory must not already exist. If you have a partially failed
pilot, choose a NEW run name (never reuse or delete an existing run by default).

This package was syntax-checked and subjected to a fake-environment unit test
in the assistant's container. Actual MetaDrive + SB3 integration must be
validated on your Windows installation during the smoke test.
