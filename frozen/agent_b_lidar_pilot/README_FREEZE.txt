Agent B LiDAR Pilot Freeze
==========================

Created: 2026-09-30 18:27:46 -05:00
Source repository: C:\Projects\MetaDriveRL

Purpose
-------
This directory freezes the completed Agent B raw-LiDAR dropout pilot.
It is historical evidence and should not be modified or reused as the
starting weights for the refined lane-state dropout experiment.

Frozen training runs
--------------------
b_lidar_burst3_p10_2m_s0
b_lidar_burst3_p10_2m_s1
b_lidar_burst3_p10_2m_s2
b_lidar_burst3_p10_2m_s3
b_lidar_burst3_p10_2m_s4
b_lidar_burst3_p20_2m_s0
b_lidar_burst3_p20_2m_s1
b_lidar_burst3_p20_2m_s2
b_lidar_burst3_p20_2m_s3
b_lidar_burst3_p20_2m_s4

Pilot definition
----------------
B10: raw LiDAR 35:275 intermittently zeroed during training at nominal 10% dropout.
B20: raw LiDAR 35:275 intermittently zeroed during training at nominal 20% dropout.
Burst length: 3 policy decisions.

The refined experiment that follows this pilot must use NEW run names
and independently initialized policies. It must not continue training
from these LiDAR-pilot checkpoints.

Copied diagnostic directories
-----------------------------
lidar_sweep_0_100_20260929_220502
b10_p10_b3_0to100_20260930_001815
stage2_endpoint_reproduction_20260930_173739
nearby19_35_ablation_20260930_193936
allperception19_275_ablation_20260930_200145
obs019_split_diagnostic_20260930_210341
obs0_9_leave_one_out_20260930_214242
minimal_lane_features_20260930_225252

Integrity
---------
provenance\checkpoint_sha256.csv contains full SHA256 hashes for all ten
final checkpoints and was verified against the source copies.

provenance\manifest_sha256.csv contains SHA256 hashes for every frozen file
except the manifest itself and its checksum file.

The original results\agent_b folders remain untouched.
