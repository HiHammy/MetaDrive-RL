<div align="center">

| 📄 **FINAL PROJECT PAPER** |
| :---: |
|  **[👉 CLICK HERE TO VIEW THE FULL REPORT (PDF) 👈](./Final%20Project%20Arrant%20and%20Jones.pdf)** |

</div>

<div align="center">

### 🎥 Project Video Demonstration
[![Watch the Project Video](https://youtube.com)](https://youtube.com)

</div>

<div align="center">

| 📄 **FINAL PROJECT PAPER** | 🎥 **PROJECT VIDEO DEMO** |
| :---: | :---: |
| ### **[👉 VIEW FULL REPORT (PDF) 👈](./Final%20Project%20Arrant%20and%20Jones.pdf)** | ### **[▶️ WATCH ON YOUTUBE ◀️](https://youtube.com)** |

</div>

 
 # MetaDrive Autonomous Driving with Robust Reinforcement Learning

Texas A&M University — CSCE 642 Deep Reinforcement Learning

Authors: Michael Arrant and Sophie Jones

## Project Overview

This project investigates the robustness of reinforcement learning
policies when important driving observations become temporarily
unavailable.

Three agents were developed and evaluated in MetaDrive:

- Agent A: Feed-forward PPO trained with complete observations.
- Agent B: Feed-forward PPO trained with intermittent lane-state dropout.
- Agent C: Recurrent PPO-LSTM trained with the same dropout conditions as B.

The study compares dropout-aware training against clean training and
investigates whether recurrent memory provides additional robustness.

## Environment

- MetaDrive 0.4.3
- Continuous steering and throttle/braking actions
- 275-dimensional observation vector
- 19 ego/navigation features
- 16 nearby-vehicle features
- 240 LiDAR measurements

The final dropout mechanism targets observation indices 1 and 2:
distance from the right road boundary and road-relative heading.

During a dropout burst, both features are replaced with 0.5.
Each burst lasts three consecutive policy decisions.

Agents B and C target 30% masked policy decisions during training.
The remaining observation features, including LiDAR, are preserved.

## Installation

Recommended Python version: 3.11

From the repository root, on Windows PowerShell:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

The original development environment used PyTorch 2.5.1+cu121.
GPU users may need the corresponding CUDA-enabled PyTorch installation.

## Training

The following commands demonstrate the principal training entry points.
Training from scratch is computationally expensive.

### Agent A

    python .\agent_a\train_agent_a.py --run example_a_s0 --seed 0 --steps 2007040

### Agent B

    python .\agent_b\train_agent_b_lane_state.py --run example_b_s0 --seed 0 --steps 2007040 --lane-dropout-fraction 0.30 --lane-dropout-burst 3 --lane-mask-value 0.5

### Agent C

    python .\agent_c\train_agent_c.py --run example_c_s0 --seed 0 --steps 2007040

Agent C's recurrent training settings and dropout configuration
are defined in its associated source and configuration files.

Use each script's --help option to inspect supported arguments.
The exact experimental configurations should be checked against
the saved run metadata when reproducing the reported results.

## Evaluation

Evaluation requires an existing trained model checkpoint.

Example Agent A baseline evaluation:

    python .\agent_a\evaluate_agent.py --run example_a_s0 --checkpoint final --episodes 50

Example Agent B evaluation at 30% lane-state dropout:

    python .\agent_b\evaluate_agent_b_lane_state.py --run example_b_s0 --checkpoint final --episodes 50 --dropout-fraction 0.30

Example Agent C evaluation at 30% lane-state dropout:

    python .\agent_c\evaluate_agent_c.py --run example_c_s0 --checkpoint final --episodes 50 --dropout-fraction 0.30

Run names above are examples, not the original experimental run IDs.

The repository's source code alone does not include the trained
checkpoints. Evaluation requires the corresponding model files,
or models produced by running the training scripts.

## Experimental Results

Agent A versus Agent B (five training seeds):

| Evaluation dropout | Agent A success | Agent B success |
| --- | ---: | ---: |
| 0% | 59.2% | 55.6% |
| 30% | 44.8% | 53.6% |
| 100% | 8.8% | 35.6% |

The 100% evaluation was an exploratory stress test.

Agent B versus Agent C (20 independent training seeds,
50 validation scenarios per model, 30% lane-state dropout):

| Metric | Agent B | Agent C |
| --- | ---: | ---: |
| Destination success | 50.9% | 19.0% |
| Route completion | 77.7% | 55.2% |
| Off-road termination | 20.0% | 55.6% |

Agent B outperformed Agent C in destination success across all
20 training seeds. The experiment did not establish the precise
cause of Agent C's lower performance.

## Reproducibility and Limitations

The experimental design used 500 training scenarios, 50 validation
scenarios, and 100 reserved final-test scenarios.

Training and validation were separated by scenario seed ranges.
The findings are limited to the tested simulator, observation
features, policy configurations, and dropout mechanism.

The results do not establish real-world autonomous-driving safety.

## Project Structure

- agent_a/ — Clean-trained PPO baseline
- agent_b/ — PPO observation-dropout experiments
- agent_c/ — Recurrent PPO-LSTM experiments
- agent_b_learning_curve/ — Agent B learning-curve utilities
- agent_c_learning_curve/ — Agent C learning-curve utilities
- exp20/ and exp20v*/ — Expanded multi-seed experimental utilities

Additional directories contain development experiments,
diagnostics, and exploratory analyses.

## Software Acknowledgments

This project uses MetaDrive, Stable-Baselines3, sb3-contrib,
Gymnasium, and PyTorch. Their respective authors retain
credit for the underlying libraries.

This repository contains student project implementations,
configuration, experiments, and evaluation utilities.
