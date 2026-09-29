"""Audit continuous-line contacts using a frozen Agent A checkpoint.

This is diagnostic-only. It does not modify the policy, reward, or official
evaluation results.

Purpose:
- Replay training or validation scenarios using the corrected environment
  (`on_continuous_line_done=False`).
- Count cases where the vehicle touches a continuous white/yellow line while
  still `on_lane=True`.
- Verify those contacts do NOT incorrectly produce `out_of_road`.
- Verify genuine `on_lane=False` departures can still produce `out_of_road`.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import shutil

from agent_a_config import (
    ROOT,
    environment_config,
    run_path,
    versions,
    write_json,
    validate_spaces,
)


def get_bool(obj, name):
    return bool(getattr(obj, name, False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="Checkpoint basename, without .zip",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "validation"],
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of scenarios to audit. Default = entire selected split.",
    )
    args = parser.parse_args()

    if not args.checkpoint or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in args.checkpoint
    ):
        parser.error("Use a checkpoint basename, not a path.")

    run = run_path(args.run)
    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    start_seed, split_count = metadata["splits"][args.split]

    if args.episodes is None:
        episodes = split_count
    else:
        episodes = args.episodes

    if not 1 <= episodes <= split_count:
        parser.error(
            f"episodes must be between 1 and {split_count} for split "
            f"{args.split}"
        )

    checkpoint = run / "checkpoints" / (args.checkpoint + ".zip")

    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    current = versions()

    for package, saved in metadata["versions"]["packages"].items():
        # CPU/CUDA wheel suffixes may differ across operating systems.
        if current["packages"][package].split("+")[0] != saved.split("+")[0]:
            raise RuntimeError(
                f"{package} version mismatch: saved {saved}, "
                f'current {current["packages"][package]}'
            )

    #from metadrive import MetaDriveEnv
    from agent_a_env import AgentAMetaDriveEnv
    from stable_baselines3 import PPO

    config = environment_config(
        args.split,
        metadata["env_overrides"],
        metadata["splits"],
    )

    # This audit is specifically intended to verify the corrected environment.
    if config.get("on_continuous_line_done") is not False:
        raise RuntimeError(
            "Expected on_continuous_line_done=False for this audit, "
            f'but found {config.get("on_continuous_line_done")}.'
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")

    output = (
        run
        / "diagnostics"
        / "continuous_line_audit"
        / f"{args.split}_{args.checkpoint}_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    shutil.copy2(
        ROOT / "audit_continuous_lines.py",
        output / "audit_continuous_lines.py",
    )
    shutil.copy2(
        ROOT / "agent_a_config.py",
        output / "agent_a_config.py",
    )

    scenario_seeds = list(
        range(start_seed, start_seed + episodes)
    )

    write_json(
        output / "audit.json",
        {
            "run": args.run,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
            "split": args.split,
            "scenario_seeds": scenario_seeds,
            "deterministic": True,
            "device": "cpu",
            "versions": current,
            "env_config": config,
            "status": "started",
        },
    )

    #env = MetaDriveEnv(config)
    env = AgentAMetaDriveEnv(config)
    rows = []

    total_steps = 0

    total_onlane_continuous_steps = 0
    total_onlane_continuous_events = 0

    total_onlane_white_steps = 0
    total_onlane_yellow_steps = 0

    episodes_with_onlane_continuous = 0
    episodes_with_onlane_white = 0
    episodes_with_onlane_yellow = 0

    fixed_false_outroad_steps = 0
    fixed_false_outroad_episodes = 0

    genuine_outroad_episodes = 0

    try:
        validate_spaces(env)

        model = PPO.load(
            str(checkpoint),
            env=env,
            device="cpu",
        )

        with (output / "episodes.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:

            writer = None

            for seed in scenario_seeds:

                reset_result = env.reset(seed=seed)

                if isinstance(reset_result, tuple):
                    obs = reset_result[0]
                else:
                    obs = reset_result

                episode_steps = 0

                onlane_continuous_steps = 0
                onlane_continuous_events = 0

                onlane_white_steps = 0
                onlane_yellow_steps = 0

                saw_onlane_continuous = False
                saw_onlane_white = False
                saw_onlane_yellow = False

                saw_fixed_false_outroad = False
                saw_genuine_outroad = False

                first_contact_step = None
                first_contact_route = None
                first_contact_white = False
                first_contact_yellow = False

                previous_onlane_continuous = False

                terminated = False
                truncated = False

                final_out_of_road = False
                final_on_lane = None
                final_white = None
                final_yellow = None
                final_route = 0.0

                while not (terminated or truncated):

                    action, _ = model.predict(
                        obs,
                        deterministic=True,
                    )

                    step_result = env.step(action)

                    if len(step_result) == 5:
                        obs, reward, terminated, truncated, info = step_result
                    else:
                        obs, reward, done, info = step_result
                        terminated = bool(done)
                        truncated = False

                    episode_steps += 1
                    total_steps += 1

                    agent = env.agent

                    on_lane = get_bool(agent, "on_lane")
                    white = get_bool(
                        agent,
                        "on_white_continuous_line",
                    )
                    yellow = get_bool(
                        agent,
                        "on_yellow_continuous_line",
                    )
                    broken = get_bool(
                        agent,
                        "on_broken_line",
                    )

                    out_of_road = bool(
                        info.get("out_of_road", False)
                    )

                    route = float(
                        info.get("route_completion", 0.0)
                    )

                    onlane_white = on_lane and white
                    onlane_yellow = on_lane and yellow
                    onlane_continuous = (
                        on_lane and (white or yellow)
                    )

                    if onlane_white:
                        onlane_white_steps += 1
                        total_onlane_white_steps += 1
                        saw_onlane_white = True

                    if onlane_yellow:
                        onlane_yellow_steps += 1
                        total_onlane_yellow_steps += 1
                        saw_onlane_yellow = True

                    if onlane_continuous:
                        onlane_continuous_steps += 1
                        total_onlane_continuous_steps += 1
                        saw_onlane_continuous = True

                        # Rising edge = one contact event instead of counting
                        # every decision while the car remains on the line.
                        if not previous_onlane_continuous:
                            onlane_continuous_events += 1
                            total_onlane_continuous_events += 1

                            if first_contact_step is None:
                                first_contact_step = episode_steps
                                first_contact_route = route
                                first_contact_white = white
                                first_contact_yellow = yellow

                    # Under the fixed environment, this is the exact suspicious
                    # case we do NOT want to see.
                    if out_of_road and onlane_continuous:
                        fixed_false_outroad_steps += 1
                        saw_fixed_false_outroad = True

                    # Genuine geometric lane departure.
                    if out_of_road and not on_lane:
                        saw_genuine_outroad = True

                    previous_onlane_continuous = onlane_continuous

                    final_out_of_road = out_of_road
                    final_on_lane = on_lane
                    final_white = white
                    final_yellow = yellow
                    final_route = route

                if saw_onlane_continuous:
                    episodes_with_onlane_continuous += 1

                if saw_onlane_white:
                    episodes_with_onlane_white += 1

                if saw_onlane_yellow:
                    episodes_with_onlane_yellow += 1

                if saw_fixed_false_outroad:
                    fixed_false_outroad_episodes += 1

                if saw_genuine_outroad:
                    genuine_outroad_episodes += 1

                row = {
                    "scenario_seed": seed,
                    "episode_steps": episode_steps,
                    "onlane_continuous_contact": saw_onlane_continuous,
                    "onlane_continuous_steps": onlane_continuous_steps,
                    "onlane_continuous_events": onlane_continuous_events,
                    "onlane_white_contact": saw_onlane_white,
                    "onlane_white_steps": onlane_white_steps,
                    "onlane_yellow_contact": saw_onlane_yellow,
                    "onlane_yellow_steps": onlane_yellow_steps,
                    "first_contact_step": first_contact_step,
                    "first_contact_route": first_contact_route,
                    "first_contact_white": first_contact_white,
                    "first_contact_yellow": first_contact_yellow,
                    "fixed_false_outroad": saw_fixed_false_outroad,
                    "genuine_outroad": saw_genuine_outroad,
                    "final_out_of_road": final_out_of_road,
                    "final_on_lane": final_on_lane,
                    "final_white": final_white,
                    "final_yellow": final_yellow,
                    "final_route_completion": final_route,
                    "terminated": terminated,
                    "truncated": truncated,
                }

                if writer is None:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=list(row),
                    )
                    writer.writeheader()

                writer.writerow(row)
                handle.flush()
                rows.append(row)

                if saw_onlane_continuous or saw_fixed_false_outroad:
                    print(
                        f"Seed {seed}: "
                        f"line_contact={saw_onlane_continuous} "
                        f"events={onlane_continuous_events} "
                        f"steps={onlane_continuous_steps} "
                        f"false_outroad={saw_fixed_false_outroad} "
                        f"genuine_outroad={saw_genuine_outroad} "
                        f"route={final_route:.1%}",
                        flush=True,
                    )

    finally:
        env.close()

    summary = {
        "run": args.run,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "scenarios_checked": episodes,
        "total_policy_steps": total_steps,

        "episodes_with_onlane_continuous_contact":
            episodes_with_onlane_continuous,

        "episodes_with_onlane_white_contact":
            episodes_with_onlane_white,

        "episodes_with_onlane_yellow_contact":
            episodes_with_onlane_yellow,

        "onlane_continuous_contact_steps":
            total_onlane_continuous_steps,

        "onlane_continuous_contact_events":
            total_onlane_continuous_events,

        "onlane_white_contact_steps":
            total_onlane_white_steps,

        "onlane_yellow_contact_steps":
            total_onlane_yellow_steps,

        "fixed_outroad_while_onlane_continuous_steps":
            fixed_false_outroad_steps,

        "fixed_outroad_while_onlane_continuous_episodes":
            fixed_false_outroad_episodes,

        "genuine_outroad_episodes":
            genuine_outroad_episodes,

        # With MetaDrive's old on_continuous_line_done=True rule,
        # an on-lane continuous-line contact is precisely the condition
        # we are investigating as a potential premature termination.
        "episodes_exposed_to_old_continuous_line_rule":
            episodes_with_onlane_continuous,
    }

    write_json(
        output / "summary.json",
        summary,
    )

    record = json.loads(
        (output / "audit.json").read_text(encoding="utf-8")
    )
    record["status"] = "complete"

    write_json(
        output / "audit.json",
        record,
    )

    print("\n===== CONTINUOUS-LINE AUDIT =====")
    print(json.dumps(summary, indent=2))
    print(f"\nAudit saved: {output}")


if __name__ == "__main__":
    main()