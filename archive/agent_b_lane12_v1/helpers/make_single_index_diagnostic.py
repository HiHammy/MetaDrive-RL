from pathlib import Path

src = Path("agent_b/evaluate_agent_a_lane_state_dropout.py")
dst = Path("agent_b/evaluate_agent_a_single_index_dropout.py")

text = src.read_text(encoding="utf-8")

needle = '''    parser.add_argument(
        "--mask-value", type=float, required=True,
'''

replacement = '''    parser.add_argument(
        "--mask-index", type=int, required=True, choices=(1, 2),
        help="Diagnostic only: mask exactly one lane-state index",
    )
    parser.add_argument(
        "--mask-value", type=float, required=True,
'''

assert needle in text, "Could not find mask-value parser block"
text = text.replace(needle, replacement, 1)

count = text.count('"masked_indices": [1, 2]')
assert count == 2, f"Expected 2 metadata occurrences, found {count}"
text = text.replace(
    '"masked_indices": [1, 2]',
    '"masked_indices": [args.mask_index]',
)

needle = '''    env = LaneStateBurstDropout(
        base_env,
'''

replacement = '''    # Diagnostic only: override the finalized paired mask without
    # modifying lane_state_dropout.py.
    LaneStateBurstDropout.MASK_INDICES = (args.mask_index,)

    env = LaneStateBurstDropout(
        base_env,
'''

assert needle in text, "Could not find wrapper construction"
text = text.replace(needle, replacement, 1)

text = text.replace(
    '"type": "paired_lane_state_burst"',
    '"type": "single_lane_state_constant_ablation"',
)

dst.write_text(text, encoding="utf-8")
print(f"Created: {dst}")
print("Original evaluator was NOT modified.")
