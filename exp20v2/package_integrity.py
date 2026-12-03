"""Fail-closed checks that exploratory B clone differs only in intended ways."""
from pathlib import Path
import hashlib

HEADER = '"""Exploratory Agent B seeds 5–19. Source clone: only the seed range\nand import discovery were changed; original Agent B script is untouched.\nThe executing clone is snapshotted into each run/source directory.\n"""\n'

def verify(package_dir: Path, original_b: Path):
    source = original_b.read_text(encoding="utf-8")
    expected = HEADER + source.replace(
        "if args.steps <= 0 or not 0 <= args.seed <= 4:",
        "if args.steps <= 0 or not 5 <= args.seed <= 19:",
    ).replace(
        'parser.error("steps must be positive; controlled training seed must be one of 0,1,2,3,4")',
        'parser.error("steps must be positive; exploratory training seed must be from 5 through 19")',
    ).replace(
        "from pathlib import Path",
        'from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_b"))',
    )
    got = (package_dir / "train_b_extension.py").read_text(encoding="utf-8")
    if got != expected:
        raise RuntimeError("Exploratory B source does not match minimal-seed-extension expected transform")
    return True
