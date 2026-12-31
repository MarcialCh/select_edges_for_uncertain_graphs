"""Run the LastFM examples at one budget or all supplied budgets."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run all LastFM queries and budgets")
    parser.add_argument("--workers", type=int, default=1, help="Workers for full-graph CIBS evaluation")
    parser.add_argument("--output", type=Path, help="Empty destination directory for a full run")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.output or Path("results/full")
    if args.full:
        if args.output is None:
            number = 1
            while out.exists():
                number += 1
                out = Path(f"results/full_{number}")
        elif out.exists() and (not out.is_dir() or any(out.iterdir())):
            parser.error("Choose an empty output directory.")
    for name in ("structures", "tables"):
        command = [sys.executable, "-B", str(ROOT / f"run_{name}.py")]
        command += ["--output", str(out / name)] if args.full else ["--quick"]
        if name == "tables":
            command += ["--workers", str(args.workers)]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
