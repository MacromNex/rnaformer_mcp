#!/usr/bin/env python3
"""Dry-run or remove terminal RNAformer jobs older than a retention window."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from jobs.manager import JobManager  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=float, default=7.0)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete matching job directories; omitted means dry-run.",
    )
    args = parser.parse_args(argv)

    manager = JobManager(args.jobs_dir) if args.jobs_dir else JobManager()
    result = manager.cleanup_jobs(max_age_days=args.days, apply=args.apply)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"success", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
