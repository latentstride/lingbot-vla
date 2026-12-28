from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from lingbot_benchmark.reporting.pipeline import generate


def main():
    parser = argparse.ArgumentParser(
        description="Generate final Phase 5 figures and documents from verified Drive logs"
    )
    parser.add_argument(
        "--drive-root", required=True, type=Path, help="Mounted lingbot-vla-benchmark directory"
    )
    parser.add_argument(
        "--ffmpeg", default="ffmpeg", help="FFmpeg executable used to generate GIFs"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Drive sources, generated documents and asset digests",
    )
    args = parser.parse_args()
    try:
        metrics = generate(
            args.drive_root.expanduser(),
            Path(__file__).resolve().parents[1],
            ffmpeg=args.ffmpeg,
            check=args.check,
        )
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Phase 5 report error: {error}\n")
    state = "Verified" if args.check else "Generated"
    print(
        f"{state} Phase 5 assets and document blocks from {len(metrics['sources'])} Drive inputs."
    )
    print(f"Phase 3 fine-tuning and evaluation: {metrics['phase3']['status']}")
    print(f"{len(metrics['assets'])} generated assets with verified SHA-256 digests.")


if __name__ == "__main__":
    main()
