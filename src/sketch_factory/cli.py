"""Command-line interface for SketchFactory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import generate_edge_sketch
from .requirements import describe_requirements
from .evaluation import generate as evaluation_generate
from .evaluation import render as evaluation_render
from .evaluation import score as evaluation_score


def _run_manifest(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with Path(args.manifest).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            item_id = str(item.get("id") or Path(item["html"]).stem)
            sketch_path = output / "sketches" / f"{item_id}.png"
            description_path = output / "requirements" / f"{item_id}.txt"
            generate_edge_sketch(
                item["html"],
                sketch_path,
                viewport_width=args.viewport_width,
                edge_low=args.edge_low,
                edge_high=args.edge_high,
            )
            if not args.skip_descriptions:
                describe_requirements(
                    item["screenshot"], item["html"], output_path=description_path
                )
            print(f"[{line_number}] completed: {item_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate DOM-aware edge sketches and webpage requirements."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sketch = subparsers.add_parser("sketch", help="Generate one edge sketch.")
    sketch.add_argument("--html", required=True)
    sketch.add_argument("--output", required=True)
    sketch.add_argument("--screenshot-output")
    sketch.add_argument("--browser-executable")
    sketch.add_argument("--viewport-width", type=int, default=1280)
    sketch.add_argument("--edge-low", type=int, default=50)
    sketch.add_argument("--edge-high", type=int, default=150)

    describe = subparsers.add_parser(
        "describe", help="Generate one requirement description."
    )
    describe.add_argument("--screenshot", required=True)
    describe.add_argument("--html", required=True)
    describe.add_argument("--output", required=True)

    batch = subparsers.add_parser("batch", help="Process a JSONL mapping file.")
    batch.add_argument("--manifest", required=True)
    batch.add_argument("--output-dir", required=True)
    batch.add_argument("--skip-descriptions", action="store_true")
    batch.add_argument("--viewport-width", type=int, default=1280)
    batch.add_argument("--edge-low", type=int, default=50)
    batch.add_argument("--edge-high", type=int, default=150)
    evaluation_generate.add_parser(subparsers)
    evaluation_render.add_parser(subparsers)
    evaluation_score.add_parser(subparsers)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "sketch":
        result = generate_edge_sketch(
            args.html,
            args.output,
            screenshot_path=args.screenshot_output,
            browser_executable=args.browser_executable,
            viewport_width=args.viewport_width,
            edge_low=args.edge_low,
            edge_high=args.edge_high,
        )
        print(result)
    elif args.command == "describe":
        print(
            describe_requirements(
                args.screenshot, args.html, output_path=args.output
            )
        )
    elif args.command == "batch":
        _run_manifest(args)
    else:
        args.handler(args)


if __name__ == "__main__":
    main()
