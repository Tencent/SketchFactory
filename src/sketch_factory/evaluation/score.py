"""Score rendered prediction images with a multimodal visual judge."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import encode_image
from .judge import CATEGORIES, JudgeClient, aggregate_scores, parse_scores


class Scorer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.reference_dir = Path(args.reference_dir)
        self.prediction_dir = Path(args.prediction_dir)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.score_path = self.output_dir / "scores.jsonl"
        self.lock = threading.Lock()
        self.records: dict[str, dict] = {}
        if self.score_path.exists() and not args.overwrite:
            for line in self.score_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.records[record["id"]] = record
        self.judge = JudgeClient(
            args.base_url, args.api_key, args.model, args.timeout
        )
        if not self.judge.model:
            raise ValueError("Set --model or use an endpoint exposing /models.")

    def process(self, sample_id: str) -> None:
        if self.records.get(sample_id, {}).get("scores") and not self.args.overwrite:
            return
        prediction = self.prediction_dir / f"{sample_id}.png"
        if not prediction.exists():
            self.records[sample_id] = {
                "id": sample_id,
                "scores": None,
                "error": "missing_prediction",
            }
            return
        try:
            raw = self.judge.score(
                encode_image(
                    self.reference_dir / f"{sample_id}.png",
                    self.args.max_image_side,
                ),
                encode_image(prediction, self.args.max_image_side),
            )
            scores = parse_scores(raw)
            if scores is None:
                raise ValueError(f"Could not parse ten scores from: {raw[:200]}")
            record = {
                "id": sample_id,
                "scores": scores,
                "aggregates": aggregate_scores(scores),
                "raw": raw.strip(),
            }
        except Exception as error:
            record = {"id": sample_id, "scores": None, "error": str(error)[:500]}
        with self.lock:
            self.records[sample_id] = record

    def run(self) -> None:
        sample_ids = sorted(path.stem for path in self.reference_dir.glob("*.png"))
        if self.args.limit:
            sample_ids = sample_ids[: self.args.limit]
        with ThreadPoolExecutor(max_workers=self.args.concurrency) as executor:
            list(executor.map(self.process, sample_ids))
        with self.score_path.open("w", encoding="utf-8") as stream:
            for sample_id in sample_ids:
                stream.write(json.dumps(self.records[sample_id]) + "\n")

        totals = {category: 0.0 for category in CATEGORIES}
        scored = 0
        for sample_id in sample_ids:
            aggregates = self.records[sample_id].get("aggregates")
            if aggregates:
                scored += 1
                for category in CATEGORIES:
                    totals[category] += aggregates[category]
        total = len(sample_ids)
        summary = {
            "judge": self.judge.model,
            "total": total,
            "scored": scored,
            "missing": total - scored,
            "coverage": scored / total if total else 0,
            # Missing or failed samples contribute zero to the primary metric.
            "metrics": {
                category: totals[category] / total if total else 0
                for category in CATEGORIES
            },
        }
        if scored:
            summary["metrics_scored_only"] = {
                category: totals[category] / scored for category in CATEGORIES
            }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "eval-score", help="Score rendered predictions with a visual judge."
    )
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-image-side", type=int, default=1568)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=lambda args: Scorer(args).run())
