"""Load SketchFactory manifests and the SketchFactory_Benchmark metadata format."""

from __future__ import annotations

import json
from pathlib import Path


def normalize_record(record: dict) -> dict:
    """Normalize a generic manifest row or a benchmark metadata row."""
    if "inputs" in record and "ground_truth" in record:
        sample_id = str(record.get("sample_id") or record["id"])
        inputs = record["inputs"]
        ground_truth = record["ground_truth"]
        html = ground_truth.get("html_with_assets") or ground_truth.get("html")
        sample_dir = Path(html).parent if html else Path("samples") / sample_id
        assets = [
            asset if str(asset).startswith("assets/") else f"assets/{asset}"
            for asset in inputs.get("assets", [])
        ]
        return {
            "id": sample_id,
            "sketch": inputs["sketch_human"],
            "requirement_file": inputs["description"],
            "html": html,
            "screenshot": ground_truth.get("screenshot"),
            "assets_dir": str(sample_dir / "assets"),
            "assets": assets,
            "annotator": record.get("annotator"),
            "annotator_slot": record.get("annotator_slot"),
        }
    return dict(record)


def load_records(path: str | Path) -> list[dict]:
    path = Path(path)
    records = [
        normalize_record(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records.sort(key=lambda record: str(record.get("id", "")))
    return records
