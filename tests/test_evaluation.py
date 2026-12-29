import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sketch_factory.evaluation.common import extract_html
from sketch_factory.evaluation.generate import Generator, build_prompt
from sketch_factory.evaluation.judge import aggregate_scores, parse_scores
from sketch_factory.evaluation.manifest import normalize_record


class EvaluationHelpersTests(unittest.TestCase):
    def test_extract_html(self):
        self.assertEqual(
            extract_html("before\n```html\n<html>ok</html>\n```\nafter"),
            "<html>ok</html>",
        )

    def test_generation_prompt(self):
        prompt = build_prompt("Build a landing page.", ["assets/logo.svg"])
        self.assertIn("senior frontend engineer", prompt)
        self.assertIn("assets/logo.svg", prompt)

    def test_parse_and_aggregate_scores(self):
        scores = parse_scores("10,9,8,7,6,5,4,3,2,1")
        self.assertEqual(scores, [10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
        aggregates = aggregate_scores(scores)
        self.assertEqual(aggregates["visual_structure_alignment"], 8.5)
        self.assertAlmostEqual(aggregates["overall"], 4.5)

    def test_parse_rejects_wrong_count(self):
        self.assertIsNone(parse_scores("10,9,8"))

    def test_benchmark_metadata_normalization(self):
        normalized = normalize_record(
            {
                "id": "sample",
                "sample_id": "sample",
                "inputs": {
                    "sketch_human": "samples/sample/sketch_human.jpg",
                    "description": "samples/sample/desc_requirement.md",
                    "assets": ["hero.jpg"],
                },
                "ground_truth": {
                    "screenshot": "samples/sample/screenshot.png",
                    "html": "samples/sample/index.html",
                    "html_with_assets": None,
                },
            }
        )
        self.assertEqual(normalized["sketch"], "samples/sample/sketch_human.jpg")
        self.assertEqual(normalized["assets"], ["assets/hero.jpg"])
        self.assertEqual(normalized["assets_dir"], "samples/sample/assets")


class _ClientResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


class GenerationIntegrationTest(unittest.TestCase):
    def test_one_record_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (16, 16), "white").save(root / "sketch.png")
            (root / "requirement.txt").write_text(
                "Create a simple page.", encoding="utf-8"
            )
            (root / "manifest.jsonl").write_text(
                json.dumps(
                    {
                        "id": "sample",
                        "sketch": "sketch.png",
                        "requirement_file": "requirement.txt",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            args = type(
                "Args",
                (),
                {
                    "manifest": str(root / "manifest.jsonl"),
                    "output_dir": str(root / "results"),
                    "base_url": "https://example.test/v1",
                    "api_key": "test",
                    "model": "candidate-model",
                    "timeout": 10,
                    "overwrite": False,
                    "max_image_side": 128,
                    "max_tokens": 100,
                    "temperature": 0,
                    "top_p": 1,
                    "limit": 0,
                    "concurrency": 1,
                },
            )()
            with patch(
                "sketch_factory.evaluation.common.OpenAICompatibleClient.chat",
                return_value="```html\n<html>ok</html>\n```",
            ):
                Generator(args).run()
            self.assertEqual(
                (root / "results/html/sample.html").read_text(),
                "<html>ok</html>",
            )
