"""Generate HTML predictions from sketches and requirements."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import OpenAICompatibleClient, encode_image, extract_html
from .manifest import load_records

GENERATION_PROMPT = """You are a senior frontend engineer. Recreate the webpage
from the supplied sketch and implementation requirement. Use HTML, CSS, and
JavaScript as needed. The result must be complete and directly runnable in a
browser.

When assets are listed below, reference them with their listed relative paths.
Use neutral placeholders only when no matching asset is available.

Implementation requirement:
{requirement}

Available assets:
{assets}

Return exactly one complete fenced `html` code block and no additional text."""


def build_prompt(requirement: str, assets: list[str]) -> str:
    return GENERATION_PROMPT.format(
        requirement=requirement.strip(),
        assets="\n".join(assets) if assets else "(none)",
    )


def validate_records(records: list[dict]) -> list[dict]:
    for record in records:
        if not record.get("id") or not record.get("sketch"):
            raise ValueError("Every record requires 'id' and 'sketch'.")
        if not (record.get("requirement") or record.get("requirement_file")):
            raise ValueError(
                "Every record requires 'requirement' or 'requirement_file'."
            )
    return records


def requirement_text(record: dict, manifest_dir: Path) -> str:
    if record.get("requirement"):
        return str(record["requirement"])
    return (manifest_dir / record["requirement_file"]).read_text(encoding="utf-8")


class Generator:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.manifest = Path(args.manifest).resolve()
        self.manifest_dir = self.manifest.parent
        self.output = Path(args.output_dir)
        self.html_dir = self.output / "html"
        self.raw_dir = self.output / "raw"
        self.html_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / "generations.jsonl"
        self.client = OpenAICompatibleClient(
            args.base_url, args.api_key, args.model, args.timeout
        )
        if not self.client.model:
            raise ValueError("Set --model or use an endpoint exposing /models.")
        self.lock = threading.Lock()

    def process(self, record: dict) -> None:
        sample_id = str(record["id"])
        output_html = self.html_dir / f"{sample_id}.html"
        if output_html.exists() and not self.args.overwrite:
            return
        try:
            sketch = (self.manifest_dir / record["sketch"]).resolve()
            prompt = build_prompt(
                requirement_text(record, self.manifest_dir),
                list(record.get("assets", [])),
            )
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": encode_image(
                                        sketch, self.args.max_image_side
                                    )
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "max_tokens": self.args.max_tokens,
                "temperature": self.args.temperature,
                "top_p": self.args.top_p,
            }
            raw = self.client.chat(payload)
            html = extract_html(raw)
            if not html:
                raise ValueError("The model returned no HTML.")
            output_html.write_text(html, encoding="utf-8")
            (self.raw_dir / f"{sample_id}.txt").write_text(raw, encoding="utf-8")
            result = {
                "id": sample_id,
                "ok": True,
                "output_chars": len(raw),
                "html_chars": len(html),
            }
        except Exception as error:
            result = {"id": sample_id, "ok": False, "error": str(error)[:500]}
        with self.lock:
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result) + "\n")

    def run(self) -> None:
        records = validate_records(load_records(self.manifest))
        if self.args.limit:
            records = records[: self.args.limit]
        with ThreadPoolExecutor(max_workers=self.args.concurrency) as executor:
            list(executor.map(self.process, records))


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "eval-generate", help="Generate HTML from sketch/requirement pairs."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--max-image-side", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=lambda args: Generator(args).run())
