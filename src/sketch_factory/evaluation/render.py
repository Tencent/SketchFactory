"""Render ground-truth and predicted HTML through the same browser pipeline."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from .manifest import load_records

def render_html(
    html_path: str | Path,
    output_path: str | Path,
    *,
    assets_dir: str | Path | None = None,
    width: int = 1280,
    height: int = 800,
    full_page: bool = True,
    wait_ms: int = 1200,
    timeout_ms: int = 30_000,
    browser_executable: str | None = None,
) -> Path:
    from playwright.sync_api import sync_playwright

    stage = Path(tempfile.mkdtemp(prefix="sketch_factory_eval_"))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        (stage / "index.html").write_text(
            Path(html_path).read_text(encoding="utf-8"), encoding="utf-8"
        )
        if assets_dir and Path(assets_dir).is_dir():
            try:
                (stage / "assets").symlink_to(Path(assets_dir).resolve())
            except OSError:
                shutil.copytree(assets_dir, stage / "assets")
        with sync_playwright() as playwright:
            options = {
                "headless": True,
                "args": ["--no-sandbox", "--disable-dev-shm-usage"],
            }
            if browser_executable:
                options["executable_path"] = browser_executable
            browser = playwright.chromium.launch(**options)
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(
                (stage / "index.html").as_uri(),
                wait_until="domcontentloaded",
                timeout=timeout_ms,
            )
            page.wait_for_timeout(wait_ms)
            page.screenshot(
                path=str(output_path),
                full_page=full_page,
                animations="disabled",
                caret="hide",
                timeout=timeout_ms,
            )
            browser.close()
        return output_path
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "eval-render", help="Render GT or predicted HTML files."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", choices=["gt", "pred"], required=True)
    parser.add_argument("--html-dir", help="Required in pred mode.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--browser-executable")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--wait-ms", type=int, default=1200)
    parser.add_argument("--timeout-ms", type=int, default=30_000)
    parser.add_argument("--no-full-page", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    manifest = Path(args.manifest).resolve()
    root = manifest.parent
    records = load_records(manifest)
    if args.limit:
        records = records[: args.limit]
    for record in records:
        sample_id = str(record["id"])
        output = Path(args.output_dir) / f"{sample_id}.png"
        if output.exists() and not args.overwrite:
            continue
        if args.mode == "gt":
            html = root / record["html"]
        else:
            if not args.html_dir:
                raise ValueError("--html-dir is required in pred mode.")
            html = Path(args.html_dir) / f"{sample_id}.html"
            if not html.exists():
                continue
        assets = root / record["assets_dir"] if record.get("assets_dir") else None
        render_html(
            html,
            output,
            assets_dir=assets,
            width=args.width,
            height=args.height,
            full_page=not args.no_full_page,
            wait_ms=args.wait_ms,
            timeout_ms=args.timeout_ms,
            browser_executable=args.browser_executable,
        )
