"""Generate an implementation-oriented webpage requirement description."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path

import requests


REQUIREMENTS_PROMPT = """Analyze the webpage screenshot and its corresponding HTML.
Write a precise implementation requirement that another developer or
code-generation model could use to recreate the page.

Describe, in top-to-bottom order:
- the page purpose and overall visual style;
- layout regions, dimensions, alignment, spacing, and responsive behavior;
- visible text hierarchy and UI controls;
- colors, typography, borders, shadows, and decorative details;
- image roles and approximate placement, without inventing hidden content;
- visible interactions that are supported by the supplied HTML.

Use concise, natural paragraphs. Do not use Markdown, bullet points, source-code
excerpts, or commentary about the analysis process."""


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def describe_requirements(
    screenshot_path: str | Path,
    html_path: str | Path,
    *,
    output_path: str | Path | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: int = 120,
) -> str:
    """Call an OpenAI-compatible multimodal endpoint."""
    screenshot_path = Path(screenshot_path)
    html_path = Path(html_path)
    api_base = (api_base or os.getenv("OPENAI_API_BASE", "")).rstrip("/")
    api_key = api_key or os.getenv("OPENAI_API_KEY", "")
    model = model or os.getenv("OPENAI_MODEL", "")
    if not api_base or not model:
        raise ValueError("OPENAI_API_BASE and OPENAI_MODEL must be configured.")

    html = html_path.read_text(encoding="utf-8")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": REQUIREMENTS_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": _data_url(screenshot_path)},
                    },
                    {
                        "type": "text",
                        "text": "Corresponding HTML:\n\n" + html,
                    },
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = requests.post(
        f"{api_base}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    try:
        description = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Unexpected API response: " + json.dumps(data)[:500]) from exc

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(description + "\n", encoding="utf-8")
    return description
