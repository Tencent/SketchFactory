"""Shared helpers for OpenAI-compatible evaluation clients."""

from __future__ import annotations

import base64
import io
import re
import time
from pathlib import Path

import requests
from PIL import Image

RETRY_STATUS = {429, 500, 502, 503, 504}
HTML_FENCE = re.compile(r"```html\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_FENCE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.DOTALL)


def extract_html(text: str) -> str:
    """Extract HTML from a fenced or plain model response."""
    match = HTML_FENCE.search(text)
    if match:
        return match.group(1).strip()
    for match in ANY_FENCE.finditer(text):
        body = match.group(1).strip()
        if "<html" in body.lower() or "<!doctype" in body.lower():
            return body
    match = ANY_FENCE.search(text)
    return match.group(1).strip() if match else text.strip()


def encode_image(path: str | Path, max_side: int = 1568) -> str:
    """Encode an image as a resized JPEG data URL."""
    path = Path(path)
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        scale = min(1.0, max_side / max(width, height)) if max_side else 1.0
        if scale < 1:
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale)))
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class OpenAICompatibleClient:
    """Small retrying client for multimodal chat-completions endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "",
        timeout: float = 600,
        max_retries: int = 5,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.model = model or self.detect_model()

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def detect_model(self) -> str:
        try:
            response = self.session.get(
                f"{self.base_url}/models", headers=self.headers(), timeout=30
            )
            response.raise_for_status()
            models = response.json().get("data", [])
            return models[0].get("id", "") if models else ""
        except Exception:
            return ""

    def chat(self, payload: dict) -> str:
        if self.model:
            payload["model"] = self.model
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers=self.headers(),
                    json=payload,
                    timeout=self.timeout,
                )
                if (
                    response.status_code in RETRY_STATUS
                    and attempt < self.max_retries
                ):
                    time.sleep(3 * attempt)
                    continue
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except requests.RequestException as error:
                last_error = error
                if attempt < self.max_retries:
                    time.sleep(3 * attempt)
                    continue
                raise
        raise last_error or RuntimeError("The model request failed.")
