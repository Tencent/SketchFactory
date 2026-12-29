"""Generate a DOM-aware edge sketch from an existing HTML document."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import cv2
import numpy as np
from bs4 import BeautifulSoup
from PIL import Image


DOM_COLLECT_JS = r"""
() => {
  const sx = window.scrollX, sy = window.scrollY;
  const hidden = (el) => {
    const s = window.getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden' ||
        parseFloat(s.opacity || '1') === 0) return true;
    if (el.closest('[aria-hidden="true"], [hidden]')) return true;
    const r = el.getBoundingClientRect();
    return r.width === 0 || r.height === 0;
  };
  const rgb = (value) => {
    const match = (value || '').match(/rgba?\(([^)]+)\)/);
    if (!match) return null;
    const parts = match[1].split(',').map(Number);
    return {r: parts[0], g: parts[1], b: parts[2],
            a: parts.length > 3 ? parts[3] : 1};
  };
  const luminance = (color) => {
    const channel = (value) => {
      value /= 255;
      return value <= 0.03928 ? value / 12.92 :
        Math.pow((value + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(color.r) + 0.7152 * channel(color.g) +
           0.0722 * channel(color.b);
  };
  const background = (el) => {
    for (let current = el; current; current = current.parentElement) {
      const color = rgb(window.getComputedStyle(current).backgroundColor);
      if (color && color.a > 0.8) return color;
    }
    return {r: 255, g: 255, b: 255, a: 1};
  };
  const lowContrast = (el) => {
    const style = window.getComputedStyle(el);
    const foreground = rgb(style.color);
    if (!foreground || foreground.a < 0.4) return true;
    let opacity = 1;
    for (let current = el; current; current = current.parentElement) {
      opacity *= parseFloat(window.getComputedStyle(current).opacity || '1');
    }
    if (opacity < 0.4) return true;
    const l1 = luminance(foreground);
    const l2 = luminance(background(el));
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05) < 1.5;
  };
  const visibleAtCenter = (rect, owner) => {
    const x = Math.min(window.innerWidth - 1, Math.max(0, rect.left + rect.width / 2));
    const y = Math.min(window.innerHeight - 1, Math.max(0, rect.top + rect.height / 2));
    // Full-page screenshots can extend below the viewport. Do not reject those
    // lines here; clipping and contrast checks still apply.
    if (rect.bottom < 0 || rect.right < 0 || rect.left > window.innerWidth) return false;
    if (y >= window.innerHeight) return true;
    const top = document.elementFromPoint(x, y);
    return !!top && (top === owner || owner.contains(top) || top.contains(owner));
  };

  const textBoxes = [];
  const suppressedTextBoxes = [];
  const walker = document.createTreeWalker(
    document.body, NodeFilter.SHOW_TEXT, null
  );
  let node;
  while ((node = walker.nextNode())) {
    if (!node.nodeValue || !node.nodeValue.trim()) continue;
    const parent = node.parentElement;
    if (!parent || ['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName) ||
        hidden(parent)) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    const suppress = lowContrast(parent);
    for (const r of range.getClientRects()) {
      if (r.width >= 2 && r.height >= 4 && visibleAtCenter(r, parent)) {
        const box = [r.left + sx, r.top + sy, r.width, r.height];
        (suppress ? suppressedTextBoxes : textBoxes).push(box);
      }
    }
  }

  document.querySelectorAll('input, textarea').forEach((el) => {
    if (hidden(el) || lowContrast(el) ||
        !(el.placeholder || el.value || '').trim()) return;
    const s = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const fs = parseFloat(s.fontSize) || 14;
    const left = r.left + (parseFloat(s.paddingLeft) || 0);
    textBoxes.push([left + sx, r.top + r.height / 2 - fs / 2 + sy,
                    Math.max(8, r.width * 0.7), fs]);
  });

  const imageBoxes = [];
  const add = (el) => {
    if (hidden(el)) return;
    const r = el.getBoundingClientRect();
    if (r.width >= 4 && r.height >= 4) {
      imageBoxes.push([r.left + sx, r.top + sy, r.width, r.height]);
    }
  };
  document.querySelectorAll('img, svg').forEach(add);
  document.querySelectorAll('*').forEach((el) => {
    const bg = window.getComputedStyle(el).backgroundImage || '';
    if (bg.includes('url(')) add(el);
  });
  return {textBoxes, suppressedTextBoxes, imageBoxes};
}
"""


def _placeholder_data_uri() -> str:
    import io

    image = Image.new("RGB", (100, 100), (224, 224, 224))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _replace_remote_images(html: str) -> str:
    """Keep image layout stable without requiring remote image availability."""
    placeholder = _placeholder_data_uri()
    soup = BeautifulSoup(html, "html.parser")
    for image in soup.find_all("img"):
        image["src"] = placeholder
        image.attrs.pop("srcset", None)
    return str(soup)


def _poly(rect: list[float]) -> np.ndarray:
    x, y, width, height = rect
    return np.array(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        dtype=np.int32,
    )


def _draw_sine(canvas: np.ndarray, rect: list[float]) -> None:
    x, y, width, height = rect
    if width <= 1 or height <= 0:
        return
    stroke = min(max(1, round(height * 0.12)), 8)
    amplitude = max(2.0, height * 0.22)
    wavelength = max(8.0, height * 1.1)
    count = max(8, int(width))
    xs = np.linspace(x, x + width, count)
    ys = y + height / 2 + amplitude * np.sin(2 * np.pi * (xs - x) / wavelength)
    points = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(
        canvas, [points], False, 255, thickness=stroke, lineType=cv2.LINE_AA
    )


def _draw_image_placeholder(canvas: np.ndarray, rect: list[float]) -> None:
    height, width = canvas.shape
    points = _poly(rect)
    x1, y1 = points[0]
    x2, y2 = points[2]
    x1, x2 = max(0, min(x1, x2)), min(width - 1, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(height - 1, max(y1, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    # Ignore page-sized backgrounds so foreground structure remains visible.
    if x2 - x1 >= width * 0.9 and y2 - y1 >= height * 0.9:
        return
    cv2.fillPoly(canvas, [points], 0)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), 255, 2)
    if min(x2 - x1, y2 - y1) >= 24:
        cv2.line(canvas, (x1, y1), (x2, y2), 255, 2)
        cv2.line(canvas, (x1, y2), (x2, y1), 255, 2)


def generate_edge_sketch(
    html_path: str | Path,
    output_path: str | Path,
    *,
    viewport_width: int = 1280,
    edge_low: int = 50,
    edge_high: int = 150,
    wait_ms: int = 800,
    navigation_timeout_ms: int = 15_000,
    browser_executable: str | Path | None = None,
    screenshot_path: str | Path | None = None,
) -> Path:
    """Render HTML, preserve structural edges, and replace text with sine waves."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required. Install it and run: playwright install chromium"
        ) from exc

    html_path = Path(html_path).resolve()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = _replace_remote_images(html_path.read_text(encoding="utf-8"))
    temporary = html_path.parent / f".sketch-factory-{os.getpid()}.html"
    temporary.write_text(html, encoding="utf-8")

    try:
        with sync_playwright() as playwright:
            executable = browser_executable or os.getenv(
                "EDGE_SKETCH_CHROMIUM_EXECUTABLE"
            )
            launch_options = {"headless": True}
            if executable:
                launch_options["executable_path"] = str(executable)
            browser = playwright.chromium.launch(**launch_options)
            page = browser.new_page(viewport={"width": viewport_width, "height": 900})
            # Local HTML may reference unavailable CDNs. Waiting for DOM content
            # keeps the pipeline usable offline; wait_ms still gives local scripts
            # and fonts a short settling window.
            page.goto(
                temporary.as_uri(),
                wait_until="domcontentloaded",
                timeout=navigation_timeout_ms,
            )
            page.wait_for_timeout(wait_ms)
            boxes = page.evaluate(DOM_COLLECT_JS)
            screenshot = page.screenshot(
                full_page=True, animations="disabled", timeout=60_000
            )
            browser.close()
    finally:
        temporary.unlink(missing_ok=True)

    image = cv2.imdecode(np.frombuffer(screenshot, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to decode the rendered page: {html_path}")
    if screenshot_path:
        screenshot_output = Path(screenshot_path)
        screenshot_output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(screenshot_output), image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sketch = cv2.Canny(gray, edge_low, edge_high)
    for rect in boxes["imageBoxes"]:
        _draw_image_placeholder(sketch, rect)
    for rect in boxes.get("suppressedTextBoxes", []):
        cv2.fillPoly(sketch, [_poly(rect)], 0)
    for rect in boxes["textBoxes"]:
        cv2.fillPoly(sketch, [_poly(rect)], 0)
    for rect in boxes["textBoxes"]:
        _draw_sine(sketch, rect)

    if not cv2.imwrite(str(output_path), 255 - sketch):
        raise RuntimeError(f"Failed to write sketch: {output_path}")
    return output_path
