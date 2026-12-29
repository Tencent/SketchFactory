# SketchFactory

SketchFactory is a toolkit for building and evaluating sketch-to-HTML datasets.
Given webpage screenshots and their corresponding HTML documents, it supports
the following workflow:

1. Generate a DOM-aware edge sketch from the HTML.
2. Generate an implementation requirement from the screenshot/HTML pair.
3. Ask a multimodal model to generate HTML from the sketch and requirement.
4. Render reference and predicted HTML through the same browser pipeline.
5. Use a separate vision model to score visual similarity.

## Method

The sketch generator:

1. renders the supplied HTML with Playwright;
2. applies Canny edge detection to preserve visible layout structure;
3. reads line-level text rectangles and image rectangles from the live DOM;
4. removes rendered text edges and replaces each text line with a deterministic
   sine wave whose amplitude, wavelength, and stroke width scale with text height;
5. replaces image regions with rectangular placeholders and diagonal crosses;
6. exports a white-background, black-line sketch.

DOM geometry is used instead of OCR, so text localization is independent of the
language, font content, and OCR model quality.

## Input contract

For sketch and requirement generation, provide a JSONL file with one object per
line:

```json
{"id":"page-001","screenshot":"/path/page-001.png","html":"/path/page-001.html"}
```

- `id` is optional; the HTML filename stem is used when omitted.
- `screenshot` is used for requirement generation.
- `html` is rendered for sketch generation and supplied as context for the
  requirement description.
- Relative CSS, JavaScript, fonts, and other local assets should remain
  accessible from the HTML file's directory.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
playwright install chromium
```

## Generate a sketch

```bash
sketch-factory sketch \
  --html /path/to/page.html \
  --output outputs/page.png
```

If Chromium is already installed outside Playwright's default cache, pass its
path explicitly:

```bash
sketch-factory sketch \
  --html /path/to/page.html \
  --output outputs/page.png \
  --browser-executable /path/to/chromium
```

Optional rendering/debug arguments:

```bash
sketch-factory sketch \
  --html /path/to/page.html \
  --output outputs/page.png \
  --screenshot-output outputs/page-rendered.png \
  --viewport-width 1280 \
  --edge-low 50 \
  --edge-high 150
```

## Generate a requirement description

Requirement generation uses an OpenAI-compatible multimodal chat-completions
endpoint.

```bash
cp .env.example .env
export OPENAI_API_BASE="https://your-endpoint.example/v1"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="your-vision-model"

sketch-factory describe \
  --screenshot /path/to/page.png \
  --html /path/to/page.html \
  --output outputs/page.txt
```

Environment variables are read from the process environment. `.env.example`
lists the supported variables and can be loaded with any shell or environment
manager.

## Batch processing

```bash
sketch-factory batch \
  --manifest examples/manifest.jsonl \
  --output-dir outputs
```

Generated files:

```text
outputs/
├── sketches/
│   └── page-001.png
└── requirements/
    └── page-001.txt
```

To generate sketches without calling a model:

```bash
sketch-factory batch \
  --manifest examples/manifest.jsonl \
  --output-dir outputs \
  --skip-descriptions
```

## Python API

```python
from sketch_factory import generate_edge_sketch, describe_requirements

generate_edge_sketch("page.html", "page-sketch.png")

describe_requirements(
    "page.png",
    "page.html",
    output_path="page-requirements.txt",
)
```

## Sketch-to-HTML evaluation

The evaluation workflow follows this sequence:

```text
sketch + requirement
    -> candidate multimodal model
    -> predicted HTML
    -> Playwright rendering
    -> predicted webpage image

ground-truth HTML
    -> the same Playwright rendering pipeline
    -> reference webpage image

reference image + prediction image
    -> independent multimodal judge
    -> ten scores and five aggregate metrics
```

The candidate model and judge can use different OpenAI-compatible endpoints.
The judge endpoint must support two images in one request.

### Benchmark structure

The released benchmark contains 414 samples and follows this layout:

```text
SketchFactory_Benchmark/
├── metadata.jsonl
├── parquet/
│   └── val.parquet
└── samples/
    └── <sample_id>/
        ├── sketch_human.jpg
        ├── desc_requirement.md
        ├── index.html
        ├── screenshot.png
        └── assets/
```

Each row in `metadata.jsonl` links the model inputs to the ground truth:

```json
{
  "id": "page-001",
  "sample_id": "page-001",
  "inputs": {
    "sketch_human": "samples/page-001/sketch_human.jpg",
    "description": "samples/page-001/desc_requirement.md",
    "assets": ["logo.svg", "hero.jpg"]
  },
  "ground_truth": {
    "screenshot": "samples/page-001/screenshot.png",
    "html": "samples/page-001/index.html",
    "html_with_assets": null
  }
}
```

`metadata.jsonl` can be passed directly to `eval-generate` and `eval-render`;
no manifest conversion is required. Asset filenames are exposed to the model as
`assets/<filename>`, and the corresponding sample-level `assets/` directory is
used when rendering both ground-truth and predicted HTML.

The Parquet file provides the validation split in a training/evaluation-friendly
container. The JSONL metadata and `samples/` tree remain the canonical format
used by the command-line tools.

### Evaluation manifest

Custom datasets can use a simpler JSONL manifest. Paths are relative to the
manifest:

```json
{
  "id": "page-001",
  "screenshot": "input/page-001.png",
  "html": "input/page-001.html",
  "sketch": "input/page-001-sketch.png",
  "requirement_file": "input/page-001-requirement.txt",
  "assets_dir": "input/assets/page-001",
  "assets": ["assets/logo.svg", "assets/hero.jpg"]
}
```

`requirement` may be supplied inline instead of `requirement_file`.
`assets_dir` and `assets` are optional.

### 1. Generate predicted HTML

```bash
sketch-factory eval-generate \
  --manifest SketchFactory_Benchmark/metadata.jsonl \
  --output-dir results/my-model \
  --base-url http://localhost:8000/v1 \
  --model my-vision-model
```

Outputs:

```text
results/my-model/
├── html/<id>.html
├── raw/<id>.txt
└── generations.jsonl
```

The generation prompt asks for one complete runnable HTML document.

### 2. Render reference and predicted HTML

```bash
sketch-factory eval-render \
  --manifest SketchFactory_Benchmark/metadata.jsonl \
  --mode gt \
  --output-dir results/reference-png

sketch-factory eval-render \
  --manifest SketchFactory_Benchmark/metadata.jsonl \
  --mode pred \
  --html-dir results/my-model/html \
  --output-dir results/my-model/prediction-png
```

Both sides use the same viewport, browser behavior, animation settings, and
full-page screenshot logic.

### 3. Score with an independent vision model

```bash
sketch-factory eval-score \
  --reference-dir results/reference-png \
  --prediction-dir results/my-model/prediction-png \
  --output-dir results/my-model/scores \
  --base-url http://localhost:8001/v1 \
  --model my-judge-model
```

The judge returns ten scores from 0 to 10:

1. layout consistency;
2. element alignment;
3. proportional accuracy;
4. visual harmony;
5. color-scheme match;
6. aesthetic resemblance;
7. font consistency;
8. textual-content match;
9. numeric and special-character accuracy;
10. user-interface consistency.

These are aggregated into:

| Aggregate | Included dimensions |
|---|---|
| `visual_structure_alignment` | layout, alignment, proportion, harmony |
| `color_aesthetic` | color scheme, aesthetic resemblance |
| `textual_content` | font, text, numeric/special characters |
| `user_interface` | UI consistency |
| `overall` | mean of the four aggregate categories |

The primary summary treats a missing prediction, failed render, failed judge
request, or unparsable response as zero. This prevents low-coverage runs from
receiving an artificially high score. A successful-samples-only average is also
reported separately.

For the benchmark, the main reported metrics should come from `metrics` in
`summary.json`, where the denominator is all 414 samples. Report `coverage`
alongside the aggregate scores. `metrics_scored_only` is diagnostic and should
not be used as the primary leaderboard result.

## Notes and limitations

- HTML is rendered locally. Only process trusted HTML because scripts included
  by that HTML can execute in the browser context.
- Remote image URLs in `<img>` elements are replaced by neutral placeholders to
  make image-region output stable. Other remote styles or scripts may still
  require network access.
- Very large background images are ignored as placeholders so they do not erase
  foreground layout edges.
- The requirement endpoint must support image inputs in the OpenAI-compatible
  `image_url` message format.
- Visual-judge scores are model-based estimates rather than deterministic image
  metrics. Report the judge model and endpoint configuration with published
  results.
- Generated HTML is untrusted input. Run rendering in an isolated environment
  without sensitive credentials or filesystem access.

## License

MIT. See [LICENSE](LICENSE).
