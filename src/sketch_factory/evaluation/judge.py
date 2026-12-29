"""Vision-model judge and score aggregation."""

from __future__ import annotations

import re

from .common import OpenAICompatibleClient

SYSTEM_PROMPT = (
    "You are an advanced visual evaluator with OCR and webpage-design analysis "
    "capabilities."
)

EVALUATION_PROMPT = """Compare the reference webpage image and the predicted
webpage image. Score each dimension from 0 to 10, where 10 means identical and
0 means completely different. Do not award 10 unless the relevant property is
effectively identical.

Return exactly ten comma-separated numbers and no other text, in this order:
1. Layout consistency
2. Element alignment
3. Proportional accuracy
4. Visual harmony
5. Color-scheme match
6. Aesthetic resemblance
7. Font consistency
8. Textual-content match
9. Numeric and special-character accuracy
10. User-interface consistency"""

DIMENSIONS = [
    "layout_consistency",
    "element_alignment",
    "proportional_accuracy",
    "visual_harmony",
    "color_scheme_match",
    "aesthetic_resemblance",
    "font_consistency",
    "textual_content_match",
    "numeric_special_accuracy",
    "ui_consistency",
]
CATEGORIES = [
    "visual_structure_alignment",
    "color_aesthetic",
    "textual_content",
    "user_interface",
    "overall",
]


def parse_scores(text: str) -> list[float] | None:
    numbers = re.findall(r"(?<![\d.])(?:10(?:\.0+)?|[0-9](?:\.\d+)?)(?![\d.])", text)
    if len(numbers) != 10:
        return None
    scores = [float(number) for number in numbers]
    return scores if all(0 <= score <= 10 for score in scores) else None


def aggregate_scores(scores: list[float]) -> dict[str, float]:
    if len(scores) != 10:
        raise ValueError("Exactly ten scores are required.")
    visual = sum(scores[:4]) / 4
    color = sum(scores[4:6]) / 2
    text = sum(scores[6:9]) / 3
    interface = scores[9]
    return {
        "visual_structure_alignment": visual,
        "color_aesthetic": color,
        "textual_content": text,
        "user_interface": interface,
        "overall": (visual + color + text + interface) / 4,
    }


class JudgeClient(OpenAICompatibleClient):
    def score(self, reference_url: str, prediction_url: str) -> str:
        return self.chat(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": EVALUATION_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {"url": reference_url},
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": prediction_url},
                            },
                        ],
                    },
                ]
            }
        )
