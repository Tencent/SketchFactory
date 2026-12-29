import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sketch_factory.requirements import describe_requirements


class _Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "A concise requirement."}}]}


class RequirementsTests(unittest.TestCase):
    def test_openai_compatible_request_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            screenshot = root / "page.png"
            html = root / "page.html"
            output = root / "requirement.txt"
            Image.new("RGB", (8, 8), "white").save(screenshot)
            html.write_text("<html><body>Hello</body></html>", encoding="utf-8")

            with patch(
                "sketch_factory.requirements.requests.post", return_value=_Response()
            ) as post:
                result = describe_requirements(
                    screenshot,
                    html,
                    output_path=output,
                    api_base="https://example.test/v1",
                    api_key="test-key",
                    model="vision-model",
                )

            self.assertEqual(result, "A concise requirement.")
            self.assertEqual(output.read_text().strip(), result)
            request = post.call_args
            self.assertEqual(
                request.args[0], "https://example.test/v1/chat/completions"
            )
            self.assertEqual(request.kwargs["json"]["model"], "vision-model")
