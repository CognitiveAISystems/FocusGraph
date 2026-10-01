import json

from focusgraph.qa.findingdory import parse_response, relaxed_match
from focusgraph.qa.hourvideo import parse_option
from focusgraph.qa.runtime import OpenRouterQA


def test_findingdory_group_metric_and_parser():
    groups, parsed = parse_response('assistant {"frame_indices": [[1, 2]], "explanation": []}')
    assert parsed is not None
    assert groups == [[1, 2]]
    assert relaxed_match(groups, [[2, 3]]) == 0.5


def test_hourvideo_reference_parser_preserves_invalid_letter():
    answer = '[{"Test":"#1","YOUR_ANSWER":"None of the statements are correct"}]'
    assert parse_option(answer) == "N"
    assert parse_option("no valid JSON") is None


def test_openrouter_payload_uses_png_and_pinned_reasoning(monkeypatch):
    from PIL import Image
    from urllib import request

    monkeypatch.setenv("FOCUSGRAPH_TEST_API_KEY", "test-only")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, *_):
            return b'{"choices":[{"message":{"content":"ok"}}]}'

    def fake_urlopen(req, timeout):
        captured.update(json.loads(req.data))
        assert timeout == 240
        return FakeResponse()

    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    adapter = OpenRouterQA("openai/gpt-5-mini", endpoint="https://example.invalid",
                           api_key_env="FOCUSGRAPH_TEST_API_KEY", reasoning="medium")
    text, _ = adapter.generate([{"type": "text", "text": "Frame [0]"},
                                {"type": "image", "image": Image.new("RGB", (8, 8))}])
    assert text == "ok"
    assert captured["reasoning"] == {"effort": "medium"}
    assert captured["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
