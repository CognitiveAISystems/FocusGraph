"""Shared selected-source-frame reader and local Qwen2.5-VL adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import base64
import io
import json
import os
import socket
import time
import urllib.error
import urllib.request

def read_frames(video: Path, indices: list[int], *, findingdory_size: bool = False) -> list[Any]:
    from PIL import Image
    import cv2

    if indices != sorted(set(indices)) or any(index < 0 for index in indices):
        raise ValueError("frame indices must be unique, sorted and nonnegative")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    images = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"cannot read source frame {index} from {video}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if findingdory_size:
                image = image.resize((180, 320), Image.Resampling.LANCZOS)
            images.append(image)
    finally:
        capture.release()
    return images


class Qwen25VL:
    """One loaded model reused across resumable QA questions."""

    def __init__(self, model_id: str, revision: str | None = None) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16,
            device_map="auto", low_cpu_mem_usage=True).eval()

    def generate(self, content: list[dict], *, max_new_tokens: int = 1024,
                 temperature: float | None = None) -> str:
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=image_inputs,
                                videos=video_inputs, padding=True,
                                return_tensors="pt").to(self.model.device)
        kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        else:
            kwargs.update({"do_sample": False, "use_cache": True})
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **kwargs)
        trimmed = [out[len(source):] for source, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)[0].strip()


class OpenRouterQA:
    """OpenRouter transport for the same FindingDory prompt and PNG images."""

    def __init__(self, model_id: str, *, endpoint: str,
                 api_key_env: str, reasoning: str = "medium") -> None:
        self.model_id = model_id
        self.endpoint = endpoint
        self.reasoning = reasoning
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise RuntimeError(f"missing {api_key_env}; no API request sent")

    def generate(self, content: list[dict], *, max_tokens: int = 8192) -> tuple[str, dict]:
        messages = [{"role": "user", "content": []}]
        for item in content:
            if item["type"] == "text":
                messages[0]["content"].append(dict(item))
            else:
                buffer = io.BytesIO()
                item["image"].save(buffer, format="PNG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                messages[0]["content"].append({"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{encoded}", "detail": "high"}})
        payload = {"model": self.model_id, "messages": messages,
                   "max_tokens": max_tokens, "reasoning": {"effort": self.reasoning},
                   "provider": {"require_parameters": True}}
        for attempt in range(6):
            request = urllib.request.Request(
                self.endpoint, data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=240) as response:
                    data = json.load(response)
                if "error" in data or not data.get("choices"):
                    raise RuntimeError("API returned no valid choice")
                choice = data["choices"][0]
                return choice["message"].get("content") or "", {
                    "usage": data.get("usage", {}), "response_model": data.get("model"),
                    "response_id": data.get("id"), "provider": data.get("provider"),
                    "finish_reason": choice.get("finish_reason")}
            except urllib.error.HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 5:
                    raise RuntimeError(f"OpenRouter HTTP {error.code}") from None
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError):
                if attempt == 5:
                    raise RuntimeError("API retry limit reached") from None
            time.sleep(min(30, 2 ** (attempt + 1)))
        raise AssertionError("unreachable retry state")
