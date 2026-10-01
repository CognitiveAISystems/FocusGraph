"""FindingDory selected-frame prompt, parser and relaxed group score."""

from __future__ import annotations

import json
import re
from typing import Any


SYSTEM_PROMPT = """You are an expert and intelligent question answering agent. You will be given frames from a video that was collected by a robot yesterday while navigating around a house and picking and placing objects.
Your job is to help the robot complete a task today by looking at the frames and selecting the frame indices that the robot should move to.
Make sure your response is all within JSON.
Note: the robot uses a magic grasp action to pick up an object, where a gripper goes close to the object and the object gets magically picked up."""


def messages(question: str, indices: list[int], images: list[Any]) -> list[dict[str, Any]]:
    if len(indices) != len(images):
        raise ValueError("each selected index needs one image")
    content: list[dict[str, Any]] = [{"type": "text", "text": SYSTEM_PROMPT}]
    for index, image in zip(indices, images):
        content.extend([{"type": "text", "text": f"Frame [{index}]"},
                        {"type": "image", "image": image}])
    content.append({"type": "text", "text": (
        "\nHere is a question about the video:\n"
        f"Question: {question}\n"
        "Use the following JSON format for the answer:\n"
        '{"frame_indices": [[frame1, frame2, frame3]], '
        '"explanation": ["detailed explanation"]}')})
    return [{"role": "user", "content": content}]


def parse_response(text: str) -> tuple[list[list[int]], dict[str, Any] | None]:
    cleaned = re.sub(r"^.*?assistant\s*", "", text.strip(), flags=re.DOTALL | re.IGNORECASE)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            value, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        groups = value.get("frame_indices")
        if isinstance(groups, list) and all(isinstance(index, (int, float)) for index in groups):
            return [[int(index) for index in groups]], value
        if isinstance(groups, list) and all(isinstance(group, list) for group in groups):
            try:
                return [[int(index) for index in group] for group in groups], value
            except (TypeError, ValueError):
                pass
    return [], None


def relaxed_match(prediction: list[list[int]], target: list[list[int]]) -> float:
    if len(prediction) != len(target) or not prediction:
        return 0.0
    product = 1.0
    for predicted_group, target_group in zip(prediction, target):
        if not predicted_group:
            return 0.0
        target_set = set(target_group)
        product *= sum(index in target_set for index in predicted_group) / len(predicted_group)
    return product
