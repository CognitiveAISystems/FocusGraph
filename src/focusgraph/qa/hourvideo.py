"""HourVideo timestamped image and five-option prompt construction."""

from __future__ import annotations

import re
import json
from pathlib import Path
from typing import Any


IMAGE_TASKS = {"navigation/room_to_room_image", "navigation/object_retrieval_image",
               "reasoning/spatial/layout"}


def timestamp_text(index: int, fps: float = 0.5) -> str:
    if index < 0 or fps <= 0:
        raise ValueError("invalid frame index or FPS")
    seconds = round(index / fps)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds_remainder = divmod(remainder, 60)
    return (f"Video frame at {hours:02d}:{minutes:02d}:{seconds_remainder:02d} "
            f"({seconds} seconds from the start):")


def content(row: dict[str, Any], selected_frames: list[int], frame_dir: Path,
            option_images_dir: Path, instruction_prompt: str,
            *, fps: float = 0.5, predictive_cutoff_sec: float | None = None,
            decoded_frames: dict[int, Any] | None = None) -> list[dict]:
    if row.get("task") == "reasoning/predictive" and predictive_cutoff_sec is not None:
        selected_frames = [index for index in selected_frames if index / fps <= predictive_cutoff_sec]
    parts: list[dict] = [{"type": "text", "text": (
        "The following are selected frames from the source video, sampled at irregular times. "
        "Each video frame is preceded by its original timestamp. Use these timestamps for temporal "
        "reasoning; adjacent frames need not be consecutive in time.")}]
    for index in selected_frames:
        frame = frame_dir / f"frame_{index:06d}.jpg"
        if decoded_frames is not None:
            image = decoded_frames[index]
        elif frame.is_file():
            image = frame
        else:
            raise FileNotFoundError(frame)
        parts.extend([{"type": "text", "text": timestamp_text(index, fps)},
                      {"type": "image", "image": image}])
    task = row["task"]
    if task in IMAGE_TASKS:
        parts.append({"type": "text", "text": f"{instruction_prompt}\nQuestion: {row['question']}\nOptions below: A: "})
        for option in range(1, 6):
            path = option_images_dir / row[f"answer_{option}"]
            if not path.is_file():
                raise FileNotFoundError(path)
            parts.append({"type": "image", "image": path})
            if option < 5:
                parts.append({"type": "text", "text": f" {chr(65 + option)}: "})
    elif task == "reasoning/predictive":
        parts.append({"type": "text", "text": (
            f"{instruction_prompt}\nHERE ARE THE MCQ TESTS:"
            f"Question: {row['question']}\nAnswers:\n{row['mcq_test']}\n")})
    else:
        parts.append({"type": "text", "text": (
            f"{instruction_prompt}\n##THE MCQ TEST IS:\n"
            f"Question: {row['question']}\nAnswers:\n{row['mcq_test']}")})
    return parts


def letterbox_images(parts: list[dict], size: tuple[int, int] = (512, 384)) -> list[dict]:
    """Apply the same resize to every video frame and answer-option image."""
    from PIL import Image, ImageOps

    result = []
    for part in parts:
        updated = dict(part)
        if updated["type"] == "image":
            source = updated["image"]
            if isinstance(source, Image.Image):
                image = source.convert("RGB")
            else:
                with Image.open(source) as opened:
                    image = opened.convert("RGB")
            fitted = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
            image = Image.new("RGB", size, (0, 0, 0))
            image.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
            updated["image"] = image
        result.append(updated)
    return result


def parse_option(text: str) -> str | None:
    """Match the reference HourVideo parser, including its malformed-output behavior."""
    cleaned = re.sub(r"},\s*", "}, ", text.replace("json", "").replace("`", ""))
    cleaned = f"[{cleaned}]"
    combined = []
    block = ""
    for line in cleaned.splitlines(keepends=True):
        line = re.sub(r"}\s+{", "},\n{", line)
        if line.strip():
            block += line
        elif block:
            try:
                combined.extend(json.loads(block.strip("`").replace("json", "").replace("\n", "")))
            except (json.JSONDecodeError, TypeError):
                pass
            block = ""
    if block:
        try:
            combined.extend(json.loads(block.strip("`").replace("json", "").replace("\n", "")))
        except (json.JSONDecodeError, TypeError):
            pass
    try:
        answer = combined[0][0].get("YOUR_ANSWER", "")
    except (IndexError, TypeError, AttributeError):
        answer = ""
    match = re.match(r"^[A-Za-z]", answer)
    return match.group(0) if match else None
