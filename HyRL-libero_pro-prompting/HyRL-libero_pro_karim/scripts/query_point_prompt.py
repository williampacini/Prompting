from __future__ import annotations

import base64
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import requests
import tyro
from PIL import Image


@dataclass
class Args:
    """Query a vLLM vision model for point annotations and visualize them.

    Attributes:
        image_path: Local image to send to the server.
        query: Natural language description of the object to locate.
        output_path: Optional destination for the annotated image; defaults to
            `<image>_points.png`.
        server_url: OpenAI-compatible /v1/chat/completions endpoint.
        model: Model identifier served by vLLM.
        system_prompt: Optional instruction injected ahead of the user prompt.
        temperature: Sampling temperature.
        top_p: Nucleus sampling probability.
        max_tokens: Maximum new tokens to generate.
        seed: Optional deterministic seed (if the backend respects it).
        request_timeout_s: HTTP timeout for the inference call.
        api_key: Optional bearer token for the server (falls back to
            OPENAI_API_KEY if omitted).
    """

    image_path: Path
    query: str
    output_path: Path | None = None
    server_url: str = "http://127.0.0.1:8111/v1/chat/completions"
    model: str = "Qwen/Qwen3-VL-30B-A3B-Instruct"
    system_prompt: str = (
        "You are a precise visual grounding assistant. "
        "Given an image, you must respond with <points> tags where each "
        "point contains normalized coordinates x and y in [0,1000]. "
        "Keep answers terse and avoid extra commentary."
    )
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 512
    seed: int | None = None
    request_timeout_s: int = 120
    api_key: str | None = None


def _encode_image(image: Image.Image) -> str:
    """Return a data URL for the provided image."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _user_prompt(query: str) -> str:
    """Build the grounding prompt."""
    return (
        f"Point to the {query.strip()} in the image. "
        'Respond with exactly one <points> tag containing a <point x=".." y=".."> '
        "where x and y are normalized percentages between 0 and 1000 relative to the image "
        'width/height. Example: <points><point x="42.0" y="18.5" /></points>. '
        "If you absolutely must provide pixel coordinates, clearly mark them as such."
    )


def _headers(api_key: str | None) -> dict[str, str]:
    """Return HTTP headers for the OpenAI-compatible endpoint."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _call_vllm(args: Args, messages: list[dict[str, Any]]) -> str:
    """Send the chat completion request and return assistant text."""
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_tokens": int(args.max_tokens),
    }
    if args.seed is not None:
        payload["seed"] = int(args.seed)

    resp = requests.post(
        args.server_url,
        headers=_headers(args.api_key or os.getenv("OPENAI_API_KEY")),
        json=payload,
        timeout=args.request_timeout_s,
    )
    resp.raise_for_status()
    body = resp.json()

    choice = body["choices"][0]["message"]["content"]
    if isinstance(choice, list):
        text = "".join(
            part.get("text", "")
            for part in choice
            if isinstance(part, dict) and part.get("type") == "text"
        )
    else:
        text = str(choice)
    return text.strip()


def _parse_points(text: str) -> list[tuple[float, float]]:
    """Parse point coordinates from model text output."""
    point_tags = re.findall(r"<point\b[^>]*>", text, flags=re.IGNORECASE)
    points: list[tuple[float, float]] = []
    for tag in point_tags:
        mx = re.search(r"\bx\s*=\s*['\"]([0-9]*\.?[0-9]+)['\"]", tag, flags=re.IGNORECASE)
        my = re.search(r"\by\s*=\s*['\"]([0-9]*\.?[0-9]+)['\"]", tag, flags=re.IGNORECASE)
        if mx and my:
            points.append((float(mx.group(1)), float(my.group(1))))

    if points:
        return [(x, y) for x, y in points if x >= 0.0 and y >= 0.0]

    tag_match = re.search(r"<points\b[^>]*>", text, flags=re.IGNORECASE)
    if tag_match:
        source = tag_match.group(0)
        xs = {
            int(i): float(v)
            for i, v in re.findall(r"x(\d+)\s*=\s*['\"]([0-9]*\.?[0-9]+)['\"]", source)
        }
        ys = {
            int(i): float(v)
            for i, v in re.findall(r"y(\d+)\s*=\s*['\"]([0-9]*\.?[0-9]+)['\"]", source)
        }
        idxs = sorted(set(xs) & set(ys))
        legacy_pts = [(xs[i], ys[i]) for i in idxs]
        return [(x, y) for x, y in legacy_pts if x >= 0.0 and y >= 0.0]

    pairs = re.findall(r"([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)", text)
    cleaned: list[tuple[float, float]] = []
    for x_str, y_str in pairs:
        x_val = float(x_str)
        y_val = float(y_str)
        if x_val >= 0.0 and y_val >= 0.0:
            cleaned.append((x_val, y_val))
    return cleaned


def _overlay_and_save(
    image: Image.Image, points: list[tuple[float, float]], save_path: Path
) -> None:
    """Overlay predicted points with pixel-space labels and write the file."""
    if not points:
        return
    width, height = image.size
    raw_xs = [x for x, _ in points]
    raw_ys = [y for _, y in points]
    is_normalized = raw_xs and raw_ys and max(max(raw_xs), max(raw_ys)) <= 1000
    if is_normalized:
        xs = [x / 1000 * width for x in raw_xs]
        ys = [y / 1000 * height for y in raw_ys]
    else:
        xs = raw_xs
        ys = raw_ys

    fig, ax = plt.subplots()
    ax.imshow(image)
    ax.scatter(xs, ys, s=70, c="red", edgecolors="white", linewidths=1.5, zorder=3)
    pixel_pairs = list(zip(xs, ys, strict=True))
    if is_normalized:
        labels = [f"{x:.1f}, {y:.1f}" for x, y in zip(raw_xs, raw_ys, strict=True)]
    else:
        labels = [
            f"({int(round(x))}, {int(round(y))})" for x, y in zip(raw_xs, raw_ys, strict=True)
        ]

    for (x_px, y_px), label in zip(pixel_pairs, labels, strict=True):
        ax.text(
            x_px + 3,
            y_px + 3,
            label,
            color="yellow",
            fontsize=9,
            weight="bold",
            zorder=4,
        )
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    fig.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def run(args: Args) -> None:
    """Main entry point for CLI usage."""
    image = Image.open(args.image_path).convert("RGB")
    data_url = _encode_image(image)

    messages: list[dict[str, Any]] = []
    if args.system_prompt.strip():
        messages.append({"role": "system", "content": args.system_prompt.strip()})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _user_prompt(args.query)},
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                },
            ],
        }
    )

    print(f"Sending request to {args.server_url}...")
    assistant_text = _call_vllm(args, messages)
    print("Model output:")
    print(assistant_text)

    points = _parse_points(assistant_text)
    if not points:
        print("No <point> coordinates detected; skipping visualization.")
        return

    save_path = args.output_path or args.image_path.with_name(f"{args.image_path.stem}_points.png")
    _overlay_and_save(image, points, save_path)
    print(f"Labeled image saved to {save_path}")


def main(args: Args) -> None:
    run(args)


if __name__ == "__main__":
    main(tyro.cli(Args))
