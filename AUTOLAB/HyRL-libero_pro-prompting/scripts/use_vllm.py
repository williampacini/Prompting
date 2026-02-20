from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import gradio as gr
import requests
import tyro


@dataclass
class Args:
    """Launch a lightweight Gradio chat UI for a vLLM OpenAI-compatible server.

    Attributes:
        server_url: Full URL to the chat completions endpoint.
        model: Model name the server is hosting (passed through as-is).
        system_prompt: System instruction prepended to every conversation.
        temperature: Sampling temperature.
        top_p: Nucleus sampling probability.
        max_tokens: Maximum new tokens to generate.
        stream: Whether to stream tokens.
        api_key: Optional bearer token for the server.
        request_timeout_s: HTTP request timeout in seconds.
        title: UI title.
        server_name: Host/interface for the Gradio web app.
        server_port: Port for the Gradio web app.
        share: Whether to enable Gradio share link.
        theme: Optional Gradio theme name.
    """

    server_url: str = "http://127.0.0.1:8000/v1/chat/completions"
    model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    system_prompt: str = "You are a helpful AI assistant."
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 1024
    stream: bool = True
    api_key: str | None = None
    request_timeout_s: int = 300

    title: str = "HyRL vLLM Chat"
    server_name: str = "0.0.0.0"
    server_port: int = 7860
    share: bool = False
    theme: str | None = None  # e.g., "soft", "glass", "monochrome", "seafoam"


def _to_openai_messages(
    history: list[Any], user_message: Any, system_prompt: str
) -> list[dict[str, str]]:
    """Convert Gradio ChatInterface history into OpenAI chat messages.

    Supports both legacy tuple format and the newer messages format.
    """
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    # History may be list of dicts ({role, content}) or list of (user, assistant) tuples
    for item in history:
        if isinstance(item, dict):
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", ""))
            if role in {"system", "user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        else:
            try:
                user, assistant = item  # type: ignore[misc]
            except Exception:
                continue
            if user:
                messages.append({"role": "user", "content": str(user)})
            if assistant:
                messages.append({"role": "assistant", "content": str(assistant)})

    # Append current user message
    if isinstance(user_message, dict):
        content = str(user_message.get("content", ""))
    else:
        content = str(user_message)
    messages.append({"role": "user", "content": content})
    return messages


def _headers(api_key: str | None) -> dict[str, str]:
    """Build HTTP headers for the OpenAI-compatible server."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _stream_chat(
    *,
    server_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    stream: bool,
    api_key: str | None,
    timeout_s: int,
) -> Iterator[dict[str, str]]:
    """Yield assistant content objects for Gradio (cumulative while streaming)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "stream": bool(stream),
    }

    with requests.post(
        server_url,
        headers=_headers(api_key),
        data=json.dumps(payload),
        timeout=timeout_s,
        stream=stream,
    ) as resp:
        resp.raise_for_status()
        if stream:
            accumulated: list[str] = []
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                if raw_line.startswith("data: "):
                    data_str = raw_line[len("data: ") :].strip()
                else:
                    # Some servers may omit the prefix
                    data_str = raw_line.strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                token = delta.get("content")
                if token:
                    accumulated.append(token)
                    yield {"role": "assistant", "content": "".join(accumulated)}
        else:
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
            yield {"role": "assistant", "content": content}


def make_chat_fn(args: Args):
    """Create a Gradio-compatible streaming chat function.

    The returned function signature matches gr.ChatInterface: fn(message, history).
    """

    def chat(user_message: Any, history: list[Any]) -> Iterator[dict[str, str]]:
        messages = _to_openai_messages(history, user_message, args.system_prompt)
        yield from _stream_chat(
            server_url=args.server_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            stream=args.stream,
            api_key=args.api_key or os.getenv("OPENAI_API_KEY"),
            timeout_s=args.request_timeout_s,
        )

    return chat


def _resolve_theme(name: str | None):
    """Return a Gradio theme object for a given name, or None if unavailable."""
    if not name:
        return None
    try:
        theme_cls = getattr(gr.themes, name.strip().capitalize())
        return theme_cls()
    except Exception:
        return None


def launch(args: Args) -> None:
    """Launch the Gradio chat UI."""
    chat_fn = make_chat_fn(args)

    description = (
        f"Model: {args.model}\n\n"
        f"Endpoint: {args.server_url}\n\n"
        "This UI streams from a vLLM OpenAI-compatible server."
    )

    theme_obj = _resolve_theme(args.theme)

    demo = gr.ChatInterface(
        fn=chat_fn,
        title=args.title,
        description=description,
        multimodal=False,
        theme=theme_obj,
        type="messages",
    )
    demo.queue()
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)


def main(args: Args) -> None:
    launch(args)


if __name__ == "__main__":
    main(tyro.cli(Args))
