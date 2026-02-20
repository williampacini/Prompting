from typing import List, Literal, Optional, Union

import tyro
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, Field


class ImageUrl(BaseModel):
    url: str


class ContentItem(BaseModel):
    type: Literal["text", "image_url"]
    text: str | None = None
    image_url: ImageUrl | None = None


class Message(BaseModel):
    role: str
    content: str | list[ContentItem] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "azure/openai/gpt-5.1"
    messages: list[Message]
    temperature: float | None = 0.2
    max_tokens: int | None = 256
    stream: bool = False
    top_p: float | None | None = None
    reasoning_effort: str | None = None
    max_completion_tokens: int | None = None


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionResponseChoice]


def create_app(api_key: str, base_url: str, async_client: bool = True) -> FastAPI:
    if async_client:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    else:
        client = OpenAI(api_key=api_key, base_url=base_url)
    app = FastAPI(title="NV Inference Proxy", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if async_client:

        @app.post("/chat/completions", response_model=ChatCompletionResponse)
        async def chat_completions(request: ChatCompletionRequest):
            try:
                client_kwargs = request.model_dump(exclude_none=True)

                # Ensure stream is False (proxy limitation for now)
                client_kwargs["stream"] = False

                response = await client.chat.completions.create(**client_kwargs)

                # Transform response to our Pydantic model
                # We can construct the response object directly from the client response attributes
                choices = [
                    ChatCompletionResponseChoice(
                        index=c.index,
                        message=Message(role=c.message.role, content=c.message.content),
                        finish_reason=c.finish_reason,
                    )
                    for c in response.choices
                ]

                return ChatCompletionResponse(
                    id=response.id, created=response.created, model=response.model, choices=choices
                )

            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

    else:

        @app.post("/chat/completions", response_model=ChatCompletionResponse)
        def chat_completions(request: ChatCompletionRequest):
            try:
                client_kwargs = request.model_dump(exclude_none=True)

                # Ensure stream is False (proxy limitation for now)
                # client_kwargs["stream"] = False

                response = client.chat.completions.create(**client_kwargs)

                # Transform response to our Pydantic model
                # We can construct the response object directly from the client response attributes
                choices = [
                    ChatCompletionResponseChoice(
                        index=c.index,
                        message=Message(role=c.message.role, content=c.message.content),
                        finish_reason=c.finish_reason,
                    )
                    for c in response.choices
                ]

                return ChatCompletionResponse(
                    id=response.id, created=response.created, model=response.model, choices=choices
                )

            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


def main(
    api_key: str,
    host: str = "0.0.0.0",
    port: int = 8110,
    base_url: str = "https://inference-api.nvidia.com/v1/",
    async_client: bool = True,
):
    """
    Start the NV Inference Proxy Server.
    """
    app = create_app(api_key=api_key, base_url=base_url, async_client=async_client)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    tyro.cli(main)
