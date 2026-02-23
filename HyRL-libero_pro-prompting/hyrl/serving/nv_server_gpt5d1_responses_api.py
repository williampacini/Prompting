from __future__ import annotations

import time
from typing import Any, Dict, Optional

import tyro
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel, ConfigDict


class ResponsesRequest(BaseModel):
    """
    A permissive request model for the OpenAI Responses API.

    This proxy allows extra fields so callers can send the full OpenAI
    request schema without us mirroring it perfectly.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    model: str = "openai/openai/gpt-5.1-codex"
    input: Any


class ResponsesResponse(BaseModel):
    """
    Minimal response shape.

    We return the upstream JSON verbatim (extra fields allowed).
    """

    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "response"
    created: int = int(time.time())
    model: str | None = None


def create_app(api_key: str, base_url: str) -> FastAPI:
    client = OpenAI(api_key=api_key, base_url=base_url)
    app = FastAPI(title="NV Inference Proxy (Responses API)", version="2.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _responses_create(request: ResponsesRequest) -> dict[str, Any]:
        client_kwargs = request.model_dump(exclude_none=True)

        response = client.responses.create(**client_kwargs)

        payload: dict[str, Any] = response.model_dump()
        output_text = getattr(response, "output_text", None)
        if output_text is not None and "output_text" not in payload:
            payload["output_text"] = output_text

        return payload

    # OpenAI clients commonly call `/v1/responses` when base_url ends with `/v1`.
    @app.post("/responses", response_model=ResponsesResponse)
    def responses(request: ResponsesRequest):
        try:
            return _responses_create(request)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/v1/responses", response_model=ResponsesResponse)
    def v1_responses(request: ResponsesRequest):
        try:
            return _responses_create(request)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


def main(
    api_key: str,
    host: str = "0.0.0.0",
    port: int = 8009,
    base_url: str = "https://inference-api.nvidia.com/v1/",
):
    """
    Start the NV Inference Proxy Server.
    """
    app = create_app(api_key=api_key, base_url=base_url)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    tyro.cli(main)
