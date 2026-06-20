"""
OpenAI-compatible API server for ROCm-LLM-Forge.
"""

import json
import time
import uuid
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class ChatCompletionRequest:
    model: str
    messages: List[ChatMessage]
    max_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    stream: bool = False
    stop: Optional[List[str]] = None


@dataclass
class ChatCompletionResponse:
    id: str
    object: str = "chat.completion"
    created: int = field(default_factory=lambda: int(time.time()))
    model: str = ""
    choices: List[Dict] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)


def create_app(engine=None, host: str = "0.0.0.0", port: int = 8000):
    """
    Create an OpenAI-compatible API server.
    
    Usage:
        app = create_app(engine=my_engine)
        app.run(host="0.0.0.0", port=8000)
    """
    try:
        from flask import Flask, request, jsonify, Response
    except ImportError:
        from fastapi import FastAPI, Request
        from fastapi.responses import StreamingResponse
        return _create_fastapi_app(engine)
    
    app = Flask(__name__)
    app.engine = engine

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        data = request.json
        messages = [
            ChatMessage(role=m["role"], content=m["content"])
            for m in data.get("messages", [])
        ]
        
        # Convert chat messages to prompt
        prompt = _messages_to_prompt(messages)
        
        response = app.engine.generate(
            prompt=prompt,
            max_tokens=data.get("max_tokens", 512),
            temperature=data.get("temperature", 1.0),
            top_p=data.get("top_p", 1.0),
            stop=data.get("stop"),
        )
        
        result = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": data.get("model", "rocm-llm-forge"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response.text,
                    },
                    "finish_reason": response.finish_reason,
                }
            ],
            "usage": response.usage,
        }
        
        return jsonify(result)

    @app.route("/v1/models", methods=["GET"])
    def list_models():
        return jsonify({
            "object": "list",
            "data": [
                {
                    "id": app.engine.config.model.split("/")[-1].lower(),
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "rocm-llm-forge",
                }
            ],
        })

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "engine": "rocm-llm-forge",
            "model": app.engine.config.model if app.engine else None,
        })

    return app


def _create_fastapi_app(engine):
    """Create FastAPI app as alternative."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    
    app = FastAPI(title="ROCm-LLM-Forge API")
    app.engine = engine

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        data = await request.json()
        messages = data.get("messages", [])
        prompt = _messages_to_prompt([
            ChatMessage(role=m["role"], content=m["content"])
            for m in messages
        ])
        
        response = engine.generate(
            prompt=prompt,
            max_tokens=data.get("max_tokens", 512),
            temperature=data.get("temperature", 1.0),
        )
        
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": data.get("model", "rocm-llm-forge"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": response.text},
                "finish_reason": "stop",
            }],
            "usage": response.usage,
        }

    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "rocm-llm-forge"}

    return app


def _messages_to_prompt(messages: List[ChatMessage]) -> str:
    """Convert chat messages to a single prompt string."""
    parts = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"<|system|>\n{msg.content}\n")
        elif msg.role == "user":
            parts.append(f"<|user|>\n{msg.content}\n")
        elif msg.role == "assistant":
            parts.append(f"<|assistant|>\n{msg.content}\n")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def serve(
    model: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    gpu_ids: Optional[List[int]] = None,
    tensor_parallel: int = 1,
    dtype: str = "fp16",
):
    """Start the ROCm-LLM-Forge API server."""
    from .engine import ROCmLLMEngine, InferenceConfig
    
    config = InferenceConfig(
        model=model,
        gpu_ids=gpu_ids or [0],
        dtype=dtype,
        tensor_parallel_size=tensor_parallel,
    )
    
    engine = ROCmLLMEngine(config=config)
    engine.initialize()
    
    app = create_app(engine=engine)
    
    logger.info(f"Starting ROCm-LLM-Forge API server on {host}:{port}")
    logger.info(f"Model: {model}")
    logger.info(f"GPUs: {gpu_ids or [0]}")
    
    if hasattr(app, "run"):
        app.run(host=host, port=port, debug=False)
    else:
        import uvicorn
        uvicorn.run(app, host=host, port=port)
