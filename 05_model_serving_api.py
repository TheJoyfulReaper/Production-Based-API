"""
Script 5: Production Model Serving API
=======================================
Demonstrates: FastAPI, streaming responses, request validation, rate limiting,
caching, structured logging, and health checks — the glue that turns a model
into a real service.

Endpoints:
    POST /v1/generate        — synchronous generation
    POST /v1/generate/stream — Server-Sent Events (SSE) streaming
    GET  /health             — liveness/readiness probe
    GET  /metrics            — basic counters

Run:
    uvicorn 05_model_serving_api:app --host 0.0.0.0 --port 8000

Dependencies:
    pip install fastapi uvicorn pydantic anthropic
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import AsyncIterator

from anthropic import Anthropic, AsyncAnthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
)
logger = logging.getLogger("model_serving")


# ----------------------------- Request models ------------------------------ #

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=10_000)
    max_tokens: int = Field(512, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    system: str | None = None


class GenerateResponse(BaseModel):
    completion: str
    model: str
    cached: bool
    latency_ms: float


# ------------------------ Cache + rate limiter ----------------------------- #

class LRUCache:
    def __init__(self, capacity: int = 1000) -> None:
        self.capacity = capacity
        self.store: dict[str, str] = {}
        self.order: deque[str] = deque()

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def put(self, key: str, value: str) -> None:
        if key in self.store:
            return
        if len(self.order) >= self.capacity:
            self.store.pop(self.order.popleft(), None)
        self.store[key] = value
        self.order.append(key)


class TokenBucketLimiter:
    """Per-client token-bucket rate limiter."""

    def __init__(self, rate_per_min: int = 60, burst: int = 10) -> None:
        self.rate = rate_per_min / 60.0  # tokens per second
        self.burst = burst
        self.buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (burst, time.time()))

    def allow(self, client_id: str) -> bool:
        tokens, last = self.buckets[client_id]
        now = time.time()
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens < 1:
            self.buckets[client_id] = (tokens, now)
            return False
        self.buckets[client_id] = (tokens - 1, now)
        return True


# ------------------------------ App setup ---------------------------------- #

cache = LRUCache(capacity=1000)
limiter = TokenBucketLimiter(rate_per_min=60, burst=10)
metrics = {"requests": 0, "cache_hits": 0, "errors": 0}
MODEL_NAME = "claude-opus-4-7"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sync_client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    app.state.async_client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    logger.info("Service started")
    yield
    logger.info("Service shutting down")


app = FastAPI(title="LLM Serving API", version="1.0.0", lifespan=lifespan)


def _cache_key(req: GenerateRequest) -> str:
    raw = f"{req.prompt}|{req.max_tokens}|{req.temperature}|{req.system}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _check_rate_limit(request: Request) -> str:
    client_id = request.client.host if request.client else "unknown"
    if not limiter.allow(client_id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    return client_id


# ------------------------------- Endpoints --------------------------------- #

@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest, request: Request) -> GenerateResponse:
    _check_rate_limit(request)
    metrics["requests"] += 1
    start = time.time()

    key = _cache_key(req)
    if (hit := cache.get(key)) is not None:
        metrics["cache_hits"] += 1
        return GenerateResponse(
            completion=hit, model=MODEL_NAME, cached=True,
            latency_ms=(time.time() - start) * 1000,
        )

    try:
        kwargs = {
            "model": MODEL_NAME,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "messages": [{"role": "user", "content": req.prompt}],
        }
        if req.system:
            kwargs["system"] = req.system

        response = await app.state.async_client.messages.create(**kwargs)
        text = response.content[0].text
        cache.put(key, text)

        return GenerateResponse(
            completion=text, model=MODEL_NAME, cached=False,
            latency_ms=(time.time() - start) * 1000,
        )
    except Exception as e:
        metrics["errors"] += 1
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail="Generation failed")


@app.post("/v1/generate/stream")
async def generate_stream(req: GenerateRequest, request: Request) -> StreamingResponse:
    _check_rate_limit(request)
    metrics["requests"] += 1

    async def event_stream() -> AsyncIterator[str]:
        try:
            kwargs = {
                "model": MODEL_NAME,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "messages": [{"role": "user", "content": req.prompt}],
            }
            if req.system:
                kwargs["system"] = req.system

            async with app.state.async_client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    yield f"data: {text}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            metrics["errors"] += 1
            logger.error(f"Stream failed: {e}")
            yield f"data: [ERROR: {e}]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/metrics")
async def get_metrics() -> dict:
    hit_rate = metrics["cache_hits"] / metrics["requests"] if metrics["requests"] else 0.0
    return {**metrics, "cache_hit_rate": round(hit_rate, 3)}
