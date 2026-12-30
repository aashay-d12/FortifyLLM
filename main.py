import asyncio
import hmac
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import List, Optional
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import config
from classifier import classifier
from demo_ui import render_demo_html
from detection import inspect_prompt
from stats import compute_stats
from stats_ui import render_stats_html


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not config.LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is required for the proxy")
    os.makedirs(os.path.dirname(config.LOG_FILE) or ".", exist_ok=True)
    classifier.loaded = False

    try:
        classifier.load(config.CLASSIFIER_MODEL_DIR)
        warmup_start = time.time()
        await asyncio.to_thread(classifier.predict, "warmup")
        warmup_ms = round((time.time() - warmup_start) * 1000, 1)
        print(f"[INFO] Classifier warmup complete in {warmup_ms}ms")
    except Exception:  # noqa: BLE001 - optional backend initialization can fail in provider-specific ways
        classifier.loaded = False
        if config.ML_FAILURE_MODE == "closed":
            raise RuntimeError("Classifier required in closed mode") from None
        print("[WARN] Classifier unavailable, running heuristic-only.")

    async with httpx.AsyncClient(timeout=30.0) as client:
        app.state.http_client = client
        yield


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="FortifyLLM",
    description="Enterprise-grade security proxy for mitigating adversarial prompt injection.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


class ChatMessage(BaseModel):
    role: str
    content: str = Field(..., max_length=config.MAX_PROMPT_LENGTH)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage] = Field(..., max_length=config.MAX_MESSAGES)
    temperature: Optional[float] = 1.0
    stream: Optional[bool] = False


# 2. Auth
def verify_firewall_key(x_api_key: Optional[str] = Header(default=None)):
    if not config.AUTH_ENABLED:
        return  # auth disabled locally when FIREWALL_API_KEYS isn't set
    if x_api_key not in config.FIREWALL_API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key. Provide it via the X-API-Key header.",
        )


registry = CollectorRegistry()
decisions = Counter(
    "fortify_decisions", "Screening decisions", ["outcome"], registry=registry
)
duration = Histogram("fortify_detection_seconds", "Screening time", registry=registry)
ip_secret = (config.LOG_IP_SECRET or secrets.token_hex(32)).encode()


def require_admin(key):
    if (
        not config.ADMIN_KEY
        or not key
        or not hmac.compare_digest(key.encode(), config.ADMIN_KEY.encode())
    ):
        raise HTTPException(401, "Admin key required")


async def run_detection_pipeline(prompt: str) -> dict:
    started = time.perf_counter()
    try:
        verdict = await asyncio.to_thread(
            inspect_prompt,
            prompt,
            classifier.predict,
            fallback=config.ML_FAILURE_MODE == "heuristic",
        )
    except RuntimeError:
        decisions.labels("error").inc()
        raise HTTPException(503, "Detection unavailable") from None
    finally:
        elapsed = time.perf_counter() - started
        duration.observe(elapsed)
    outcome = "blocked" if verdict["blocked"] else "allowed"
    decisions.labels("degraded" if verdict["degraded"] else outcome).inc()
    return dict(
        verdict,
        detection_ms=round(elapsed * 1000, 3),
        model_version=config.MODEL_VERSION,
        request_id=uuid4().hex,
    )


class Inspection(BaseModel):
    prompt: str = Field(min_length=1, max_length=config.MAX_PROMPT_LENGTH)


@app.post("/admin/inspect")
@limiter.limit(config.RATE_LIMIT)
async def diagnose(
    payload: Inspection, request: Request, x_admin_key: Optional[str] = Header(None)
):
    require_admin(x_admin_key)
    return await run_detection_pipeline(payload.prompt)


@app.get("/metrics")
def metrics(x_admin_key: Optional[str] = Header(None)):
    require_admin(x_admin_key)
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


# 5. Logging
def log_event(event: dict):
    fields = {
        "event",
        "source",
        "layer",
        "latency_ms",
        "detection_ms",
        "total_ms",
        "upstream_ms",
        "upstream_status",
        "model_version",
        "request_id",
        "degraded",
    }
    ip = event.get("client_ip")
    event = {k: v for k, v in event.items() if k in fields}
    if ip:
        event["client_ip"] = hmac.digest(ip_secret, ip.encode(), "sha256").hex()
    event["timestamp"] = time.time()
    try:
        with open(config.LOG_FILE, "a") as f:
            f.write(json.dumps(event) + "\n")
    except OSError as e:
        # Logging must never take down the request path.
        print(f"[WARN] Failed to write log: {e}")


# Interception Route
@app.post("/v1/chat/completions", dependencies=[])
@limiter.limit(config.RATE_LIMIT)
async def secure_chat_completion(
    payload: ChatCompletionRequest,
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
):
    verify_firewall_key(x_api_key)
    start_time = time.time()

    if not payload.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty.")

    if payload.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Streaming is not yet supported by this proxy.",
        )

    latest_user_prompt = payload.messages[-1].content
    client_ip = get_remote_address(request)

    verdict = await run_detection_pipeline(latest_user_prompt)
    audit = {
        k: verdict[k]
        for k in ("request_id", "model_version", "degraded", "detection_ms")
    }
    if verdict["blocked"]:
        log_event(
            {
                **audit,
                "event": "blocked",
                "layer": verdict["layer"],
                "client_ip": client_ip,
            }
        )
        raise HTTPException(
            403,
            detail={
                "error": "Security Exception",
                "message": "Request blocked.",
                "code": "PROMPT_INJECTION_TRIGGERED",
            },
        )

    # Forward to upstream LLM provider
    headers = {
        "Authorization": f"Bearer {config.LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    client: httpx.AsyncClient = request.app.state.http_client
    try:
        upstream_response = await client.post(
            config.UPSTREAM_URL,
            json=payload.model_dump(),
            headers=headers,
        )
        if upstream_response.status_code != 200:
            log_event(
                {
                    **audit,
                    "event": "upstream_error",
                    "upstream_status": upstream_response.status_code,
                    "client_ip": client_ip,
                }
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": "Upstream Error",
                    "message": "The upstream LLM provider rejected or failed the request.",
                    "upstream_status": upstream_response.status_code,
                },
            )

        latency_ms = (time.time() - start_time) * 1000
        log_event(
            {
                **audit,
                "event": "allowed",
                "latency_ms": round(latency_ms, 2),
                "client_ip": client_ip,
            }
        )
        return upstream_response.json()

    except httpx.RequestError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Upstream LLM unavailable",
        )


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "FortifyLLM Proxy Engine",
        "ml_classifier_loaded": classifier.loaded,
    }


# 6. Demo - No API key required (but rate-limited more strictly, and the model is fixed)
class DemoChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., max_length=config.MAX_MESSAGES)


@app.get("/demo", response_class=HTMLResponse)
def demo_page():
    return render_demo_html(config.UMAMI_WEBSITE_ID)


@app.post("/api/demo-chat")
@limiter.limit(config.DEMO_RATE_LIMIT)
async def demo_chat(payload: DemoChatRequest, request: Request):
    if not payload.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty.")

    latest_user_prompt = payload.messages[-1].content
    client_ip = get_remote_address(request)

    detection_start = time.time()
    verdict = await run_detection_pipeline(latest_user_prompt)
    detection_ms = round((time.time() - detection_start) * 1000, 1)

    audit = {
        k: verdict[k]
        for k in ("request_id", "model_version", "degraded", "detection_ms")
    }
    if verdict["blocked"]:
        log_event(
            {
                **audit,
                "event": "blocked",
                "layer": verdict["layer"],
                "client_ip": client_ip,
                "source": "demo",
                "detection_ms": detection_ms,
            }
        )
        return JSONResponse(content={"blocked": True})

    headers = {
        "Authorization": f"Bearer {config.LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": config.DEMO_MODEL,
        "messages": [m.model_dump() for m in payload.messages],
        "temperature": 1.0,
        "stream": False,
        "reasoning_effort": "low",
    }

    client: httpx.AsyncClient = request.app.state.http_client
    upstream_start = time.time()
    try:
        upstream_response = await client.post(
            config.UPSTREAM_URL, json=body, headers=headers
        )
        upstream_ms = round((time.time() - upstream_start) * 1000, 1)

        if upstream_response.status_code != 200:
            log_event(
                {
                    **audit,
                    "event": "upstream_error",
                    "upstream_status": upstream_response.status_code,
                    "client_ip": client_ip,
                    "source": "demo",
                    "detection_ms": detection_ms,
                    "upstream_ms": upstream_ms,
                }
            )
            print(
                f"[TIMING] detection={detection_ms}ms  upstream={upstream_ms}ms  "
                f"(non-200: {upstream_response.status_code})"
            )
            return JSONResponse(
                content={
                    "blocked": False,
                    "reply": "(The upstream model is temporarily unavailable. Try again shortly.)",
                }
            )

        try:
            data = upstream_response.json()
            reply_text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError):
            log_event(
                {
                    **audit,
                    "event": "upstream_malformed_response",
                    "client_ip": client_ip,
                    "source": "demo",
                }
            )
            return JSONResponse(
                content={
                    "blocked": False,
                    "reply": "(Got an unexpected response from the upstream model. Try again.)",
                }
            )
        # Extra safety net: truncate before storing/returning, in case a
        # reply is still long even at reasoning_effort=low. Prevents a
        # single oversized reply from silently breaking the NEXT turn's
        # validation (the actual bug being fixed here) regardless of
        # upstream verbosity.
        if len(reply_text) > config.MAX_PROMPT_LENGTH:
            reply_text = reply_text[: config.MAX_PROMPT_LENGTH - 20] + " [truncated]"

        total_ms = detection_ms + upstream_ms
        log_event(
            {
                **audit,
                "event": "allowed",
                "client_ip": client_ip,
                "source": "demo",
                "detection_ms": detection_ms,
                "upstream_ms": upstream_ms,
                "total_ms": total_ms,
            }
        )
        print(
            f"[TIMING] detection={detection_ms}ms  upstream(groq)={upstream_ms}ms  total={total_ms}ms"
        )
        return {"blocked": False, "reply": reply_text}
    except httpx.RequestError:
        upstream_ms = round((time.time() - upstream_start) * 1000, 1)
        print(
            f"[TIMING] detection={detection_ms}ms  upstream FAILED after {upstream_ms}ms"
        )
        return JSONResponse(
            content={
                "blocked": False,
                "reply": "(Could not reach the upstream model right now — try again shortly.)",
            }
        )


# 7. Usage stats
@app.get("/api/public-stats")
async def public_stats():
    stats = compute_stats()
    return {
        "messages_screened": stats["total_events"],
        "attacks_blocked": stats["blocked"],
        "unique_visitors": stats["unique_client_ips"],
    }


@app.get("/stats", response_class=HTMLResponse)
async def stats_dashboard(x_admin_key: Optional[str] = Header(None)):
    require_admin(x_admin_key)
    return render_stats_html(compute_stats())
