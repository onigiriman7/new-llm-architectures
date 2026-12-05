"""
Orchestrator — receives a raw prompt and dispatches it to all active MLPs
in parallel using asyncio.gather. Waits for all, then merges results.

This is the async parallel dispatch from Phase 5 of the design doc:
    T_async = max_m(τ_m) + T_merge   (instead of Σ τ_m for sequential)

Flow:
    1. POST /infer  ← user sends prompt
    2. GET  router/active → get list of enabled MLPs and their gate weights
    3. asyncio.gather → fire all MLP /infer calls simultaneously
    4. Collect results, merge, return OrchestratorResponse
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import asyncio
import time
import uuid
import httpx

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from shared.schema import (
    MLPRequest, MLPResponse, OrchestratorResponse, ActiveMLPList, MLPConfig
)

app = FastAPI(title="AMA Orchestrator", version="0.1.0")

ROUTER_URL = os.getenv("ROUTER_URL", "http://localhost:8000")
HTTP_TIMEOUT = float(os.getenv("MLP_TIMEOUT_S", "10.0"))


# ── Inbound request to orchestrator ──────────────────────────────────────────

class PromptRequest(BaseModel):
    prompt: str
    request_id: str | None = None   # auto-generated if not provided


# ── Core parallel dispatch ────────────────────────────────────────────────────

async def call_mlp(
    client: httpx.AsyncClient,
    mlp: MLPConfig,
    req: MLPRequest,
) -> MLPResponse | None:
    """
    Send a request to a single MLP service and return its response.
    Returns None if the MLP fails, so one bad service doesn't kill the batch.
    """
    try:
        resp = await client.post(
            f"{mlp.url}/infer",
            json=req.model_dump(),
            timeout=HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        return MLPResponse(**resp.json())
    except Exception as e:
        print(f"[orchestrator] MLP '{mlp.name}' failed: {e}")
        return None


async def dispatch_parallel(
    prompt: str,
    request_id: str,
    active_mlps: list[MLPConfig],
) -> list[MLPResponse]:
    """
    Fire all MLP requests simultaneously with asyncio.gather.
    This is the key parallelism mechanism — all MLPs start at the same time,
    total wall-clock time ≈ slowest MLP, not sum of all MLPs.
    """
    async with httpx.AsyncClient() as client:
        tasks = [
            call_mlp(
                client=client,
                mlp=mlp,
                req=MLPRequest(
                    prompt=prompt,
                    request_id=request_id,
                    gate_weight=mlp.gate_weight,
                ),
            )
            for mlp in active_mlps
        ]
        # All tasks fire simultaneously here
        results = await asyncio.gather(*tasks)

    # Filter out failed MLPs (None results)
    return [r for r in results if r is not None]


async def get_active_mlps() -> list[MLPConfig]:
    """Fetch the current active MLP list from the router service."""
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(f"{ROUTER_URL}/active", timeout=3.0)
            resp.raise_for_status()
            data = ActiveMLPList(**resp.json())
            return data.active
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Router unavailable: {e}"
            )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/infer", response_model=OrchestratorResponse)
async def infer(req: PromptRequest) -> OrchestratorResponse:
    """
    Main inference endpoint. Receives a raw prompt, dispatches to all
    active MLPs in parallel, and returns merged results.
    """
    request_id = req.request_id or str(uuid.uuid4())[:8]
    t0 = time.perf_counter()

    # 1. Get active MLP list from router
    active_mlps = await get_active_mlps()
    if not active_mlps:
        raise HTTPException(status_code=503, detail="No active MLPs — enable at least one via the router.")

    # 2. Dispatch to all active MLPs in parallel
    results = await dispatch_parallel(
        prompt=req.prompt,
        request_id=request_id,
        active_mlps=active_mlps,
    )

    total_latency_ms = round((time.perf_counter() - t0) * 1000, 3)

    return OrchestratorResponse(
        request_id=request_id,
        prompt=req.prompt,
        results=results,
        total_latency_ms=total_latency_ms,
        active_mlps=[m.name for m in active_mlps],
    )


@app.get("/health")
async def health():
    """Check orchestrator is up and can reach the router."""
    router_ok = False
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{ROUTER_URL}/health", timeout=2.0)
            router_ok = r.status_code == 200
    except Exception:
        pass
    return {
        "status": "ok",
        "service": "orchestrator",
        "router_reachable": router_ok,
        "router_url": ROUTER_URL,
    }


@app.get("/latency-test")
async def latency_test():
    """
    Run a test prompt and report per-MLP latency alongside total time.
    Shows the parallelism benefit clearly:
        sequential_estimate = sum of individual latencies
        actual_parallel     = total_latency_ms (should be ≈ max, not sum)
    """
    test_prompt = "compute the attention output for this sequence"
    request_id = "latency-test"
    t0 = time.perf_counter()

    active_mlps = await get_active_mlps()
    results = await dispatch_parallel(test_prompt, request_id, active_mlps)

    total_ms = round((time.perf_counter() - t0) * 1000, 3)
    sequential_estimate = round(sum(r.latency_ms for r in results), 3)

    return {
        "prompt": test_prompt,
        "active_mlps": [r.domain for r in results],
        "per_mlp_latency_ms": {r.domain: r.latency_ms for r in results},
        "sequential_estimate_ms": sequential_estimate,
        "actual_parallel_ms": total_ms,
        "speedup_factor": round(sequential_estimate / total_ms, 2) if total_ms > 0 else None,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
