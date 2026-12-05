"""
Router service — manages the operator gate config.

GET  /config          → full config (all MLPs)
POST /config          → update config (enable/disable MLPs, change weights)
GET  /active          → only enabled MLPs (what orchestrator calls before dispatch)
POST /toggle/{name}   → flip a single MLP on or off

This is the operator hard-gate from the design doc:
    g_m = G_op[m] * g_soft[m]
Here G_op is what you control through this service.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from fastapi import FastAPI, HTTPException
from shared.schema import MLPConfig, RouterConfig, ActiveMLPList
import json, os

app = FastAPI(title="AMA Router", version="0.1.0")

# ── Default config — edit this or POST /config to change at runtime ───────────
DEFAULT_CONFIG = RouterConfig(mlps=[
    MLPConfig(name="text",    url="http://localhost:8001", enabled=True,  gate_weight=1.0),
    MLPConfig(name="numeric", url="http://localhost:8002", enabled=True,  gate_weight=1.0),
])

# In-memory config state (in production, persist to disk or a config store)
_config: RouterConfig = DEFAULT_CONFIG.model_copy(deep=True)


@app.get("/config", response_model=RouterConfig)
def get_config():
    """Return the full MLP config including disabled MLPs."""
    return _config


@app.post("/config", response_model=RouterConfig)
def set_config(new_config: RouterConfig):
    """Replace the entire config. Used for bulk updates."""
    global _config
    _config = new_config
    return _config


@app.get("/active", response_model=ActiveMLPList)
def get_active():
    """Return only enabled MLPs. Orchestrator calls this before each dispatch."""
    active = [m for m in _config.mlps if m.enabled]
    return ActiveMLPList(active=active)


@app.post("/toggle/{name}", response_model=MLPConfig)
def toggle_mlp(name: str):
    """Flip a single MLP on or off by name."""
    for mlp in _config.mlps:
        if mlp.name == name:
            mlp.enabled = not mlp.enabled
            return mlp
    raise HTTPException(status_code=404, detail=f"MLP '{name}' not found in config")


@app.post("/gate/{name}/{weight}", response_model=MLPConfig)
def set_gate_weight(name: str, weight: float):
    """Set the operator gate weight for a specific MLP (0.0 to 1.0)."""
    if not 0.0 <= weight <= 1.0:
        raise HTTPException(status_code=400, detail="Gate weight must be between 0.0 and 1.0")
    for mlp in _config.mlps:
        if mlp.name == name:
            mlp.gate_weight = weight
            return mlp
    raise HTTPException(status_code=404, detail=f"MLP '{name}' not found in config")


@app.get("/health")
def health():
    return {"status": "ok", "service": "router"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
