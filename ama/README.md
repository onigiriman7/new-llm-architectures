# AMA — Asynchronous Multimodal Architecture
## Parallel MLP Microservice Implementation (Phase 2 & 5)

> **What is in this repo so far:** `orchestrator/main.py`, `router/main.py`,
> `shared/base_mlp_service.py`, `docker-compose.yml` and a test dashboard
> (`ama_test_dashboard.html`). The files `shared/schema.py`, `mlp_text/`, `mlp_numeric/`, the
> Dockerfiles and `requirements.txt` described below are not committed yet, so the services
> will not start from this folder alone.

---

## Services

| Port | Service | Role |
|------|---------|------|
| 8000 | `router` | Operator gate — controls which MLPs are active |
| 8001 | `mlp_text` | Text domain MLP (PyTorch, 55k params) |
| 8002 | `mlp_numeric` | Numeric domain MLP (PyTorch, 55k params) |
| 8080 | `orchestrator` | Parallel dispatch + merge |

---

## Quick Start

### With Docker (recommended)
```bash
docker-compose up --build
```

### Without Docker
```bash
pip install -r requirements.txt

# Start each service in a separate terminal
python router/main.py          # port 8000
python mlp_text/main.py        # port 8001
python mlp_numeric/main.py     # port 8002
python orchestrator/main.py    # port 8080
```

---

## Usage

### Inference
```bash
curl -X POST http://localhost:8080/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "compute the attention score for this sequence"}'
```

Response:
```json
{
  "request_id": "a3f1b2c4",
  "prompt": "compute the attention score for this sequence",
  "results": [
    {
      "domain": "text",
      "output": "compute output token sequence",
      "tokens": [12, 30, 55, 38, 77],
      "gate_weight": 1.0,
      "latency_ms": 3.2
    },
    {
      "domain": "numeric",
      "output": "0.85 127 0.00 int16 64",
      "tokens": [247, 194, 0, 299, 128],
      "gate_weight": 1.0,
      "latency_ms": 1.1
    }
  ],
  "total_latency_ms": 18.4,
  "active_mlps": ["text", "numeric"]
}
```

### Latency test (shows parallelism benefit)
```bash
curl http://localhost:8080/latency-test
```

### Operator gate — disable an MLP at runtime
```bash
# Toggle numeric MLP off
curl -X POST http://localhost:8000/toggle/numeric

# Set gate weight (0.0 to 1.0)
curl -X POST http://localhost:8000/gate/text/0.7

# Check current config
curl http://localhost:8000/active
```

---

## Adding a new MLP domain

1. Create `mlp_control/main.py`:
```python
from shared.base_mlp_service import build_mlp_app
import uvicorn

CONTROL_VOCAB = ["0", "64", "128", "192", "255", "PWM_HIGH", "PWM_LOW", ...]

app = build_mlp_app(
    domain="control",
    vocab=CONTROL_VOCAB,
    input_dim=128,
    hidden_dim=64,    # small — restricted vocab needs less capacity
    port=8003,
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003)
```

2. Register it with the router:
```bash
curl -X POST http://localhost:8000/config \
  -H "Content-Type: application/json" \
  -d '{
    "mlps": [
      {"name": "text",    "url": "http://localhost:8001", "enabled": true,  "gate_weight": 1.0},
      {"name": "numeric", "url": "http://localhost:8002", "enabled": true,  "gate_weight": 1.0},
      {"name": "control", "url": "http://localhost:8003", "enabled": true,  "gate_weight": 1.0}
    ]
  }'
```

That's it — the orchestrator picks it up automatically on the next request.

---

## Project Structure

```
ama/
├── shared/
│   ├── schema.py            # Pydantic models shared by all services
│   └── base_mlp_service.py  # FastAPI app factory — one MLP service template
├── router/
│   └── main.py              # Operator gate config service
├── mlp_text/
│   └── main.py              # Text domain MLP (port 8001)
├── mlp_numeric/
│   └── main.py              # Numeric domain MLP (port 8002)
├── orchestrator/
│   └── main.py              # Parallel dispatch + merge (port 8080)
├── docker-compose.yml
└── requirements.txt
```

---

## Next Steps (from design doc)

- **Phase 3**: Replace operator gate weights with a learned router (W_router trained with L_gate + L_balance)
- **Phase 4**: Add Memory State (f_compress + cross-attention read at embedding stage)
- **Replace encode_prompt()** in `base_mlp_service.py` with a real tokenizer + embedding lookup
- **Add weights**: train each MLP on domain-specific data and save to `mlp_text/weights.pt`, `mlp_numeric/weights.pt`
