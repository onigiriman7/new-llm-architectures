"""
Base MLP service template.
Each domain MLP (text, numeric, etc.) inherits from this and overrides:
  - DOMAIN        : str   — domain name
  - VOCAB         : list  — token vocabulary for this domain
  - build_model() : nn.Module — the actual PyTorch MLP

The FastAPI app and /infer endpoint are identical across all MLPs.
Only the weights and vocab differ.
"""
import sys, os, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import torch
import torch.nn as nn
from fastapi import FastAPI
from shared.schema import MLPRequest, MLPResponse


class BaseMLP(nn.Module):
    """
    Standard two-layer feedforward MLP.
    Maps input_dim → hidden_dim → output_dim (vocab size).

    This is the per-domain expert from the design doc:
        o_m = W2_m · ReLU(W1_m · a_t + b1_m) + b2_m

    In this microservice version, the MLP also handles its own
    tokenization and decoding — it receives raw text and returns
    decoded output, hiding the embedding step inside the service.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_mlp_app(
    domain: str,
    vocab: list[str],
    input_dim: int,
    hidden_dim: int,
    port: int,
    weights_path: str | None = None,
) -> FastAPI:
    """
    Factory: builds a complete FastAPI app for one domain MLP.

    Args:
        domain      : human-readable name, e.g. "text" or "numeric"
        vocab       : list of output tokens this domain can produce
        input_dim   : embedding vector dimension coming in (matches orchestrator)
        hidden_dim  : MLP hidden layer size
        port        : for display/health only (uvicorn handles actual binding)
        weights_path: optional path to a .pt file with saved weights

    Returns a FastAPI app ready to serve on the given port.
    """
    output_dim = len(vocab)
    model = BaseMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)

    if weights_path and os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        print(f"[{domain}] Loaded weights from {weights_path}")
    else:
        print(f"[{domain}] No weights found — using random initialization")

    model.eval()

    # Simple character-level or word-level encoding for the prompt
    # In a real system this would be your modality-specific tokenizer
    def encode_prompt(text: str, dim: int) -> torch.Tensor:
        """
        Encode raw prompt text into a fixed-size float vector.
        This is a placeholder for a real tokenizer + embedding lookup.
        Uses a deterministic hash-based encoding so identical prompts
        produce identical vectors (useful for testing).
        """
        vec = torch.zeros(dim)
        for i, ch in enumerate(text[:dim]):
            vec[i % dim] += ord(ch) / 255.0
        # Normalize
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec

    def decode_tokens(token_ids: list[int]) -> str:
        """Map token IDs back to domain vocabulary strings."""
        return " ".join(vocab[tid % output_dim] for tid in token_ids)

    app = FastAPI(title=f"AMA MLP — {domain}", version="0.1.0")

    @app.post("/infer", response_model=MLPResponse)
    def infer(req: MLPRequest) -> MLPResponse:
        t0 = time.perf_counter()

        # 1. Encode prompt → fixed-size vector
        x = encode_prompt(req.prompt, input_dim).unsqueeze(0)  # (1, input_dim)

        # 2. Forward pass through MLP
        with torch.no_grad():
            logits = model(x)                          # (1, output_dim)

        # 3. Top-k sampling: pick top 5 tokens by logit score
        topk = torch.topk(logits[0], k=min(5, output_dim))
        token_ids = topk.indices.tolist()

        # 4. Decode token IDs to domain vocab strings
        output_text = decode_tokens(token_ids)

        latency_ms = (time.perf_counter() - t0) * 1000

        return MLPResponse(
            request_id=req.request_id,
            domain=domain,
            output=output_text,
            tokens=token_ids,
            gate_weight=req.gate_weight,
            latency_ms=round(latency_ms, 3),
        )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "service": f"mlp_{domain}",
            "domain": domain,
            "vocab_size": output_dim,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "param_count": sum(p.numel() for p in model.parameters()),
        }

    @app.get("/vocab")
    def get_vocab():
        """Expose the domain vocabulary — useful for debugging and inspection."""
        return {"domain": domain, "vocab": vocab, "size": len(vocab)}

    return app
