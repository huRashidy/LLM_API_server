import time
from pathlib import Path
from typing import Optional
import anyio
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import torch
import yaml

# Imports from benchmark package installed via `pip install -e .`
from models.transformer import Transformer
from transformers import AutoTokenizer

# 1. Instantiate FastAPI Application
app = FastAPI(
    title="TinyStories Custom LLM API",
    description="Production-grade web service for serving custom Transformer models.",
    version="1.0.0",
)


# 2. Define Input & Output Data Validation Schemas
class GenerationRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=500,
        json_schema_extra={"example": "Once upon a time, a small duck"},
    )
    max_new_tokens: int = Field(default=50, ge=1, le=256)
    temperature: float = Field(default=0.7, ge=0.01, le=2.0)
    top_k: Optional[int] = Field(default=50, ge=1)


class GenerationResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    inference_time_ms: float


# Global dictionary storing in-memory model instances across HTTP requests
MODEL_STATE = {"model": None, "tokenizer": None, "loaded": False}

# FIX 1: Resolve paths dynamically relative to script location rather than working directory
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "weights" / "mha_config.yaml"
WEIGHTS_PATH = BASE_DIR / "weights" / "model.pt"


# 3. Model Bootstrapping on Server Startup
@app.on_event("startup")
def load_model_and_tokenizer():
    print("[SYSTEM] Bootstrapping server...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # A. Parse YAML Configuration cleanly into Python dict
    if not CONFIG_PATH.exists():
        print(f"[ERROR] Configuration file not found at: {CONFIG_PATH}")
        return

    try:
        with open(CONFIG_PATH, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"[ERROR] Could not parse config file: {e}")
        return

    try:
        model = Transformer(**config)

        if WEIGHTS_PATH.exists():
            print(f"[SYSTEM] Loading weights from {WEIGHTS_PATH}")
            
            torch.load(WEIGHTS_PATH, weights_only = True, map_location=device)
            
        else:
            print(
                f"[WARN] No weights found at {WEIGHTS_PATH}. Running with initialized weights."
            )

        model.to(device)
        model.eval()
        MODEL_STATE["model"] = model
    except Exception as e:
        print(f"[ERROR] Model initialization failed: {e}")
        return  # FIX 2: Early exit on error prevents setting MODEL_STATE["loaded"] = True

    # C. Initialize Tokenizer
    try:
        MODEL_STATE["tokenizer"] = AutoTokenizer.from_pretrained("gpt2")
    except Exception as e:
        print(f"[ERROR] Failed loading tokenizer: {e}")
        return  # FIX 2: Early exit on error

    MODEL_STATE["loaded"] = True
    print(f"[SYSTEM] TinyStories model successfully loaded on [{device}]!")


# 4. Helper Function: Autoregressive Generation Loop
def run_custom_generation(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 50,
    temperature: float = 0.7,
    top_k: Optional[int] = 50,
) -> torch.Tensor:
    curr_input_ids = input_ids

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(curr_input_ids)

            if hasattr(logits, "logits"):
                logits = logits.logits

            # Logit scaling by temperature
            next_token_logits = logits[:, -1, :] / temperature

            # Top-K truncation
            if top_k is not None:
                v, _ = torch.topk(
                    next_token_logits, min(top_k, next_token_logits.size(-1))
                )
                next_token_logits[next_token_logits < v[:, [-1]]] = -float(
                    "Inf"
                )

            # Softmax to probabilities & sample next token index
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            curr_input_ids = torch.cat([curr_input_ids, next_token], dim=1)

    return curr_input_ids


# 5. Define HTTP Endpoints
@app.get("/")
def read_root():
    """Root route providing endpoint metadata."""
    return {
        "status": "online",
        "message": "TinyStories LLM API running. Navigate to /docs to test endpoints.",
    }


@app.get("/healthz")
def health_check():
    """Health check endpoint for monitoring tools."""
    return {"status": "healthy", "model_loaded": MODEL_STATE["loaded"]}


@app.post("/v1/generate", response_model=GenerationResponse)
async def generate_story(payload: GenerationRequest):
    """Primary inference route."""
    if (
        not MODEL_STATE["loaded"]
        or MODEL_STATE["model"] is None
        or MODEL_STATE["tokenizer"] is None
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or tokenizer is not loaded into memory.",
        )

    model = MODEL_STATE["model"]
    tokenizer = MODEL_STATE["tokenizer"]
    device = next(model.parameters()).device

    start_time = time.perf_counter()

    # Encode prompt string to input IDs
    input_ids = tokenizer.encode(payload.prompt, return_tensors="pt").to(
        device
    )
    prompt_len = input_ids.shape[1]

    # Generate tokens
    output_ids = await anyio.to_thread.run_sync(
        run_custom_generation,
        model,
        input_ids,
        payload.max_new_tokens,
        payload.temperature,
        payload.top_k,
    )

    # Decode newly generated token IDs to string
    generated_tokens = output_ids[0, prompt_len:]
    generated_text = tokenizer.decode(
        generated_tokens, skip_special_tokens=True
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return GenerationResponse(
        generated_text=generated_text,
        tokens_generated=len(generated_tokens),
        inference_time_ms=round(elapsed_ms, 2),
    )

@app.on_event("shutdown")
async def cleanup_resources():
    # 1. Clear GPU memory cache
    torch.cuda.empty_cache()
    # 2. Close active database or message queue connections
    print("Server shut down cleanly.")