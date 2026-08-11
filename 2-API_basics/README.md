# TinyStories Custom LLM API & Server Basics

A production-grade web service built with **FastAPI**, **PyTorch**, and **AnyIO** to deploy, serve, and benchmark custom Transformer models (TinyStories) with non-blocking event loops and worker thread delegation.

---

## 📌 Project Overview

This sub-repository documents the transition from raw networking fundamentals to building and containerizing a high-concurrency LLM inference service.

### Key Milestones & Commit History
1. **`8b931d9` - Network Basics**: Exploratory networking scripts inspecting sockets, requests, and low-level protocol behavior.
2. **`e3e2b24` - FastAPI Basics & TinyStories Deployment**: Designed input/output validation schemas using Pydantic, model weights initialization (`weights/model.pt`), autoregressive sampling logic, and HTTP endpoints.
3. **`7b1acd7` - Non-Blocking Event Loops & Worker-Thread Offloading**: Delegated synchronous PyTorch generation loops to threadpools using `anyio.to_thread.run_sync()`. Enabled concurrent health check requests (`/healthz`) during compute-heavy token generation. Created `benchmark_concurrency.py` for stress testing.
4. **`69c707a` - Docker Containerization**: Created lightweight Dockerfile and `.dockerignore` to package the PyTorch API server into reproducible containers.

---

## 🛠 Tech Stack

* **Framework**: FastAPI, Uvicorn
* **ML/DL Engine**: PyTorch, Hugging Face Transformers (`AutoTokenizer`)
* **Concurrency**: AnyIO (Worker thread offloading)
* **Data Validation**: Pydantic v2
* **Containerization**: Docker

---

## 📁 Repository Structure

```text
2-API_basics/
├── Dockerfile                  # Container definition for API deployment
├── .dockerignore               # Build optimization exclusions
├── requirements.txt            # Python dependencies
├── tiny_stories_api.py         # Main FastAPI application & autoregressive sampler
├── models/                     # Custom Transformer model definitions
└── weights/
    ├── mha_config.yaml         # Model architecture hyperparameters
    └── model.pt                # PyTorch model weights checkpoint
```

---

## 🚀 Getting Started

### 1. Local Setup

Ensure you have Python 3.8+ installed.

```bash
# Install dependencies
pip install -r requirements.txt

# Run the FastAPI server with Uvicorn
uvicorn 2-API_basics.tiny_stories_api:app --host 0.0.0.0 --port 8000 --reload
```

The interactive API documentation will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

### 2. Docker Setup

To build and run the API inside a Docker container:

```bash
# Build the Docker image
docker build -t tinystories-api -f 2-API_basics/Dockerfile 2-API_basics/

# Run the container
docker run -p 8000:8000 tinystories-api
```

---

## 📡 API Endpoints Summary

### `GET /`
Returns basic server status information and health landing guidance.

### `GET /healthz`
Health monitoring endpoint returning model loading status without blocking during generation.

* **Response**:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### `POST /v1/generate`
Main autoregressive text generation endpoint using temperature scaling and top-K sampling.

* **Request Body**:
```json
{
  "prompt": "Once upon a time, a small duck",
  "max_new_tokens": 50,
  "temperature": 0.7,
  "top_k": 50
}
```

* **Response Body**:
```json
{
  "generated_text": "Once upon a time, a small duck found a bright shiny key in the forest...",
  "tokens_generated": 50,
  "inference_time_ms": 142.85
}
```

---

## ⚡ Concurrency & Performance Benchmarking

To ensure heavy PyTorch CPU/GPU inference doesn't block the main FastAPI event loop, long-running text generation calls are offloaded asynchronously to worker threads using AnyIO:

```python
output_ids = await anyio.to_thread.run_sync(
    run_custom_generation,
    model,
    input_ids,
    payload.max_new_tokens,
    payload.temperature,
    payload.top_k,
)
```

### Running Benchmark Tests

Execute the concurrency benchmark script located at the repository root:

```bash
python benchmark_concurrency.py
```

This verifies that `/healthz` monitoring requests return sub-millisecond response times even when 3 concurrent `/v1/generate` requests are executing simultaneously.
