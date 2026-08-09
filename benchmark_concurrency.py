import asyncio
import time
import httpx

BASE_URL = "http://127.0.0.1:8000"


async def send_generation_request(
    client: httpx.AsyncClient, request_id: int
) -> dict:
    """Simulates a heavy text generation request from a user."""
    payload = {
        "prompt": f"Once upon a time in story number {request_id}",
        "max_new_tokens": 40,
        "temperature": 0.7,
        "top_k": 50,
    }

    start = time.perf_counter()
    print(f"[GEN {request_id}] Launched request...")

    response = await client.post(f"{BASE_URL}/v1/generate", json=payload)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"[GEN {request_id}] Finished in {elapsed_ms:.2f} ms")
    return response.json()


async def send_health_check(client: httpx.AsyncClient, check_id: int) -> float:
    """Simulates a lightweight monitoring health check."""
    start = time.perf_counter()
    response = await client.get(f"{BASE_URL}/healthz")
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(
        f"  [HEALTH {check_id}] Status: {response.status_code} | Latency: {elapsed_ms:.2f} ms"
    )
    return elapsed_ms


async def run_benchmark():
    # Increase client timeout limits to accommodate model generation loops
    timeout = httpx.Timeout(30.0, connect=10.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        print("=== Starting Phase 3 Concurrency Benchmark ===")

        # 1. Fire 3 concurrent story generation tasks
        gen_tasks = [
            asyncio.create_task(send_generation_request(client, i + 1))
            for i in range(3)
        ]

        # 2. Interleave periodic health checks every 150ms while generations execute
        health_tasks = []
        for i in range(8):
            await asyncio.sleep(0.15)
            health_tasks.append(
                asyncio.create_task(send_health_check(client, i + 1))
            )

        # 3. Wait for all tasks to settle
        await asyncio.gather(*gen_tasks)
        health_latencies = await asyncio.gather(*health_tasks)

        avg_health_latency = sum(health_latencies) / len(health_latencies)
        print("\n=== Benchmark Summary ===")
        print(
            f"Average Health Check Latency during active GPU inference: {avg_health_latency:.2f} ms"
        )


if __name__ == "__main__":
    asyncio.run(run_benchmark())