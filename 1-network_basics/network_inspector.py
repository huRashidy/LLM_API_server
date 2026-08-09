import json
import time
import urllib.error
import urllib.request


def inspect_endpoint(url: str, payload: dict) -> None:
    print(f"--- Interacting with Endpoint: {url} ---")

    # 1. Convert Python dictionary to JSON string, then encode text into raw UTF-8 bytes
    json_bytes = json.dumps(payload).encode("utf-8")

    # 2. Construct low-level HTTP POST request
    req = urllib.request.Request(
        url,
        data=json_bytes,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "PureCLINetworkInspector/1.0",
        },
        method="POST",
    )

    start_time = time.perf_counter()

    try:
        # 3. Open OS socket connection and transmit bytes
        with urllib.request.urlopen(req) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000

            print(f"[STATUS] Code: {response.status}")
            print(f"[LATENCY] Round-trip time: {latency_ms:.2f} ms")
            print("\n[HEADERS Received]:")
            for key, val in response.headers.items():
                print(f"  {key}: {val}")

            response_body = response.read().decode("utf-8")
            print("\n[BODY Returned]:")
            print(response_body)

    except urllib.error.HTTPError as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        print(f"[HTTP ERROR] Status: {e.code}")
        print(f"[LATENCY] Failed in: {latency_ms:.2f} ms")
        print(f"[REASON]: {e.read().decode('utf-8')}")

    except urllib.error.URLError as e:
        print(f"[NETWORK FAILURE] Unreachable host: {e.reason}")


if __name__ == "__main__":
    TEST_URL = "https://postman-echo.com/post"
    TEST_PAYLOAD = {
        "prompt": "Once upon a time, a small model learned networking.",
        "max_tokens": 50,
    }

    inspect_endpoint(TEST_URL, TEST_PAYLOAD)
