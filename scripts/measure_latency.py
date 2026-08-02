"""Measure avg and p95 latency of the /predict endpoint.
Run while the API server is up in another terminal."""
import statistics
import time

import requests

URL = "http://127.0.0.1:8000/predict"
N_REQUESTS = 200

payload = {}          # empty JSON = use the defaults in CustomerInput

# Warm-up (first request pays one-time costs; not representative)
requests.post(URL, json=payload)

latencies = []
for _ in range(N_REQUESTS):
    start = time.perf_counter()
    r = requests.post(URL, json=payload)
    latencies.append((time.perf_counter() - start) * 1000)  # ms
    r.raise_for_status()

latencies.sort()
avg = statistics.mean(latencies)
p95 = latencies[int(0.95 * len(latencies)) - 1]

print(f"Requests: {N_REQUESTS}")
print(f"Avg latency: {avg:.1f} ms")
print(f"p95 latency: {p95:.1f} ms")
print(f"Min / Max:   {latencies[0]:.1f} / {latencies[-1]:.1f} ms")