import time
import httpx
import numpy as np

BASE_URL = "http://127.0.0.1:8000"  # or your live Render URL

# 1. Replace with a valid sample payload matching your Pydantic schema
sample_customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5, "TotalCharges": 1074.0
}

# Warm up (especially important on Render)
with httpx.Client(base_url=BASE_URL, timeout=60) as client:
    # Warm up
    client.post("/predict?explain=false", json=sample_customer)

    # Benchmark single /predict (100 requests -> p95)
    single_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        r = client.post("/predict?explain=false", json=sample_customer)
        r.raise_for_status()
        single_times.append((time.perf_counter() - t0) * 1000)

    print(f"Single /predict -> median: {np.median(single_times):.1f} ms | p95: {np.percentile(single_times, 95):.1f} ms")

    # Benchmark batch endpoint (100 profiles/request, 20 runs -> median/p95)
    batch_payload = {"customers": [sample_customer] * 100}
    batch_times = []
    for _ in range(20):
        t0 = time.perf_counter()
        r = client.post("/predict/batch", json=batch_payload)
        r.raise_for_status()
        assert len(r.json()["predictions"]) == 100  # verifies all 100 returned
        batch_times.append((time.perf_counter() - t0) * 1000)

    print(f"Batch (100 profiles) -> median: {np.median(batch_times):.1f} ms | p95: {np.percentile(batch_times, 95):.1f} ms")