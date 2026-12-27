import time
import httpx
import numpy as np

BASE_URL = "https://customer-churn-predictor-hju5.onrender.com"  # or your live Render URL

# 1. Replace with a valid sample payload matching your Pydantic schema
sample_customer = {
        "MonthlyRevenue": 52.0,
        "MonthlyMinutes": 340.0,
        "TotalRecurringCharge": 45.0,
        "OverageMinutes": 15.0,
        "RoamingCalls": 0.0,
        "PercChangeMinutes": -20.0,
        "PercChangeRevenues": -1.5,
        "DroppedCalls": 4.0,
        "BlockedCalls": 1.0,
        "CustomerCareCalls": 1.0,
        "ReceivedCalls": 70.0,
        "InboundCalls": 20.0,
        "OutboundCalls": 55.0,
        "OffPeakCallsInOut": 45.0,
        "MonthsInService": 15,
        "UniqueSubs": 1,
        "ActiveSubs": 1,
        "Handsets": 1,
        "CurrentEquipmentDays": 310,
        "AgeHH1": 0.0,
        "HandsetPrice": "Unknown",
        "CreditRating": "2-High",
        "RetentionCalls": 0,
        "ChildrenInHH": "No",
        "HandsetRefurbished": "No",
        "HandsetWebCapable": "Yes",
        "RespondsToMailOffers": "No",
        "MaritalStatus": "Unknown",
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