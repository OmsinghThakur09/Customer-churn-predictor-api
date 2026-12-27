# tests/test_churn_predictor.py
"""End-to-end test suite for preprocessing, inference, SHAP, and FastAPI."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.schemas import CustomerInput
from src.predict import load_artifacts, run_batch_prediction, run_prediction
from src.preprocess import get_feature_names, prepare_dataframe

EXPECTED_RAW_FIELDS = {
    "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
    "OverageMinutes", "RoamingCalls", "PercChangeMinutes",
    "PercChangeRevenues", "DroppedCalls", "BlockedCalls",
    "CustomerCareCalls", "ReceivedCalls", "InboundCalls",
    "OutboundCalls", "OffPeakCallsInOut", "MonthsInService",
    "UniqueSubs", "ActiveSubs", "Handsets", "CurrentEquipmentDays",
    "AgeHH1", "HandsetPrice", "CreditRating", "RetentionCalls",
    "ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable",
    "RespondsToMailOffers", "MaritalStatus",
}

HIGH_RISK_CUSTOMER = {
    "customer_id": 1,
    "MonthlyRevenue": 42.5,
    "MonthlyMinutes": 95.0,
    "TotalRecurringCharge": 30.0,
    "OverageMinutes": 45.0,
    "RoamingCalls": 0.0,
    "PercChangeMinutes": -310.0,
    "PercChangeRevenues": -22.5,
    "DroppedCalls": 16.0,
    "BlockedCalls": 9.0,
    "CustomerCareCalls": 9.0,
    "ReceivedCalls": 18.0,
    "InboundCalls": 8.0,
    "OutboundCalls": 25.0,
    "OffPeakCallsInOut": 14.0,
    "MonthsInService": 24,
    "UniqueSubs": 2,
    "ActiveSubs": 1,
    "Handsets": 1,
    "CurrentEquipmentDays": 720,
    "AgeHH1": 0.0,               # disguised missing value
    "HandsetPrice": "Unknown",   # string -> NaN -> median imputed
    "CreditRating": "5-Low",     # regex-parsed string
    "RetentionCalls": 2,
    "ChildrenInHH": "No",
    "HandsetRefurbished": "Yes",
    "HandsetWebCapable": "No",
    "RespondsToMailOffers": "No",
    "MaritalStatus": "Unknown",  # flags MaritalStatus_missing = 1
}

LOW_RISK_CUSTOMER = {
    "customer_id": "AD45-1",
    "MonthlyRevenue": 74.0,
    "MonthlyMinutes": 1280.0,
    "TotalRecurringCharge": 70.0,
    "OverageMinutes": 0.0,
    "RoamingCalls": 0.0,
    "PercChangeMinutes": 90.0,
    "PercChangeRevenues": 5.0,
    "DroppedCalls": 1.0,
    "BlockedCalls": 0.0,
    "CustomerCareCalls": 0.0,
    "ReceivedCalls": 310.0,
    "InboundCalls": 95.0,
    "OutboundCalls": 190.0,
    "OffPeakCallsInOut": 175.0,
    "MonthsInService": 48,
    "UniqueSubs": 2,
    "ActiveSubs": 2,
    "Handsets": 4,
    "CurrentEquipmentDays": 55,
    "AgeHH1": 52.0,
    "HandsetPrice": 200,
    "CreditRating": "1-Highest",
    "RetentionCalls": 0,
    "ChildrenInHH": "Yes",
    "HandsetRefurbished": "No",
    "HandsetWebCapable": "Yes",
    "RespondsToMailOffers": "Yes",
    "MaritalStatus": "Yes",
}


@pytest.fixture(scope="module")
def client():
    """Spin up FastAPI with lifespan active, but keep Groq disabled for offline CI."""
    with TestClient(api_main.app) as test_client:
        original_client = api_main.groq_client
        api_main.groq_client = None
        try:
            yield test_client
        finally:
            api_main.groq_client = original_client


# ---------------------------------------------------------------------------
# 1. Artifacts & Contract Sync
# ---------------------------------------------------------------------------

def test_artifacts_and_feature_contract_in_sync():
    preprocessor, model, explainer, metadata = load_artifacts()
    preproc_features = get_feature_names(preprocessor)

    assert len(preproc_features) == 30
    assert metadata["n_features"] == 30
    assert metadata["feature_names"] == preproc_features
    assert model.n_features_in_ == 30
    assert "MaritalStatus_missing" in preproc_features
    assert explainer is not None


def test_preprocessor_not_pickled_from_main():
    preprocessor, *_ = load_artifacts()
    fe_module = type(preprocessor.named_steps["feature_engineer"]).__module__
    assert fe_module != "__main__"


def test_pydantic_schema_matches_raw_inputs():
    schema_fields = set(CustomerInput.model_fields) - {"customer_id"}
    assert schema_fields == EXPECTED_RAW_FIELDS


# ---------------------------------------------------------------------------
# 2. Preprocessing & Inference Logic
# ---------------------------------------------------------------------------

def test_preprocessing_handles_missing_and_mixed_types():
    preprocessor, *_ = load_artifacts()
    mixed_customer = {**LOW_RISK_CUSTOMER, "CreditRating": 2, "HandsetPrice": None}

    df = prepare_dataframe(pd.DataFrame([HIGH_RISK_CUSTOMER, mixed_customer]))
    matrix = preprocessor.transform(df)

    assert matrix.shape == (2, 30)
    assert not np.isnan(matrix).any()
    assert df["MaritalStatus_missing"].tolist() == [1, 0]


def test_prediction_ordering_and_shap_output():
    _, _, _, metadata = load_artifacts()
    valid_features = set(metadata["feature_names"])

    high = run_prediction(HIGH_RISK_CUSTOMER)
    low = run_prediction(LOW_RISK_CUSTOMER)

    assert 0.0 <= low["churn_probability"] < high["churn_probability"] <= 1.0
    assert high["risk_level"] == "HIGH"
    assert low["risk_level"] == "LOW"
    assert "$0/year" not in high["business_impact"]
    assert len(high["top_factors"]) == 3
    assert all(f["feature_names"] in valid_features for f in high["top_factors"])


def test_batch_matches_single_and_handles_empty():
    assert run_batch_prediction([]) == []

    single_high = run_prediction(HIGH_RISK_CUSTOMER)
    single_low = run_prediction(LOW_RISK_CUSTOMER)
    batch = run_batch_prediction([HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER])

    assert len(batch) == 2
    assert batch[0]["churn_probability"] == single_high["churn_probability"]
    assert batch[1]["churn_probability"] == single_low["churn_probability"]


# ---------------------------------------------------------------------------
# 3. FastAPI Endpoints
# ---------------------------------------------------------------------------

def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_predict_endpoint(client):
    resp = client.post("/predict", params={"explain": False}, json=HIGH_RISK_CUSTOMER)
    assert resp.status_code == 200

    body = resp.json()
    assert body["risk_level"] == "HIGH"
    assert len(body["top_factors"]) == 3
    assert body["explanation"]


def test_whatif_endpoint_reduces_risk(client):
    payload = {
        "customer": HIGH_RISK_CUSTOMER,
        "proposed_change": {
            "CurrentEquipmentDays": 30,
            "PercChangeMinutes": 50.0,
            "RetentionCalls": 0,
        },
    }
    resp = client.post("/predict/whatif", params={"explain": False}, json=payload)
    assert resp.status_code == 200

    body = resp.json()
    assert body["proposed"]["churn_probability"] < body["current"]["churn_probability"]
    assert body["risk_reduction_pct"] > 0


def test_batch_endpoint_and_summary(client):
    payload = {
        "include_explanations": False,
        "customers": [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER],
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200

    body = resp.json()
    summary = body["summary"]
    assert len(body["predictions"]) == 2
    assert summary["total_customers"] == 2
    assert (
        summary["high_risk_count"]
        + summary["medium_risk_count"]
        + summary["low_risk_count"]
        == 2
    )
    assert summary["total_annual_revenue_at_risk"] > 0


# ---------------------------------------------------------------------------
# 4. API Validation Guardrails
# ---------------------------------------------------------------------------

def test_predict_rejects_invalid_payload(client):
    bad_customer = {**HIGH_RISK_CUSTOMER, "CurrentEquipmentDays": -10, "ChildrenInHH": "maybe"}
    resp = client.post("/predict", params={"explain": False}, json=bad_customer)
    assert resp.status_code == 422


def test_batch_rejects_empty_list(client):
    resp = client.post("/predict/batch", json={"customers": []})
    assert resp.status_code == 422


def test_whatif_rejects_unknown_field(client):
    payload = {
        "customer": HIGH_RISK_CUSTOMER,
        "proposed_change": {"MonthlyCharges": 50.0},  # old Telco field name
    }
    resp = client.post("/predict/whatif", params={"explain": False}, json=payload)
    assert resp.status_code == 422