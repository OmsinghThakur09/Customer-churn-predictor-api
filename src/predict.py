# src/predict.py

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.preprocess import load_preprocessor, prepare_dataframe

# paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


# print(MODELS_DIR)


# loading models and metadata
@lru_cache(maxsize=1)
def load_artifacts() -> tuple:
    """Load preprocessor, model, SHAP explainer, and metadata once in memory."""
    preprocessor = load_preprocessor(str(MODELS_DIR / "preprocessor.pkl"))
    model = joblib.load(MODELS_DIR / "churn_model.pkl")
    shap_explainer = shap.TreeExplainer(model)

    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        metadata = json.load(f)

    feature_names = metadata.get("feature_names", [])
    if not feature_names:
        feature_names = pd.read_csv(DATA_DIR / "feature_names.csv").iloc[:,0].tolist()
    metadata["feature_names"] = feature_names

    return preprocessor, model, shap_explainer, metadata


# preprocessor, _, _, metadata = load_artifacts()
# print(metadata.keys())
# print(metadata)          


# get risk according to probability
def get_risk_level(probability: float, risk_tiers: dict, threshold: float) -> str:
    low_max = risk_tiers.get("low_max", threshold)
    medium_max = risk_tiers.get("medium_max", 0.45)

    if probability >= medium_max:
        return "HIGH"
    if probability >= low_max:
        return "MEDIUM"
    return "LOW"


def extract_top_factors(sv_row: np.ndarray, feature_names: list, top_n: int = 3) -> list:
    top_indices = np.argsort(np.abs(sv_row))[::-1][:top_n]
    return [
        {
            "feature_names": feature_names[idx],
            "impact": f"{float(sv_row[idx]):+.4f}",
            "direction": "increases churn risk" if sv_row[idx] > 0 else "decreases churn risk",
        }
        for idx in top_indices
    ]


# Business Impact
def calculate_business_impact(probability: float, monthly_revenue: float) -> str:
    annual_value = monthly_revenue * 12
    expected_loss = probability * annual_value
    return (
        f"Expected revenue at risk: ${expected_loss:,.0f}/year "
        f"(${monthly_revenue:.0f}/month × 12 × {probability:.0%} churn probability)"
    )


def get_recommended_action(risk_level: str) -> str:
    actions = {
        "HIGH": "Immediate retention outreach — offer handset upgrade or loyalty credit within 48 hours",
        "MEDIUM": "Add to watch list — trigger proactive usage check-in and plan-fit review",
        "LOW": "No action needed — customer relationship is healthy",
    }
    return actions[risk_level]


def run_batch_prediction(customer_dict: list[dict]) -> list[dict]:
    """Vectorized preprocessing, XGBoost inference, and SHAP for 1 or N customers."""
    if not customer_dict:
        return []

    preprocessor, model, shap_explainer,  metadata = load_artifacts()
    threshold = metadata.get("threshold", 0.5)
    risk_tiers = metadata.get("risk_tiers", {"low_max": threshold, "medium_max": 0.45})
    feature_names = metadata["feature_names"]

    # 1. Single vectorized Dataframe -> ColumnTransformer pass
    df = prepare_dataframe(pd.DataFrame(customer_dict))
    processed = preprocessor.transform(df)

    # 2. Single vectorized predict_proba & TreeExplainer pass
    probs = model.predict_proba(processed)[:, 1]
    shap_values = shap_explainer.shap_values(processed)
    sv_matrix = shap_values[1] if isinstance(shap_values, list) else shap_values

    # 3. Format outputs
    results = []
    for i, customer in enumerate(customer_dict):
        prob = float(probs[i])
        risk_level = get_risk_level(prob, risk_tiers, threshold)
        
        raw_rev = customer.get("MonthlyRevenue")
        if raw_rev is None or pd.isna(raw_rev):
            raw_rev = customer.get("TotalRecurringCharge")
        monthly_revenue = 0.0 if (raw_rev is None or pd.isna(raw_rev)) else float(raw_rev)    
        
        results.append({
            "churn_probability": round(prob, 4),
            "risk_level": risk_level,
            "top_factors": extract_top_factors(sv_matrix[i], feature_names),
            "business_impact": calculate_business_impact(prob, monthly_revenue),
            "recommended_action": get_recommended_action(risk_level),
            "explanation": None,
        })

    return results

    
def run_prediction(customer_dict: dict) -> dict:
    return run_batch_prediction([customer_dict])[0]


if __name__ == "__main__":

    TEST_CUSTOMERS = [
        {
            "label": "Customer A — Expected: HIGH (retention escalation + aging device)",
            "data": {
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
                "AgeHH1": 28.0,
                "HandsetPrice": "Unknown",
                "CreditRating": "5-Low",
                "RetentionCalls": 2,
                "ChildrenInHH": "No",
                "HandsetRefurbished": "Yes",
                "HandsetWebCapable": "No",
                "RespondsToMailOffers": "No",
                "MaritalStatus": "Unknown",
            },
        },
        {
            "label": "Customer B — Expected: HIGH (bill shock + heavy call drops)",
            "data": {
                "MonthlyRevenue": 112.0,
                "MonthlyMinutes": 240.0,
                "TotalRecurringCharge": 45.0,
                "OverageMinutes": 135.0,
                "RoamingCalls": 4.5,
                "PercChangeMinutes": -190.0,
                "PercChangeRevenues": 38.0,
                "DroppedCalls": 14.0,
                "BlockedCalls": 8.0,
                "CustomerCareCalls": 7.0,
                "ReceivedCalls": 40.0,
                "InboundCalls": 12.0,
                "OutboundCalls": 48.0,
                "OffPeakCallsInOut": 30.0,
                "MonthsInService": 18,
                "UniqueSubs": 1,
                "ActiveSubs": 1,
                "Handsets": 1,
                "CurrentEquipmentDays": 530,
                "AgeHH1": 34.0,
                "HandsetPrice": 30,
                "CreditRating": "4-Medium",
                "RetentionCalls": 1,
                "ChildrenInHH": "No",
                "HandsetRefurbished": "Yes",
                "HandsetWebCapable": "Yes",
                "RespondsToMailOffers": "No",
                "MaritalStatus": "No",
            },
        },
        {
            "label": "Customer C — Expected: MEDIUM (aging handset + mild usage dip)",
            "data": {
                "MonthlyRevenue": 58.0,
                "MonthlyMinutes": 380.0,
                "TotalRecurringCharge": 50.0,
                "OverageMinutes": 25.0,
                "RoamingCalls": 0.5,
                "PercChangeMinutes": -55.0,
                "PercChangeRevenues": -4.0,
                "DroppedCalls": 5.0,
                "BlockedCalls": 2.0,
                "CustomerCareCalls": 2.0,
                "ReceivedCalls": 85.0,
                "InboundCalls": 24.0,
                "OutboundCalls": 65.0,
                "OffPeakCallsInOut": 52.0,
                "MonthsInService": 19,
                "UniqueSubs": 1,
                "ActiveSubs": 1,
                "Handsets": 2,
                "CurrentEquipmentDays": 440,
                "AgeHH1": 39.0,
                "HandsetPrice": 80,
                "CreditRating": "3-Good",
                "RetentionCalls": 0,
                "ChildrenInHH": "No",
                "HandsetRefurbished": "No",
                "HandsetWebCapable": "Yes",
                "RespondsToMailOffers": "No",
                "MaritalStatus": "No",
            },
        },
        {
            "label": "Customer D — Expected: LOW (recently upgraded + stable family plan)",
            "data": {
                "customer_id": "AD45-1",
                "MonthlyRevenue": 62.0,
                "MonthlyMinutes": 920.0,
                "TotalRecurringCharge": 60.0,
                "OverageMinutes": 0.0,
                "RoamingCalls": 0.0,
                "PercChangeMinutes": 45.0,
                "PercChangeRevenues": 2.0,
                "DroppedCalls": 2.0,
                "BlockedCalls": 0.0,
                "CustomerCareCalls": 0.0,
                "ReceivedCalls": 210.0,
                "InboundCalls": 65.0,
                "OutboundCalls": 140.0,
                "OffPeakCallsInOut": 120.0,
                "MonthsInService": 36,
                "UniqueSubs": 2,
                "ActiveSubs": 2,
                "Handsets": 3,
                "CurrentEquipmentDays": 85,
                "AgeHH1": 46.0,
                "HandsetPrice": 150,
                "CreditRating": "1-Highest",
                "RetentionCalls": 0,
                "ChildrenInHH": "Yes",
                "HandsetRefurbished": "No",
                "HandsetWebCapable": "Yes",
                "RespondsToMailOffers": "Yes",
                "MaritalStatus": "Yes",
            },
        },
        {
            "label": "Customer E — Expected: LOW (loyal long-term + fresh handset)",
            "data": {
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
            },
        },
        {
            "label": "Customer F — Expected: Borderline (~25% threshold + missing-value handling)",
            "data": {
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
            },
        },
    ]

    print("\n" + "=" * 65)
    print("  CUSTOMER CHURN PREDICTION Test Run")
    print("=" * 65)

    for customer in TEST_CUSTOMERS:
        print(f"\n{'─' * 65}")
        print(f"  {customer['label']}")
        print(f"{'─' * 65}")

        result = run_prediction(customer["data"])

        risk_icons = {
            "HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"
        }
        icon = risk_icons.get(result["risk_level"], "⚪")

        print(f"  {icon} Risk Level        : {result['risk_level']}")
        print(f"  📊 Churn Probability : {result['churn_probability']:.1%}")
        print(f"  💰 Business Impact   : {result['business_impact']}")
        print(f"  🎯 Action            : {result['recommended_action']}")
        print(f"\n  Top Factors Driving This Prediction:")
        for i, f in enumerate(result["top_factors"], 1):
            print(f"    {i}. {f['feature_names']}")
            print(f"       Impact: {f['impact']}  ({f['direction']})")

    print("\n" + "=" * 65)
