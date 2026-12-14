# src/predict.py

import json
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import joblib
from src.preprocess import load_preprocessor, prepare_dataframe

# paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


# print(MODELS_DIR)


# loading models and metadata
@lru_cache(maxsize=1)
def load_artifacts() -> tuple:
    """Load artifacts once and cache in memory across all API requests."""
    preprocessor = load_preprocessor(str(MODELS_DIR / "preprocessor.pkl"))
    model = joblib.load(MODELS_DIR / "churn_model.pkl")
    shap_explainer = joblib.load(MODELS_DIR / "shap_explainer.pkl")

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
def get_risk_level(probability: float, threshold: float) -> str:
    """
    calculating boundaries for risk level decision based on best threshold we are getting from
    ROC curve.
    :param probability:
    :param threshold:
    :return:
    """
    if probability >= 0.80:
        return "CRITICAL"
    elif probability >= 0.60:
        return "HIGH"
    elif probability >= threshold:
        return "MEDIUM"
    return "LOW"


def extract_top_factors(sv_row: np.ndarray, feature_names: list, top_n: int=3) -> list:
    top_indices = np.argsort(np.abs(sv_row))[::-1][:top_n]
    return[{
        "feature_names": feature_names[idx],
        "impact": f"{float(sv_row[idx]):+.4f}",
        "direction": "increases churn risk" if sv_row[idx] > 0 else "decreases churn risk",
    }
    for idx in top_indices
    ]


# Business Impact
def calculate_business_impact(probability: float, monthly_charges: float) -> str:
    annual_value = monthly_charges * 12
    expected_loss = probability * annual_value
    return (
        f"Expected revenue at risk: ₹{expected_loss:,.0f}/year "
        f"(₹{monthly_charges:.0f}/month × 12 × {probability:.0%} churn probability)"
    )


def get_recommended_action(risk_level: str) -> str:
    actions = {
        "CRITICAL": "Immediate retention call — offer contract upgrade + 20% discount",
        "HIGH": "Flag for retention team — personalised offer within 48 hours",
        "MEDIUM": "Add to watch list — trigger check-in email campaign",
        "LOW": "No action needed — customer relationship is healthy"
    }
    return actions[risk_level]


def run_batch_prediction(customer_dict: list[dict]) -> list[dict]:
    """Vectorized preprocessing, XGBoost inference, and SHAP for 1 or N customers."""
    if not customer_dict:
        return []

    preprocessor, model, shap_explainer, metadata = load_artifacts()
    threshold = metadata.get("optimal_threshold", metadata.get("threshold", 0.5))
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
        risk_level = get_risk_level(prob, threshold)
        monthly_charge = customer.get("MonthlyCharges", 0.0)

        results.append({
            "churn_probability": round(prob, 4),
            "risk_level": risk_level,
            "top_factors": extract_top_factors(sv_matrix[i], feature_names),
            "business_impact": calculate_business_impact(prob, monthly_charge),
            "recommended_action": get_recommended_action(risk_level),
            "explanation": None,
        })

    return results

    
def run_prediction(customer_dict: dict) -> dict:
    return run_batch_prediction([customer_dict])[0]


if __name__ == "__main__":

    TEST_CUSTOMERS = [
        {
            "label": "Customer A — Expected: CRITICAL",
            "data": {"customer_id": 1,
                     "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
                     "Dependents": "No", "tenure": 1, "PhoneService": "Yes",
                     "MultipleLines": "No", "InternetService": "Fiber optic",
                     "OnlineSecurity": "No", "OnlineBackup": "No",
                     "DeviceProtection": "No", "TechSupport": "No",
                     "StreamingTV": "No", "StreamingMovies": "No",
                     "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                     "PaymentMethod": "Electronic check",
                     "MonthlyCharges": 95.0, "TotalCharges": 95.0
                     }
        },
        {
            "label": "Customer B — Expected: HIGH",
            "data": {
                "gender": "Female", "SeniorCitizen": 1, "Partner": "No",
                "Dependents": "No", "tenure": 5, "PhoneService": "Yes",
                "MultipleLines": "Yes", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "Yes", "StreamingMovies": "Yes",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.0, "TotalCharges": 425.0
            }
        },
        {
            "label": "Customer C — Expected: MEDIUM",
            "data": {
                "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 18, "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "Yes", "StreamingMovies": "No",
                "Contract": "One year", "PaperlessBilling": "Yes",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 65.0, "TotalCharges": 1170.0
            }
        },
        {
            "label": "Customer D — Expected: LOW",
            "data": {"customer_id": "AD45-1",
                     "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
                     "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes",
                     "MultipleLines": "Yes", "InternetService": "DSL",
                     "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
                     "DeviceProtection": "Yes", "TechSupport": "Yes",
                     "StreamingTV": "No", "StreamingMovies": "No",
                     "Contract": "Two year", "PaperlessBilling": "No",
                     "PaymentMethod": "Bank transfer (automatic)",
                     "MonthlyCharges": 45.0, "TotalCharges": 2700.0
                     }
        },
        {
            "label": "Customer E — Expected: LOW (loyal long-term)",
            "data": {
                "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "Yes", "tenure": 72, "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year", "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 22.0, "TotalCharges": 1584.0
            }
        },
        {
            "label": "Customer F  — Expected: ~50% borderline",
            "data": {
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 16,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 55.0,
                "TotalCharges": 880.0
            }
        }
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
            "CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"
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
