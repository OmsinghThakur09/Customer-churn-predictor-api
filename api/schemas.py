# api/schemas.py

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

"""
BaseModel is the parent class for all request/response shapes. 
Field lets you add metadata like descriptions and example values that show up in Swagger docs.
The Config class with json_schema_extra populates the "Example Value" in Swagger UI automatically.
Clients see exactly what JSON to send without reading any docs."""


# CustomerInput(expected format and datatypes of customer input)
class CustomerInput(BaseModel):
    customer_id: Optional[str] = Field(default=None, description="Optional ID to trace results")
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 3, "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.5, "TotalCharges": 286.5
            }
        }


class ShapFactor(BaseModel):
    feature_names: str
    impact: str
    direction: str


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_level: str
    top_factors: List[ShapFactor]
    business_impact: str
    recommended_action: str
    explanation: str


# what-if endpoint
class WhatIfInput(BaseModel):
    customer: CustomerInput
    proposed_change: Dict[str, Any] = Field(
        ...,
        description="Feature Key-value pairs to change",
        json_schema_extra={
            "example": {"Contract": "Two year", "OnlineSecurity": "yes"}
        }
    )


class WhatIfResponse(BaseModel):
    current: PredictionResponse
    proposed: PredictionResponse
    risk_reduction_pct: float
    intervention_value: str
    recommendation: str


# Batch endpoint
class BatchInput(BaseModel):
    customers: List[CustomerInput] = Field(min_length=1, max_length=100)
    include_explanations: bool = Field(default=False)

    class Config:
        json_schema_extra = {
            "example": {
              "include_explanations": False,
              "customers": [
                {
                  "customer_id": "CUST_001",
                  "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
                  "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
                  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
                  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
                  "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                  "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 286.5
                },
                {
                  "customer_id": "CUST_002",
                  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
                  "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
                  "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
                  "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
                  "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
                  "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 45.0, "TotalCharges": 2700.0
                },
                {
                  "customer_id": "CUST_003",
                  "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
                  "tenure": 8, "PhoneService": "Yes", "MultipleLines": "No",
                  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
                  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
                  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                  "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 562.8
                }
              ]
            }
        }


class BatchSummary(BaseModel):
    """
    Executive summary across all predictions.
    This is what goes on the dashboard, not the individual rows.
    """
    total_customers: int
    critical_risk_count: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    average_churn_probability: float
    total_annual_revenue_at_risk: float
    top_churn_drivers: List[str]


class BatchPredictionResponse(BaseModel):
    """
    Full batch response: individual predictions + executive summary
    """
    predictions: List[PredictionResponse]
    summary: BatchSummary
