# api/schemas.py

from pydantic import BaseModel, ConfigDict, Field
from typing import Any, Dict, List, Literal, Optional, Union

"""
BaseModel is the parent class for all request/response shapes. 
Field lets you add metadata like descriptions and example values that show up in Swagger docs.
The Config class with json_schema_extra populates the "Example Value" in Swagger UI automatically.
Clients see exactly what JSON to send without reading any docs."""

YesNo = Literal["Yes", "No"]

# CustomerInput(expected format and datatypes of customer input)
class CustomerInput(BaseModel):
    customer_id: Optional[Union[str, int]] = Field(
        default=None, description="Optional ID to trace results"
    )
    MonthlyRevenue: float
    MonthlyMinutes: float = Field(ge=0)
    TotalRecurringCharge: float
    OverageMinutes: float = Field(ge=0)
    RoamingCalls: float = Field(ge=0)
    PercChangeMinutes: float
    PercChangeRevenues: float
    DroppedCalls: float = Field(ge=0)
    BlockedCalls: float = Field(ge=0)
    CustomerCareCalls: float = Field(ge=0)
    ReceivedCalls: float = Field(ge=0)
    InboundCalls: float = Field(ge=0)
    OutboundCalls: float = Field(ge=0)
    OffPeakCallsInOut: float = Field(ge=0)
    MonthsInService: float = Field(ge=0)
    UniqueSubs: int = Field(ge=0)
    ActiveSubs: int = Field(ge=0)
    Handsets: int = Field(ge=0)
    CurrentEquipmentDays: int = Field(ge=0)
    AgeHH1: Optional[float] = Field(default=None, ge=0)
    HandsetPrice: Optional[Union[float, int, str]] = Field(default=None)
    CreditRating: Union[str, int, float]
    RetentionCalls: int = Field(ge=0)
    ChildrenInHH: YesNo
    HandsetRefurbished: YesNo
    HandsetWebCapable: YesNo
    RespondsToMailOffers: YesNo
    MaritalStatus: Optional[Literal["Yes", "No", "Unknown"]] = Field(default=None)

    model_config = ConfigDict(
        json_schema_extra={ 
            "example": {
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
            }
        }
    )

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
            "example": {"PercChangeMinutes": 45.02, "CurrentEquipmentDays": 238}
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
                {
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
                {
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
