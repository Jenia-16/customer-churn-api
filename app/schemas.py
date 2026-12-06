from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """
    Input data required for one churn prediction.
    """

    model_config = ConfigDict(extra="forbid")

    credit_score: int = Field(
        ...,
        alias="CreditScore",
        ge=300,
        le=850,
        description="Customer credit score."
    )

    geography: Literal[
        "France",
        "Germany",
        "Spain"
    ] = Field(
        ...,
        alias="Geography",
        description="Customer country."
    )

    gender: Literal[
        "Female",
        "Male"
    ] = Field(
        ...,
        alias="Gender",
        description="Customer gender."
    )

    age: int = Field(
        ...,
        alias="Age",
        ge=18,
        le=100,
        description="Customer age."
    )

    tenure: int = Field(
        ...,
        alias="Tenure",
        ge=0,
        le=10,
        description="Number of years the customer has been with the bank."
    )

    balance: float = Field(
        ...,
        alias="Balance",
        ge=0,
        description="Customer account balance."
    )

    num_of_products: int = Field(
        ...,
        alias="NumOfProducts",
        ge=1,
        le=4,
        description="Number of bank products owned."
    )

    has_cr_card: Literal[0, 1] = Field(
        ...,
        alias="HasCrCard",
        description="Whether the customer has a credit card."
    )

    is_active_member: Literal[0, 1] = Field(
        ...,
        alias="IsActiveMember",
        description="Whether the customer is an active member."
    )

    estimated_salary: float = Field(
        ...,
        alias="EstimatedSalary",
        ge=0,
        description="Estimated customer salary."
    )


class PredictionResponse(BaseModel):
    """
    Output returned by the churn prediction API.
    """

    churn_probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Probability that the customer will churn."
    )

    will_churn: bool = Field(
        ...,
        description="Whether the probability exceeds the selected threshold."
    )

    risk_level: Literal[
        "low",
        "high"
    ] = Field(
        ...,
        description="Risk category based on the selected threshold."
    )

    threshold: float = Field(
        ...,
        ge=0,
        le=1,
        description="Classification threshold used by the model."
    )

    model_name: str = Field(
        ...,
        description="Name of the trained model."
    )