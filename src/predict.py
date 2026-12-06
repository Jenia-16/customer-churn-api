import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "artifacts" / "churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"


def load_model_and_metadata() -> tuple[Any, dict]:
    """
    Load the trained model and its metadata.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


def predict_churn(customer_data: dict) -> dict:
    """
    Generate a churn prediction for one customer.

    Parameters
    ----------
    customer_data:
        Dictionary containing the customer's feature values.

    Returns
    -------
    dict:
        Churn probability, prediction, and threshold information.
    """

    model, metadata = load_model_and_metadata()

    feature_columns = metadata["feature_columns"]
    threshold = float(metadata["selected_threshold"])

    missing_columns = [
        column
        for column in feature_columns
        if column not in customer_data
    ]

    if missing_columns:
        raise ValueError(
            "Missing required feature(s): "
            + ", ".join(missing_columns)
        )

    # Use only the features expected by the model
    # and preserve the training column order.
    model_input = {
        column: customer_data[column]
        for column in feature_columns
    }

    input_dataframe = pd.DataFrame(
        [model_input],
        columns=feature_columns
    )

    churn_probability = float(
        model.predict_proba(input_dataframe)[0][1]
    )

    will_churn = churn_probability >= threshold

    if will_churn:
        risk_level = "high"
    else:
        risk_level = "low"

    return {
        "churn_probability": round(churn_probability, 4),
        "will_churn": bool(will_churn),
        "risk_level": risk_level,
        "threshold": threshold,
        "model_name": metadata["model_name"]
    }