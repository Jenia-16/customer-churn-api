from fastapi import FastAPI, HTTPException

from app.schemas import CustomerFeatures, PredictionResponse
from src.predict import load_model_and_metadata, predict_churn


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "A REST API that predicts whether a bank customer "
        "is likely to churn."
    ),
    version="1.0.0"
)


@app.get("/health")
def health_check() -> dict:
    """
    Check whether the API and model are available.
    """

    try:
        load_model_and_metadata()

        return {
            "status": "ok",
            "model_loaded": True
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not available."
        )


@app.get("/model-info")
def model_info() -> dict:
    """
    Return information about the loaded model.
    """

    try:
        _, metadata = load_model_and_metadata()

        return {
            "model_name": metadata["model_name"],
            "target_column": metadata["target_column"],
            "feature_count": len(metadata["feature_columns"]),
            "feature_columns": metadata["feature_columns"],
            "selected_threshold": metadata["selected_threshold"],
            "test_metrics": metadata["test_metrics"]
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model metadata is not available."
        )


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """
    Predict churn probability for one customer.
    """

    try:
        # Convert the validated Pydantic object into the
        # original dataset column names expected by the model.
        customer_data = customer.model_dump(
            by_alias=True
        )

        result = predict_churn(customer_data)

        return PredictionResponse.model_validate(result)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not available."
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected prediction error occurred."
        )
@app.get("/")
def root() -> dict:
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model-info"
    }